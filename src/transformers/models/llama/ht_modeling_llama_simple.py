# coding=utf-8
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from typing import Callable, List, Optional, Tuple, Union

import torch
import torch.utils.checkpoint
from torch import nn
import torch.nn.functional as F
from ...activations import ACT2FN
from ...cache_utils import Cache, DynamicCache, StaticCache
from ...generation import GenerationMixin
from ...modeling_attn_mask_utils import AttentionMaskConverter
from ...integrations import use_kernel_forward_from_hub
from ...masking_utils import create_causal_mask, sdpa_mask
from ...modeling_flash_attention_utils import FlashAttentionKwargs
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    QuestionAnsweringModelOutput,
    SequenceClassifierOutputWithPast,
    TokenClassifierOutput,
)
from ...modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...pytorch_utils import ALL_LAYERNORM_LAYERS
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple, logging
from ...utils.ht_basic_torch_utils import get_tensor_fingerprint
from .configuration_llama import LlamaConfig
from ...utils.ht_sdpa_attention_simple import SdpaAttentionSimple

logger = logging.get_logger(__name__)

class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        LlamaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


ALL_LAYERNORM_LAYERS.append(LlamaRMSNorm)


class LlamaRotaryEmbedding(nn.Module):
    def __init__(self, config: LlamaConfig, device=None):
        super().__init__()
        # BC: "rope_type" was originally "type"
        if hasattr(config, "rope_scaling") and config.rope_scaling is not None:
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    def _dynamic_frequency_update(self, position_ids, device):
        """
        dynamic RoPE layers should recompute `inv_freq` in the following situations:
        1 - growing beyond the cached sequence length (allow scaling)
        2 - the current sequence length is in the original scale (avoid losing precision with small sequences)
        """
        seq_len = torch.max(position_ids) + 1
        if seq_len > self.max_seq_len_cached:  # growth
            inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device, seq_len=seq_len)
            self.register_buffer("inv_freq", inv_freq, persistent=False)  # TODO joao: may break with compilation
            self.max_seq_len_cached = seq_len

        if seq_len < self.original_max_seq_len and self.max_seq_len_cached > self.original_max_seq_len:  # reset
            # This .to() is needed if the model has been moved to a device after being initialized (because
            # the buffer is automatically moved, but not the original copy)
            self.original_inv_freq = self.original_inv_freq.to(device)
            self.register_buffer("inv_freq", self.original_inv_freq, persistent=False)
            self.max_seq_len_cached = self.original_max_seq_len

    @torch.no_grad()
    def forward(self, x, position_ids, layer_id=0):
        if "dynamic" in self.rope_type:
            self._dynamic_frequency_update(position_ids, device=x.device)

        offset = layer_id * 1e-38
        position_ids = position_ids + offset
        # Core RoPE block
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()

        # Force float32 (see https://github.com/huggingface/transformers/pull/29285)
        device_type = x.device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()

        # Advanced RoPE types (e.g. yarn) apply a post-processing scaling factor, equivalent to scaling attention
        cos = cos * self.attention_scaling
        sin = sin * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)




def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`, *optional*):
            Deprecated and unused.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class LlamaMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=config.mlp_bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


class LlamaAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        print(f"LlamaAttention[{self.layer_idx}] hidden_size: {config.hidden_size}, num_attention_heads: {config.num_attention_heads}, num_key_value_heads: {config.num_key_value_heads}, num_key_value_groups: {self.num_key_value_groups}, head_dim: {self.head_dim}, scaling: {self.scaling}")
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.mute = True

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.rotary_emb = LlamaRotaryEmbedding(config=config)
        self.decode_ctx_len = 128 + 1 ## past_key_value=128, attn_mask=129
        self.left_true_right_false = True
        self.use_sdpa_simple = True
        self.sdpa_attn_simple = SdpaAttentionSimple(layer_idx=self.layer_idx, fill_val_fp32=-1024.0)
        print(f"LlamaAttention[{self.layer_idx}] use_sdpa_simple: {self.use_sdpa_simple}, q_proj: {self.q_proj.weight.shape}, k_proj: {self.k_proj.weight.shape}, v_proj: {self.v_proj.weight.shape}, o_proj: {self.o_proj.weight.shape}")

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: Optional[torch.LongTensor],
        attention_mask: Optional[torch.Tensor],
        past_key_value: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        print(f"[LlamaAttention][qkv_proj] query_states: {query_states.shape}, key_states: {key_states.shape}, value_states: {value_states.shape}") if not self.mute else None

        cos, sin = self.rotary_emb(hidden_states, position_ids, self.layer_idx)
        ''' ## <fingerprint checkpoint>
        if self.layer_idx % 8 == 0:
            get_tensor_fingerprint(cos, f"cos_{self.layer_idx}")
            get_tensor_fingerprint(sin, f"sin_{self.layer_idx}")
        ''' ## <fingerprint checkpoint>

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        print(f"[LlamaAttention][rotary_pos_emb] query_states: {query_states.shape}, key_states: {key_states.shape}") if not self.mute else None

        # save current key_states and value_states for returning as present_key_value
        current_key = key_states
        current_value = value_states

        if past_key_value is not None:
            assert position_ids.shape[1] == 1, f"decode model invalid position_ids shape: {position_ids.shape}"
            past_i_key = past_key_value[0]
            past_i_value = past_key_value[1]
            print(f"[LlamaAttention] past_{self.layer_idx}_key: {past_i_key.shape}, past_{self.layer_idx}_value: {past_i_value.shape}") if not self.mute else None
            ## concat past_key_value with current_key_value
            key_states = torch.cat([past_i_key, current_key], dim=2)
            value_states = torch.cat([past_i_value, current_value], dim=2)
            print(f"[LlamaAttention] concat_key_states: {key_states.shape}, concat_value_states: {value_states.shape}") if not self.mute else None

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation == "sdpa" and kwargs.get("output_attentions", False):
            logger.warning_once(
                "`torch.nn.functional.scaled_dot_product_attention` does not support `output_attentions=True`. Falling back to "
                'eager attention. This warning can be removed using the argument `attn_implementation="eager"` when loading the model.'
            )
        else:
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        if self.use_sdpa_simple:
            attn_output, attn_weights = self.sdpa_attn_simple.sdpa_attention_forward_4d(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                **kwargs,
            )
        else:
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                **kwargs,
            )
        print(f"[LlamaAttention][attention_interface] attn_output: {attn_output.shape}, attn_weights: {attn_weights.shape if attn_weights is not None else None} \n\n") if not self.mute else None

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        # add present_key_value to return
        present_key_value = (current_key, current_value)
        return attn_output, attn_weights, present_key_value


# class LlamaDecoderLayer(GradientCheckpointingLayer):
class LlamaDecoderLayer(nn.Module):
    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = LlamaAttention(config=config, layer_idx=layer_idx)

        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # necessary, but kept here for BC
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        # hidden_states, self_attn_weights = self.self_attn(
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)

        # add present_key_value to outputs
        if use_cache:
            outputs += (present_key_value,)

        return outputs


class LlamaPreTrainedModelSimple(PreTrainedModel):
    config_class = LlamaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["LlamaDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _supports_cache_class = True
    _supports_quantized_cache = True
    _supports_static_cache = True
    _supports_attention_backend = True

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, LlamaRMSNorm):
            module.weight.data.fill_(1.0)


class LlamaModelSimple(LlamaPreTrainedModelSimple, GenerationMixin):
    def __init__(self, config: LlamaConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [LlamaDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.padding_left_true_right_false = True
        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def attn_mask_bool_to_float(self, attn_mask_bool: torch.Tensor, num_attention_heads:int=None, fill_val_fp32 = float("-inf")):
        # num_attention_heads = 32
        # prefill_padding_length = 64
        assert num_attention_heads is not None, "num_attention_heads must be provided"
        attn_bias = torch.zeros(size=[1, num_attention_heads, attn_mask_bool.shape[-2], attn_mask_bool.shape[-1]], dtype=torch.float, device=attn_mask_bool.device)
        attn_bias.masked_fill_(attn_mask_bool.logical_not(), fill_val_fp32)
        print(f"[attn_mask_bool_to_float] attn_bias: {attn_bias.shape}")
        return attn_bias

    '''
        1) (gather) input_ids --> inputs_embeds
        2) (mask_fill) attention_mask_2d_int --> attention_mask_4d_float
        3) history_kv_len for multi-round dialogs
    '''
    def preproc(
        self,
        input_ids_2d_int: torch.Tensor,
        attention_mask_2d_int: torch.Tensor,
        prefill_true_decode_false: bool = True,
        prefill_padding_length: int = 64,
        decode_padding_length: int = 129,
        history_kv_len: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        print(f"\n\n[preproc] input_ids_2d_int({input_ids_2d_int.dtype}): {input_ids_2d_int.shape}, attention_mask_2d_int({attention_mask_2d_int.dtype}): {attention_mask_2d_int.shape}")
        assert input_ids_2d_int.ndim == 2, "input_ids_2d_int must be 2D"
        assert input_ids_2d_int.dtype == torch.int64, "input_ids_2d_int must be int"
        assert attention_mask_2d_int.ndim == 2, "attention_mask_2d_int must be 2D"
        assert attention_mask_2d_int.dtype == torch.int64, "attention_mask_2d_int must be int"

        pad_token_id = self.config.pad_token_id
        if pad_token_id is None:
            if self.padding_left_true_right_false:
                pad_token_id = self.config.bos_token_id
            else:
                pad_token_id = self.config.eos_token_id[-1] if (type(self.config.eos_token_id)==list) else self.config.eos_token_id

        ## do mask broadcast
        kv_offset = 0
        cache_position = None
        position_ids = None
        causal_mask_4d_bool = None
        real_kv_len = attention_mask_2d_int.shape[1]
        if prefill_true_decode_false:
            print(f"[preproc][prefil] pad_token_id: {pad_token_id}, prefill_padding_length: {prefill_padding_length}, real_kv_len: {real_kv_len}")
            ## do padding
            if self.padding_left_true_right_false:
                # attention_mask = inputs_tokens["attention_mask"]
                pad_length = prefill_padding_length - real_kv_len
                input_ids_2d_int = F.pad(input_ids_2d_int, (pad_length, 0, 0, 0), "constant", pad_token_id)
                print(f"[preproc] input_ids_2d_int: {input_ids_2d_int}")
                attention_mask_2d_int = F.pad(attention_mask_2d_int, (pad_length, 0, 0, 0), "constant", 0)
                ## generate position_ids
                position_ids = attention_mask_2d_int.long().cumsum(-1) - 1
                position_ids.masked_fill_(attention_mask_2d_int == 0, 1)
                position_ids = position_ids.int()
            else:
                raise ValueError(f"right padding not supported")

            ## generate causal_mask_4d_bool
            cache_position = torch.arange(0, attention_mask_2d_int.shape[1]) ## attn_mask after padding
            ## Notice: pad_length must > 0, or return None
            causal_mask_4d_bool = sdpa_mask(
                batch_size = input_ids_2d_int.shape[0],
                cache_position = cache_position,
                kv_length = attention_mask_2d_int.shape[1],
                kv_offset = kv_offset,
                attention_mask = attention_mask_2d_int,  #.to(torch.bool),
                local_size = None,
                allow_is_causal_skip = True,
                # mask_function = causal_mask_function ## keep default mask_function
            )
        else:
            print(f"[preproc][decode] pad_token_id: {pad_token_id}, decode_padding_length: {decode_padding_length}")
            pad_length = decode_padding_length - real_kv_len
            ## TODO: do padding
            cache_position = torch.tensor([real_kv_len - 1])
            position_ids = cache_position.unsqueeze(0)
            position_ids = position_ids.int()
            attention_mask_2d_int = F.pad(attention_mask_2d_int, (pad_length, 0, 0, 0), "constant", 0)
            ## 2d_int to 4d_bool
            causal_mask_4d_bool = attention_mask_2d_int.unsqueeze(1).unsqueeze(2).to(torch.bool)

        ## do embedding
        inputs_embeds = self.embed_tokens(input_ids_2d_int)
        print(f"[preproc] input_ids_2d_int: {input_ids_2d_int.shape}, inputs_embeds: {inputs_embeds.shape}, position_ids: {position_ids.shape}")

        ## keep consistency with cpp, fill zero where inputs_embeds are pad_token_id
        ## if compare fingerprint with original huggingface model, disalbe this zero-fill.
        if prefill_true_decode_false:
            pad_length = prefill_padding_length - real_kv_len
            if self.padding_left_true_right_false:
                inputs_embeds[:, 0:pad_length, :] = 0.0
            else:
                inputs_embeds[:, real_kv_len:prefill_padding_length, :] = 0.0

        causal_mask_4d_fp32 = self.attn_mask_bool_to_float(causal_mask_4d_bool, num_attention_heads=self.config.num_attention_heads, fill_val_fp32=-1024.0)
        print(f"[preproc] attention_mask_2d_int({attention_mask_2d_int.dtype}): {attention_mask_2d_int.shape}, causal_mask_4d_bool({causal_mask_4d_bool.dtype}): {causal_mask_4d_bool.shape}, causal_mask_4d_fp32({causal_mask_4d_fp32.dtype}): {causal_mask_4d_fp32.shape}")
        return inputs_embeds, causal_mask_4d_fp32, position_ids

    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **flash_attn_kwargs: Unpack[FlashAttentionKwargs],
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training and use_cache:
            logger.warning_once(
                "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`."
            )
            use_cache = False

        # # TODO (joao): remove this exception in v4.56 -- it exists for users that try to pass a legacy cache
        # if not isinstance(past_key_values, (type(None), Cache)):
        #     raise ValueError("The `past_key_values` should be either a `Cache` object or `None`.")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            # past_key_values = DynamicCache() ## DynamicCache no longer needed
            assert position_ids.shape[1] > 1, "should be prefill, position_ids must > 1"

        # if cache_position is None:
        #     past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        #     cache_position = torch.arange(
        #         past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
        #     )

        if position_ids is None:
            # position_ids = cache_position.unsqueeze(0)
            raise ValueError("position_ids must be passed in")

        ## use pass-in causal_mask_4d_fp32
        # causal_mask = self._update_causal_mask(
        #     attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions
        # )
        causal_mask = attention_mask  ## using causal_mask_4d_fp32

        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        position_embeddings = None

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        # define next_decoder_cache
        next_decoder_cache = () if use_cache else None

        layer_idx = 0
        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            past_key_value_per_layer = None
            if past_key_values is not None:
                past_key_value_per_layer = [past_key_values[2*layer_idx], past_key_values[2*layer_idx+1]]
            layer_idx += 1

            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_value=past_key_value_per_layer,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **flash_attn_kwargs,
            )

            hidden_states = layer_outputs[0]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

            # Add present_key_value to next_decoder_cache for outputting
            if use_cache:
                next_decoder_cache += (layer_outputs[-1],)

        hidden_states = self.norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        output = BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_decoder_cache if use_cache else None,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )
        return output if return_dict else output.to_tuple()

    def _update_causal_mask(
        self,
        attention_mask: torch.Tensor,
        input_tensor: torch.Tensor,
        cache_position: torch.Tensor,
        past_key_values: Cache,
        output_attentions: bool,
    ):
        if self.config._attn_implementation == "flash_attention_2":
            if attention_mask is not None and (attention_mask == 0.0).any():
                return attention_mask
            return None

        # For SDPA, when possible, we will rely on its `is_causal` argument instead of its `attn_mask` argument, in
        # order to dispatch on Flash Attention 2. This feature is not compatible with static cache, as SDPA will fail
        # to infer the attention mask.
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        using_static_cache = isinstance(past_key_values, StaticCache)

        # When output attentions is True, sdpa implementation's forward method calls the eager implementation's forward
        if self.config._attn_implementation == "sdpa" and not using_static_cache and not output_attentions:
            if AttentionMaskConverter._ignore_causal_mask_sdpa(
                attention_mask,
                inputs_embeds=input_tensor,
                past_key_values_length=past_seen_tokens,
                is_training=self.training,
            ):
                return None

        dtype, device = input_tensor.dtype, input_tensor.device
        sequence_length = input_tensor.shape[1]
        if using_static_cache:
            target_length = past_key_values.get_max_cache_shape()
        else:
            target_length = (
                attention_mask.shape[-1]
                if isinstance(attention_mask, torch.Tensor)
                else past_seen_tokens + sequence_length + 1
            )

        # In case the provided `attention` mask is 2D, we generate a causal mask here (4D).
        causal_mask = self._prepare_4d_causal_attention_mask_with_cache_position(
            attention_mask,
            sequence_length=sequence_length,
            target_length=target_length,
            dtype=dtype,
            device=device,
            cache_position=cache_position,
            batch_size=input_tensor.shape[0],
        )

        if (
            self.config._attn_implementation == "sdpa"
            and attention_mask is not None
            and attention_mask.device.type in ["cuda", "xpu"]
            and not output_attentions
        ):
            # Attend to all tokens in fully masked rows in the causal_mask, for example the relevant first rows when
            # using left padding. This is required by F.scaled_dot_product_attention memory-efficient attention path.
            # Details: https://github.com/pytorch/pytorch/issues/110213
            min_dtype = torch.finfo(dtype).min
            causal_mask = AttentionMaskConverter._unmask_unattended(causal_mask, min_dtype)

        return causal_mask

    @staticmethod
    def _prepare_4d_causal_attention_mask_with_cache_position(
        attention_mask: torch.Tensor,
        sequence_length: int,
        target_length: int,
        dtype: torch.dtype,
        device: torch.device,
        cache_position: torch.Tensor,
        batch_size: int,
        **kwargs,
    ):
        """
        Creates a causal 4D mask of shape `(batch_size, 1, query_length, key_value_length)` from a 2D mask of shape
        `(batch_size, key_value_length)`, or if the input `attention_mask` is already 4D, do nothing.

        Args:
            attention_mask (`torch.Tensor`):
                A 2D attention mask of shape `(batch_size, key_value_length)` or a 4D attention mask of shape
                `(batch_size, 1, query_length, key_value_length)`.
            sequence_length (`int`):
                The sequence length being processed.
            target_length (`int`):
                The target length: when generating with static cache, the mask should be as long as the static cache,
                to account for the 0 padding, the part of the cache that is not filled yet.
            dtype (`torch.dtype`):
                The dtype to use for the 4D attention mask.
            device (`torch.device`):
                The device to plcae the 4D attention mask on.
            cache_position (`torch.Tensor`):
                Indices depicting the position of the input sequence tokens in the sequence.
            batch_size (`torch.Tensor`):
                Batch size.
        """
        if attention_mask is not None and attention_mask.dim() == 4:
            # In this case we assume that the mask comes already in inverted form and requires no inversion or slicing.
            causal_mask = attention_mask
        else:
            min_dtype = torch.finfo(dtype).min
            causal_mask = torch.full(
                (sequence_length, target_length), fill_value=min_dtype, dtype=dtype, device=device
            )
            if sequence_length != 1:
                causal_mask = torch.triu(causal_mask, diagonal=1)
            causal_mask *= torch.arange(target_length, device=device) > cache_position.reshape(-1, 1)
            causal_mask = causal_mask[None, None, :, :].expand(batch_size, 1, -1, -1)
            if attention_mask is not None:
                causal_mask = causal_mask.clone()  # copy to contiguous memory for in-place edit
                mask_length = attention_mask.shape[-1]
                padding_mask = causal_mask[:, :, :, :mask_length] + attention_mask[:, None, None, :].to(
                    causal_mask.device
                )
                padding_mask = padding_mask == 0
                causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
                    padding_mask, min_dtype
                )

        return causal_mask

class KwargsForCausalLM(FlashAttentionKwargs, TransformersKwargs): ...


# class LlamaForCausalLMSimple(LlamaPreTrainedModelSimple, GenerationMixin):
class LlamaForCausalLMSimple(LlamaPreTrainedModelSimple):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        super().__init__(config)
        self.model = LlamaModelSimple(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    def preproc(
        self,
        input_ids_2d_int: torch.Tensor,
        attention_mask_2d_int: torch.Tensor,
        prefill_true_decode_false: bool = True,
        prefill_padding_length: int = 64,
        decode_padding_length: int = 129,
        history_kv_len: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.model.preproc(
            input_ids_2d_int=input_ids_2d_int, 
            attention_mask_2d_int=attention_mask_2d_int, 
            prefill_true_decode_false=prefill_true_decode_false,
            prefill_padding_length=prefill_padding_length,
            decode_padding_length=decode_padding_length,
            history_kv_len=history_kv_len
        )

    # @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: Unpack[KwargsForCausalLM],
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Example:

        ```python
        >>> from transformers import AutoTokenizer, LlamaForCausalLMSimple

        >>> model = LlamaForCausalLMSimple.from_pretrained("meta-llama/Llama-2-7b-hf")
        >>> tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if input_ids is not None:
            real_seq_len = input_ids[0, -1].item()
            if real_seq_len > 1:
                pad_seq_len = input_ids.shape[1]
                ### hack position_ids, the default padding value is 1, but the fill value won't change any results.
                position_ids[:, 0:(pad_seq_len-1-real_seq_len)] = 0
                get_tensor_fingerprint(position_ids, "position_ids")
            print(f"[LlamaForCausalLMSimple] input_ids: {input_ids.shape}, attention_mask: {attention_mask.shape}")
            print(f"[LlamaForCausalLMSimple] position_ids ({position_ids.shape}), {position_ids}")

        if past_key_values is None:
            print(f"[LlamaForCausalLMSimple] past_key_values is None, should be prefill")
            assert position_ids.shape[1] > 1, "prefill should have more than one token"
        elif isinstance(past_key_values, Cache):
            raise NotImplementedError("past_key_values must be List[torch.FloatTensor]")
        else:
            assert isinstance(past_key_values, list), "past_key_values must be List[torch.FloatTensor]"
            assert len(past_key_values) == 2*self.model.config.num_hidden_layers, "past_key_values length {} must equal to num_hidden_layers 2*{}".format(len(past_key_values), self.model.config.num_hidden_layers)

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs[0]
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

class PrefillLlamaForCausalLMSimple(LlamaForCausalLMSimple):
    def __init__(self, config):
        super().__init__(config)

    def preproc(
        self,
        input_ids_2d_int: torch.Tensor,
        attention_mask_2d_int: torch.Tensor,
        prefill_padding_length: int = 64,
        history_kv_len: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.model.preproc(
            input_ids_2d_int=input_ids_2d_int, 
            attention_mask_2d_int=attention_mask_2d_int,
            prefill_true_decode_false=True,
            prefill_padding_length=prefill_padding_length,
            history_kv_len=history_kv_len
        )

    def forward(
        self,
        inputs_embeds_fp32,
        causal_mask_4d_fp32,
        position_ids_int32
    ):
        outputs = super().forward(
            inputs_embeds=inputs_embeds_fp32,
            attention_mask=causal_mask_4d_fp32,
            position_ids=position_ids_int32,
            logits_to_keep=1,  ## only keep the last logit
            use_cache=True,
            past_key_values=None,
            output_attentions=False,
            output_hidden_states=False
        )

        logits = outputs.logits

        # in outputs, past_key_values is tuple of (present_i_key, present_i_value)
        present_key_values = []
        for idx, layer_past in enumerate(outputs.past_key_values):
            (present_i_key, present_i_value) = layer_past
            present_key_values.append(present_i_key)
            present_key_values.append(present_i_value)
            # print(f"[PrefillLlamaForCausalLMSimple] present_{idx}_key: {present_i_key.shape}, present_{idx}_value: {present_i_value.shape}")

        return logits, present_key_values

class DecodeLlamaForCausalLMSimple(LlamaForCausalLMSimple):
    def __init__(self, config):
        super().__init__(config)

    def preproc(
        self,
        input_ids_2d_int: torch.Tensor,
        attention_mask_2d_int: torch.Tensor,
        decode_padding_length: int = 129,
        history_kv_len: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.model.preproc(
            input_ids_2d_int=input_ids_2d_int, 
            attention_mask_2d_int=attention_mask_2d_int,
            prefill_true_decode_false=False,
            decode_padding_length=decode_padding_length,
            history_kv_len=history_kv_len
        )

    def forward(
        self,
        inputs_embeds_fp32,
        causal_mask_4d_fp32,
        position_ids_int32,
        past_key_values:List[torch.FloatTensor],
    ):
        outputs = super().forward(
            inputs_embeds=inputs_embeds_fp32,
            attention_mask=causal_mask_4d_fp32,
            position_ids=position_ids_int32,
            logits_to_keep=1,  ## only keep the last logit
            use_cache=True,
            past_key_values=past_key_values,
            output_attentions=False,
            output_hidden_states=False
        )

        logits = outputs.logits

        # in outputs, past_key_values is tuple of (present_i_key, present_i_value)
        present_key_values = []
        for layer_past in outputs.past_key_values:
            idx = len(present_key_values)
            (present_i_key, present_i_value) = layer_past
            present_key_values.extend(layer_past)
            # print(f"[PrefillLlamaForCausalLMSimple] present_i_key[{idx}]: {present_i_key.shape}, present_i_value[{idx}]: {present_i_value.shape}")

        return logits, tuple(present_key_values)


__all__ = [
    "PrefillLlamaForCausalLMSimple",
    "DecodeLlamaForCausalLMSimple",
    "LlamaForCausalLMSimple",
    "LlamaModelSimple",
    "LlamaPreTrainedModelSimple",
]
