from typing import Optional, Tuple
import torch
from .ht_basic_torch_utils import get_tensor_fingerprint

class SdpaAttentionSimple(object):
    def __init__(self, layer_idx: int=0, fill_val_fp32: float=-1024.0):
        self.fill_val_fp32 = fill_val_fp32  ## better float("-inf")
        self.static_last_seq_len = 0
        self.layer_idx = layer_idx
        self.mute = True
        print(f"[SdpaAttentionSimple] fill_val_fp32: {self.fill_val_fp32}, layer_idx: {self.layer_idx}")

    def attn_mask_get_fingerprint(self, attn_mask: torch.Tensor):
        if self.layer_idx == 0:
            get_tensor_fingerprint(attn_mask, "attn_mask")
        # this_seq_len = attn_mask.shape[-1]
        # if this_seq_len != self.static_last_seq_len:
        #     print(f"[attn_mask_get_fingerprint] this_seq_len: {this_seq_len} != static_last_seq_len: {self.static_last_seq_len}")
        #     self.static_last_seq_len = this_seq_len
        #     get_tensor_fingerprint(attn_mask, "attn_mask")

    def attn_mask_bool_to_float(self, attn_mask_bool: torch.Tensor, query: torch.Tensor):
        if attn_mask_bool.dtype is torch.bool:
            num_attention_heads = query.shape[1]
            
            # num_attention_heads = 32
            # prefill_padding_length = 64
            attn_bias = torch.zeros(size=[1, num_attention_heads, attn_mask_bool.shape[-2], attn_mask_bool.shape[-1]], dtype=torch.float, device=attn_mask_bool.device)
            attn_bias.masked_fill_(attn_mask_bool.logical_not(), self.fill_val_fp32)
            print(f"[attn_mask_bool_to_float] attn_bias: {attn_bias.shape}") if not self.mute else None
            return attn_bias
        else:
            print(f"[attn_mask_bool_to_float] attn_mask not bool: {attn_mask_bool.dtype}, {attn_mask_bool.shape}") if not self.mute else None
            return attn_mask_bool

    def repeat_kv(self, hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
        """
        This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
        num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
        """
        batch, num_key_value_heads, slen, head_dim = hidden_states.shape
        if n_rep == 1:
            return hidden_states
        hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        print(f"[repeat_kv] k/v: {hidden_states.shape}, batch: {batch}, num_key_value_heads: {num_key_value_heads}, n_rep: {n_rep}, slen: {slen}, head_dim: {head_dim}") if not self.mute else None
        return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

    # https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
    def simple_scaled_dot_product_attention(
        self, 
        query, 
        key, 
        value, 
        attn_mask=None, 
        dropout_p=0.0,
        scale=None, 
        is_causal=False, 
        enable_gqa=False
    ) -> torch.Tensor:
        L, S = query.size(-2), key.size(-2)
        scale_factor = 1 / math.sqrt(query.size(-1)) if scale is None else scale
        attn_bias = torch.zeros(size=[1, 1, L, S], dtype=query.dtype, device=query.device)
        # print(f"[simple_scaled_dot_product_attention][inputs] query: {query.shape}, key: {key.shape}, value: {value.shape}")
        # print(f"[simple_scaled_dot_product_attention][inputs] L: {L}, S: {S}, scale_factor: {scale_factor}, dropout_p: {dropout_p}, is_causal: {is_causal}, enable_gqa: {enable_gqa}, attn_bias: {attn_bias.shape}")
        if is_causal:
            assert attn_mask is None
            temp_mask = torch.ones(size=[1, 1, L, S], dtype=torch.bool).tril(diagonal=0)
            ## False && [-inf] means deprecate, attn_bias[idx] with mask=False will be deprecated
            attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
            attn_bias.to(query.dtype)
            # print(f"[simple_scaled_dot_product_attention][is_causal] temp_mask: {temp_mask.shape} attn_bias: {attn_bias.shape}")
            # print(f"[simple_scaled_dot_product_attention][is_causal] \nattn_bias: {attn_bias}")

        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn_bias.masked_fill_(attn_mask.logical_not(), float("-inf"))
                # print(f"[simple_scaled_dot_product_attention][attn_mask bool] attn_mask: {attn_mask.shape} attn_bias: {attn_bias.shape}")
            else:
                attn_bias = attn_mask + attn_bias
                # print(f"[simple_scaled_dot_product_attention][attn_mask float] attn_mask: {attn_mask.shape} attn_bias: {attn_bias.shape}")

        if enable_gqa:
            key = key.repeat_interleave(query.size(-3)//key.size(-3), -3)
            value = value.repeat_interleave(query.size(-3)//value.size(-3), -3)
            raise NotImplementedError(f"[simple_scaled_dot_product_attention][enable_gqa] key: {key.shape} value: {value.shape}")

        attn_weight = query @ key.transpose(-2, -1) * scale_factor
        print(f"[simple_scaled_dot_product_attention][query @ key] attn_weight: {attn_weight.shape} scale_factor: {scale_factor}") if not self.mute else None
        # get_tensor_fingerprint(attn_weight, "attn_weight-1")
        attn_weight += attn_bias
        # get_tensor_fingerprint(attn_weight, "attn_weight-2")
        # print(f"[simple_scaled_dot_product_attention][attn_weight += attn_bias] attn_weight: {attn_weight.shape} attn_bias: {attn_bias.shape}")
        attn_weight = torch.softmax(attn_weight, dim=-1)
        # get_tensor_fingerprint(attn_weight, "attn_weight-3")
        # print(f"[simple_scaled_dot_product_attention][softmax] attn_weight: {attn_weight.shape}")
        attn_weight = torch.dropout(attn_weight, dropout_p, train=False)
        # get_tensor_fingerprint(attn_weight, "attn_weight-3")
        # print(f"[simple_scaled_dot_product_attention][dropout] attn_weight: {attn_weight.shape}")
        attn_output = attn_weight @ value
        # get_tensor_fingerprint(attn_weight, "attn_weight-4")
        # print(f"[simple_scaled_dot_product_attention][output] attn_weights: {attn_weight.shape}, value: {value.shape}, attn_output: {attn_output.shape}")
        return attn_output

    def sdpa_attention_forward_4d(
        self,
        module: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        dropout: float = 0.0,
        scaling: Optional[float] = None,
        is_causal: Optional[bool] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, None]:
        if kwargs.get("output_attentions", False) or kwargs.get("head_mask", None) is not None:
            raise NotImplementedError(
                "`sdpa` attention does not support `output_attentions=True` or `head_mask`."
                " Please set your attention to `eager` if you want any of these features."
            )

        if hasattr(module, "num_key_value_groups"):
            key = self.repeat_kv(key, module.num_key_value_groups)
            value = self.repeat_kv(value, module.num_key_value_groups)

        if attention_mask is not None and attention_mask.ndim == 4:
            # attention_mask = attention_mask[:, :, :, : key.shape[-2]]
            if attention_mask.shape[-1] != key.shape[-2]:
                raise NotImplementedError(f"attention_mask.shape[-1] ({attention_mask.shape}) != key.shape[-2] ({key.shape})")

        # SDPA with memory-efficient backend is bugged with non-contiguous inputs and custom attn_mask for some torch versions
        # Reference: https://github.com/pytorch/pytorch/issues/112577.
        query = query.contiguous()
        key = key.contiguous()
        value = value.contiguous()

        # We dispatch to SDPA's Flash Attention or Efficient kernels via this `is_causal` if statement instead of an inline conditional assignment
        # in SDPA to support both torch.compile's dynamic shapes and full graph options. An inline conditional prevents dynamic shapes from compiling.
        # Note that it is important to check first for the shape, otherwise compile will fail with `argument 'is_causal' must be bool, not SymBool`
        if is_causal is None:
            # The last condition is for encoder (decoder) models which specify this by passing their own `is_causal` flag
            # This is mainly due to those models having mixed implementations for encoder, decoder, and encoder-decoder attns
            is_causal = query.shape[2] > 1 and attention_mask is None and getattr(module, "is_causal", True)

        # Shapes (e.g. query.shape[2]) are tensors during jit tracing, resulting in `is_causal` being a tensor.
        # We convert it to a bool for the SDPA kernel that only accepts bools.
        if torch.jit.is_tracing() and isinstance(is_causal, torch.Tensor):
            is_causal = is_causal.item()

        ### broadcast attention_mask
        attention_mask = self.attn_mask_bool_to_float(attention_mask, query)
        # self.attn_mask_get_fingerprint(attention_mask)

        attn_output = torch.nn.functional.scaled_dot_product_attention(
        # attn_output = self.simple_scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=dropout,
            scale=scaling,
            is_causal=is_causal,
        )
        attn_output = attn_output.transpose(1, 2).contiguous()
        print(f"[sdpa_attention_forward_4d][{self.layer_idx}] is_causal: {is_causal}, scale: {scaling}, query ({query.dtype}): {query.shape}, key: {key.shape}, value: {value.shape}, attention_mask ({attention_mask.dtype if attention_mask is not None else None}): {attention_mask.shape if attention_mask is not None else None}, attn_output: {attn_output.shape if attn_output is not None else None}") if not self.mute else None
        # print(f"[sdpa_attention_forward] attention_mask: {attention_mask}")

        ''' ## <fingerprint checkpoint>
        if self.layer_idx %8 == 0:
            get_tensor_fingerprint(query, "query")
            get_tensor_fingerprint(key, "key")
            get_tensor_fingerprint(value, "value")
            get_tensor_fingerprint(attention_mask, "attention_mask")
            get_tensor_fingerprint(attn_output, "attn_output")
        ''' ## <fingerprint checkpoint>

        return attn_output, None
