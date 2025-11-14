# Copyright 2024 The Qwen team, Alibaba Group and The HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch llama model."""

import os, sys, random, json, time
import unittest
import onnxruntime as ort
from typing import Final, Dict, List, Tuple
import numpy as np
from packaging import version
sys.path.insert(0, "/home/hugoliu/github/hf/hf_transformers/src")
# sys.path.insert(0, "/home/hugoliu/alaska/ws_llm/hf_transformers/transformers/src")  # insert at beginning to prioritize
from transformers import AutoTokenizer, StaticCache, is_torch_available, LlamaTokenizer, GPT2TokenizerFast
from transformers.generation.configuration_utils import GenerationConfig
from transformers.testing_utils import (
    Expectations,
    cleanup,
    require_read_token,
    require_torch,
    require_torch_accelerator,
    slow,
    torch_device,
)

# from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
import onnx
from onnxsim import simplify
from onnx.external_data_helper import convert_model_to_external_data
from transformers.utils.ht_compress_onnx_model import compress_onnx_model, uncompress_onnx_model
# from transformers.masking_utils import sdpa_mask
from transformers.utils.ht_basic_torch_utils import get_tensor_fingerprint
if is_torch_available():
    import torch
    import torch.nn.functional as F
    from transformers import (
        LlamaForCausalLMSimple,
        PrefillLlamaForCausalLMSimple,
        DecodeLlamaForCausalLMSimple
        # LlamaModel,
        # LlamaTokenizer,
    )

def merge_onnx_data_and_simplify(model_path:str):
    onnx.checker.check_model(model_path, full_check=True)
    model_dir_name = os.path.dirname(model_path)
    print(f"[merge_onnx_data_and_simplify] model_dir_name: {model_dir_name}")
    onnx_model = onnx.load(model_path)
    print(f"[merge_onnx_data_and_simplify] opset_import: {onnx_model.opset_import}, ir_version: {onnx_model.ir_version}")

    model_comp, removed_inits = compress_onnx_model(onnx_model)
    print(f"compress_onnx_model, removed_inits: {len(removed_inits)}")

    model_simp, check = simplify(model_comp)
    if not check:
        raise ValueError(f"simplify compressed model {model_path} failed")
    print(f"simplify model {model_path} success")

    model_simp = uncompress_onnx_model(model_simp, removed_inits)
    print(f"uncompress model success")

    if check:
        sim_model_path = model_path.replace(".onnx", "_simp.onnx")

        external_file = os.path.basename(sim_model_path) + ".data"
        convert_model_to_external_data(
                model_simp,
                all_tensors_to_one_file=True,
                location=external_file,
                size_threshold=1024,
                convert_attribute=False)

        onnx.save(model_simp, sim_model_path) ## save_as_external_data=True
        print(f"[merge_onnx_data_and_simplify] save simp model to: {sim_model_path}")
        ## remove old files.
        keep_files = [sim_model_path, sim_model_path+".data"]
        for filename in os.listdir(model_dir_name):
            file_path = os.path.join(model_dir_name, filename)
            if os.path.isfile(file_path) and file_path not in keep_files:
                try:
                    os.remove(file_path)
                    print(f"remove: {file_path}")
                except Exception as e:
                    print(f"remove {file_path} error: {e}")
    else:
        print("Failed to simplify model.")
    return

class OrtModelInfer(object):
    def __init__(self):
        print(f"[OrtModelInfer] init...")
        print(f"[OrtModelInfer] ort.get_version_string: {ort.get_version_string()}")
        print(f"[OrtModelInfer] ort.get_build_info: {ort.get_build_info()}")
        print(f"[OrtModelInfer] ort.get_device: {ort.get_device()}")
        # print("ort.get_all_providers: {}".format(ort.get_all_providers()))
        print(f"[OrtModelInfer] ort.get_available_providers: {ort.get_available_providers()}")
        ort.set_default_logger_severity(0)
        ort.set_default_logger_verbosity(0)
        print(f"[OrtModelInfer] set ort log verbose")

    def LoadModel(self, model_path:str):
        self.sess = ort.InferenceSession(model_path)
        self.model_input_names = [input.name for input in self.sess.get_inputs()]
        self.model_input_shapes = [input.shape for input in self.sess.get_inputs()]
        self.model_output_names = [output.name for output in self.sess.get_outputs()]
        print(f"[LoadModel] {model_path} model_input_names: {self.model_input_names}, model_output_names: {self.model_output_names}")

    def RunModel(self, input_tensors:List[np.array]=None):
        if input_tensors is None:
            raise ValueError("[RunModel] input_tensors is None")

        ### make input dict
        input_dict = {}
        for idx in range(len(self.model_input_names)):
            input_tensor = input_tensors[idx]
            input_dict[self.model_input_names[idx]] = input_tensor
            print(f"[RunModel] input_tensor[{idx}], name: {self.model_input_names[idx]}, shape: {input_tensor.shape}")
            # print(f"[RunModel] input_tensor[{idx}]: {input_tensor}")

        tick = time.time()
        # for i in range(100):
        output_tensors = self.sess.run(self.model_output_names, input_dict)
        # print("[RunModel] total output tensors: {}".format(len(output_tensors)))
        # print(f"[RunModel] per frame time: {(time.time()-tick)/100} sec")

        for idx in range(len(output_tensors)):
            output_tensor = output_tensors[idx]
            print(f"[RunModel] output_tensor[{idx}], name: {self.model_output_names[idx]}, shape: {output_tensor.shape}")
            # print(f"[RunModel] output_tensor[{idx}]: {output_tensor}")
        return output_tensors


@require_torch
class Llama2A3SimpleTest(unittest.TestCase):
    # @unittest.skip("skip Llama2A3SimpleTest")
    @classmethod
    ### run once before all tests
    def setUpClass(self):
        print(f"Llama2A3SimpleTest setUpClass")
        ## https://www.modelscope.cn/models/modelscope/Llama-2-7b-chat-ms
        ## https://www.modelscope.cn/models/LLM-Research/Llama-3.2-3B-Instruct
        ## self.hf_model_path = "/mnt/c/hugo/CNB/hf_data/Llama-3.2-1B-Instruct"
        self.hf_model_path = "/home/hugoliu/alaska/ws_llm/hf_data/Llama-3.2-1B-Instruct"
        # self.hf_model_path = "/home/hugoliu/alaska/ws_llm/hf_data/Llama-2-7b-chat-ms"
        self.config = None
        self.fp32_true_bf16_false = False
        ## sumcheck of bf16 is different from fp32
        self.load_llama2a3_prefill_model(cast_fp32=self.fp32_true_bf16_false)
        self.load_llama2a3_decode_model(cast_fp32=self.fp32_true_bf16_false)
        self.simplify_onnx = True
        self.prefill_padding_length = 128
        self.max_new_tokens = 64
        self.max_ctx_len = 1024
        self.decode_padding_length = self.max_ctx_len + 1
        ## reserve 2*N kv cache
        self.clear_kv_cache()

    ### run once after all tests
    # @unittest.skip("skip Llama2A3SimpleTest")
    @classmethod
    def tearDownClass(self):
        print(f"Llama2A3SimpleTest tearDownClass")

    @classmethod
    def get_embedding_info(self, embedding_weight):
        return {
            'shape': embedding_weight.shape,
            'dtype': embedding_weight.dtype,
            'vocab_size': embedding_weight.shape[0],
            'hidden_size': embedding_weight.shape[1],
        }

    @classmethod
    def load_llama2a3_prefill_model(self, cast_fp32:bool = False):
        print(f"loading model from {self.hf_model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.hf_model_path,
        )
        # print(f"get_chat_template: {tokenizer.get_chat_template()}")
        print(f"eos_token: {self.tokenizer.eos_token}")
        # tokenizer.eos_token = "</s>"
        if "Llama-3.2" in self.hf_model_path:
            llama3d2_chat_template = "{{- bos_token }}\n{%- if custom_tools is defined %}\n    {%- set tools = custom_tools %}\n{%- endif %}\n{%- if not tools_in_user_message is defined %}\n    {%- set tools_in_user_message = true %}\n{%- endif %}\n{%- if not date_string is defined %}\n    {%- if strftime_now is defined %}\n        {%- set date_string = strftime_now(\"%d %b %Y\") %}\n    {%- else %}\n        {%- set date_string = \"26 Jul 2024\" %}\n    {%- endif %}\n{%- endif %}\n{%- if not tools is defined %}\n    {%- set tools = none %}\n{%- endif %}\n\n{#- This block extracts the system message, so we can slot it into the right place. #}\n{%- if messages[0]['role'] == 'system' %}\n    {%- set system_message = messages[0]['content']|trim %}\n    {%- set messages = messages[1:] %}\n{%- else %}\n    {%- set system_message = \"\" %}\n{%- endif %}\n\n{#- System message #}\n{{- \"<|start_header_id|>system<|end_header_id|>\\n\\n\" }}\n{%- if tools is not none %}\n    {{- \"Environment: ipython\\n\" }}\n{%- endif %}\n {%- if tools is not none and not tools_in_user_message %}\n    {{- \"You have access to the following functions. To call a function, please respond with JSON for a function call.\" }}\n    {{- 'Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.' }}\n    {{- \"Do not use variables.\\n\\n\" }}\n    {%- for t in tools %}\n        {{- t | tojson(indent=4) }}\n        {{- \"\\n\\n\" }}\n    {%- endfor %}\n{%- endif %}\n{{- system_message }}\n{{- \"<|eot_id|>\" }}\n\n{#- Custom tools are passed in a user message with some extra guidance #}\n{%- if tools_in_user_message and not tools is none %}\n    {#- Extract the first user message so we can plug it in here #}\n    {%- if messages | length != 0 %}\n        {%- set first_user_message = messages[0]['content']|trim %}\n        {%- set messages = messages[1:] %}\n    {%- else %}\n        {{- raise_exception(\"Cannot put tools in the first user message when there's no first user message!\") }}\n{%- endif %}\n    {{- '<|start_header_id|>user<|end_header_id|>\\n\\n' -}}\n    {{- \"Given the following functions, please respond with a JSON for a function call \" }}\n    {{- \"with its proper arguments that best answers the given prompt.\\n\\n\" }}\n    {{- 'Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.' }}\n    {{- \"Do not use variables.\\n\\n\" }}\n    {%- for t in tools %}\n        {{- t | tojson(indent=4) }}\n        {{- \"\\n\\n\" }}\n    {%- endfor %}\n    {{- first_user_message + \"<|eot_id|>\"}}\n{%- endif %}\n\n{%- for message in messages %}\n    {%- if not (message.role == 'ipython' or message.role == 'tool' or 'tool_calls' in message) %}\n        {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n'+ message['content'] | trim + '<|eot_id|>' }}\n    {%- elif 'tool_calls' in message %}\n        {%- if not message.tool_calls|length == 1 %}\n            {{- raise_exception(\"This model only supports single tool-calls at once!\") }}\n        {%- endif %}\n        {%- set tool_call = message.tool_calls[0].function %}\n        {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' -}}\n        {{- '{\"name\": \"' + tool_call.name + '\", ' }}\n        {{- '\"parameters\": ' }}\n        {{- tool_call.arguments | tojson }}\n        {{- \"}\" }}\n        {{- \"<|eot_id|>\" }}\n    {%- elif message.role == \"tool\" or message.role == \"ipython\" %}\n        {{- \"<|start_header_id|>ipython<|end_header_id|>\\n\\n\" }}\n        {%- if message.content is mapping or message.content is iterable %}\n            {{- message.content | tojson }}\n        {%- else %}\n            {{- message.content }}\n        {%- endif %}\n        {{- \"<|eot_id|>\" }}\n    {%- endif %}\n{%- endfor %}\n{%- if add_generation_prompt %}\n    {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}\n{%- endif %}\n"
            self.tokenizer.chat_template = llama3d2_chat_template

        self.prefill_model = PrefillLlamaForCausalLMSimple.from_pretrained(
            self.hf_model_path, 
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        if cast_fp32:
            self.prefill_model.to(torch.float32)
        self.prefill_model.eval()
        self.config = self.prefill_model.config
        self.pad_token_id = self.config.pad_token_id
        self.bos_token_id = self.config.bos_token_id
        self.eos_token_id = self.config.eos_token_id if (type(self.config.eos_token_id)==list) else [self.config.eos_token_id]
        self.num_hidden_layers = self.config.num_hidden_layers
        self.num_attention_heads = self.config.num_attention_heads
        self.num_key_value_heads = self.config.num_key_value_heads
        self.head_dim = self.config.hidden_size // self.num_attention_heads
        print(f"[load_llama2a3_prefill_model] num_hidden_layers: {self.num_hidden_layers}, pad_token_id: {self.pad_token_id}, bos_token_id: {self.bos_token_id}, eos_token_id: {self.eos_token_id}")
        # self.prefill_emb_layer = self.prefill_model.get_input_embeddings()
        # print(f"[load_llama2a3_prefill_model] emb_layer: {self.get_embedding_info(self.prefill_emb_layer.weight.data)}")

    @classmethod
    def load_llama2a3_decode_model(self, cast_fp32:bool = False):
        print(f"loading model from {self.hf_model_path}")
        ''' ## export decoder doesn't need tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.hf_model_path,
        )
        # print(f"get_chat_template: {tokenizer.get_chat_template()}")
        print(f"eos_token: {self.tokenizer.eos_token}")
        # tokenizer.eos_token = "</s>"
        if "Llama-3.2" in self.hf_model_path:
            llama3d2_chat_template = "{{- bos_token }}\n{%- if custom_tools is defined %}\n    {%- set tools = custom_tools %}\n{%- endif %}\n{%- if not tools_in_user_message is defined %}\n    {%- set tools_in_user_message = true %}\n{%- endif %}\n{%- if not date_string is defined %}\n    {%- if strftime_now is defined %}\n        {%- set date_string = strftime_now(\"%d %b %Y\") %}\n    {%- else %}\n        {%- set date_string = \"26 Jul 2024\" %}\n    {%- endif %}\n{%- endif %}\n{%- if not tools is defined %}\n    {%- set tools = none %}\n{%- endif %}\n\n{#- This block extracts the system message, so we can slot it into the right place. #}\n{%- if messages[0]['role'] == 'system' %}\n    {%- set system_message = messages[0]['content']|trim %}\n    {%- set messages = messages[1:] %}\n{%- else %}\n    {%- set system_message = \"\" %}\n{%- endif %}\n\n{#- System message #}\n{{- \"<|start_header_id|>system<|end_header_id|>\\n\\n\" }}\n{%- if tools is not none %}\n    {{- \"Environment: ipython\\n\" }}\n{%- endif %}\n {%- if tools is not none and not tools_in_user_message %}\n    {{- \"You have access to the following functions. To call a function, please respond with JSON for a function call.\" }}\n    {{- 'Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.' }}\n    {{- \"Do not use variables.\\n\\n\" }}\n    {%- for t in tools %}\n        {{- t | tojson(indent=4) }}\n        {{- \"\\n\\n\" }}\n    {%- endfor %}\n{%- endif %}\n{{- system_message }}\n{{- \"<|eot_id|>\" }}\n\n{#- Custom tools are passed in a user message with some extra guidance #}\n{%- if tools_in_user_message and not tools is none %}\n    {#- Extract the first user message so we can plug it in here #}\n    {%- if messages | length != 0 %}\n        {%- set first_user_message = messages[0]['content']|trim %}\n        {%- set messages = messages[1:] %}\n    {%- else %}\n        {{- raise_exception(\"Cannot put tools in the first user message when there's no first user message!\") }}\n{%- endif %}\n    {{- '<|start_header_id|>user<|end_header_id|>\\n\\n' -}}\n    {{- \"Given the following functions, please respond with a JSON for a function call \" }}\n    {{- \"with its proper arguments that best answers the given prompt.\\n\\n\" }}\n    {{- 'Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.' }}\n    {{- \"Do not use variables.\\n\\n\" }}\n    {%- for t in tools %}\n        {{- t | tojson(indent=4) }}\n        {{- \"\\n\\n\" }}\n    {%- endfor %}\n    {{- first_user_message + \"<|eot_id|>\"}}\n{%- endif %}\n\n{%- for message in messages %}\n    {%- if not (message.role == 'ipython' or message.role == 'tool' or 'tool_calls' in message) %}\n        {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n'+ message['content'] | trim + '<|eot_id|>' }}\n    {%- elif 'tool_calls' in message %}\n        {%- if not message.tool_calls|length == 1 %}\n            {{- raise_exception(\"This model only supports single tool-calls at once!\") }}\n        {%- endif %}\n        {%- set tool_call = message.tool_calls[0].function %}\n        {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' -}}\n        {{- '{\"name\": \"' + tool_call.name + '\", ' }}\n        {{- '\"parameters\": ' }}\n        {{- tool_call.arguments | tojson }}\n        {{- \"}\" }}\n        {{- \"<|eot_id|>\" }}\n    {%- elif message.role == \"tool\" or message.role == \"ipython\" %}\n        {{- \"<|start_header_id|>ipython<|end_header_id|>\\n\\n\" }}\n        {%- if message.content is mapping or message.content is iterable %}\n            {{- message.content | tojson }}\n        {%- else %}\n            {{- message.content }}\n        {%- endif %}\n        {{- \"<|eot_id|>\" }}\n    {%- endif %}\n{%- endfor %}\n{%- if add_generation_prompt %}\n    {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}\n{%- endif %}\n"
            self.tokenizer.chat_template = llama3d2_chat_template
        '''

        self.decode_model = DecodeLlamaForCausalLMSimple.from_pretrained(
            self.hf_model_path, 
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        if cast_fp32:
            self.decode_model.to(torch.float32)
        self.decode_model.eval()
        self.config = self.decode_model.config
        self.pad_token_id = self.config.pad_token_id
        self.bos_token_id = self.config.bos_token_id
        self.eos_token_id = self.config.eos_token_id if (type(self.config.eos_token_id)==list) else [self.config.eos_token_id]
        self.num_hidden_layers = self.config.num_hidden_layers
        self.num_attention_heads = self.config.num_attention_heads
        self.num_key_value_heads = self.config.num_key_value_heads
        self.head_dim = self.config.hidden_size // self.num_attention_heads
        print(f"[load_llama2a3_decode_model] num_hidden_layers: {self.num_hidden_layers}, pad_token_id: {self.pad_token_id}, bos_token_id: {self.bos_token_id}, eos_token_id: {self.eos_token_id}")
        # self.decode_emb_layer = self.decode_model.get_input_embeddings()
        # print(f"[load_llama2a3_decode_model] emb_layer: {self.get_embedding_info(self.decode_emb_layer.weight.data)}")

    # @unittest.skip("skip test_llama2a3_prefill_export")
    def test_llama2a3_prefill_export(self):
        print(f"test_llama2a3_prefill_export")

        question = "7+8=?"
        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant ",
            },
            {"role": "user", "content": f"{question} "},
        ]
        prompt_temp = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        print(f"apply_chat_template: {prompt_temp}")
        inputs_tokens = self.tokenizer(prompt_temp, return_tensors="pt").to(self.prefill_model.device)
        print(f"prompt_temp: {prompt_temp}, inputs_tokens: {inputs_tokens}")

        input_ids = inputs_tokens["input_ids"]
        attention_mask = inputs_tokens["attention_mask"]
        position_ids = None

        print(f"[preproc] input_ids: {input_ids.shape}, attention_mask: {attention_mask.shape}")
        inputs_embeds_fp32, causal_mask_4d_fp32, position_ids_int32 = self.prefill_model.preproc(input_ids, attention_mask, self.prefill_padding_length)
        print(f"[preproc] inputs_embeds_fp32: {inputs_embeds_fp32.shape}, causal_mask_4d_fp32: {causal_mask_4d_fp32.shape}, position_ids_int32: {position_ids_int32.shape}")
        logits, present_key_values_list = self.prefill_model(
            inputs_embeds_fp32 = inputs_embeds_fp32,
            causal_mask_4d_fp32 = causal_mask_4d_fp32,
            position_ids_int32 = position_ids_int32,
        )
        print(f"logits: {logits.shape}")

        # prefill_onnx_path = "./llama3d2_3b_prefill_x28/llama3d2_simple_prefill.onnx"
        prefill_onnx_path = "./llama2_7b_prefill_x32/llama2_simple_prefill.onnx"
        if not os.path.exists(prefill_onnx_path):
            output_names_list = ['last_logits']
            for i in range(self.num_hidden_layers):
                output_names_list.append(f"present.{i}.key")
                output_names_list.append(f"present.{i}.value")

            with torch.no_grad():
                torch.onnx.export(
                    self.prefill_model,
                    (
                        inputs_embeds_fp32,
                        causal_mask_4d_fp32,
                        position_ids_int32
                    ),
                    f = prefill_onnx_path,
                    export_params=True,
                    opset_version=17,
                    do_constant_folding=True,
                    external_data=True,
                    input_names=[
                        "inputs_embeds_fp32",
                        "causal_mask_4d_fp32",
                        "position_ids_int32"
                    ],
                    output_names=output_names_list
                )
            print(f"[test_llama2a3_prefill_export]: {prefill_onnx_path}")
            if self.simplify_onnx:
                merge_onnx_data_and_simplify(prefill_onnx_path)

    # @unittest.skip("skip test_llama2a3_decode_export")
    def test_llama2a3_decode_export(self):
        print(f"test_llama2a3_decode_export")

        ## generate dummy input_ids && attention_mask
        input_ids_int64 = torch.randint(0, self.config.vocab_size, (1, 1), dtype=torch.int64)
        real_kv_len = random.randint(2, self.prefill_padding_length)
        real_attn_mask_int64 = torch.ones(size=[1, real_kv_len], dtype=torch.int64)

        print(f"[preproc] input_ids_int64: {input_ids_int64.shape}, real_attn_mask_int64: {real_attn_mask_int64.shape}")
        inputs_embeds_fp32, causal_mask_4d_fp32, position_ids_int32 = self.decode_model.preproc(input_ids_int64, real_attn_mask_int64, self.decode_padding_length)
        print(f"[preproc] inputs_embeds_fp32: {inputs_embeds_fp32.shape}, causal_mask_4d_fp32: {causal_mask_4d_fp32.shape}, position_ids_int32: {position_ids_int32.shape}")

        ## generate dummy past_key_values list
        past_key_values_list = []
        for i in range(self.num_hidden_layers):
            past_i_key = torch.randn(size=[1, self.num_key_value_heads, self.max_ctx_len, self.head_dim], dtype=torch.float32)
            past_i_value = torch.randn(size=[1, self.num_key_value_heads, self.max_ctx_len, self.head_dim], dtype=torch.float32)
            past_key_values_list.append(past_i_key)
            past_key_values_list.append(past_i_value)

        logits, present_key_values_list = self.decode_model(
            inputs_embeds_fp32 = inputs_embeds_fp32,
            causal_mask_4d_fp32 = causal_mask_4d_fp32,
            position_ids_int32 = position_ids_int32,
            past_key_values = past_key_values_list
        )

        # decode_onnx_path = "./llama3d2_3b_decode_x28/llama3d2_simple_decode.onnx"
        decode_onnx_path = "./llama2_7b_decode_x32/llama2_simple_decode.onnx"
        if not os.path.exists(decode_onnx_path):
            input_names_list=[
                "inputs_embeds_fp32",
                "causal_mask_4d_fp32",
                "position_ids_int32"
            ]

            output_names_list = ['last_logits']
            for i in range(self.num_hidden_layers):
                output_names_list.append(f"present.{i}.key")
                output_names_list.append(f"present.{i}.value")
                input_names_list.append(f"past_key_values.{i}.key")
                input_names_list.append(f"past_key_values.{i}.value")

            with torch.no_grad():
                torch.onnx.export(
                    self.decode_model,
                    (
                        inputs_embeds_fp32,
                        causal_mask_4d_fp32,
                        position_ids_int32,
                        past_key_values_list
                    ),
                    f = decode_onnx_path,
                    export_params=True,
                    opset_version=17,
                    do_constant_folding=True,
                    external_data=True,
                    input_names=input_names_list,
                    output_names=output_names_list
                )
            print(f"[test_llama2a3_prefill_export]: {decode_onnx_path}")

            if self.simplify_onnx:
                merge_onnx_data_and_simplify(decode_onnx_path)

    @classmethod
    def clear_kv_cache(self):
        self.history_kv_len = 0
        self.empty_kv_len = self.max_ctx_len
        self.kv_cache_list = [None] * self.num_hidden_layers * 2
        kv_cache_dtype = torch.float32 if self.fp32_true_bf16_false else torch.bfloat16
        ## init NCHW kvcache with zero
        for i in range(self.num_hidden_layers):
            self.kv_cache_list[i * 2] = torch.zeros(size=[1, self.num_key_value_heads, self.max_ctx_len, self.head_dim], dtype=kv_cache_dtype)
            self.kv_cache_list[i * 2 + 1] = torch.zeros(size=[1, self.num_key_value_heads, self.max_ctx_len, self.head_dim], dtype=kv_cache_dtype)
        print(f"[clear_kv_cache] init kvcache list: ({len(self.kv_cache_list)})")

    @classmethod
    def run_llama2a3_simple_ppl_with_kvcache(self, question:str, system_template:dict=None):
        print(f"run_llama2a3_simple_ppl_with_kvcache")
        messages = []
        if system_template:
            messages.append(system_template)
        messages.append({"role": "user", "content": f"{question}"})

        prompt_temp = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        print(f"apply_chat_template: {prompt_temp}")
        inputs_tokens = self.tokenizer(prompt_temp, return_tensors="pt").to(self.prefill_model.device)
        print(f"prompt_temp: {prompt_temp}, inputs_tokens: {inputs_tokens}")

        input_ids = inputs_tokens["input_ids"]
        attention_mask = inputs_tokens["attention_mask"]
        real_prefill_len = input_ids.shape[1]

        print(f"[run_llama2a3_simple_ppl_with_kvcache] input_ids: {input_ids.shape}, attention_mask: {attention_mask.shape}, real_prefill_len: {real_prefill_len}")
        inputs_embeds_fp32, causal_mask_4d_fp32, position_ids_int32 = self.prefill_model.preproc(input_ids, attention_mask, self.prefill_padding_length, self.history_kv_len)
        print(f"[run_llama2a3_simple_ppl_with_kvcache] inputs_embeds_fp32: {inputs_embeds_fp32.shape}, causal_mask_4d_fp32: {causal_mask_4d_fp32.shape}, position_ids_int32: {position_ids_int32.shape}")

        ''' ## <fingerprint checkpoint>
        get_tensor_fingerprint(inputs_embeds_fp32, "inputs_embeds_fp32")
        get_tensor_fingerprint(position_ids_int32, "position_ids_int32")
        get_tensor_fingerprint(causal_mask_4d_fp32, "causal_mask_4d_fp32")
        # for idx in range(self.prefill_padding_length):
        #     get_tensor_fingerprint(inputs_embeds_fp32[:, idx, :], f"inputs_embeds_fp32[{idx}]")
        # return
        ''' ## <fingerprint checkpoint>

        logits, present_key_values_list = self.prefill_model(
            inputs_embeds_fp32 = inputs_embeds_fp32,
            causal_mask_4d_fp32 = causal_mask_4d_fp32,
            position_ids_int32 = position_ids_int32,
        )

        ''' ## <fingerprint checkpoint>
        for i in range(0, self.num_hidden_layers, 8):
            past_i_key = present_key_values_list[i * 2]
            past_i_value = present_key_values_list[i * 2 + 1]
            get_tensor_fingerprint(past_i_key, f"prefill_present_{i}_key")
            get_tensor_fingerprint(past_i_value, f"prefill_present_{i}_value")
        get_tensor_fingerprint(logits, "prefill_last_logits")
        return
        ''' ## <fingerprint checkpoint>

        gen_token = torch.argmax(logits[:, -1, :], dim=-1)
        gen_char = self.tokenizer.decode(gen_token, skip_special_tokens=True)
        gen_token_list = [gen_token]
        new_token_count = 1
        print(f"[run_llama2a3_simple_ppl_with_kvcache][{new_token_count}] logits: {logits.shape}, gen_token: {gen_token}, gen_char: {gen_char}")

        ## update context
        real_ctx_len = real_prefill_len + self.history_kv_len
        if real_ctx_len > self.max_ctx_len:
            print(f"[run_llama2a3_simple_ppl_with_kvcache] ctx overflow, {real_ctx_len} > {self.max_ctx_len}")
        self.history_kv_len = real_ctx_len if real_ctx_len < self.max_ctx_len else self.max_ctx_len
        self.empty_kv_len = self.max_ctx_len - self.history_kv_len
        print(f"[run_llama2a3_simple_ppl_with_kvcache] real_prefill_len: {real_prefill_len}, kv_history_len: {self.history_kv_len}, empty_kv_len: {self.empty_kv_len}")

        ## store present_key_values_list in self.kv_cache_list for decoding
        for i in range(self.num_hidden_layers):
            present_i_key = present_key_values_list[i * 2]
            present_i_value = present_key_values_list[i * 2 + 1]

            ''' ## the most naive method: overwrite ctx with prefill outputs each time.
            empty_kv_len = self.max_ctx_len - real_prefill_len
            kv_padding_length = self.max_ctx_len - self.prefill_padding_length
            self.kv_cache_list[i * 2] = F.pad(present_i_key, (0, 0, kv_padding_length, 0), "constant", 0)
            self.kv_cache_list[i * 2 + 1] = F.pad(present_i_value, (0, 0, kv_padding_length, 0), "constant", 0)
            ## clear useless kv tensors
            self.kv_cache_list[i * 2][:, :, :empty_kv_len, :] = 0
            self.kv_cache_list[i * 2 + 1][:, :, :empty_kv_len, :] = 0 
            ''' ## the most naive method: overwrite ctx with prefill outputs each time.

            # ''' ## more resonable method: append prefill outputs after history, and slice total ctx.

            history_i_key = self.kv_cache_list[i * 2]
            history_i_value = self.kv_cache_list[i * 2 + 1]
            ctx_i_key = torch.cat([history_i_key, present_i_key], dim=2)
            ctx_i_value = torch.cat([history_i_value, present_i_value], dim=2)

            ## discard overflow cache
            self.kv_cache_list[i * 2] = ctx_i_key[:, :, -self.max_ctx_len:, :]
            self.kv_cache_list[i * 2 + 1] = ctx_i_value[:, :, -self.max_ctx_len:, :]
            
            # ''' ## more resonable method: append prefill outputs after history, and slice total ctx.

            print(f"[run_llama2a3_simple_ppl_with_kvcache] past_i_key: {self.kv_cache_list[i * 2].shape}, past_i_value: {self.kv_cache_list[i * 2 + 1].shape}")

        ## decode loop
        while new_token_count < self.max_new_tokens:
            ## token to input_ids_2d_int
            input_ids_int64 = gen_token.unsqueeze(0)
            real_kv_len = real_prefill_len + new_token_count
            real_attn_mask_int64 = torch.ones(size=[1, real_kv_len], dtype=torch.int64)
            print(f"[run_llama2a3_simple_ppl_with_kvcache] input_ids_int64: {input_ids_int64.shape}, real_attn_mask_int64: {real_attn_mask_int64.shape}")
            inputs_embeds_fp32, causal_mask_4d_fp32, position_ids_int32 = self.decode_model.preproc(input_ids_int64, real_attn_mask_int64, self.decode_padding_length, self.history_kv_len)
            print(f"[run_llama2a3_simple_ppl_with_kvcache] inputs_embeds_fp32: {inputs_embeds_fp32.shape}, causal_mask_4d_fp32: {causal_mask_4d_fp32.shape}, position_ids_int32: {position_ids_int32.shape}")

            ''' ## <fingerprint checkpoint>
            get_tensor_fingerprint(inputs_embeds_fp32, "inputs_embeds_fp32")
            get_tensor_fingerprint(position_ids_int32, "position_ids_int32")
            get_tensor_fingerprint(causal_mask_4d_fp32, "causal_mask_4d_fp32")
            for i in range(self.num_hidden_layers):
                past_i_key = self.kv_cache_list[i * 2]
                past_i_value = self.kv_cache_list[i * 2 + 1]
                get_tensor_fingerprint(past_i_key, f"prefill_present_{i}_key")
                get_tensor_fingerprint(past_i_value, f"prefill_present_{i}_value")
            ''' ## <fingerprint checkpoint>

            logits, present_key_values_list = self.decode_model(
                inputs_embeds_fp32 = inputs_embeds_fp32,
                causal_mask_4d_fp32 = causal_mask_4d_fp32,
                position_ids_int32 = position_ids_int32,
                past_key_values = self.kv_cache_list
            )

            ''' ## <fingerprint checkpoint>
            get_tensor_fingerprint(logits, "decode_last_logits")
            for i in range(self.num_hidden_layers):
                present_i_key = present_key_values_list[i * 2]
                present_i_value = present_key_values_list[i * 2 + 1]
                get_tensor_fingerprint(present_i_key, f"decode_present_{i}_key")
                get_tensor_fingerprint(present_i_value, f"decode_present_{i}_value")
            return
            ''' ## <fingerprint checkpoint>

            new_token_count += 1
            gen_token = torch.argmax(logits[:, -1, :], dim=-1)
            gen_char = self.tokenizer.decode(gen_token, skip_special_tokens=True)
            gen_token_list.append(gen_token)
            print(f"[run_llama2a3_simple_ppl_with_kvcache][{new_token_count}] logits: {logits.shape}, gen_token: {gen_token}, gen_char: {gen_char}")

            if gen_token.item() in self.eos_token_id:
                print(f"[run_llama2a3_simple_ppl_with_kvcache][{new_token_count}] EOS token {gen_token.item()} detected")
                break

            ## shift kv cache
            self.history_kv_len += 1
            for i in range(self.num_hidden_layers):
                past_i_key = self.kv_cache_list[i * 2]
                past_i_value = self.kv_cache_list[i * 2 + 1]
                present_i_key = present_key_values_list[i * 2]
                present_i_value = present_key_values_list[i * 2 + 1]

                past_i_key = torch.cat([past_i_key, present_i_key], dim=2)
                past_i_value = torch.cat([past_i_value, present_i_value], dim=2)

                ## discard first cache
                self.kv_cache_list[i * 2] = past_i_key[:, :, 1:, :]
                self.kv_cache_list[i * 2 + 1] = past_i_value[:, :, 1:, :]

            ''' ## <fingerprint checkpoint>
            for i in range(self.num_hidden_layers):
                past_i_key = self.kv_cache_list[i * 2]
                past_i_value = self.kv_cache_list[i * 2 + 1]
                get_tensor_fingerprint(past_i_key, f"decode_past_{i}_key")
                get_tensor_fingerprint(past_i_value, f"decode_past_{i}_value")
            return
            ''' ## <fingerprint checkpoint>

        gen_token_list = torch.cat(gen_token_list)
        gen_str = self.tokenizer.decode(gen_token_list, skip_special_tokens=True)
        print(f"[run_llama2a3_simple_ppl_with_kvcache] new_token_count: {new_token_count}, gen_str: {gen_str}, gen_token_list: {gen_token_list}")
        return gen_str

    # @unittest.skip("skip test_llama2a3_single_round")
    def test_llama2a3_single_round(self):
        print(f"test_llama2a3_single_round")
        self.clear_kv_cache()

        question = "7+8=?"
        # question = "can tiger fly ?"
        system_template = {
                "role": "system",
                "content": "You are a helpful assistant ",
        }
        answer = self.run_llama2a3_simple_ppl_with_kvcache(question, system_template)
        print(f"question: {question}, answer: {answer}")

    @unittest.skip("skip test_llama2a3_multi_round")
    def test_llama2a3_multi_round(self):
        print(f"test_llama2a3_multi_round")
        ## can't deal with multi-round question without history kvcache
        question_list = [
            "if x=7, then x+3=?",  ## 7+3=10
            "x-3=?",               ## 7-3=4
            "if y=70, then y+30=?",## 70+30=100
            "x+y=?",               ## 7+70=77 
            "if z=28, then z*3=?", ## 28*3=84
            "z/4=?",               ## 28/4=7
            "x+z=?",               ## 7+28=35
            "y-z=?",               ## 70-28=42
            "y-(x+z)=?",           ## 70-(7+28)=35
            "x*(y-z)=?"            ## 7*(70-28)=294
        ]
        system_template = {
            "role": "system",
            "content": "You are a helpful assistant",
        }

        answer_list = []
        for question in question_list:
            answer_list.append(self.run_llama2a3_simple_ppl_with_kvcache(question, system_template))

        for i, answer in enumerate(answer_list):
            print(f"[{i}] question: {question_list[i]}, answer: {answer}")


@require_torch
class Llama3d2OnnxTest(unittest.TestCase):
    @unittest.skip("skip Llama3d2OnnxTest")
    @classmethod
    ### run once before all tests
    def setUpClass(self):
        print(f"Llama3d2OnnxTest setUpClass")
        ## https://www.modelscope.cn/models/LLM-Research/Llama-3.2-3B-Instruct
        self.hf_model_path = "/home/hugoliu/alaska/ws_llm/hf_data/Llama-3.2-1B-Instruct"
        # self.hf_model_path = "/mnt/c/hugo/CNB/hf_data/Llama-3.2-1B-Instruct"
        # self.load_hf_config(conf_json_path=os.path.join(self.hf_model_path, "config.json"))
        self.load_llama2a3_base_model(cast_fp32=True)
        ## load onnx models
        self.prefill_onnx_model = OrtModelInfer()
        self.decode_onnx_model = OrtModelInfer()
        # self.prefill_onnx_model.LoadModel(model_path="/mnt/c/siengine/SELLM/export_models/llama3d2_1b/llama3d2_1b_prefill_x1/llama2a3_simple_prefill_simp.onnx")
        self.prefill_onnx_model.LoadModel(model_path="/home/hugoliu/alaska/ws_llm/hf_transformers/transformers/llama3d2_1b_prefill_x16/llama2a3_simple_prefill_simp.onnx")
        # self.decode_onnx_model.LoadModel(model_path="/mnt/c/siengine/SELLM/export_models/llama3d2_1b/llama3d2_1b_decode_x1/llama2a3_simple_decode_simp.onnx")
        self.decode_onnx_model.LoadModel(model_path="/home/hugoliu/alaska/ws_llm/hf_transformers/transformers/llama3d2_1b_decode_x16/llama2a3_simple_decode_simp.onnx")
        self.prefill_padding_length = 64
        self.max_new_tokens = 64
        self.max_ctx_len = self.prefill_padding_length + self.max_new_tokens
        self.decode_padding_length = self.max_ctx_len + 1
        self.padding_left_true_right_false = True

    ### run once after all tests
    @unittest.skip("skip Llama3d2OnnxTest")
    @classmethod
    def tearDownClass(self):
        print(f"Llama3d2OnnxTest tearDownClass")

    @classmethod
    def load_hf_config(self, conf_json_path:str):
        with open(conf_json_path, 'r', encoding='utf-8') as file:
            json_data = json.load(file)
            print(f"[load_hf_config] from {conf_json_path} load {json_data['architectures']}")
            self.pad_token_id = json_data['pad_token_id']
            self.bos_token_id = json_data['bos_token_id']
            self.eos_token_id = json_data['eos_token_id']
            self.num_hidden_layers = json_data['num_hidden_layers']
            self.num_attention_heads = json_data['num_attention_heads']
            self.num_key_value_heads = json_data['num_key_value_heads']
            self.head_dim = json_data['hidden_size'] // self.num_attention_heads
        print(f"[load_llama2a3_decode_model] num_hidden_layers: {self.num_hidden_layers}, pad_token_id: {self.pad_token_id}, bos_token_id: {self.bos_token_id}, eos_token_id: {self.eos_token_id}")

    @classmethod
    def load_llama2a3_base_model(self, cast_fp32:bool = True):
        print(f"loading model from {self.hf_model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.hf_model_path,
        )
        # print(f"get_chat_template: {tokenizer.get_chat_template()}")
        print(f"eos_token: {self.tokenizer.eos_token}")
        # tokenizer.eos_token = "</s>"
        if "Llama-3.2" in self.hf_model_path:
            llama3d2_chat_template = "{{- bos_token }}\n{%- if custom_tools is defined %}\n    {%- set tools = custom_tools %}\n{%- endif %}\n{%- if not tools_in_user_message is defined %}\n    {%- set tools_in_user_message = true %}\n{%- endif %}\n{%- if not date_string is defined %}\n    {%- if strftime_now is defined %}\n        {%- set date_string = strftime_now(\"%d %b %Y\") %}\n    {%- else %}\n        {%- set date_string = \"26 Jul 2024\" %}\n    {%- endif %}\n{%- endif %}\n{%- if not tools is defined %}\n    {%- set tools = none %}\n{%- endif %}\n\n{#- This block extracts the system message, so we can slot it into the right place. #}\n{%- if messages[0]['role'] == 'system' %}\n    {%- set system_message = messages[0]['content']|trim %}\n    {%- set messages = messages[1:] %}\n{%- else %}\n    {%- set system_message = \"\" %}\n{%- endif %}\n\n{#- System message #}\n{{- \"<|start_header_id|>system<|end_header_id|>\\n\\n\" }}\n{%- if tools is not none %}\n    {{- \"Environment: ipython\\n\" }}\n{%- endif %}\n {%- if tools is not none and not tools_in_user_message %}\n    {{- \"You have access to the following functions. To call a function, please respond with JSON for a function call.\" }}\n    {{- 'Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.' }}\n    {{- \"Do not use variables.\\n\\n\" }}\n    {%- for t in tools %}\n        {{- t | tojson(indent=4) }}\n        {{- \"\\n\\n\" }}\n    {%- endfor %}\n{%- endif %}\n{{- system_message }}\n{{- \"<|eot_id|>\" }}\n\n{#- Custom tools are passed in a user message with some extra guidance #}\n{%- if tools_in_user_message and not tools is none %}\n    {#- Extract the first user message so we can plug it in here #}\n    {%- if messages | length != 0 %}\n        {%- set first_user_message = messages[0]['content']|trim %}\n        {%- set messages = messages[1:] %}\n    {%- else %}\n        {{- raise_exception(\"Cannot put tools in the first user message when there's no first user message!\") }}\n{%- endif %}\n    {{- '<|start_header_id|>user<|end_header_id|>\\n\\n' -}}\n    {{- \"Given the following functions, please respond with a JSON for a function call \" }}\n    {{- \"with its proper arguments that best answers the given prompt.\\n\\n\" }}\n    {{- 'Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.' }}\n    {{- \"Do not use variables.\\n\\n\" }}\n    {%- for t in tools %}\n        {{- t | tojson(indent=4) }}\n        {{- \"\\n\\n\" }}\n    {%- endfor %}\n    {{- first_user_message + \"<|eot_id|>\"}}\n{%- endif %}\n\n{%- for message in messages %}\n    {%- if not (message.role == 'ipython' or message.role == 'tool' or 'tool_calls' in message) %}\n        {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n'+ message['content'] | trim + '<|eot_id|>' }}\n    {%- elif 'tool_calls' in message %}\n        {%- if not message.tool_calls|length == 1 %}\n            {{- raise_exception(\"This model only supports single tool-calls at once!\") }}\n        {%- endif %}\n        {%- set tool_call = message.tool_calls[0].function %}\n        {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' -}}\n        {{- '{\"name\": \"' + tool_call.name + '\", ' }}\n        {{- '\"parameters\": ' }}\n        {{- tool_call.arguments | tojson }}\n        {{- \"}\" }}\n        {{- \"<|eot_id|>\" }}\n    {%- elif message.role == \"tool\" or message.role == \"ipython\" %}\n        {{- \"<|start_header_id|>ipython<|end_header_id|>\\n\\n\" }}\n        {%- if message.content is mapping or message.content is iterable %}\n            {{- message.content | tojson }}\n        {%- else %}\n            {{- message.content }}\n        {%- endif %}\n        {{- \"<|eot_id|>\" }}\n    {%- endif %}\n{%- endfor %}\n{%- if add_generation_prompt %}\n    {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}\n{%- endif %}\n"
            self.tokenizer.chat_template = llama3d2_chat_template

        self.torch_model = LlamaForCausalLMSimple.from_pretrained(
            self.hf_model_path, 
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        if cast_fp32:
            self.torch_model.to(torch.float32)
        self.torch_model.eval()
        self.config = self.torch_model.config
        self.pad_token_id = self.config.pad_token_id
        self.bos_token_id = self.config.bos_token_id
        self.eos_token_id = self.config.eos_token_id
        self.num_hidden_layers = self.config.num_hidden_layers
        self.num_attention_heads = self.config.num_attention_heads
        self.num_key_value_heads = self.config.num_key_value_heads
        self.head_dim = self.config.hidden_size // self.num_attention_heads
        print(f"[load_llama2a3_prefill_model] num_hidden_layers: {self.num_hidden_layers}, pad_token_id: {self.pad_token_id}, bos_token_id: {self.bos_token_id}, eos_token_id: {self.eos_token_id}")

    @unittest.skip("skip test_llama2a3_onnx_ppl_with_kvcache")
    def test_llama2a3_onnx_ppl_with_kvcache(self):
        print(f"test_llama2a3_onnx_ppl_with_kvcache")
        question = "7+8=?"
        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant",
            },
            {"role": "user", "content": f"{question}"},
        ]
        prompt_temp = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        print(f"apply_chat_template: {prompt_temp}")
        inputs_tokens = self.tokenizer(prompt_temp, return_tensors="pt").to(self.torch_model.device)
        print(f"prompt_temp: {prompt_temp}, inputs_tokens: {inputs_tokens}")

        input_ids = inputs_tokens["input_ids"]
        attention_mask = inputs_tokens["attention_mask"]
        real_prefill_len = input_ids.shape[1]

        print(f"[test_llama2a3_onnx_ppl_with_kvcache] input_ids: {input_ids.shape}, attention_mask: {attention_mask.shape}, real_prefill_len: {real_prefill_len}")
        inputs_embeds_fp32, causal_mask_4d_fp32, position_ids_int32 = self.torch_model.preproc(
            input_ids_2d_int=input_ids,
            attention_mask_2d_int=attention_mask,
            prefill_true_decode_false=True,
            prefill_padding_length = self.prefill_padding_length,
            decode_padding_length = self.decode_padding_length,
        )
        print(f"[test_llama2a3_onnx_ppl_with_kvcache] inputs_embeds_fp32: {inputs_embeds_fp32.shape}, causal_mask_4d_fp32: {causal_mask_4d_fp32.shape}, position_ids_int32: {position_ids_int32.shape}")

        prefill_output_list = self.prefill_onnx_model.RunModel(
            [inputs_embeds_fp32.detach().numpy(), causal_mask_4d_fp32.detach().numpy(), position_ids_int32.detach().numpy()]
        )

        ''' ## <fingerprint checkpoint>
        get_tensor_fingerprint(inputs_embeds_fp32, "inputs_embeds_fp32")
        get_tensor_fingerprint(position_ids_int32, "position_ids_int32")
        get_tensor_fingerprint(causal_mask_4d_fp32, "causal_mask_4d_fp32")
        for idx in range(self.prefill_padding_length):
            get_tensor_fingerprint(inputs_embeds_fp32[:, idx, :], f"inputs_embeds_fp32[{idx}]")
        '''

        logits = torch.from_numpy(prefill_output_list[0])
        key_values_cache_list = []
        for i in range(self.num_hidden_layers):
            past_i_key = torch.from_numpy(prefill_output_list[i * 2 + 1])
            past_i_value = torch.from_numpy(prefill_output_list[i * 2 + 2])
            key_values_cache_list.append(past_i_key)
            key_values_cache_list.append(past_i_value)

        # ''' ## <fingerprint checkpoint>
        get_tensor_fingerprint(logits, "prefill_last_logits")
        for i in range(self.num_hidden_layers):
            past_i_key = key_values_cache_list[i * 2]
            past_i_value = key_values_cache_list[i * 2 + 1]
            get_tensor_fingerprint(past_i_key, f"prefill_present_{i}_key")
            get_tensor_fingerprint(past_i_value, f"prefill_present_{i}_value")
        # ''' ## <fingerprint checkpoint>

        gen_token = torch.argmax(logits[:, -1, :], dim=-1)
        gen_char = self.tokenizer.decode(gen_token, skip_special_tokens=True)
        gen_token_list = [gen_token]
        new_token_count = 1
        print(f"[test_llama2a3_onnx_ppl_with_kvcache][{new_token_count}] logits: {logits.shape}, gen_token: {gen_token}, gen_char: {gen_char}")

        ## pad key_values_cache_list for decoding
        kv_padding_length = self.max_ctx_len - self.prefill_padding_length
        for i in range(self.num_hidden_layers):
            past_i_key = key_values_cache_list[i * 2]
            past_i_value = key_values_cache_list[i * 2 + 1]
            key_values_cache_list[i * 2] = F.pad(past_i_key, (0, 0, kv_padding_length, 0), "constant", 0)
            key_values_cache_list[i * 2 + 1] = F.pad(past_i_value, (0, 0, kv_padding_length, 0), "constant", 0)
            print(f"[test_llama2a3_onnx_ppl_with_kvcache][padding] past_i_key: {key_values_cache_list[i * 2].shape}, past_i_value: {key_values_cache_list[i * 2 + 1].shape}")

        ## decode loop
        while new_token_count < self.max_new_tokens:
            ## token to input_ids_2d_int
            input_ids_int64 = gen_token.unsqueeze(0)
            real_kv_len = real_prefill_len + new_token_count
            real_attn_mask_int64 = torch.ones(size=[1, real_kv_len], dtype=torch.int64)
            print(f"[test_llama2a3_onnx_ppl_with_kvcache] input_ids_int64: {input_ids_int64.shape}, real_attn_mask_int64: {real_attn_mask_int64.shape}")
            inputs_embeds_fp32, causal_mask_4d_fp32, position_ids_int32 = self.torch_model.preproc(
                input_ids_2d_int=input_ids_int64,
                attention_mask_2d_int=real_attn_mask_int64,
                prefill_true_decode_false=False,
                prefill_padding_length = self.prefill_padding_length,
                decode_padding_length = self.decode_padding_length,
            )
            print(f"[test_llama2a3_onnx_ppl_with_kvcache] inputs_embeds_fp32: {inputs_embeds_fp32.shape}, causal_mask_4d_fp32: {causal_mask_4d_fp32.shape}, position_ids_int32: {position_ids_int32.shape}")

            decode_input_list = [inputs_embeds_fp32.detach().numpy(), causal_mask_4d_fp32.detach().numpy(), position_ids_int32.detach().numpy()]
            for i in range(self.num_hidden_layers):
                past_i_key = key_values_cache_list[i * 2].numpy()
                past_i_value = key_values_cache_list[i * 2 + 1].numpy()
                decode_input_list.append(past_i_key)
                decode_input_list.append(past_i_value)
            decode_output_list = self.decode_onnx_model.RunModel(decode_input_list)
            logits = torch.from_numpy(decode_output_list[0])
            present_key_values_list = []
            for i in range(self.num_hidden_layers):
                past_i_key = torch.from_numpy(decode_output_list[i * 2 + 1])
                past_i_value = torch.from_numpy(decode_output_list[i * 2 + 2])
                present_key_values_list.append(past_i_key)
                present_key_values_list.append(past_i_value)

            new_token_count += 1
            gen_token = torch.argmax(logits[:, -1, :], dim=-1)
            gen_char = self.tokenizer.decode(gen_token, skip_special_tokens=True)
            gen_token_list.append(gen_token)
            print(f"[test_llama2a3_onnx_ppl_with_kvcache][{new_token_count}] logits: {logits.shape}, gen_token: {gen_token}, gen_char: {gen_char}")

            if gen_token.item() in self.eos_token_id:
                print(f"[test_llama2a3_onnx_ppl_with_kvcache][{new_token_count}] EOS token {gen_token.item()} detected")
                break

            ## shift kv cache
            for i in range(self.num_hidden_layers):
                past_i_key = key_values_cache_list[i * 2]
                past_i_value = key_values_cache_list[i * 2 + 1]
                present_i_key = present_key_values_list[i * 2]
                present_i_value = present_key_values_list[i * 2 + 1]

                past_i_key = torch.cat([past_i_key, present_i_key], dim=2)
                past_i_value = torch.cat([past_i_value, present_i_value], dim=2)

                ## discard first cache
                key_values_cache_list[i * 2] = past_i_key[:, :, 1:, :]
                key_values_cache_list[i * 2 + 1] = past_i_value[:, :, 1:, :]
        gen_str = self.tokenizer.decode(torch.cat(gen_token_list), skip_special_tokens=True)
        print(f"[test_llama2a3_onnx_ppl_with_kvcache] new_token_count: {new_token_count}, gen_str: {gen_str}, gen_token_list: {gen_token_list}")


def run_specific_tests(test_names):
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    # suite.addTest(Llama3d2OnnxTest("test_llama2a3_onnx_ppl_with_kvcache"))
    # suite.addTest(Llama2A3SimpleTest("test_llama2a3_prefill_export"))
    # suite.addTest(Llama2A3SimpleTest("test_llama2a3_decode_export"))
    suite.addTest(Llama2A3SimpleTest("test_llama2a3_single_round"))
    # suite.addTest(Llama2A3SimpleTest("test_llama2a3_multi_round"))

    # for test_name in test_names:
    #     suite.addTest(Llama2A3SimpleTest(test_name))

    runner = unittest.TextTestRunner(verbosity=2)
    return runner.run(suite)

if __name__ == "__main__":
    # unittest.main()
    # run_specific_tests(["run_llama2a3_simple_ppl_with_kvcache"])
    # run_specific_tests(["test_llama2a3_prefill_export", "test_llama2a3_decode_export"])
    run_specific_tests([""])
