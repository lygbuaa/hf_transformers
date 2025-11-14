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
"""Testing suite for the PyTorch Qwen2 model."""

import gc
import unittest
import torch.nn.functional as F

import pytest,sys
from packaging import version
# sys.path.insert(0, "/home/hugoliu/alaska/ws_llm/hf_transformers/transformers/src")  # insert at beginning to prioritize
sys.path.insert(0, "/home/hugoliu/github/hf/hf_transformers/src")  # insert at beginning to prioritize
from transformers import AutoTokenizer, Qwen2Config, is_torch_available, set_seed
from transformers.generation.configuration_utils import GenerationConfig
from transformers.testing_utils import (
    backend_empty_cache,
    require_bitsandbytes,
    require_flash_attn,
    require_torch,
    require_torch_gpu,
    require_torch_sdpa,
    slow,
    torch_device,
)
from transformers.utils.import_utils import is_torch_greater_or_equal


if is_torch_available():
    import torch

    from transformers import (
        Qwen2ForCausalLM,
        Qwen2ForQuestionAnswering,
        Qwen2ForSequenceClassification,
        Qwen2ForTokenClassification,
        Qwen2Model,
    )


# from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester

from enum import Enum
class PaddingMode(Enum):
    Left = 1
    Right = 2
    No = 3

@require_torch
class Qwen2SimpleTest(unittest.TestCase):
    @classmethod
    ### run once before all tests
    def setUpClass(self):
        print(f"Qwen2SimpleTest setUpClass")

    ### run once after all tests        
    @classmethod
    def tearDownClass(self):
        print(f"Qwen2SimpleTest tearDownClass")

    @unittest.skip("skip test_model_450m_embedding")
    def test_model_450m_embedding(self):
        print(f"test_model_450m_embedding")
        input_ids = [1, 306, 4658, 278, 6593, 310, 2834, 338]
        # model = Qwen2ForCausalLM.from_pretrained("Qwen/Qwen2-0.5B", device_map="auto")
        hf_model_path = "/mnt/c/hugo/CNB/hf_data/Qwen2.5-0.5B-Instruct"
        print(f"loading model from {hf_model_path}")
        tokenizer = AutoTokenizer.from_pretrained(hf_model_path)
        ## load model as bf16
        model = Qwen2ForCausalLM.from_pretrained(
            hf_model_path, 
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            offload_folder="offload"  # 临时卸载文件夹
        )
        ## extract embedding layer from model
        emb_layer = model.get_input_embeddings()
        hidden_states_bf16 = emb_layer(torch.tensor(input_ids).to(model.device))
        print(f"hidden_states_bf16 shape: {hidden_states_bf16.shape}, type: {hidden_states_bf16.dtype}, first 10: {hidden_states_bf16[0, 0:10]}")
        hidden_states_fp32 = hidden_states_bf16.float()
        print(f"hidden_states_fp32 shape: {hidden_states_fp32.shape}, type: {hidden_states_fp32.dtype}, first 10: {hidden_states_fp32[0, 0:10]}")

    @unittest.skip("skip test_model_manual_padding")
    def test_model_manual_padding(self):
        print(f"test_model_manual_padding")
        input_ids = [1, 306, 4658, 278, 6593, 310, 2834, 338]
        # model = Qwen2ForCausalLM.from_pretrained("Qwen/Qwen2-0.5B", device_map="auto")
        hf_model_path = "/mnt/c/hugo/CNB/hf_data/Qwen2.5-0.5B-Instruct"
        print(f"loading model from {hf_model_path}")
        tokenizer = AutoTokenizer.from_pretrained(hf_model_path)
        model = Qwen2ForCausalLM.from_pretrained(hf_model_path, local_files_only=True)

        prompt = "100-5=?"
        messages = [
            {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
        prompt_temp = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs_tokens = tokenizer(prompt_temp, return_tensors="pt").to(model.device)
        print(f"prompt_temp: {prompt_temp}, inputs_tokens: {inputs_tokens}")
        padding_mode = PaddingMode.Left
        padding_full_length = 1024
        padding_token_id = 151643

        ## TODO: also make padding in decoding stage
        if padding_mode == PaddingMode.Right:
            input_ids = inputs_tokens["input_ids"]
            attention_mask = inputs_tokens["attention_mask"]
            pad_length = padding_full_length - input_ids.size(1)
            input_ids = F.pad(input_ids, (0, pad_length, 0, 0), "constant", padding_token_id)
            attention_mask = F.pad(attention_mask, (0, pad_length, 0, 0), "constant", 0) # attention_mask right-padding with 0, bad generate if padding with 1.
            inputs_tokens["input_ids"] = input_ids
            inputs_tokens["attention_mask"] = attention_mask
        elif padding_mode == PaddingMode.Left:
            input_ids = inputs_tokens["input_ids"]
            attention_mask = inputs_tokens["attention_mask"]
            pad_length = padding_full_length - input_ids.size(1)
            input_ids = F.pad(input_ids, (pad_length, 0, 0, 0), "constant", padding_token_id)
            attention_mask = F.pad(attention_mask, (pad_length, 0, 0, 0), "constant", 0) # attention_mask right-padding with 0, bad generate if padding with 1.
            inputs_tokens["input_ids"] = input_ids
            inputs_tokens["attention_mask"] = attention_mask
        else:
            pass
        print(f"pad_length: {pad_length}, inputs_tokens after padding: {inputs_tokens}")

        # input_ids = torch.tensor([input_ids]).to(model.model.embed_tokens.weight.device)
        ## run model, without generate
        '''
        input_ids = inputs_tokens["input_ids"]
        with torch.no_grad():
            out = model(input_ids).logits.float().cpu()
        print(f"model output: {out[0, 0, :30]}")
        '''
        ### run model with greedy generate, full_generate_ids = input + generate, set use_cache=False to disable DynamicCache
        full_generated_ids = model.generate(**inputs_tokens, max_new_tokens=50, temperature=0.0, do_sample=False, use_cache=True)
        only_generated_ids = full_generated_ids[0, input_ids.size(1):]
        print(f"full_generated_ids: {full_generated_ids.shape}, only_generated_ids: {only_generated_ids.shape}")
        generate_str = tokenizer.decode(only_generated_ids, skip_special_tokens=True)
        print(f"generate_str: {generate_str}")
        # torch.testing.assert_close(out[0, 0, :30], EXPECTED_SLICE, rtol=1e-4, atol=1e-4)

        del model
        backend_empty_cache(torch_device)
        gc.collect()


    # @unittest.skip("skip test_model_auto_padding")
    def test_model_auto_padding(self):
        print(f"test_model_auto_padding")
        # model = Qwen2ForCausalLM.from_pretrained("Qwen/Qwen2-0.5B", device_map="auto")
        # hf_model_path = "/mnt/c/hugo/CNB/hf_data/Qwen2.5-0.5B-Instruct"
        # hf_model_path = "/home/hugoliu/alaska/ws_llm/hf_data/Qwen2.5-0.5B-Instruct"
        hf_model_path = "/home/hugoliu/alaska/ws_llm/hf_data/DeepSeek-R1-Distill-Qwen-1.5B"
        print(f"loading model from {hf_model_path}")
        tokenizer = AutoTokenizer.from_pretrained(
            hf_model_path,
            # padding_side="right" ##left padding is ok.
        )
        ## by default, AutoTokenizer use bos_token_id, which is not good for right-padding, so set it to eos_token_id manually.
        tokenizer.pad_token = tokenizer.eos_token
        model = Qwen2ForCausalLM.from_pretrained(hf_model_path, local_files_only=True)

        # prompt = "who are you?"
        # prompt = "100-5=?"
        prompt = u"现在鸡和兔子关在同一个笼子里, 从上面数有35个头, 从下面数有94只脚。问鸡和兔子各有几只?"
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
        prompt_temp = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        print(f"prompt_temp: {prompt_temp}")

        inputs_tokens = tokenizer(
            prompt_temp, 
            # padding=True,
            # padding="max_length", 
            # max_length=128,  ##1024 or 128
            # truncation=True,
            return_tensors="pt"
        ).to(model.device)
        input_ids = inputs_tokens["input_ids"]
        attention_mask = inputs_tokens["attention_mask"]
        print(f"input_ids: {input_ids.shape}, attention_mask: {attention_mask.shape}, after padding inputs_tokens: {inputs_tokens}")
        ### run model with greedy generate, full_generate_ids = input + generate, set use_cache=False to disable DynamicCache
        full_generated_ids = model.generate(**inputs_tokens, max_new_tokens=512, temperature=0.0, do_sample=False, use_cache=True)
        only_generated_ids = full_generated_ids[0, input_ids.size(1):]
        print(f"full_generated_ids: {full_generated_ids.shape}, only_generated_ids: {only_generated_ids.shape}")
        generate_str = tokenizer.decode(only_generated_ids, skip_special_tokens=True)
        print(f"generate_str: {generate_str}")
        # torch.testing.assert_close(out[0, 0, :30], EXPECTED_SLICE, rtol=1e-4, atol=1e-4)

        del model
        backend_empty_cache(torch_device)
        gc.collect()


if __name__ == "__main__":
    unittest.main()