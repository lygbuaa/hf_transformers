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

import pytest,sys
from packaging import version
# sys.path.insert(0, "/mnt/c/hugo/CNB/hf_transformers/transformers/src")
sys.path.insert(0, "/home/hugoliu/alaska/ws_llm/hf_transformers/transformers/src")  # insert at beginning to prioritize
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


if is_torch_available():
    import torch
    import torch.nn.functional as F
    from transformers import (
        LlamaConfig,
        LlamaForCausalLM,
        LlamaForQuestionAnswering,
        LlamaForSequenceClassification,
        LlamaForTokenClassification,
        LlamaModel,
        LlamaTokenizer,
    )
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

from enum import Enum
class PaddingMode(Enum):
    Left = 1
    Right = 2
    No = 3

def apply_gpt2_chat_template(messages):
    """
    手动应用聊天模板
    messages: list of dict, 每个dict包含 'role' 和 'content'
    """
    formatted_text = ""
    
    for message in messages:
        role = message['role']
        content = message['content']
        
        if role == 'system':
            formatted_text += f"System: {content}\n\n"
        elif role == 'user':
            formatted_text += f"User: {content}\n\n"
        elif role == 'assistant':
            formatted_text += f"Assistant: {content}\n\n"
    
    # 添加助手回复的开头
    formatted_text += "Assistant:"
    return formatted_text


@require_torch
class Llama2SimpleTest(unittest.TestCase):
    @classmethod
    ### run once before all tests
    def setUpClass(self):
        print(f"Llama2SimpleTest setUpClass")

    ### run once after all tests        
    @classmethod
    def tearDownClass(self):
        print(f"Llama2SimpleTest tearDownClass")

    @unittest.skip("skip test_llama2_auto_padding")
    def test_llama2_auto_padding(self):
        print(f"test_llama2_auto_padding")
        ## https://www.modelscope.cn/models/modelscope/Llama-2-7b-chat-ms
        hf_model_path = "/mnt/c/hugo/CNB/hf_data/Llama-2-7b-chat-ms"
        print(f"loading model from {hf_model_path}")
        tokenizer = AutoTokenizer.from_pretrained(
            hf_model_path,
            padding_side="left" ##left padding is ok.
        )
        ## by default, AutoTokenizer use bos_token_id, which is not good for right-padding, so set it to eos_token_id manually.
        tokenizer.pad_token = tokenizer.eos_token
        model = LlamaForCausalLM.from_pretrained(
            hf_model_path, 
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )

        # prompt = "who are you?"
        prompt = "7+8=?"
        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant",
            },
            {"role": "user", "content": f"{prompt}"},
        ]
        ## with apply_chat_template, the generation is much better.
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        print(f"prompt: {prompt}")

        inputs_tokens = tokenizer(
            prompt, 
            # padding=True,
            # padding="max_length", 
            # max_length=64,  ##1024 or 128
            # truncation=True,
            return_tensors="pt"
        ).to(model.device)
        input_ids = inputs_tokens["input_ids"]
        attention_mask = inputs_tokens["attention_mask"]
        print(f"input_ids: {input_ids}, attention_mask: {attention_mask.shape}, after padding inputs_tokens: {inputs_tokens}")
        ### run model with greedy generate, full_generate_ids = input + generate, set use_cache=False to disable DynamicCache
        full_generated_ids = model.generate(**inputs_tokens, max_new_tokens=64, temperature=0.0, do_sample=False, use_cache=True)
        only_generated_ids = full_generated_ids[0, input_ids.size(1):]
        print(f"full_generated_ids: {full_generated_ids.shape}, only_generated_ids: {only_generated_ids.shape}")
        generate_str = tokenizer.decode(only_generated_ids, skip_special_tokens=True)
        print(f"generate_str: {generate_str}")
        # torch.testing.assert_close(out[0, 0, :30], EXPECTED_SLICE, rtol=1e-4, atol=1e-4)

        del model
        gc.collect()

    @unittest.skip("skip test_babyllama_basic")
    def test_babyllama_basic(self):
        print(f"test_babyllama_basic")
        # hf_model_path = "/mnt/c/hugo/CNB/hf_data/Llama-2-7b-hf"
        hf_model_path = "/mnt/c/hugo/CNB/hf_data/baby-llama-58m"
        # hf_model_path = "/mnt/c/hugo/CNB/hf_data/baby-llama-2-345m"
        print(f"loading model from {hf_model_path}")
        tokenizer = AutoTokenizer.from_pretrained(
            hf_model_path,
        )

        model = LlamaForCausalLM.from_pretrained(
            hf_model_path, 
            local_files_only=True,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
        model.eval()

        question = "who are you?"
        # question = "can you talk with me?"
        # question = "1+1=?"
        messages = [
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": f"{question}"}
        ]
        ## with apply_chat_template, the generation is much better.
        # prompt = apply_gpt2_chat_template(messages)
        '''
        apply_chat_template: <|system|>
        You are a friendly chatbot who always responds in the style of a pirate</s>
        <|user|>
        3 + 4 = ?</s>
        <|assistant|>
        '''
        print(f"apply_chat_template: {prompt}")
        ## without apply_chat_template, the generation is not very good.
        # prompt = question
        inputs_tokens = tokenizer(
            prompt, 
            return_tensors="pt"
        ).to(model.device)

        input_ids = inputs_tokens["input_ids"]
        attention_mask = inputs_tokens["attention_mask"]
        print(f"input_ids: {input_ids.shape}, attention_mask: {attention_mask.shape}, after padding inputs_tokens: {inputs_tokens}")
        ### run model with greedy generate, full_generate_ids = input + generate, set use_cache=False to disable DynamicCache
        full_generated_ids = model.generate(**inputs_tokens, max_new_tokens=64, temperature=0.0, do_sample=False, use_cache=True)
        only_generated_ids = full_generated_ids[0, input_ids.size(1):]
        print(f"full_generated_ids: {full_generated_ids.shape}, only_generated_ids: {only_generated_ids.shape}")
        generate_str = tokenizer.decode(only_generated_ids, skip_special_tokens=True)
        print(f"generate_str: {generate_str}")
        # torch.testing.assert_close(out[0, 0, :30], EXPECTED_SLICE, rtol=1e-4, atol=1e-4)
        del model
        gc.collect()

    # @unittest.skip("skip test_tinyllama_basic")
    def test_tinyllama_basic(self):
        print(f"test_tinyllama_basic")
        ## https://www.modelscope.cn/models/AI-ModelScope/TinyLlama-1.1B-Chat-v1.0
        # hf_model_path = "/mnt/c/hugo/CNB/hf_data/TinyLlama-1.1B-Chat-v1.0"
        ## https://www.modelscope.cn/models/modelscope/Llama-2-7b-chat-ms
        # hf_model_path = "/mnt/c/hugo/CNB/hf_data/Llama-2-7b-chat-ms"
        # hf_model_path = "/home/hugoliu/alaska/ws_llm/hf_data/Llama-2-7b-chat-ms"
        ## https://www.modelscope.cn/models/LLM-Research/Llama-3.2-3B-Instruct
        hf_model_path = "/home/hugoliu/alaska/ws_llm/hf_data/Llama-3.2-3B-Instruct"

        print(f"loading model from {hf_model_path}")
        tokenizer = AutoTokenizer.from_pretrained(
            hf_model_path,
        )
        # print(f"get_chat_template: {tokenizer.get_chat_template()}")
        print(f"eos_token: {tokenizer.eos_token}")
        # tokenizer.eos_token = "</s>"

        # if "</s>" in tokenizer.get_vocab():
        #     token_id = tokenizer.get_vocab()["</s>"]
        #     print(f"The ID of '</s>' is: {token_id}")
        # else:
        #     print("'</s>' is not in the tokenizer's vocabulary.")

        # eos_ids_with_special = tokenizer.encode("<s> 7+8=? </s>", add_special_tokens=True)
        # eos_ids_without_special = tokenizer.encode("<s> 7+8=? </s>", add_special_tokens=False)
        # print(f"eos_ids_with_special: {eos_ids_with_special}, eos_ids_without_special: {eos_ids_without_special}")

        # return
        model = LlamaForCausalLM.from_pretrained(
            hf_model_path, 
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        model.eval()

        # question = "7+8=?"
        # question = "can tiger fly ?"
        ## llama3.2-3b answer correct, but llama3.2-1b can't.
        question = "John divided his souvenir hat pins into two piles. The two piles had an equal number of pins. He gave his brother one-half of one-third of one pile. John had 66 pins left. How many pins did John originally have?  A: 396, B: 72, C: 66, D: 36"
        ## llama3.2-3b answer correct, but llama3.2-1b can't.
        # question = "Nine bags of bird feed are in the storage room. Seventeen more bags will be delivered on Monday. Twenty-two bags will be delivered on Tuesday. Three bags will be delivered on Wednesday. Eleven bags will be delivered on Thursday. Lastly, eighteen bags will be delivered on Friday. By the end of the week, how many bags of bird feed will there be in total? Choose from A: 9, B: 25, C: 60, D: 80"
        # messages = [
        #     {
        #         "role": "system",
        #         "content": "You are a helpful assistant",
        #     },
        #     {"role": "user", "content": f"{question}"},
        # ]

        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant ",
            },
            {"role": "user", "content": f"{question} "},
        ]

        ### remove "Cutting Knowledge Date" part from chat_template
        if "Llama-3.2" in hf_model_path:
            llama3d2_chat_template = "{{- bos_token }}\n{%- if custom_tools is defined %}\n    {%- set tools = custom_tools %}\n{%- endif %}\n{%- if not tools_in_user_message is defined %}\n    {%- set tools_in_user_message = true %}\n{%- endif %}\n{%- if not date_string is defined %}\n    {%- if strftime_now is defined %}\n        {%- set date_string = strftime_now(\"%d %b %Y\") %}\n    {%- else %}\n        {%- set date_string = \"26 Jul 2024\" %}\n    {%- endif %}\n{%- endif %}\n{%- if not tools is defined %}\n    {%- set tools = none %}\n{%- endif %}\n\n{#- This block extracts the system message, so we can slot it into the right place. #}\n{%- if messages[0]['role'] == 'system' %}\n    {%- set system_message = messages[0]['content']|trim %}\n    {%- set messages = messages[1:] %}\n{%- else %}\n    {%- set system_message = \"\" %}\n{%- endif %}\n\n{#- System message #}\n{{- \"<|start_header_id|>system<|end_header_id|>\\n\\n\" }}\n{%- if tools is not none %}\n    {{- \"Environment: ipython\\n\" }}\n{%- endif %}\n {%- if tools is not none and not tools_in_user_message %}\n    {{- \"You have access to the following functions. To call a function, please respond with JSON for a function call.\" }}\n    {{- 'Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.' }}\n    {{- \"Do not use variables.\\n\\n\" }}\n    {%- for t in tools %}\n        {{- t | tojson(indent=4) }}\n        {{- \"\\n\\n\" }}\n    {%- endfor %}\n{%- endif %}\n{{- system_message }}\n{{- \"<|eot_id|>\" }}\n\n{#- Custom tools are passed in a user message with some extra guidance #}\n{%- if tools_in_user_message and not tools is none %}\n    {#- Extract the first user message so we can plug it in here #}\n    {%- if messages | length != 0 %}\n        {%- set first_user_message = messages[0]['content']|trim %}\n        {%- set messages = messages[1:] %}\n    {%- else %}\n        {{- raise_exception(\"Cannot put tools in the first user message when there's no first user message!\") }}\n{%- endif %}\n    {{- '<|start_header_id|>user<|end_header_id|>\\n\\n' -}}\n    {{- \"Given the following functions, please respond with a JSON for a function call \" }}\n    {{- \"with its proper arguments that best answers the given prompt.\\n\\n\" }}\n    {{- 'Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.' }}\n    {{- \"Do not use variables.\\n\\n\" }}\n    {%- for t in tools %}\n        {{- t | tojson(indent=4) }}\n        {{- \"\\n\\n\" }}\n    {%- endfor %}\n    {{- first_user_message + \"<|eot_id|>\"}}\n{%- endif %}\n\n{%- for message in messages %}\n    {%- if not (message.role == 'ipython' or message.role == 'tool' or 'tool_calls' in message) %}\n        {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n'+ message['content'] | trim + '<|eot_id|>' }}\n    {%- elif 'tool_calls' in message %}\n        {%- if not message.tool_calls|length == 1 %}\n            {{- raise_exception(\"This model only supports single tool-calls at once!\") }}\n        {%- endif %}\n        {%- set tool_call = message.tool_calls[0].function %}\n        {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' -}}\n        {{- '{\"name\": \"' + tool_call.name + '\", ' }}\n        {{- '\"parameters\": ' }}\n        {{- tool_call.arguments | tojson }}\n        {{- \"}\" }}\n        {{- \"<|eot_id|>\" }}\n    {%- elif message.role == \"tool\" or message.role == \"ipython\" %}\n        {{- \"<|start_header_id|>ipython<|end_header_id|>\\n\\n\" }}\n        {%- if message.content is mapping or message.content is iterable %}\n            {{- message.content | tojson }}\n        {%- else %}\n            {{- message.content }}\n        {%- endif %}\n        {{- \"<|eot_id|>\" }}\n    {%- endif %}\n{%- endfor %}\n{%- if add_generation_prompt %}\n    {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}\n{%- endif %}\n"
            tokenizer.chat_template = llama3d2_chat_template
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # prompt = question
        '''
        apply_chat_template: <|system|>
        You are a helpful assistant</s>
        <|user|>
        3 + 4 = ?</s>
        <|assistant|>
        '''
        print(f"apply_chat_template: {prompt}")
        ## without apply_chat_template, the generation is not very good.
        # prompt = question
        inputs_tokens = tokenizer(prompt, return_tensors="pt").to(model.device)
        input_ids = inputs_tokens["input_ids"]

        attention_mask = inputs_tokens["attention_mask"]
        print(f"input_ids: {input_ids}, attention_mask: {attention_mask.shape}, after padding inputs_tokens: {inputs_tokens}")
        ### run model with greedy generate, full_generate_ids = input + generate, set use_cache=False to disable DynamicCache
        full_generated_ids = model.generate(**inputs_tokens, max_new_tokens=256, temperature=0.0, do_sample=False, use_cache=True)
        only_generated_ids = full_generated_ids[0, input_ids.size(1):]
        print(f"full_generated_ids: {full_generated_ids.shape}, only_generated_ids: {only_generated_ids.shape}")
        # generate_str = tokenizer.decode(only_generated_ids, skip_special_tokens=True)
        generate_str = tokenizer.decode(full_generated_ids[0, input_ids.size(1):], skip_special_tokens=False)
        print(f"generate_str: {generate_str}")
        # torch.testing.assert_close(out[0, 0, :30], EXPECTED_SLICE, rtol=1e-4, atol=1e-4)
        del model
        gc.collect()


if __name__ == "__main__":
    unittest.main()