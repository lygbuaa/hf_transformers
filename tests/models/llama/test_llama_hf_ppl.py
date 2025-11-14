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

import sys
from packaging import version
sys.path.insert(0, "/home/hugoliu/github/hf/hf_transformers/src")  # insert at beginning to prioritize
# sys.path.insert(0, "/home/hugoliu/alaska/ws_llm/hf_transformers/transformers/src")  # insert at beginning to prioritize
import transformers
from transformers import AutoTokenizer, StaticCache, is_torch_available, LlamaTokenizer, GPT2TokenizerFast
from transformers.generation.configuration_utils import GenerationConfig
from transformers.utils.ht_basic_torch_utils import get_tensor_fingerprint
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
        # LlamaConfig,
        HTLlamaForCausalLM,
        # LlamaForQuestionAnswering,
        # LlamaForSequenceClassification,
        # LlamaForTokenClassification,
        # LlamaModel,
        # LlamaTokenizer,
    )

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
class Llama2a3PplTest(unittest.TestCase):
    # @unittest.skip("skip Llama2a3PplTest")
    @classmethod
    ### run once before all tests
    def setUpClass(self):
        print(f"Llama2a3PplTest setUpClass")
        ## https://www.modelscope.cn/models/modelscope/Llama-2-7b-chat-ms
        # self.hf_model_path = "/home/hugoliu/alaska/ws_llm/hf_data/Llama-2-7b-chat-ms"
        ## https://www.modelscope.cn/models/LLM-Research/Llama-3.2-3B-Instruct
        self.hf_model_path = "/home/hugoliu/alaska/ws_llm/hf_data/Llama-3.2-1B-Instruct"
        self.cast_attn_mask_to_float = True
        self.padding_mode = PaddingMode.No
        self.prefill_padding_length = 256
        self.decode_padding_full_length = 1024
        self.max_new_tokens = 512
        self.load_llama2a3_model()

    ### run once after all tests        
    # @unittest.skip("skip Llama2a3PplTest")
    @classmethod
    def tearDownClass(self):
        print(f"Llama2a3PplTest tearDownClass")

    @classmethod
    def get_embedding_info(self):
        embedding_weight = self.emb_layer.weight.data
        return {
            'shape': embedding_weight.shape,
            'dtype': embedding_weight.dtype,
            'vocab_size': embedding_weight.shape[0],
            'hidden_size': embedding_weight.shape[1],
        }

    @classmethod
    def load_llama2a3_model(self):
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

        self.model = HTLlamaForCausalLM.from_pretrained(
            self.hf_model_path, 
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        # self.model.to(torch.float32)
        self.model.eval()
        self.config = self.model.config
        self.emb_layer = self.model.get_input_embeddings()
        print(f"[load_llama2a3_model] emb_layer: {self.get_embedding_info()}")
        self.pad_token_id = self.model.config.pad_token_id
        self.bos_token_id = self.model.config.bos_token_id
        self.eos_token_id = self.model.config.eos_token_id if (type(self.config.eos_token_id)==list) else [self.config.eos_token_id]
        if self.pad_token_id is None:
            if self.padding_mode == PaddingMode.Left:
                self.pad_token_id = self.bos_token_id
            elif self.padding_mode == PaddingMode.Right:
                self.pad_token_id = self.eos_token_id[0]
            else:
                pass
                # raise ValueError("Padding mode must be either 'left' or 'right'.")
            print(f"[load_llama2a3_model] update pad_token_id: {self.pad_token_id}")
        print(f"[load_llama2a3_model] pad_token_id: {self.pad_token_id}, bos_token_id: {self.bos_token_id}, eos_token_id: {self.eos_token_id}")


    @classmethod
    ## ValueError("`attention_mask` passed to `generate` must be 2D.")
    def prefill_attn_mask_bool_to_float(self, attn_mask_bool: torch.Tensor):
        attn_bias = torch.zeros(size=[1, self.model.config.num_attention_heads, self.prefill_padding_length, self.prefill_padding_length], dtype=torch.float, device=self.model.device)
        attn_bias.masked_fill_(attn_mask_bool.logical_not(), float("-inf"))
        print(f"[prefill_attn_mask_bool_to_float] attn_bias: {attn_bias.shape}")
        return attn_bias

    @unittest.skip("skip test_llama3d2_tokenizer")
    def test_llama3d2_tokenizer(self):
        print(f"test_llama3d2_tokenizer")

        question = "7+80=?"
        # question = "can tiger fly ?"
        ## llama3.2-3b answer correct, but llama3.2-1b can't.
        # question = "John divided his souvenir hat pins into two piles. The two piles had an equal number of pins. He gave his brother one-half of one-third of one pile. John had 66 pins left. How many pins did John originally have?  A: 396, B: 72, C: 66, D: 36"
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
                "content": "You are a helpful assistant",
            },
            {"role": "user", "content": f"{question}"},
        ]

        ### remove "Cutting Knowledge Date" part from chat_template

        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # prompt = question
        print(f"apply_chat_template: {prompt}")
        ## without apply_chat_template, the generation is not very good.
        # prompt = question
        inputs_tokens = self.tokenizer(
            prompt, 
            return_tensors="pt"
        ).to(self.model.device)
        input_ids = inputs_tokens["input_ids"]

        attention_mask = inputs_tokens["attention_mask"]
        print(f"input_ids: {input_ids}, attention_mask: {attention_mask.shape}, after padding inputs_tokens: {inputs_tokens}")

    @unittest.skip("skip test_llama3d2_embedding")
    def test_llama3d2_embedding(self):
        print(f"test_llama3d2_embedding")
        ids_arr = torch.tensor([[128000, 128000, 128006, 9125, 128007, 271, 2675, 527, 264, 11190, 18328, 128009, 128006, 882, 128007, 271, 22, 10, 23, 20477, 128009, 128006, 78191, 128007, 271]])
        hs_golden = self.emb_layer(ids_arr).float()
        print(f"[test_llama3d2_embedding] hs_golden: {hs_golden.shape}")
        get_tensor_fingerprint(hs_golden, "hs_golden")

    @classmethod
    def run_llama2a3_with_padding(self, question:str, system_template:dict=None):
        print(f"run_llama2a3_with_padding")
        messages = []
        if system_template:
            messages.append(system_template)

        ## for llama2 tokenzier, a blank space is needed at the end, or the eos token is split into two tokens
        messages.append({"role": "user", "content": f"{question} "})
        prompt_temp = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        print(f"apply_chat_template: {prompt_temp}")
        inputs_tokens = self.tokenizer(prompt_temp, return_tensors="pt").to(self.model.device)
        print(f"prompt_temp: {prompt_temp}, inputs_tokens: {inputs_tokens}")

        padding_token_id = self.pad_token_id
        
        input_ids = inputs_tokens["input_ids"]
        attention_mask = inputs_tokens["attention_mask"]
        pad_length = self.prefill_padding_length - input_ids.size(1)
        if self.padding_mode == PaddingMode.Right:
            input_ids = F.pad(input_ids, (0, pad_length, 0, 0), "constant", padding_token_id)
            attention_mask = F.pad(attention_mask, (0, pad_length, 0, 0), "constant", 0) # attention_mask right-padding with 0, bad generate if padding with 1.
        elif self.padding_mode == PaddingMode.Left:
            input_ids = F.pad(input_ids, (pad_length, 0, 0, 0), "constant", padding_token_id)
            attention_mask = F.pad(attention_mask, (pad_length, 0, 0, 0), "constant", 0) # attention_mask right-padding with 0, bad generate if padding with 1.
        else:
            pass
        inputs_tokens["input_ids"] = input_ids
        # if self.cast_attn_mask_to_float:
        #     attention_mask = self.prefill_attn_mask_bool_to_float(attention_mask)
        inputs_tokens["attention_mask"] = attention_mask
        print(f"pad_length: {pad_length}, inputs_tokens after padding: {inputs_tokens}")

        ### check input_ids fingerprint
        # get_tensor_fingerprint(inputs_tokens["input_ids"], "input_ids")

        # input_ids = torch.tensor([input_ids]).to(model.model.embed_tokens.weight.device)
        ## run model, without generate
        '''
        input_ids = inputs_tokens["input_ids"]
        with torch.no_grad():
            out = model(input_ids).logits.float().cpu()
        print(f"model output: {out[0, 0, :30]}")
        '''
        ### run model with greedy generate, full_generate_ids = input + generate, set use_cache=False to disable DynamicCache
        full_generated_ids = self.model.generate(**inputs_tokens, max_new_tokens=self.max_new_tokens, temperature=0.0, do_sample=False, use_cache=True)
        only_generated_ids = full_generated_ids[0, input_ids.size(1):]
        print(f"full_generated_ids: {full_generated_ids.shape}, only_generated_ids: {only_generated_ids.shape}, {only_generated_ids}")
        generate_str = self.tokenizer.decode(only_generated_ids, skip_special_tokens=True)
        print(f"generate_str: {generate_str}")
        return generate_str


    # @unittest.skip("skip test_llama2a3_single_round")
    def test_llama2a3_single_round(self):
        print(f"test_llama2a3_single_round")
        self.prefill_padding_length = 64
        # question = "7+80=?"
        # system_template = {
        #     "role": "system",
        #     "content": "You are a helpful assistant ",
        # }
        # self.run_llama2a3_with_padding(question, system_template)
        question_list = [
            "7+3=?",  ## 7+3=10
            # "7-3=?",  ## 7-3=4
            # "70+30=?",## 70+30=100
            # "7+70=?", ## 7+70=77 
            # "28*3=?", ## 28*3=84
            # "28/4=?", ## 28/4=7
            # "7+28=?", ## 7+28=35
            # "70-28=?",## 70-28=42
            # "70-(7+28)=?", ## 70-(7+28)=35
            # "7*(70-28)=?"  ## 7*(70-28)=294
        ]
        system_template = {
            "role": "system",
            "content": "You are a helpful assistant ",
        }

        answer_list = []
        for question in question_list:
            answer_list.append(self.run_llama2a3_with_padding(question, system_template))

        for i, answer in enumerate(answer_list):
            print(f"[{i}] question: {question_list[i]}, answer: {answer}")

    @unittest.skip("skip test_llama2a3_multi_round")
    def test_llama2a3_multi_round(self):
        print(f"test_llama2a3_multi_round")
        self.prefill_padding_length = 64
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
            "content": "You are a helpful assistant ",
        }

        answer_list = []
        for question in question_list:
            answer_list.append(self.run_llama2a3_with_padding(question, system_template))
        
        for i, answer in enumerate(answer_list):
            print(f"[{i}] question: {question_list[i]}, answer: {answer}")


    # @unittest.skip("skip test_llama2a3_mmlu")
    def test_llama2a3_mmlu(self):
        print(f"test_llama2a3_mmlu")
        self.prefill_padding_length = 256
        self.max_new_tokens = 512
        ## B: 72
        ## D: 80
        ## 12x兔, 23x鸡
        question_list = [
            "John divided his souvenir hat pins into two piles. The two piles had an equal number of pins. He gave his brother one-half of one-third of one pile. John had 66 pins left. How many pins did John originally have?  A: 396, B: 72, C: 66, D: 36",
            "Nine bags of bird feed are in the storage room. Seventeen more bags will be delivered on Monday. Twenty-two bags will be delivered on Tuesday. Three bags will be delivered on Wednesday. Eleven bags will be delivered on Thursday. Lastly, eighteen bags will be delivered on Friday. By the end of the week, how many bags of bird feed will there be in total? Choose from A: 9, B: 25, C: 60, D: 80",
            u"现在鸡和兔子关在同一个笼子里, 从上面数有35个头, 从下面数有94只脚。问鸡和兔子各有几只?"
        ]
        system_template = {
            "role": "system",
            "content": "You are a helpful assistant ",
        }

        answer_list = []
        for question in question_list:
            answer_list.append(self.run_llama2a3_with_padding(question, system_template))
        
        for i, answer in enumerate(answer_list):
            print(f"[{i}] question: {question_list[i]}, answer: {answer}")


def run_specific_tests(test_names):
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTest(Llama2a3PplTest("test_llama2a3_single_round"))
    # suite.addTest(Llama2a3PplTest("test_llama2a3_multi_round"))
    # suite.addTest(Llama2a3PplTest("test_llama2a3_mmlu"))

    # for test_name in test_names:
    #     suite.addTest(Llama2a3PplTest(test_name))

    runner = unittest.TextTestRunner(verbosity=2)
    return runner.run(suite)


if __name__ == "__main__":
    print(f"**** [transformers version: {transformers.__version__}] ****")
    # unittest.main()
    # run_specific_tests(["test_llama3d2_padding"])
    run_specific_tests([""])
