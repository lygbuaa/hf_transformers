# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch Qwen2.5-VL model."""

import copy
import gc
import tempfile
import unittest, os
import requests, sys, torch
import torch.nn.functional as F
import PIL

sys.path.append("/mnt/c/hugo/CNB/hf_transformers/src")
from transformers import AutoTokenizer, Qwen2Config, is_torch_available, set_seed
from transformers.generation.configuration_utils import GenerationConfig
from transformers import (
    AutoProcessor,
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLModel,
    is_torch_available,
    is_vision_available,
)
from transformers.testing_utils import (
    backend_empty_cache,
    is_flaky,
    require_cv2,
    require_flash_attn,
    require_torch,
    require_torch_gpu,
    slow,
    torch_device,
)
from transformers.utils import is_cv2_available

from ...generation.test_utils import GenerationTesterMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import (
    ModelTesterMixin,
    _config_zero_init,
    floats_tensor,
    ids_tensor,
)

from enum import Enum
class PaddingMode(Enum):
    Left = 1
    Right = 2
    No = 3

@require_torch
class Qwen2d5VLSimpleTest(unittest.TestCase):
    @classmethod
    ### run once before all tests
    def setUpClass(self):
        print(f"Qwen2d5VLSimpleTest setUpClass")
        # model = Qwen2ForCausalLM.from_pretrained("Qwen/Qwen2-0.5B", device_map="auto")
        hf_model_path = "/mnt/c/hugo/CNB/hf_data/Qwen2.5-VL-3B-Instruct"
        print(f"loading model from {hf_model_path}")
        
        ## load model as bf16
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            hf_model_path, 
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            offload_folder="offload"  # 临时卸载文件夹
        )
        self.vocab_size = 151936
        self.tokenizer = AutoTokenizer.from_pretrained(hf_model_path)
        self.processor = AutoProcessor.from_pretrained(hf_model_path)
        # self.processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")
        ## extract embedding layer from model
        self.emb_layer = self.model.get_input_embeddings()
        self.image_url_1 = "tests/models/qwen2_5_vl/assets/dog_and_girl.jpeg"
        self.pil_image_1 = PIL.Image.open(self.image_url_1)
        print(f"[PIL] raw image mode: {self.pil_image_1.mode}, format: {self.pil_image_1.format}, size: {self.pil_image_1.size}, height: {self.pil_image_1.height}, width: {self.pil_image_1.width}")
        self.pil_image_1_small = self.pil_image_1.resize((256, 144))
        print(f"[PIL] small image mode: {self.pil_image_1_small.mode}, format: {self.pil_image_1_small.format}, size: {self.pil_image_1_small.size}, height: {self.pil_image_1_small.height}, width: {self.pil_image_1_small.width}")
        self.image_url_2 = "tests/models/qwen2_5_vl/assets/cat_and_girl.jpeg"
        self.pil_image_2 = PIL.Image.open(self.image_url_2)
        print(f"[PIL] raw image mode: {self.pil_image_2.mode}, format: {self.pil_image_2.format}, size: {self.pil_image_2.size}, height: {self.pil_image_2.height}, width: {self.pil_image_2.width}")
        self.pil_image_2_small = self.pil_image_2.resize((256, 144))


    ### run once after all tests        
    @classmethod
    def tearDownClass(self):
        print(f"Qwen2d5VLSimpleTest tearDownClass")
        self.pil_image_1.close()
        del self.model
        backend_empty_cache(torch_device)
        gc.collect()

    def save_tensor_to_file(self, tensor, file_name):
        with open(file_name, 'wb') as f:
            f.write(tensor.detach().numpy().tobytes())
        print(f"save_tensor_to_file: {file_name}")

    @unittest.skip("skip test_bf16_bytes")
    def test_bf16_bytes(self):
        ## define bf16 variable
        var_bf16 = torch.tensor([3.1415], dtype=torch.bfloat16)
        var_uint8 = var_bf16.view(torch.uint8)
        var_bytes = bytearray(var_uint8.numpy().tolist())
        print(f"var_bf16: {var_bf16} var_uint8: {var_uint8} var_bytes: {var_bytes}")
        ## put bf16 into bytearray, little endian
        arr4 = bytearray(b'\x00\x00\x00\x00')
        arr4[2:4] = var_bytes
        # arr4[0:2] = var_bytes
        ## convert bytearray to fp32
        var_fp32 = torch.tensor(arr4, dtype=torch.uint8).view(torch.float)
        print(f"arr4: {arr4}, var_fp32: {var_fp32}")

    @unittest.skip("skip test_model_3b_embedding")
    def test_model_3b_embedding(self):
        print(f"test_model_3b_embedding")
        # input_ids = [1, 306, 4658, 278, 6593, 310, 2834, 338]
        input_ids = torch.randint(low=0, high=self.vocab_size-1, size=(1, 16))
        hidden_states_bf16 = self.emb_layer(input_ids)
        print(f"hidden_states_bf16 shape: {hidden_states_bf16.shape}, type: {hidden_states_bf16.dtype}, first 16 digits: {hidden_states_bf16[0, 0, 0:16]}")
        hidden_states_fp32 = hidden_states_bf16.float()
        print(f"hidden_states_fp32 shape: {hidden_states_fp32.shape}, type: {hidden_states_fp32.dtype}, first 16 digits: {hidden_states_fp32[0, 0, 0:16]}")
        full_ids_arr = torch.arange(0, 151936)
        hs_bf16 = self.emb_layer(full_ids_arr)
        hs_bf16_abs = torch.abs(hs_bf16)
        ### [-0.208, 0.203]
        print(f"full_ids_arr shape: {full_ids_arr.shape}, hs_bf16: {hs_bf16.shape}, hidden_states range: [{hs_bf16.min()}, {hs_bf16.max()}], abs_min: {hs_bf16_abs.min()}")

        down16_ids_arr = torch.arange(0, 151936, 16)
        down16_hs_fp32 = self.emb_layer(down16_ids_arr).float()
        ###  [-0.197, 0.166]
        print(f"down16_ids_arr shape: {down16_ids_arr.shape}, down16_hs_fp32: {down16_hs_fp32.shape}, hidden_states range: [{down16_hs_fp32.min()}, {down16_hs_fp32.max()}]")
        bin_tensors_dir = "tmp_tensor_dir"
        hs_file_path = f"{bin_tensors_dir}/qwen2d5_vl_3b_embedding_fp32_down16.bin"
        if not os.path.exists(hs_file_path):
            os.makedirs(bin_tensors_dir, exist_ok=True)
            self.save_tensor_to_file(down16_hs_fp32, hs_file_path)

    @unittest.skip("skip test_model_3b_processor")
    def test_model_3b_processor(self):
        print(f"[test_model_3b_processor] with image_url: {self.image_url_1}")
        inputs = self.processor(text="描述图片", images=self.pil_image_1_small, return_tensors="pt")
        ### processor could not accept this jpeg image directly.
        # inputs = self.processor(text="描述图片", images=self.image_url_1, return_tensors="pt")
        # print(f"processor inputs: {inputs}")
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        pixel_values = inputs["pixel_values"]
        image_grid_thw = inputs["image_grid_thw"]
        print(f"input_ids: {input_ids}, attention_mask: {attention_mask}, pixel_values: {pixel_values.shape}, image_grid_thw: {image_grid_thw}")

    # @unittest.skip("skip test_model_3b_pil_image")
    def test_model_3b_pil_image(self):
        print(f"[test_model_3b_pil_image] with: {self.image_url_1}")
        messages = [
            {
                "role":"user",
                "content":[
                    {
                        "type":"image",
                        "image": self.pil_image_1_small
                    },
                    {
                        "type":"text",
                        "text":"Describe the image"
                    }
                ]
            }
        ]
        print(f"input messages: {messages}")

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        )
        # inputs = self.processor(messages, return_tensors="pt")
        # inputs = self.processor(text="描述图片", images=self.pil_image_1, return_tensors="pt")
        print(f"[processor.apply_chat_template] inputs: {inputs}")
        generated_ids = self.model.generate(**inputs, max_new_tokens=64, temperature=0.0, do_sample=False, use_cache=True)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        print(f"[model.generate] generated_ids: {generated_ids[0].shape}, generated_ids_trimmed: {generated_ids_trimmed[0].shape}")
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        print(f"output_text: {output_text}")


    @unittest.skip("skip test_model_3b_pil_images")
    def test_model_3b_pil_images(self):
        print(f"[test_model_3b_pil_images] with: {self.image_url_1} and {self.image_url_2}")
        messages = [
            {
                "role":"user",
                "content":[
                    {
                        "type":"image",
                        "image": self.pil_image_1_small
                    },
                    {
                        "type":"image",
                        "image": self.pil_image_2_small
                    },
                    {
                        "type":"text",
                        "text":"Describe the similarities between these two images"
                    }
                ]
            }
        ]
        print(f"input messages: {messages}")

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        )
        # inputs = self.processor(messages, return_tensors="pt")
        # inputs = self.processor(text="描述图片", images=self.pil_image_1, return_tensors="pt")
        print(f"[processor.apply_chat_template] inputs: {inputs}")
        generated_ids = self.model.generate(**inputs, max_new_tokens=32, temperature=0.0, do_sample=False, use_cache=True)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        print(f"[model.generate] generated_ids: {generated_ids[0].shape}, generated_ids_trimmed: {generated_ids_trimmed[0].shape}")
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        print(f"output_text: {output_text}")


    @unittest.skip("skip processor could not accept this jpeg image directly.")
    def test_model_3b_url(self):
        print(f"[test_model_3b_url] with image_url: {self.image_url_1}")
        messages = [
            {
                "role":"user",
                "content":[
                    {
                        "type":"image",
                        "url": self.image_url_1
                    },
                    {
                        "type":"text",
                        "text":"Describe this image."
                    }
                ]
            }
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        )
        print(f"[processor.apply_chat_template] inputs: {inputs}")

        generated_ids = self.model.generate(**inputs, max_new_tokens=128, temperature=0.0, do_sample=False, use_cache=True)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        print(f"[model.generate] generated_ids: {generated_ids.shape}, generated_ids_trimmed: {generated_ids_trimmed.shape}")
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        print(f"output_text: {output_text}")

if __name__ == "__main__":
    unittest.main()