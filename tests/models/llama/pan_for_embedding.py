import unittest
import numpy as np
import sys, os, argparse
sys.path.insert(0, "/mnt/c/hugo/CNB/hf_transformers/transformers/src")  # insert at beginning to prioritize
from transformers import is_torch_available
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
        LlamaForCausalLM,
        Qwen2ForCausalLM,
        Qwen2_5_VLForConditionalGeneration,
    )

def parse_args():
    parser = argparse.ArgumentParser(description='PanEmbeddingFromLLM')
    parser.add_argument('--hf_model_path', help='huggingface model path', type=str, default="/mnt/c/hugo/CNB/hf_data/Llama-3.2-3B-Instruct")
    parser.add_argument('--export_embedding_path', help='export embedding bin file path', type=str, default="./embedding_bf16.bin")
    parser.add_argument('--check_emb', help='1: check emb correctness, 0: do nothing', type=int, default=1)
    args = parser.parse_args()
    print(f"[parse_args] {args}")
    return args

def get_tensor_fingerprint(tensor: torch.Tensor, name: str, mute: bool=False):
    tensor_min = tensor.min().item()
    tensor_max = tensor.max().item()
    tensor_1d = tensor.flatten()
    tensor_length = tensor_1d.numel()
    tensor_sum = 0.0
    tenosr_sum_mod5 = 0.0
    tenosr_sum_mod7 = 0.0
    tensor_sum_square = 0.0
    for i in range(tensor_length):
        tensor_sum += tensor_1d[i]
        tensor_sum_square += tensor_1d[i] * tensor_1d[i]
        if i % 5 == 0:
            tenosr_sum_mod5 += tensor_1d[i]
        if i % 7 == 0:
            tenosr_sum_mod7 += tensor_1d[i]
    if not mute:
        print(f"\n[get_tensor_fingerprint][{name}]\n\
            shape: {tensor.shape}\n\
            min: {tensor_min:.6f}\n\
            max: {tensor_max:.6f}\n\
            sum: {tensor_sum:.6f}\n\
            sum_square: {tensor_sum_square:.6f}\n\
            sum_mod5: {tenosr_sum_mod5:.6f}\n\
            sum_mod7: {tenosr_sum_mod7:.6f}\n")
    return (tensor_min, tensor_max, tensor_sum, tensor_sum_square, tenosr_sum_mod5, tenosr_sum_mod7)

def compare_two_tensor(golden_tensor: torch.tensor, silver_tensor: torch.tensor, epsilon: float=1e-6) -> bool:
    xy_cos = F.cosine_similarity(golden_tensor.reshape(1, -1), silver_tensor.reshape(1, -1), dim=1).item()
    abs_diff = torch.abs(golden_tensor - silver_tensor)
    mean_abs_error = torch.mean(abs_diff).item()
    max_abs_error = torch.max(abs_diff).item()
    print(f"[compare_two_tensor] golden_tensor range: [{torch.min(golden_tensor)}, {torch.max(golden_tensor)}], silver_tensor range: [{torch.min(silver_tensor)}, {torch.max(silver_tensor)}]")
    print(f"[compare_two_tensor] mean_abs_error: {mean_abs_error}, max_abs_error: {max_abs_error}, xy_cos: {xy_cos}")
    if mean_abs_error > epsilon or max_abs_error > epsilon:
        return False
    return True

class PanEmbeddingFromLLM(object):
    def __init__(self, hf_data_path):
        self.hf_data_path = hf_data_path
        print(f"[PanEmbeddingFromLLM] load model from {hf_data_path}")
        if "Llama" in hf_data_path:
            self.model = LlamaForCausalLM.from_pretrained(
                hf_data_path, 
                local_files_only=True,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            )
            print(f"[PanEmbeddingFromLLM] using LlamaForCausalLM")
        elif "Qwen2.5-VL" in hf_data_path:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                hf_data_path, 
                local_files_only=True,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            )
            print(f"[PanEmbeddingFromLLM] using Qwen2_5_VLForConditionalGeneration")
        elif "Qwen2.5" in hf_data_path:
            self.model = Qwen2ForCausalLM.from_pretrained(
                hf_data_path, 
                local_files_only=True,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            )
            print(f"[PanEmbeddingFromLLM] using Qwen2ForCausalLM")
        self.model.eval()
        self.emb_layer = self.model.get_input_embeddings()
        self.pad_token_id = self.model.config.pad_token_id
        print(f"[PanEmbeddingFromLLM] emb_layer: {self.get_embedding_info()}")

    def get_embedding_info(self):
        embedding_weight = self.emb_layer.weight.data
        return {
            'shape': embedding_weight.shape,
            'dtype': embedding_weight.dtype,
            'vocab_size': embedding_weight.shape[0],
            'hidden_size': embedding_weight.shape[1],
            'pad_token_id': self.pad_token_id,
        }

    def get_embedding_shape(self):
        return self.get_embedding_info()['shape']

    def get_embedding_vocab_size(self):
        return self.get_embedding_info()['vocab_size']
    
    def get_embedding_hidden_size(self):
        return self.get_embedding_info()['hidden_size']

    def save_bf16_tensor_to_bin(self, tensor, file_path):
        with open(file_path, 'wb') as f:
            tensor_cpu = tensor.detach().cpu()
            tensor_bytes = tensor_cpu.view(torch.uint16).numpy().tobytes()
            f.write(tensor_bytes)
        print(f"save_bf16_tensor_to_bin: {file_path}")
    
    def load_bf16_tensor_from_bin(self, file_path):
        shape = self.get_embedding_shape()
        with open(file_path, 'rb') as f:
            data_bytes = f.read()
        tensor_uint16 = torch.frombuffer(bytearray(data_bytes), dtype=torch.uint16)
        tensor_bf16 = tensor_uint16.view(torch.bfloat16).reshape(shape)
        return tensor_bf16

    def make_embedding_from_bin(self, file_path):
        emb_layer = torch.nn.Embedding(
            self.get_embedding_vocab_size(),
            self.get_embedding_hidden_size(),
            padding_idx=self.pad_token_id,
            device=torch_device,
            dtype=torch.bfloat16,
            _weight=self.load_bf16_tensor_from_bin(file_path),
        )
        emb_layer.eval()
        return emb_layer

    def save_fp32_tensor_to_bin(self, tensor, file_path):
        with open(file_path, 'wb') as f:
            f.write(tensor.detach().numpy().tobytes())
        print(f"save_fp32_tensor_to_bin: {file_path}")

    def save_embedding_to_bin(self, output_path=None):
        embedding_weight = self.emb_layer.weight.data
        if embedding_weight.dtype != torch.bfloat16:
            embedding_weight = embedding_weight.to(torch.bfloat16)
        if output_path is None:
            model_name = os.path.basename(self.hf_data_path.rstrip('/'))
            output_path = f"{model_name}_embedding.bin"
        print(f"[PanEmbeddingFromLLM] Embedding shape: {embedding_weight.shape}, data-type: {embedding_weight.dtype}")
        # embedding_weight.cpu().numpy().tofile(output_path)
        self.save_bf16_tensor_to_bin(embedding_weight, output_path)
        print(f"[PanEmbeddingFromLLM] Embedding layer saved to: {output_path}")
        return output_path

    def check_embedding_bin(self, emb_bin_path):
        ### downsample vocab to 1024
        vocab_size = self.get_embedding_vocab_size()
        ids_arr = torch.arange(0, vocab_size, int(vocab_size/1024))
        print(f"[check_embedding_bin] emb_bin_path: {emb_bin_path}, vocab_size: {vocab_size}, ids_arr: {ids_arr.shape}")
        hs_golden = self.emb_layer(ids_arr).float()
        # print(f"hs_golden: {hs_golden.shape}")
        # get_tensor_fingerprint(hs_golden, "hs_golden")
        emb_silver = self.make_embedding_from_bin(emb_bin_path)
        hs_silver = emb_silver(ids_arr).float()
        return compare_two_tensor(hs_golden, hs_silver)


@require_torch
class PanForEmbeddingTest(unittest.TestCase):
    @classmethod
    ### run once before all tests
    def setUpClass(self):
        self.args = parse_args()
        self.check_emb = True
        print(f"PanForEmbeddingTest setUpClass")

    ### run once after all tests        
    @classmethod
    def tearDownClass(self):
        print(f"PanForEmbeddingTest tearDownClass")

    # @unittest.skip("skip test_embedding_export")
    def test_embedding_export(self):
        print(f"test_embedding_export")
        llama_pan = PanEmbeddingFromLLM(self.args.hf_model_path)
        llama_pan.save_embedding_to_bin(self.args.export_embedding_path)
        self.assertTrue(os.path.exists(self.args.export_embedding_path))
        if self.check_emb:
            self.assertTrue(llama_pan.check_embedding_bin(self.args.export_embedding_path))

def run_specific_tests(test_names):
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    for test_name in test_names:
        suite.addTest(PanForEmbeddingTest(test_name))
    
    runner = unittest.TextTestRunner(verbosity=2)
    return runner.run(suite)

if __name__ == "__main__":
    # unittest.main()
    run_specific_tests(["test_embedding_export"])
