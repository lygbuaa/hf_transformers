import os, sys, random, json, time
import torch


def get_tensor_fingerprint_naive(tensor: torch.Tensor, name: str, mute: bool=False):
    tensor_1d = tensor.detach().flatten().double()
    tensor_min = tensor_1d.min().item()
    tensor_max = tensor_1d.max().item()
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


## using torch for acceleration, results slightly different with naive implementation if using float()
def get_tensor_fingerprint(tensor: torch.Tensor, name: str, mute: bool=False):
    tensor_1d = tensor.detach().flatten().double()
    tensor_min = tensor_1d.min().item()
    tensor_max = tensor_1d.max().item()
    tensor_length = tensor_1d.numel()
    tensor_sum = tensor_1d.sum().item()
    tensor_sum_square = (tensor_1d * tensor_1d).sum().item()

    indices = torch.arange(tensor_length, device=tensor_1d.device)
    mod5_mask = (indices % 5 == 0)
    mod7_mask = (indices % 7 == 0)

    tenosr_sum_mod5 = tensor_1d[mod5_mask].sum().item()
    tenosr_sum_mod7 = tensor_1d[mod7_mask].sum().item()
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
