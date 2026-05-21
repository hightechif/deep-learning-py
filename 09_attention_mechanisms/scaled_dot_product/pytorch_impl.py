import torch
import torch.nn as nn
import math

class PyTorchScaledDotProductAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        dk = q.size(-1)
        # Compute scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dk)
        # Softmax
        attn_weights = torch.softmax(scores, dim=-1)
        # Compute output
        return torch.matmul(attn_weights, v)
