import torch
import torch.nn as nn
import importlib.util
import os
import sys

# Dynamic import to avoid name-collision with other pytorch_impl.py files on search path
mha_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../09_attention_mechanisms/multi_head_attention/pytorch_impl.py"))
spec = importlib.util.spec_from_file_location("pytorch_mha", mha_path)
mha_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mha_module)
PyTorchMultiHeadAttention = mha_module.PyTorchMultiHeadAttention

class PyTorchTransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dim_feedforward: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.mha = PyTorchMultiHeadAttention(embed_dim, num_heads)
        self.ln1 = nn.LayerNorm(embed_dim, eps=eps)
        self.ln2 = nn.LayerNorm(embed_dim, eps=eps)
        
        self.linear1 = nn.Linear(embed_dim, dim_feedforward, bias=True)
        self.linear2 = nn.Linear(dim_feedforward, embed_dim, bias=True)
        self.relu = nn.ReLU()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Multi-Head Self-Attention + Residual
        attn_out = self.mha(x, x, x)
        x_sum1 = x + attn_out
        
        # 2. LN1
        x1 = self.ln1(x_sum1)
        
        # 3. Feed Forward MLP + Residual
        mlp_out = self.linear2(self.relu(self.linear1(x1)))
        x_sum2 = x1 + mlp_out
        
        # 4. LN2
        return self.ln2(x_sum2)
