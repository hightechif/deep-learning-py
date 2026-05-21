import torch
import torch.nn as nn
import math

class PyTorchMultiHeadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        B, T, _ = q.size()
        H = self.num_heads
        d_h = self.head_dim
        
        # 1. Project inputs: shape (B, T, embed_dim)
        q_p = self.q_proj(q)
        k_p = self.k_proj(k)
        v_p = self.v_proj(v)
        
        # 2. Split heads: shape (B, H, T, d_h)
        q_s = q_p.view(B, T, H, d_h).transpose(1, 2)
        k_s = k_p.view(B, T, H, d_h).transpose(1, 2)
        v_s = v_p.view(B, T, H, d_h).transpose(1, 2)
        
        # 3. Compute scores: shape (B, H, T, T)
        scores = torch.matmul(q_s, k_s.transpose(-2, -1)) / math.sqrt(d_h)
        
        # 4. Softmax
        attn_weights = torch.softmax(scores, dim=-1)
        
        # 5. Weighted sum: shape (B, H, T, d_h)
        y_s = torch.matmul(attn_weights, v_s)
        
        # 6. Concat: shape (B, T, embed_dim)
        y_c = y_s.transpose(1, 2).contiguous().view(B, T, self.embed_dim)
        
        # 7. Output projection
        return self.out_proj(y_c)
