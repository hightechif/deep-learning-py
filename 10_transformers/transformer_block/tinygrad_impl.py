from tinygrad import Tensor
import importlib.util
import os
import sys

# Dynamic import to avoid name-collision with other tinygrad_impl.py files on search path
mha_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../09_attention_mechanisms/multi_head_attention/tinygrad_impl.py"))
spec = importlib.util.spec_from_file_location("tinygrad_mha", mha_path)
mha_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mha_module)
TinyGradMultiHeadAttention = mha_module.TinyGradMultiHeadAttention

class TinyGradLayerNorm:
    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        self.eps = eps
        self.gamma = Tensor.ones(d_model)
        self.beta = Tensor.zeros(d_model)
        
        self.gamma.requires_grad = True
        self.beta.requires_grad = True
        
    def __call__(self, x: Tensor) -> Tensor:
        mean = x.mean(axis=-1, keepdim=True)
        var = (x - mean).square().mean(axis=-1, keepdim=True)
        x_hat = (x - mean) * (var + self.eps).rsqrt()
        return x_hat * self.gamma + self.beta

class TinyGradTransformerBlock:
    def __init__(self, embed_dim: int, num_heads: int, dim_feedforward: int, eps: float = 1e-5) -> None:
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dim_feedforward = dim_feedforward
        
        self.mha = TinyGradMultiHeadAttention(embed_dim, num_heads)
        self.ln1 = TinyGradLayerNorm(embed_dim, eps)
        self.ln2 = TinyGradLayerNorm(embed_dim, eps)
        
        # Feed-forward MLP weights
        self.w1 = Tensor.zeros(embed_dim, dim_feedforward)
        self.b1 = Tensor.zeros(dim_feedforward)
        self.w2 = Tensor.zeros(dim_feedforward, embed_dim)
        self.b2 = Tensor.zeros(embed_dim)
        
        self.w1.requires_grad = True
        self.b1.requires_grad = True
        self.w2.requires_grad = True
        self.b2.requires_grad = True
        
    def forward(self, x: Tensor) -> Tensor:
        # 1. Multi-Head Self-Attention + Residual
        attn_out = self.mha.forward(x, x, x)
        x_sum1 = x + attn_out
        
        # 2. LN1
        x1 = self.ln1(x_sum1)
        
        # 3. MLP
        mlp_out = (x1.dot(self.w1) + self.b1).relu().dot(self.w2) + self.b2
        x_sum2 = x1 + mlp_out
        
        # 4. LN2
        return self.ln2(x_sum2)
