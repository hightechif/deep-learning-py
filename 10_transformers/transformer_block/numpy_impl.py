import numpy as np
import importlib.util
import os
import sys

# Dynamic import to avoid name-collision with other numpy_impl.py files on search path
mha_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../09_attention_mechanisms/multi_head_attention/numpy_impl.py"))
spec = importlib.util.spec_from_file_location("numpy_mha", mha_path)
mha_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mha_module)
NumPyMultiHeadAttention = mha_module.NumPyMultiHeadAttention

class NumPyLayerNorm:
    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        self.d_model = d_model
        self.eps = eps
        self.gamma = np.ones(d_model, dtype=np.float32)
        self.beta = np.zeros(d_model, dtype=np.float32)
        
        self.x: np.ndarray = np.array([])
        self.mean: np.ndarray = np.array([])
        self.var: np.ndarray = np.array([])
        self.x_hat: np.ndarray = np.array([])
        
        self.dgamma: np.ndarray = np.array([])
        self.dbeta: np.ndarray = np.array([])
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        self.mean = np.mean(x, axis=-1, keepdims=True)
        self.var = np.var(x, axis=-1, keepdims=True)
        self.x_hat = (x - self.mean) / np.sqrt(self.var + self.eps)
        return self.gamma * self.x_hat + self.beta
        
    def backward(self, dout: np.ndarray) -> np.ndarray:
        N = self.x.shape[-1]
        self.dgamma = np.sum(dout * self.x_hat, axis=(0, 1))
        self.dbeta = np.sum(dout, axis=(0, 1))
        
        dx_hat = dout * self.gamma
        dvar = np.sum(dx_hat * (self.x - self.mean) * -0.5 * (self.var + self.eps) ** -1.5, axis=-1, keepdims=True)
        dmean = np.sum(dx_hat * -1.0 / np.sqrt(self.var + self.eps), axis=-1, keepdims=True) + dvar * np.mean(-2.0 * (self.x - self.mean), axis=-1, keepdims=True)
        
        dx = dx_hat / np.sqrt(self.var + self.eps) + dvar * 2.0 * (self.x - self.mean) / N + dmean / N
        return dx

class NumPyTransformerBlock:
    def __init__(self, embed_dim: int, num_heads: int, dim_feedforward: int, eps: float = 1e-5) -> None:
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dim_feedforward = dim_feedforward
        
        self.mha = NumPyMultiHeadAttention(embed_dim, num_heads)
        self.ln1 = NumPyLayerNorm(embed_dim, eps)
        self.ln2 = NumPyLayerNorm(embed_dim, eps)
        
        # Feed-forward MLP weights
        self.w1 = np.random.randn(embed_dim, dim_feedforward).astype(np.float32)
        self.b1 = np.random.randn(dim_feedforward).astype(np.float32)
        self.w2 = np.random.randn(dim_feedforward, embed_dim).astype(np.float32)
        self.b2 = np.random.randn(embed_dim).astype(np.float32)
        
        # Cache variables for MLP
        self.x1: np.ndarray = np.array([])
        self.z1: np.ndarray = np.array([])
        self.a1: np.ndarray = np.array([])
        
        # Parameter gradients
        self.dw1: np.ndarray = np.array([])
        self.db1: np.ndarray = np.array([])
        self.dw2: np.ndarray = np.array([])
        self.db2: np.ndarray = np.array([])
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        # 1. Multi-Head Self-Attention + Residual
        attn_out = self.mha.forward(x, x, x)
        x_sum1 = x + attn_out
        
        # 2. LN1
        self.x1 = self.ln1.forward(x_sum1)
        
        # 3. Feed Forward MLP: self.x1 -> self.z1 -> self.a1 -> z2
        self.z1 = np.dot(self.x1, self.w1) + self.b1
        self.a1 = np.maximum(self.z1, 0) # ReLU
        z2 = np.dot(self.a1, self.w2) + self.b2
        
        # 4. Residual + LN2
        x_sum2 = self.x1 + z2
        out = self.ln2.forward(x_sum2)
        return out
        
    def backward(self, dout: np.ndarray) -> np.ndarray:
        # 1. Backward through LN2
        dx_sum2 = self.ln2.backward(dout)
        
        # 2. Backward through MLP
        # z2 = a1 * w2 + b2
        self.dw2 = np.einsum('bti,btj->ij', self.a1, dx_sum2)
        self.db2 = np.sum(dx_sum2, axis=(0, 1))
        da1 = np.dot(dx_sum2, self.w2.T)
        
        # ReLU backward: dz1 = da1 * (z1 > 0)
        dz1 = da1 * (self.z1 > 0)
        self.dw1 = np.einsum('bti,btj->ij', self.x1, dz1)
        self.db1 = np.sum(dz1, axis=(0, 1))
        dx1_mlp = np.dot(dz1, self.w1.T)
        
        # Total gradient for x1 is sum of direct residual path and MLP path
        dx1 = dx_sum2 + dx1_mlp
        
        # 3. Backward through LN1
        dx_sum1 = self.ln1.backward(dx1)
        
        # 4. Backward through Self-Attention
        dq, dk, dv = self.mha.backward(dx_sum1)
        dx_attn = dq + dk + dv
        
        # Total gradient for input x is sum of direct residual path and Attention path
        dx = dx_sum1 + dx_attn
        return dx
