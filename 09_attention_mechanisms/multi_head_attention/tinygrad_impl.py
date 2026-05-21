from tinygrad import Tensor
import math

class TinyGradMultiHeadAttention:
    def __init__(self, embed_dim: int, num_heads: int) -> None:
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        # Initialize matching NumPy's shapes
        self.w_q = Tensor.zeros(embed_dim, embed_dim)
        self.b_q = Tensor.zeros(embed_dim)
        self.w_k = Tensor.zeros(embed_dim, embed_dim)
        self.b_k = Tensor.zeros(embed_dim)
        self.w_v = Tensor.zeros(embed_dim, embed_dim)
        self.b_v = Tensor.zeros(embed_dim)
        self.w_o = Tensor.zeros(embed_dim, embed_dim)
        self.b_o = Tensor.zeros(embed_dim)
        
        self.w_q.requires_grad = True
        self.b_q.requires_grad = True
        self.w_k.requires_grad = True
        self.b_k.requires_grad = True
        self.w_v.requires_grad = True
        self.b_v.requires_grad = True
        self.w_o.requires_grad = True
        self.b_o.requires_grad = True
        
    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        B, T, _ = q.shape
        H = self.num_heads
        d_h = self.head_dim
        
        # 1. Project inputs: shape (B, T, embed_dim)
        q_p = q.dot(self.w_q) + self.b_q
        k_p = k.dot(self.w_k) + self.b_k
        v_p = v.dot(self.w_v) + self.b_v
        
        # 2. Split heads: shape (B, H, T, d_h)
        q_s = q_p.reshape(B, T, H, d_h).transpose(1, 2)
        k_s = k_p.reshape(B, T, H, d_h).transpose(1, 2)
        v_s = v_p.reshape(B, T, H, d_h).transpose(1, 2)
        
        # 3. Compute scores: shape (B, H, T, T)
        scores = q_s.matmul(k_s.transpose(-2, -1)) / math.sqrt(d_h)
        
        # 4. Softmax
        attn_weights = scores.softmax(axis=-1)
        
        # 5. Weighted sum: shape (B, H, T, d_h)
        y_s = attn_weights.matmul(v_s)
        
        # 6. Concat: shape (B, T, embed_dim)
        y_c = y_s.transpose(1, 2).reshape(B, T, self.embed_dim)
        
        # 7. Output projection
        return y_c.dot(self.w_o) + self.b_o
