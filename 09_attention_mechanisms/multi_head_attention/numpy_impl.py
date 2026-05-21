import numpy as np

class NumPyMultiHeadAttention:
    def __init__(self, embed_dim: int, num_heads: int) -> None:
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        # Initialize projection parameters
        self.w_q = np.random.randn(embed_dim, embed_dim).astype(np.float32)
        self.b_q = np.random.randn(embed_dim).astype(np.float32)
        
        self.w_k = np.random.randn(embed_dim, embed_dim).astype(np.float32)
        self.b_k = np.random.randn(embed_dim).astype(np.float32)
        
        self.w_v = np.random.randn(embed_dim, embed_dim).astype(np.float32)
        self.b_v = np.random.randn(embed_dim).astype(np.float32)
        
        self.w_o = np.random.randn(embed_dim, embed_dim).astype(np.float32)
        self.b_o = np.random.randn(embed_dim).astype(np.float32)
        
        # Cache variables
        self.q: np.ndarray = np.array([])
        self.k: np.ndarray = np.array([])
        self.v: np.ndarray = np.array([])
        
        self.q_proj: np.ndarray = np.array([])
        self.k_proj: np.ndarray = np.array([])
        self.v_proj: np.ndarray = np.array([])
        
        self.q_split: np.ndarray = np.array([])
        self.k_split: np.ndarray = np.array([])
        self.v_split: np.ndarray = np.array([])
        
        self.attn_weights: np.ndarray = np.array([])
        self.y_split: np.ndarray = np.array([])
        self.y_concat: np.ndarray = np.array([])
        
        # Parameter gradients
        self.dw_q: np.ndarray = np.array([])
        self.db_q: np.ndarray = np.array([])
        self.dw_k: np.ndarray = np.array([])
        self.db_k: np.ndarray = np.array([])
        self.dw_v: np.ndarray = np.array([])
        self.db_v: np.ndarray = np.array([])
        self.dw_o: np.ndarray = np.array([])
        self.db_o: np.ndarray = np.array([])
        
    def forward(self, q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
        self.q = q
        self.k = k
        self.v = v
        
        B, T, _ = q.shape
        H = self.num_heads
        d_h = self.head_dim
        
        # 1. Project inputs: shape (B, T, embed_dim)
        self.q_proj = np.dot(q, self.w_q) + self.b_q
        self.k_proj = np.dot(k, self.w_k) + self.b_k
        self.v_proj = np.dot(v, self.w_v) + self.b_v
        
        # 2. Reshape and transpose to split heads: shape (B, H, T, d_h)
        self.q_split = self.q_proj.reshape(B, T, H, d_h).transpose(0, 2, 1, 3)
        self.k_split = self.k_proj.reshape(B, T, H, d_h).transpose(0, 2, 1, 3)
        self.v_split = self.v_proj.reshape(B, T, H, d_h).transpose(0, 2, 1, 3)
        
        # 3. Compute attention scores: shape (B, H, T, T)
        scores = np.matmul(self.q_split, self.k_split.transpose(0, 1, 3, 2)) / np.sqrt(d_h)
        
        # 4. Softmax
        scores_max = np.max(scores, axis=-1, keepdims=True)
        exp_scores = np.exp(scores - scores_max)
        self.attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        
        # 5. Weighted sum: shape (B, H, T, d_h)
        self.y_split = np.matmul(self.attn_weights, self.v_split)
        
        # 6. Transpose and reshape back: shape (B, T, embed_dim)
        self.y_concat = self.y_split.transpose(0, 2, 1, 3).reshape(B, T, self.embed_dim)
        
        # 7. Output projection: shape (B, T, embed_dim)
        out = np.dot(self.y_concat, self.w_o) + self.b_o
        return out
        
    def backward(self, dout: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        B, T, _ = self.q.shape
        H = self.num_heads
        d_h = self.head_dim
        
        # 1. Backward through Output projection
        # out = y_concat * w_o + b_o
        self.dw_o = np.einsum('bti,btj->ij', self.y_concat, dout)
        self.db_o = np.sum(dout, axis=(0, 1))
        dy_concat = np.dot(dout, self.w_o.T)
        
        # 2. Reshape and transpose dy_concat back to dy_split: shape (B, H, T, d_h)
        dy_split = dy_concat.reshape(B, T, H, d_h).transpose(0, 2, 1, 3)
        
        # 3. Backward through attention product y_split = attn_weights * v_split
        # dv_split = attn_weights^T * dy_split
        dv_split = np.matmul(self.attn_weights.transpose(0, 1, 3, 2), dy_split)
        d_attn_weights = np.matmul(dy_split, self.v_split.transpose(0, 1, 3, 2))
        
        # 4. Backward through Softmax
        d_scores = self.attn_weights * (d_attn_weights - np.sum(d_attn_weights * self.attn_weights, axis=-1, keepdims=True))
        
        # 5. Backward through scaling
        d_scores_scaled = d_scores / np.sqrt(d_h)
        
        # 6. Backward through scores = q_split * k_split^T
        dq_split = np.matmul(d_scores_scaled, self.k_split)
        dk_split = np.matmul(d_scores_scaled.transpose(0, 1, 3, 2), self.q_split)
        
        # 7. Reshape and transpose back to original projected shape: shape (B, T, embed_dim)
        dq_proj = dq_split.transpose(0, 2, 1, 3).reshape(B, T, self.embed_dim)
        dk_proj = dk_split.transpose(0, 2, 1, 3).reshape(B, T, self.embed_dim)
        dv_proj = dv_split.transpose(0, 2, 1, 3).reshape(B, T, self.embed_dim)
        
        # 8. Backward through Q, K, V projections
        self.dw_q = np.einsum('bti,btj->ij', self.q, dq_proj)
        self.db_q = np.sum(dq_proj, axis=(0, 1))
        dq = np.dot(dq_proj, self.w_q.T)
        
        self.dw_k = np.einsum('bti,btj->ij', self.k, dk_proj)
        self.db_k = np.sum(dk_proj, axis=(0, 1))
        dk = np.dot(dk_proj, self.w_k.T)
        
        self.dw_v = np.einsum('bti,btj->ij', self.v, dv_proj)
        self.db_v = np.sum(dv_proj, axis=(0, 1))
        dv = np.dot(dv_proj, self.w_v.T)
        
        return dq, dk, dv
