import numpy as np

class NumPyScaledDotProductAttention:
    def __init__(self) -> None:
        self.q: np.ndarray = np.array([])
        self.k: np.ndarray = np.array([])
        self.v: np.ndarray = np.array([])
        self.attn_weights: np.ndarray = np.array([])
        
    def forward(self, q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
        self.q = q
        self.k = k
        self.v = v
        
        B, T_q, dk = q.shape
        
        # 1. Compute scores: shape (B, T_q, T_k)
        scores = np.matmul(q, k.transpose(0, 2, 1)) / np.sqrt(dk)
        
        # 2. Stable batch Softmax
        scores_max = np.max(scores, axis=-1, keepdims=True)
        exp_scores = np.exp(scores - scores_max)
        self.attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        
        # 3. Compute attention output: shape (B, T_q, dv)
        out = np.matmul(self.attn_weights, v)
        return out
        
    def backward(self, dout: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        B, T_q, dk = self.q.shape
        
        # 1. Gradients with respect to attn_weights and v
        # out = attn_weights * v
        d_attn_weights = np.matmul(dout, self.v.transpose(0, 2, 1))
        dv = np.matmul(self.attn_weights.transpose(0, 2, 1), dout)
        
        # 2. Gradient through Softmax
        # d_scores = attn_weights * (d_attn_weights - sum(d_attn_weights * attn_weights))
        d_scores = self.attn_weights * (d_attn_weights - np.sum(d_attn_weights * self.attn_weights, axis=-1, keepdims=True))
        
        # 3. Gradient through scaling
        d_scores_scaled = d_scores / np.sqrt(dk)
        
        # 4. Gradients with respect to q and k
        # scores = q * k^T
        dq = np.matmul(d_scores_scaled, self.k)
        dk_grad = np.matmul(d_scores_scaled.transpose(0, 2, 1), self.q)
        
        return dq, dk_grad, dv
