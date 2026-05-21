from tinygrad import Tensor
import math

class TinyGradScaledDotProductAttention:
    def __init__(self) -> None:
        pass
        
    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        dk = q.shape[-1]
        # Compute scores
        scores = q.matmul(k.transpose(-2, -1)) / math.sqrt(dk)
        # Softmax
        attn_weights = scores.softmax(axis=-1)
        # Compute output
        return attn_weights.matmul(v)
