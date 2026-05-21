from tinygrad import Tensor
import numpy as np

class TinyGradPositionalEncoding:
    def __init__(self, seq_len: int, d_model: int) -> None:
        pe = np.zeros((seq_len, d_model), dtype=np.float32)
        position = np.arange(seq_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
        
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        
        self.pe = Tensor(pe[np.newaxis, :, :])
        
    def forward(self, x: Tensor) -> Tensor:
        T = x.shape[1]
        return x + self.pe[:, :T, :]
