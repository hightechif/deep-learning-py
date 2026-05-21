import numpy as np

class NumPyPositionalEncoding:
    def __init__(self, seq_len: int, d_model: int) -> None:
        self.pe = np.zeros((seq_len, d_model), dtype=np.float32)
        position = np.arange(seq_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
        
        self.pe[:, 0::2] = np.sin(position * div_term)
        self.pe[:, 1::2] = np.cos(position * div_term)
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        # Adds positional encoding to sequence of shape (B, T, d_model)
        T = x.shape[1]
        return x + self.pe[np.newaxis, :T, :]
