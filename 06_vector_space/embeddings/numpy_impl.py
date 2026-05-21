import numpy as np

class NumPyEmbedding:
    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        
        # Initialize embedding matrix
        self.weight = np.random.randn(vocab_size, embedding_dim).astype(np.float32)
        
        self.x: np.ndarray = np.array([])
        self.dw: np.ndarray = np.array([])
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        # Perform discrete look-up along axis 0 of weight matrix
        out = self.weight[x]
        return out
        
    def backward(self, dout: np.ndarray) -> None:
        # Downstream gradient dout shape: (N, T, embedding_dim)
        self.dw = np.zeros_like(self.weight)
        
        # Accumulate gradients in-place at index coordinates of self.x
        np.add.at(self.dw, self.x, dout)
        return None
