import torch
import torch.nn as nn

class PyTorchEmbedding(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embedding_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.emb(x)
