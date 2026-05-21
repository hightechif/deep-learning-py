from tinygrad import Tensor
from tinygrad.nn import Embedding

class TinyGradEmbedding:
    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        self.emb = Embedding(vocab_size, embedding_dim)
        # Explicitly track gradients on weight parameter
        self.emb.weight.requires_grad = True
        
    def forward(self, x: Tensor) -> Tensor:
        return self.emb(x)
