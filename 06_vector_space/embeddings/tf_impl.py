from typing import Any

try:
    import tensorflow as tf
except ImportError:
    tf = None  # type: ignore

class TFEmbedding:
    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        if tf is not None:
            self.emb = tf.keras.layers.Embedding(vocab_size, embedding_dim)
            self.emb.build((None, None))
        else:
            self.emb = None
            
    def forward(self, x: Any) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        return self.emb(x)
