from typing import Any
import numpy as np

try:
    import tensorflow as tf
except ImportError:
    tf = None  # type: ignore

class TFPositionalEncoding:
    def __init__(self, seq_len: int, d_model: int) -> None:
        if tf is not None:
            pe = np.zeros((seq_len, d_model), dtype=np.float32)
            position = np.arange(seq_len)[:, np.newaxis]
            div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
            
            pe[:, 0::2] = np.sin(position * div_term)
            pe[:, 1::2] = np.cos(position * div_term)
            
            self.pe = tf.constant(pe[np.newaxis, :, :], dtype=tf.float32)
        else:
            self.pe = None
            
    def forward(self, x: Any) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        T = tf.shape(x)[1]
        return x + self.pe[:, :T, :]
