from typing import Any

try:
    import tensorflow as tf
except ImportError:
    tf = None  # type: ignore

class TFScaledDotProductAttention:
    def __init__(self) -> None:
        pass
        
    def forward(self, q: Any, k: Any, v: Any) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        dk = tf.cast(tf.shape(q)[-1], tf.float32)
        # Compute scores
        scores = tf.matmul(q, k, transpose_b=True) / tf.math.sqrt(dk)
        # Softmax
        attn_weights = tf.nn.softmax(scores, axis=-1)
        # Compute output
        return tf.matmul(attn_weights, v)
