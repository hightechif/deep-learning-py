import typing
from typing import Any

try:
    import tensorflow as tf
except ImportError:
    tf = None  # type: ignore

class TFPerceptron:
    """
    Classic Rosenblatt Perceptron implemented in TensorFlow.
    """
    def __init__(self, input_dim: int) -> None:
        if tf is not None:
            self.w = tf.Variable(tf.zeros([input_dim, 1], dtype=tf.float32), trainable=False)
            self.b = tf.Variable(tf.zeros([1], dtype=tf.float32), trainable=False)
        else:
            self.w = None
            self.b = None
            
    def forward(self, X: Any) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        z = tf.matmul(X, self.w) + self.b
        return tf.where(z >= 0.0, 1.0, 0.0)
        
    def compute_updates(self, X: Any, y_pred: Any, y_true: Any) -> tuple[Any, Any]:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        error = y_true - y_pred
        dw = -tf.matmul(X, error, transpose_a=True)
        db = -tf.reduce_sum(error, axis=0)
        return dw, db
