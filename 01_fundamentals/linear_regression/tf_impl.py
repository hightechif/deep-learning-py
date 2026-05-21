import typing
from typing import Any

try:
    import tensorflow as tf
except ImportError:
    tf = None  # type: ignore

class TFLinearRegression:
    """
    Linear Regression implemented in TensorFlow.
    """
    def __init__(self, input_dim: int) -> None:
        if tf is not None:
            self.w = tf.Variable(tf.zeros([input_dim, 1], dtype=tf.float32))
            self.b = tf.Variable(tf.zeros([1], dtype=tf.float32))
        else:
            self.w = None
            self.b = None

    def forward(self, X: Any) -> Any:
        """
        Forward pass: compute Xw + b.
        """
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        return tf.matmul(X, self.w) + self.b

    def compute_gradients(self, X: Any, y_true: Any) -> tuple[Any, Any]:
        """
        Compute gradients using tf.GradientTape.
        """
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
            
        with tf.GradientTape() as tape:
            y_pred = self.forward(X)
            loss = tf.reduce_mean(tf.square(y_pred - y_true))
            
        dw, db = tape.gradient(loss, [self.w, self.b])
        return dw, db
