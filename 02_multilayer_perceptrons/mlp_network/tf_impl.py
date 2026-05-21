import typing
from typing import Any

try:
    import tensorflow as tf
except ImportError:
    tf = None  # type: ignore

class TFMLP:
    """
    A simple 2-layer MLP in TensorFlow: Dense1 -> ReLU -> Dense2
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        if tf is not None:
            self.w1 = tf.Variable(tf.zeros([input_dim, hidden_dim], dtype=tf.float32))
            self.b1 = tf.Variable(tf.zeros([hidden_dim], dtype=tf.float32))
            self.w2 = tf.Variable(tf.zeros([hidden_dim, output_dim], dtype=tf.float32))
            self.b2 = tf.Variable(tf.zeros([output_dim], dtype=tf.float32))
        else:
            self.w1, self.b1, self.w2, self.b2 = None, None, None, None
            
    def forward(self, x: Any) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        h1 = tf.matmul(x, self.w1) + self.b1
        a1 = tf.nn.relu(h1)
        out = tf.matmul(a1, self.w2) + self.b2
        return out
        
    def compute_gradients(self, x: Any, y_true: Any) -> tuple[Any, Any, Any, Any]:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        with tf.GradientTape() as tape:
            y_pred = self.forward(x)
            loss = tf.reduce_mean(tf.square(y_pred - y_true))
        dw1, db1, dw2, db2 = tape.gradient(loss, [self.w1, self.b1, self.w2, self.b2])
        return dw1, db1, dw2, db2
