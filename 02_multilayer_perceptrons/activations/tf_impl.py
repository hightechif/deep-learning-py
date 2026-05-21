import typing
from typing import Any

try:
    import tensorflow as tf
except ImportError:
    tf = None  # type: ignore

class TFReLU:
    def forward(self, x: Any) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        return tf.nn.relu(x)

class TFSigmoid:
    def forward(self, x: Any) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        return tf.nn.sigmoid(x)

class TFSoftmax:
    def forward(self, x: Any) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        return tf.nn.softmax(x, axis=-1)

def compute_tf_activation_grad(activation_class: Any, x_np: Any, dout_np: Any) -> Any:
    if tf is None:
        raise ImportError("TensorFlow is not installed.")
    x = tf.Variable(x_np, dtype=tf.float32)
    with tf.GradientTape() as tape:
        y = activation_class().forward(x)
    return tape.gradient(y, x, output_gradients=dout_np)
