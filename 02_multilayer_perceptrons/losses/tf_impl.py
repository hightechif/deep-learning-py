import typing
from typing import Any

try:
    import tensorflow as tf
except ImportError:
    tf = None  # type: ignore

class TFMSELoss:
    def forward(self, y_pred: Any, y_true: Any) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        return tf.reduce_mean(tf.square(y_pred - y_true))

class TFCrossEntropyLoss:
    def forward(self, y_pred: Any, y_true: Any) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        y_pred_clipped = tf.clip_by_value(y_pred, 1e-15, 1.0 - 1e-15)
        return -tf.reduce_sum(y_true * tf.math.log(y_pred_clipped)) / tf.cast(tf.shape(y_pred)[0], tf.float32)

def compute_tf_loss_grad(loss_fn_class: Any, y_pred_np: Any, y_true_np: Any) -> Any:
    if tf is None:
        raise ImportError("TensorFlow is not installed.")
    y_pred = tf.Variable(y_pred_np, dtype=tf.float32)
    y_true = tf.constant(y_true_np, dtype=tf.float32)
    with tf.GradientTape() as tape:
        loss = loss_fn_class().forward(y_pred, y_true)
    return tape.gradient(loss, y_pred)
