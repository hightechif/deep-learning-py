import typing
from typing import Any

try:
    import tensorflow as tf
except ImportError:
    tf = None  # type: ignore

class TFDropout:
    def __init__(self, p: float = 0.5) -> None:
        self.p = p
        self.mode = "train"
        
    def forward(self, x: Any) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        training = (self.mode == "train")
        return tf.nn.dropout(x, rate=self.p) if training else x

class TFBatchNorm1d:
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1) -> None:
        if tf is not None:
            # TF BatchNormalization momentum is 1 - pytorch_momentum (i.e. 0.9)
            self.bn = tf.keras.layers.BatchNormalization(axis=-1, epsilon=eps, momentum=1.0 - momentum)
            self.mode = "train"
        else:
            self.bn, self.mode = None, None
            
    def forward(self, x: Any) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        training = (self.mode == "train")
        return self.bn(x, training=training)
