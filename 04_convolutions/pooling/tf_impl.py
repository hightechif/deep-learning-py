from typing import Any

try:
    import tensorflow as tf
except ImportError:
    tf = None  # type: ignore

class TFMaxPooling2D:
    def __init__(self, pool_size: int = 2, stride: int = 2) -> None:
        if tf is not None:
            self.pool = tf.keras.layers.MaxPooling2D(
                pool_size=pool_size,
                strides=stride,
                data_format='channels_first'
            )
        else:
            self.pool = None
            
    def forward(self, x: Any) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        return self.pool(x)
