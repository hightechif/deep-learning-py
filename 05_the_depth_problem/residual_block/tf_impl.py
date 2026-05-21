from typing import Any

try:
    import tensorflow as tf
except ImportError:
    tf = None  # type: ignore

class TFResidualBlock:
    def __init__(self, in_features: int, hidden_features: int, eps: float = 1e-5) -> None:
        if tf is not None:
            self.fc1 = tf.keras.layers.Dense(hidden_features, use_bias=True)
            self.relu = tf.keras.layers.ReLU()
            self.fc2 = tf.keras.layers.Dense(in_features, use_bias=True)
            self.ln = tf.keras.layers.LayerNormalization(axis=-1, epsilon=eps)
            
            # Build layers
            self.fc1.build((None, in_features))
            self.fc2.build((None, hidden_features))
            self.ln.build((None, in_features))
        else:
            self.fc1 = None
            self.fc2 = None
            self.ln = None
            
    def forward(self, x: Any) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        out = self.fc2(self.relu(self.fc1(x)))
        out = out + x
        return self.ln(out)
