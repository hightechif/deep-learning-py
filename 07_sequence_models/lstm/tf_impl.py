from typing import Any

try:
    import tensorflow as tf
except ImportError:
    tf = None  # type: ignore

class TFLSTM:
    def __init__(self, in_features: int, hidden_features: int) -> None:
        if tf is not None:
            self.lstm = tf.keras.layers.LSTM(
                units=hidden_features,
                use_bias=True,
                return_sequences=True
            )
            self.lstm.build((None, None, in_features))
        else:
            self.lstm = None
            
    def forward(self, x: Any, h0: Any | None = None, c0: Any | None = None) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        # LSTM cell accepts initial_state as [h0, c0]
        if h0 is not None and c0 is not None:
            return self.lstm(x, initial_state=[h0, c0])
        return self.lstm(x)
