from typing import Any

try:
    import tensorflow as tf
except ImportError:
    tf = None  # type: ignore

class TFRNN:
    def __init__(self, in_features: int, hidden_features: int) -> None:
        if tf is not None:
            self.rnn = tf.keras.layers.SimpleRNN(
                units=hidden_features,
                activation='tanh',
                use_bias=True,
                return_sequences=True
            )
            self.rnn.build((None, None, in_features))
        else:
            self.rnn = None
            
    def forward(self, x: Any, h0: Any | None = None) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        # SimpleRNN accepts initial_state as a list/tuple
        if h0 is not None:
            return self.rnn(x, initial_state=[h0])
        return self.rnn(x)
