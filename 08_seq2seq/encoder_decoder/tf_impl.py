from typing import Any

try:
    import tensorflow as tf
except ImportError:
    tf = None  # type: ignore

class TFSeq2Seq:
    def __init__(self, in_features: int, hidden_features: int) -> None:
        if tf is not None:
            self.encoder = tf.keras.layers.SimpleRNN(
                units=hidden_features,
                activation='tanh',
                use_bias=True,
                return_state=True
            )
            self.decoder = tf.keras.layers.SimpleRNN(
                units=hidden_features,
                activation='tanh',
                use_bias=True,
                return_sequences=True
            )
            self.encoder.build((None, None, in_features))
            self.decoder.build((None, None, in_features))
        else:
            self.encoder = None
            self.decoder = None
            
    def forward(self, x_enc: Any, x_dec: Any) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        # Encoder returns (out, final_state)
        _, h_enc = self.encoder(x_enc)
        
        # Decoder
        out_dec = self.decoder(x_dec, initial_state=[h_enc])
        return out_dec
