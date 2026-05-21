from typing import Any
import importlib.util
import os
import sys

# Dynamic import to avoid name-collision with other tf_impl.py files on search path
mha_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../09_attention_mechanisms/multi_head_attention/tf_impl.py"))
spec = importlib.util.spec_from_file_location("tf_mha", mha_path)
mha_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mha_module)
TFMultiHeadAttention = mha_module.TFMultiHeadAttention

try:
    import tensorflow as tf
except ImportError:
    tf = None  # type: ignore

class TFTransformerBlock:
    def __init__(self, embed_dim: int, num_heads: int, dim_feedforward: int, eps: float = 1e-5) -> None:
        if tf is not None:
            self.mha = TFMultiHeadAttention(embed_dim, num_heads)
            self.ln1 = tf.keras.layers.LayerNormalization(epsilon=eps)
            self.ln2 = tf.keras.layers.LayerNormalization(epsilon=eps)
            
            self.linear1 = tf.keras.layers.Dense(dim_feedforward, use_bias=True, activation='relu')
            self.linear2 = tf.keras.layers.Dense(embed_dim, use_bias=True)
            
            self.linear1.build((None, None, embed_dim))
            self.linear2.build((None, None, dim_feedforward))
        else:
            self.mha = None
            self.ln1 = None
            self.ln2 = None
            self.linear1 = None
            self.linear2 = None
            
    def forward(self, x: Any) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        # 1. Multi-Head Self-Attention + Residual
        attn_out = self.mha.forward(x, x, x)
        x_sum1 = x + attn_out
        
        # 2. LN1
        x1 = self.ln1(x_sum1)
        
        # 3. MLP + Residual
        mlp_out = self.linear2(self.linear1(x1))
        x_sum2 = x1 + mlp_out
        
        # 4. LN2
        return self.ln2(x_sum2)
