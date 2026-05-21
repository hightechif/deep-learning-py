from typing import Any

try:
    import tensorflow as tf
except ImportError:
    tf = None  # type: ignore

class TFMultiHeadAttention:
    def __init__(self, embed_dim: int, num_heads: int) -> None:
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        if tf is not None:
            self.q_proj = tf.keras.layers.Dense(embed_dim, use_bias=True)
            self.k_proj = tf.keras.layers.Dense(embed_dim, use_bias=True)
            self.v_proj = tf.keras.layers.Dense(embed_dim, use_bias=True)
            self.out_proj = tf.keras.layers.Dense(embed_dim, use_bias=True)
            
            self.q_proj.build((None, None, embed_dim))
            self.k_proj.build((None, None, embed_dim))
            self.v_proj.build((None, None, embed_dim))
            self.out_proj.build((None, None, embed_dim))
        else:
            self.q_proj = None
            self.k_proj = None
            self.v_proj = None
            self.out_proj = None
            
    def forward(self, q: Any, k: Any, v: Any) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
            
        B = tf.shape(q)[0]
        T = tf.shape(q)[1]
        H = self.num_heads
        d_h = self.head_dim
        
        # 1. Project inputs: shape (B, T, embed_dim)
        q_p = self.q_proj(q)
        k_p = self.k_proj(k)
        v_p = self.v_proj(v)
        
        # 2. Split heads: shape (B, H, T, d_h)
        # Reshape: (B, T, H, d_h) then Transpose: (B, H, T, d_h)
        q_s = tf.transpose(tf.reshape(q_p, (B, T, H, d_h)), [0, 2, 1, 3])
        k_s = tf.transpose(tf.reshape(k_p, (B, T, H, d_h)), [0, 2, 1, 3])
        v_s = tf.transpose(tf.reshape(v_p, (B, T, H, d_h)), [0, 2, 1, 3])
        
        # 3. Compute scores: shape (B, H, T, T)
        scores = tf.matmul(q_s, k_s, transpose_b=True) / tf.math.sqrt(tf.cast(d_h, tf.float32))
        
        # 4. Softmax
        attn_weights = tf.nn.softmax(scores, axis=-1)
        
        # 5. Weighted sum: shape (B, H, T, d_h)
        y_s = tf.matmul(attn_weights, v_s)
        
        # 6. Concat: shape (B, T, embed_dim)
        y_c = tf.reshape(tf.transpose(y_s, [0, 2, 1, 3]), (B, T, self.embed_dim))
        
        # 7. Output projection
        return self.out_proj(y_c)
