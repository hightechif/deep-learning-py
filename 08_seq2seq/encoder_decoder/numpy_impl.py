import numpy as np

class NumPyRNN:
    def __init__(self, in_features: int, hidden_features: int) -> None:
        self.in_features = in_features
        self.hidden_features = hidden_features
        
        self.w_xh = np.random.randn(in_features, hidden_features).astype(np.float32)
        self.w_hh = np.random.randn(hidden_features, hidden_features).astype(np.float32)
        self.b_h = np.random.randn(hidden_features).astype(np.float32)
        
        self.x: np.ndarray = np.array([])
        self.h0: np.ndarray = np.array([])
        self.h: list[np.ndarray] = []
        
        self.dw_xh: np.ndarray = np.array([])
        self.dw_hh: np.ndarray = np.array([])
        self.db_h: np.ndarray = np.array([])
        
    def forward(self, x: np.ndarray, h0: np.ndarray | None = None) -> np.ndarray:
        self.x = x
        B, T, D = x.shape
        H = self.hidden_features
        
        if h0 is None:
            h0 = np.zeros((B, H), dtype=np.float32)
        self.h0 = h0
        
        self.h = []
        h_prev = h0
        
        for t in range(T):
            x_t = x[:, t, :]
            h_t = np.tanh(np.dot(x_t, self.w_xh) + np.dot(h_prev, self.w_hh) + self.b_h)
            self.h.append(h_t)
            h_prev = h_t
            
        out = np.stack(self.h, axis=1)
        return out
        
    def backward(self, dout: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        B, T, H = dout.shape
        D = self.in_features
        
        self.dw_xh = np.zeros_like(self.w_xh)
        self.dw_hh = np.zeros_like(self.w_hh)
        self.db_h = np.zeros_like(self.b_h)
        dx = np.zeros_like(self.x)
        
        dh_next = np.zeros((B, H), dtype=np.float32)
        
        for t in reversed(range(T)):
            x_t = self.x[:, t, :]
            h_t = self.h[t]
            h_prev = self.h[t-1] if t > 0 else self.h0
            
            dh_t = dout[:, t, :] + dh_next
            dz_t = dh_t * (1.0 - h_t ** 2)
            
            self.dw_xh += np.dot(x_t.T, dz_t)
            self.dw_hh += np.dot(h_prev.T, dz_t)
            self.db_h += np.sum(dz_t, axis=0)
            
            dx[:, t, :] = np.dot(dz_t, self.w_xh.T)
            dh_next = np.dot(dz_t, self.w_hh.T)
            
        # Returns (dx, dh0)
        return dx, dh_next

class NumPySeq2Seq:
    def __init__(self, in_features: int, hidden_features: int) -> None:
        self.encoder = NumPyRNN(in_features, hidden_features)
        self.decoder = NumPyRNN(in_features, hidden_features)
        
    def forward(self, x_enc: np.ndarray, x_dec: np.ndarray) -> np.ndarray:
        # Encoder forward pass
        h_enc_seq = self.encoder.forward(x_enc)
        # Final encoder state
        h_enc_last = h_enc_seq[:, -1, :]
        
        # Decoder forward pass
        out_dec = self.decoder.forward(x_dec, h_enc_last)
        return out_dec
        
    def backward(self, dout: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Decoder backward pass
        dx_dec, dh_enc = self.decoder.backward(dout)
        
        # Encoder downstream gradient is zero except at the last time step where it receives dh_enc
        B, T_enc, _ = self.encoder.x.shape
        H = self.encoder.hidden_features
        dout_enc = np.zeros((B, T_enc, H), dtype=np.float32)
        dout_enc[:, -1, :] = dh_enc
        
        # Encoder backward pass
        dx_enc, _ = self.encoder.backward(dout_enc)
        
        return dx_enc, dx_dec
