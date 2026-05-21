import numpy as np

class NumPyRNN:
    def __init__(self, in_features: int, hidden_features: int) -> None:
        self.in_features = in_features
        self.hidden_features = hidden_features
        
        # Initialize parameters
        self.w_xh = np.random.randn(in_features, hidden_features).astype(np.float32)
        self.w_hh = np.random.randn(hidden_features, hidden_features).astype(np.float32)
        self.b_h = np.random.randn(hidden_features).astype(np.float32)
        
        # Caching variables
        self.x: np.ndarray = np.array([])
        self.h0: np.ndarray = np.array([])
        self.h: list[np.ndarray] = []
        
        # Parameter gradients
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
        
        # Forward pass step-by-step in time
        for t in range(T):
            x_t = x[:, t, :]
            h_t = np.tanh(np.dot(x_t, self.w_xh) + np.dot(h_prev, self.w_hh) + self.b_h)
            self.h.append(h_t)
            h_prev = h_t
            
        # Stack all hidden states along sequence dimension: shape (B, T, H)
        out = np.stack(self.h, axis=1)
        return out
        
    def backward(self, dout: np.ndarray) -> np.ndarray:
        B, T, H = dout.shape
        D = self.in_features
        
        # Initialize gradients
        self.dw_xh = np.zeros_like(self.w_xh)
        self.dw_hh = np.zeros_like(self.w_hh)
        self.db_h = np.zeros_like(self.b_h)
        dx = np.zeros_like(self.x)
        
        dh_next = np.zeros((B, H), dtype=np.float32)
        
        # Backpropagation Through Time (BPTT) in reverse order
        for t in reversed(range(T)):
            x_t = self.x[:, t, :]
            h_t = self.h[t]
            h_prev = self.h[t-1] if t > 0 else self.h0
            
            # Combine incoming gradients from step t and step t+1
            dh_t = dout[:, t, :] + dh_next
            
            # Backprop through tanh activation
            dz_t = dh_t * (1.0 - h_t ** 2)
            
            # Accumulate parameter gradients
            self.dw_xh += np.dot(x_t.T, dz_t)
            self.dw_hh += np.dot(h_prev.T, dz_t)
            self.db_h += np.sum(dz_t, axis=0)
            
            # Propagate gradients back to input x_t and previous hidden state
            dx[:, t, :] = np.dot(dz_t, self.w_xh.T)
            dh_next = np.dot(dz_t, self.w_hh.T)
            
        return dx
