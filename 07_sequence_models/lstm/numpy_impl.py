import numpy as np

def sigmoid(x: np.ndarray) -> np.ndarray:
    # Stable sigmoid
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

class NumPyLSTM:
    def __init__(self, in_features: int, hidden_features: int) -> None:
        self.in_features = in_features
        self.hidden_features = hidden_features
        H = hidden_features
        
        # Initialize consolidated gate parameters: shape (in_features, 4 * H) and (hidden_features, 4 * H)
        self.w_x = np.random.randn(in_features, 4 * H).astype(np.float32)
        self.w_h = np.random.randn(hidden_features, 4 * H).astype(np.float32)
        self.b = np.random.randn(4 * H).astype(np.float32)
        
        # Caching variables
        self.x: np.ndarray = np.array([])
        self.h0: np.ndarray = np.array([])
        self.c0: np.ndarray = np.array([])
        
        self.h: list[np.ndarray] = []
        self.c: list[np.ndarray] = []
        self.i: list[np.ndarray] = []
        self.f: list[np.ndarray] = []
        self.g: list[np.ndarray] = []
        self.o: list[np.ndarray] = []
        self.tanh_c: list[np.ndarray] = []
        
        # Parameter gradients
        self.dw_x: np.ndarray = np.array([])
        self.dw_h: np.ndarray = np.array([])
        self.db: np.ndarray = np.array([])
        
    def forward(self, x: np.ndarray, h0: np.ndarray | None = None, c0: np.ndarray | None = None) -> np.ndarray:
        self.x = x
        B, T, D = x.shape
        H = self.hidden_features
        
        if h0 is None:
            h0 = np.zeros((B, H), dtype=np.float32)
        if c0 is None:
            c0 = np.zeros((B, H), dtype=np.float32)
            
        self.h0 = h0
        self.c0 = c0
        
        self.h = []
        self.c = []
        self.i = []
        self.f = []
        self.g = []
        self.o = []
        self.tanh_c = []
        
        h_prev = h0
        c_prev = c0
        
        for t in range(T):
            x_t = x[:, t, :]
            # Linear projection of input and hidden state
            a = np.dot(x_t, self.w_x) + np.dot(h_prev, self.w_h) + self.b
            
            # Split into 4 gates: input, forget, cell gate, output gate
            a_i = a[:, :H]
            a_f = a[:, H:2*H]
            a_g = a[:, 2*H:3*H]
            a_o = a[:, 3*H:]
            
            i_t = sigmoid(a_i)
            f_t = sigmoid(a_f)
            g_t = np.tanh(a_g)
            o_t = sigmoid(a_o)
            
            # Update cell and hidden states
            c_t = f_t * c_prev + i_t * g_t
            tc = np.tanh(c_t)
            h_t = o_t * tc
            
            # Cache all steps
            self.i.append(i_t)
            self.f.append(f_t)
            self.g.append(g_t)
            self.o.append(o_t)
            self.c.append(c_t)
            self.tanh_c.append(tc)
            self.h.append(h_t)
            
            h_prev = h_t
            c_prev = c_t
            
        # Stack all hidden states along sequence dimension: shape (B, T, H)
        out = np.stack(self.h, axis=1)
        return out
        
    def backward(self, dout: np.ndarray) -> np.ndarray:
        B, T, H = dout.shape
        D = self.in_features
        
        # Initialize parameter gradients
        self.dw_x = np.zeros_like(self.w_x)
        self.dw_h = np.zeros_like(self.w_h)
        self.db = np.zeros_like(self.b)
        dx = np.zeros_like(self.x)
        
        dh_next = np.zeros((B, H), dtype=np.float32)
        dc_next = np.zeros((B, H), dtype=np.float32)
        
        for t in reversed(range(T)):
            x_t = self.x[:, t, :]
            h_prev = self.h[t-1] if t > 0 else self.h0
            c_prev = self.c[t-1] if t > 0 else self.c0
            
            # Retrieve cached steps
            c_t = self.c[t]
            tc = self.tanh_c[t]
            i_t = self.i[t]
            f_t = self.f[t]
            g_t = self.g[t]
            o_t = self.o[t]
            
            # Hidden state downstream + sequential gradient
            dh_t = dout[:, t, :] + dh_next
            
            # Output gate gradient
            do_t = dh_t * tc
            
            # Cell state gradient (propagates through output gate tanh and sequentially from t+1)
            dc_t = dc_next + (dh_t * o_t) * (1.0 - tc ** 2)
            
            # Forget, input, and candidate cell gate gradients
            df_t = dc_t * c_prev
            di_t = dc_t * g_t
            dg_t = dc_t * i_t
            dc_next = dc_t * f_t  # sequential cell gradient for step t-1
            
            # Gate activation pre-activation gradients
            da_i = di_t * i_t * (1.0 - i_t)
            da_f = df_t * f_t * (1.0 - f_t)
            da_g = dg_t * (1.0 - g_t ** 2)
            da_o = do_t * o_t * (1.0 - o_t)
            
            # Concatenate gate pre-activation gradients: shape (B, 4 * H)
            da = np.hstack([da_i, da_f, da_g, da_o])
            
            # Accumulate parameter gradients
            self.dw_x += np.dot(x_t.T, da)
            self.dw_h += np.dot(h_prev.T, da)
            self.db += np.sum(da, axis=0)
            
            # Propagate back to step input and previous hidden state
            dx[:, t, :] = np.dot(da, self.w_x.T)
            dh_next = np.dot(da, self.w_h.T)
            
        return dx
