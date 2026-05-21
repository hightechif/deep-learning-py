from tinygrad import Tensor

class TinyGradLSTM:
    def __init__(self, in_features: int, hidden_features: int) -> None:
        self.in_features = in_features
        self.hidden_features = hidden_features
        H = hidden_features
        
        # Initialize parameters matching NumPy's shapes
        self.w_x = Tensor.zeros(in_features, 4 * H)
        self.w_h = Tensor.zeros(hidden_features, 4 * H)
        self.b = Tensor.zeros(4 * H)
        
        # Explicitly set requires_grad = True
        self.w_x.requires_grad = True
        self.w_h.requires_grad = True
        self.b.requires_grad = True
        
    def forward(self, x: Tensor, h0: Tensor | None = None, c0: Tensor | None = None) -> Tensor:
        B, T, D = x.shape
        H = self.hidden_features
        
        if h0 is None:
            h0 = Tensor.zeros(B, H)
        if c0 is None:
            c0 = Tensor.zeros(B, H)
            
        h_t = h0
        c_t = c0
        states = []
        
        for t in range(T):
            x_t = x[:, t, :]
            # Linear projection
            a = x_t.dot(self.w_x) + h_t.dot(self.w_h) + self.b
            
            # Split into 4 gates: input, forget, cell gate, output gate
            i_t = a[:, :H].sigmoid()
            f_t = a[:, H:2*H].sigmoid()
            g_t = a[:, 2*H:3*H].tanh()
            o_t = a[:, 3*H:].sigmoid()
            
            c_t = f_t * c_t + i_t * g_t
            h_t = o_t * c_t.tanh()
            states.append(h_t)
            
        reshaped_states = [s.reshape(B, 1, H) for s in states]
        out = Tensor.cat(*reshaped_states, dim=1)
        return out
