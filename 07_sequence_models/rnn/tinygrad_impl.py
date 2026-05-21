from tinygrad import Tensor

class TinyGradRNN:
    def __init__(self, in_features: int, hidden_features: int) -> None:
        self.in_features = in_features
        self.hidden_features = hidden_features
        
        # Initialize parameters matching NumPy's shapes
        self.w_xh = Tensor.zeros(in_features, hidden_features)
        self.w_hh = Tensor.zeros(hidden_features, hidden_features)
        self.b_h = Tensor.zeros(hidden_features)
        
        # Explicitly set requires_grad = True
        self.w_xh.requires_grad = True
        self.w_hh.requires_grad = True
        self.b_h.requires_grad = True
        
    def forward(self, x: Tensor, h0: Tensor | None = None) -> Tensor:
        B, T, D = x.shape
        H = self.hidden_features
        
        if h0 is None:
            h0 = Tensor.zeros(B, H)
            
        h_t = h0
        states = []
        
        # Loop over time steps using TinyGrad's native lazy operators
        for t in range(T):
            x_t = x[:, t, :]
            # h_t = tanh(x_t * w_xh + h_prev * w_hh + b_h)
            h_t = (x_t.dot(self.w_xh) + h_t.dot(self.w_hh) + self.b_h).tanh()
            states.append(h_t)
            
        # Stack states along axis 1
        # In TinyGrad, we can use Tensor.cat over a reshaped list
        reshaped_states = [s.reshape(B, 1, H) for s in states]
        out = Tensor.cat(*reshaped_states, dim=1)
        return out
