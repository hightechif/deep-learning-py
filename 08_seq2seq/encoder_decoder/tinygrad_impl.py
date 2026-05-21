from tinygrad import Tensor

class TinyGradRNN:
    def __init__(self, in_features: int, hidden_features: int) -> None:
        self.in_features = in_features
        self.hidden_features = hidden_features
        
        # Initialize matching NumPy's shapes
        self.w_xh = Tensor.zeros(in_features, hidden_features)
        self.w_hh = Tensor.zeros(hidden_features, hidden_features)
        self.b_h = Tensor.zeros(hidden_features)
        
        # Explicitly set requires_grad = True
        self.w_xh.requires_grad = True
        self.w_hh.requires_grad = True
        self.b_h.requires_grad = True
        
    def forward(self, x: Tensor, h0: Tensor | None = None) -> tuple[Tensor, Tensor]:
        B, T, D = x.shape
        H = self.hidden_features
        
        if h0 is None:
            h0 = Tensor.zeros(B, H)
            
        h_t = h0
        states = []
        
        for t in range(T):
            x_t = x[:, t, :]
            h_t = (x_t.dot(self.w_xh) + h_t.dot(self.w_hh) + self.b_h).tanh()
            states.append(h_t)
            
        reshaped_states = [s.reshape(B, 1, H) for s in states]
        out = Tensor.cat(*reshaped_states, dim=1)
        return out, h_t

class TinyGradSeq2Seq:
    def __init__(self, in_features: int, hidden_features: int) -> None:
        self.encoder = TinyGradRNN(in_features, hidden_features)
        self.decoder = TinyGradRNN(in_features, hidden_features)
        
    def forward(self, x_enc: Tensor, x_dec: Tensor) -> Tensor:
        _, h_enc = self.encoder.forward(x_enc)
        out_dec, _ = self.decoder.forward(x_dec, h_enc)
        return out_dec
