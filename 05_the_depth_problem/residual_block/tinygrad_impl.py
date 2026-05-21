from tinygrad import Tensor
from tinygrad.nn import Linear, LayerNorm

class TinyGradResidualBlock:
    def __init__(self, in_features: int, hidden_features: int, eps: float = 1e-5) -> None:
        self.fc1 = Linear(in_features, hidden_features, bias=True)
        self.fc2 = Linear(hidden_features, in_features, bias=True)
        self.ln = LayerNorm(in_features, eps=eps)
        
        # Explicitly set requires_grad = True on parameters
        self.fc1.weight.requires_grad = True
        if self.fc1.bias is not None:
            self.fc1.bias.requires_grad = True
        self.fc2.weight.requires_grad = True
        if self.fc2.bias is not None:
            self.fc2.bias.requires_grad = True
        if self.ln.weight is not None:
            self.ln.weight.requires_grad = True
        if self.ln.bias is not None:
            self.ln.bias.requires_grad = True
            
    def forward(self, x: Tensor) -> Tensor:
        out = self.fc1(x).relu()
        out = self.fc2(out)
        out = out + x
        return self.ln(out)
