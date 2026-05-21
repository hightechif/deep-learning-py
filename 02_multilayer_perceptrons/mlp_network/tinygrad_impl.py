from tinygrad import Tensor

class TinyGradMLP:
    """
    A simple 2-layer MLP in TinyGrad: Dense1 -> ReLU -> Dense2
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        self.w1 = Tensor.zeros(input_dim, hidden_dim, requires_grad=True)
        self.b1 = Tensor.zeros(hidden_dim, requires_grad=True)
        self.w2 = Tensor.zeros(hidden_dim, output_dim, requires_grad=True)
        self.b2 = Tensor.zeros(output_dim, requires_grad=True)
        
    def forward(self, x: Tensor) -> Tensor:
        h1 = x.matmul(self.w1) + self.b1
        a1 = h1.relu()
        out = a1.matmul(self.w2) + self.b2
        return out
        
    def compute_gradients(self, x: Tensor, y_true: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Compute and return gradients using TinyGrad's backward pass.
        """
        # Clear existing gradients
        self.w1.grad = None
        self.b1.grad = None
        self.w2.grad = None
        self.b2.grad = None
        
        y_pred = self.forward(x)
        loss = ((y_pred - y_true) ** 2).mean()
        loss.backward()
        
        assert self.w1.grad is not None
        assert self.b1.grad is not None
        assert self.w2.grad is not None
        assert self.b2.grad is not None
        
        return self.w1.grad, self.b1.grad, self.w2.grad, self.b2.grad
