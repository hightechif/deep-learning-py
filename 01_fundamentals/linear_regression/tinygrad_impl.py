from tinygrad import Tensor

class TinyGradLinearRegression:
    """
    Linear Regression implemented in TinyGrad.
    """
    def __init__(self, input_dim: int) -> None:
        self.w = Tensor.zeros(input_dim, 1, requires_grad=True)
        self.b = Tensor.zeros(1, requires_grad=True)
        
    def forward(self, X: Tensor) -> Tensor:
        """
        Forward pass: compute Xw + b.
        """
        return X.matmul(self.w) + self.b
        
    def compute_gradients(self, X: Tensor, y_true: Tensor) -> tuple[Tensor, Tensor]:
        """
        Compute gradients using TinyGrad's backward pass.
        """
        # Clear existing gradients (if any) by manual reset or recreate
        self.w.grad = None
        self.b.grad = None
        
        y_pred = self.forward(X)
        loss = ((y_pred - y_true) ** 2).mean()
        loss.backward()
        
        assert self.w.grad is not None
        assert self.b.grad is not None
        
        return self.w.grad, self.b.grad
