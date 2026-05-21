import torch
import torch.nn as nn

class PyTorchLinearRegression(nn.Module):
    """
    Linear Regression implemented in PyTorch.
    """
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        # Initialize weights and bias with exact same structure as NumPy
        self.w = nn.Parameter(torch.zeros(input_dim, 1, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: compute Xw + b.
        """
        return torch.matmul(X, self.w) + self.b
        
    def compute_gradients(self, X: torch.Tensor, y_true: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute gradients manually using PyTorch's autograd for comparative testing.
        """
        self.zero_grad()
        y_pred = self.forward(X)
        loss = torch.mean((y_pred - y_true) ** 2)
        loss.backward()
        
        # Extract gradients (asserting they are not None)
        assert self.w.grad is not None
        assert self.b.grad is not None
        
        return self.w.grad.clone(), self.b.grad.clone()
