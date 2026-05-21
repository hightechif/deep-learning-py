import torch
import torch.nn as nn

class PyTorchMLP(nn.Module):
    """
    A simple 2-layer MLP in PyTorch: Dense1 -> ReLU -> Dense2
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        # Explicit Parameters to match NumPy model
        self.w1 = nn.Parameter(torch.zeros(input_dim, hidden_dim, dtype=torch.float32))
        self.b1 = nn.Parameter(torch.zeros(hidden_dim, dtype=torch.float32))
        self.w2 = nn.Parameter(torch.zeros(hidden_dim, output_dim, dtype=torch.float32))
        self.b2 = nn.Parameter(torch.zeros(output_dim, dtype=torch.float32))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = torch.matmul(x, self.w1) + self.b1
        a1 = torch.relu(h1)
        out = torch.matmul(a1, self.w2) + self.b2
        return out
        
    def compute_gradients(self, x: torch.Tensor, y_true: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute and return gradients for w1, b1, w2, b2 using MSE Loss.
        """
        self.zero_grad()
        y_pred = self.forward(x)
        loss = torch.mean((y_pred - y_true) ** 2)
        loss.backward()
        
        assert self.w1.grad is not None
        assert self.b1.grad is not None
        assert self.w2.grad is not None
        assert self.b2.grad is not None
        
        return self.w1.grad.clone(), self.b1.grad.clone(), self.w2.grad.clone(), self.b2.grad.clone()
