import torch
import torch.nn as nn

class PyTorchPerceptron(nn.Module):
    """
    Classic Rosenblatt Perceptron implemented in PyTorch.
    """
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.zeros(input_dim, 1, dtype=torch.float32), requires_grad=False)
        self.b = nn.Parameter(torch.zeros(1, dtype=torch.float32), requires_grad=False)
        
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Compute predictions: 1.0 if Xw + b >= 0 else 0.0
        """
        z = torch.matmul(X, self.w) + self.b
        return torch.where(z >= 0.0, 1.0, 0.0)
        
    def compute_updates(self, X: torch.Tensor, y_pred: torch.Tensor, y_true: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute manual updates.
        """
        error = y_true - y_pred
        dw = -torch.matmul(X.T, error)
        db = -torch.sum(error, dim=0)
        return dw, db
