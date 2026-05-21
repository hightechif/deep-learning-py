import torch
import torch.nn as nn

class PyTorchResidualBlock(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_features, in_features, bias=True)
        self.ln = nn.LayerNorm(in_features, eps=eps)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.fc2(self.relu(self.fc1(x)))
        out = out + x
        return self.ln(out)
