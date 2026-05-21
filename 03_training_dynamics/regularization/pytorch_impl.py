import torch
import torch.nn as nn

class PyTorchDropout(nn.Module):
    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=p)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x)

class PyTorchBatchNorm1d(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(num_features, eps=eps, momentum=momentum, affine=True)
        # Initialize parameters to match NumPy defaults
        with torch.no_grad():
            self.bn.weight.fill_(1.0)
            self.bn.bias.fill_(0.0)
            self.bn.running_mean.fill_(0.0)
            self.bn.running_var.fill_(1.0)
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(x)
