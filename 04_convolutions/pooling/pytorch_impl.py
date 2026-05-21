import torch
import torch.nn as nn

class PyTorchMaxPooling2D(nn.Module):
    def __init__(self, pool_size: int = 2, stride: int = 2) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=pool_size, stride=stride)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(x)
