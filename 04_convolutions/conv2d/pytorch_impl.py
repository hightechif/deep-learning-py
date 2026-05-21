import torch
import torch.nn as nn

class PyTorchConv2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)
