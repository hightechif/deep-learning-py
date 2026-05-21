from tinygrad import Tensor
from tinygrad.nn import Conv2d

class TinyGradConv2D:
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0) -> None:
        self.conv = Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=True)
        # Explicitly set requires_grad = True on parameters
        self.conv.weight.requires_grad = True
        if self.conv.bias is not None:
            self.conv.bias.requires_grad = True
            
    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)
