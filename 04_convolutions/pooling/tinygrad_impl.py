from tinygrad import Tensor

class TinyGradMaxPooling2D:
    def __init__(self, pool_size: int = 2, stride: int = 2) -> None:
        self.pool_size = pool_size
        self.stride = stride
        
    def forward(self, x: Tensor) -> Tensor:
        return x.max_pool2d(kernel_size=(self.pool_size, self.pool_size), stride=self.stride)
