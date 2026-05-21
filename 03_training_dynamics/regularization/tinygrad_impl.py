from tinygrad import Tensor
from tinygrad.nn import BatchNorm

class TinyGradDropout:
    def __init__(self, p: float = 0.5) -> None:
        self.p = p
        
    def forward(self, x: Tensor, training: bool = True) -> Tensor:
        Tensor.training = training
        return x.dropout(self.p)

class TinyGradBatchNorm1d:
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1) -> None:
        self.bn = BatchNorm(num_features, eps=eps, momentum=momentum)
        self.bn.weight.requires_grad = True
        self.bn.bias.requires_grad = True
        
    def forward(self, x: Tensor, training: bool = True) -> Tensor:
        Tensor.training = training
        return self.bn(x)
