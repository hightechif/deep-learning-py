from tinygrad import Tensor
from tinygrad.nn.optim import SGD, Adam

class TinyGradSGDMomentum:
    def __init__(self, w_init: Tensor, lr: float = 0.01, momentum: float = 0.9) -> None:
        self.w = Tensor(w_init.numpy(), requires_grad=True)
        self.optimizer = SGD([self.w], lr=lr, momentum=momentum)
        
    def step(self, grad: Tensor) -> Tensor:
        Tensor.training = True
        self.w.grad = grad.clone()
        self.optimizer.step()
        return self.w
        
class TinyGradAdam:
    def __init__(self, w_init: Tensor, lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.w = Tensor(w_init.numpy(), requires_grad=True)
        # Note: TinyGrad Adam takes b1 and b2 as parameters (or betas tuple depending on version).
        # Let's check how Adam is defined: Adam(params, lr, b1, b2, eps).
        # Let's specify b1 and b2 explicitly to be compatible with both styles.
        self.optimizer = Adam([self.w], lr=lr, b1=beta1, b2=beta2, eps=eps)
        
    def step(self, grad: Tensor) -> Tensor:
        Tensor.training = True
        self.w.grad = grad.clone()
        self.optimizer.step()
        return self.w
