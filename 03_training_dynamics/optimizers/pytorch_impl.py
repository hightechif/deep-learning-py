import torch
import torch.optim as optim

class PyTorchSGDMomentum:
    def __init__(self, w_init: torch.Tensor, lr: float = 0.01, momentum: float = 0.9) -> None:
        self.w = torch.nn.Parameter(w_init.clone().detach())
        self.optimizer = optim.SGD([self.w], lr=lr, momentum=momentum)
        
    def step(self, grad: torch.Tensor) -> torch.Tensor:
        self.optimizer.zero_grad()
        self.w.grad = grad.clone().detach()
        self.optimizer.step()
        return self.w.clone().detach()

class PyTorchAdam:
    def __init__(self, w_init: torch.Tensor, lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.w = torch.nn.Parameter(w_init.clone().detach())
        self.optimizer = optim.Adam([self.w], lr=lr, betas=(beta1, beta2), eps=eps)
        
    def step(self, grad: torch.Tensor) -> torch.Tensor:
        self.optimizer.zero_grad()
        self.w.grad = grad.clone().detach()
        self.optimizer.step()
        return self.w.clone().detach()
