import torch
import torch.nn as nn

class PyTorchReLU:
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x)

class PyTorchSigmoid:
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x)

class PyTorchSoftmax:
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(x, dim=-1)

# Helper function to compute PyTorch gradients for activations
def compute_pytorch_activation_grad(activation_fn: nn.Module, x_np: torch.Tensor, dout_np: torch.Tensor) -> torch.Tensor:
    x = x_np.clone().detach().requires_grad_(True)
    y = activation_fn(x) if hasattr(activation_fn, "__call__") else activation_fn.forward(x)  # type: ignore
    y.backward(dout_np)
    assert x.grad is not None
    return x.grad
