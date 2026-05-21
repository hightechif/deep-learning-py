import torch
import torch.nn as nn

class PyTorchMSELoss:
    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        return torch.mean((y_pred - y_true) ** 2)

class PyTorchCrossEntropyLoss:
    """
    Categorical Cross Entropy for probability inputs (post-softmax) in PyTorch.
    """
    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        y_pred_clipped = torch.clamp(y_pred, 1e-15, 1.0 - 1e-15)
        return -torch.sum(y_true * torch.log(y_pred_clipped)) / y_pred.shape[0]

def compute_pytorch_loss_grad(loss_fn: nn.Module, y_pred_np: torch.Tensor, y_true_np: torch.Tensor) -> torch.Tensor:
    y_pred = y_pred_np.clone().detach().requires_grad_(True)
    y_true = y_true_np.clone().detach()
    loss = loss_fn.forward(y_pred, y_true) if hasattr(loss_fn, "forward") else loss_fn(y_pred, y_true)  # type: ignore
    loss.backward()
    assert y_pred.grad is not None
    return y_pred.grad
