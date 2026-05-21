from tinygrad import Tensor

class TinyGradMSELoss:
    def forward(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        return ((y_pred - y_true) ** 2).mean()

class TinyGradCrossEntropyLoss:
    """
    Categorical Cross Entropy Loss in TinyGrad.
    """
    def forward(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        y_pred_clipped = y_pred.clip(1e-15, 1.0 - 1e-15)
        return -(y_true * y_pred_clipped.log()).sum() / y_pred.shape[0]

def compute_tinygrad_loss_grad(loss_fn_class: type, y_pred_np: Tensor, y_true_np: Tensor) -> Tensor:
    y_pred = Tensor(y_pred_np.numpy(), requires_grad=True)
    y_true = Tensor(y_true_np.numpy(), requires_grad=False)
    loss = loss_fn_class().forward(y_pred, y_true)
    loss.backward()
    assert y_pred.grad is not None
    return y_pred.grad
