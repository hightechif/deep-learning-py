from tinygrad import Tensor

class TinyGradReLU:
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()

class TinyGradSigmoid:
    def forward(self, x: Tensor) -> Tensor:
        return x.sigmoid()

class TinyGradSoftmax:
    def forward(self, x: Tensor) -> Tensor:
        # Default softmax along last dimension
        return x.softmax(axis=-1)

def compute_tinygrad_activation_grad(activation_fn_class: type, x_np: Tensor, dout_np: Tensor) -> Tensor:
    x = Tensor(x_np.numpy(), requires_grad=True)
    y = activation_fn_class().forward(x)
    y.backward(dout_np)
    assert x.grad is not None
    return x.grad
