from tinygrad import Tensor

class TinyGradPerceptron:
    """
    Classic Rosenblatt Perceptron implemented in TinyGrad.
    """
    def __init__(self, input_dim: int) -> None:
        self.w = Tensor.zeros(input_dim, 1, requires_grad=False)
        self.b = Tensor.zeros(1, requires_grad=False)
        
    def forward(self, X: Tensor) -> Tensor:
        """
        Compute predictions: 1.0 if Xw + b >= 0 else 0.0
        """
        z = X.matmul(self.w) + self.b
        return (z >= 0.0).where(1.0, 0.0)
        
    def compute_updates(self, X: Tensor, y_pred: Tensor, y_true: Tensor) -> tuple[Tensor, Tensor]:
        """
        Compute manual updates according to the Perceptron Learning Rule.
        """
        error = y_true - y_pred
        dw = -X.transpose().matmul(error)
        db = -error.sum(axis=0)
        return dw, db
