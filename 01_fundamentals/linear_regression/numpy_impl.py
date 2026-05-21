import numpy as np

class NumPyLinearRegression:
    """
    Linear Regression implemented purely in NumPy.
    Implements y_pred = Xw + b and manual backprop.
    """
    def __init__(self, input_dim: int) -> None:
        # Initialize weights and bias deterministically or randomly
        # We will set weights and bias to shape (D, 1) and (1,)
        self.w: np.ndarray = np.zeros((input_dim, 1), dtype=np.float32)
        self.b: np.ndarray = np.zeros((1,), dtype=np.float32)
        
    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Forward pass: compute Xw + b.
        X shape: (N, D), w shape: (D, 1), b shape: (1,)
        Returns shape: (N, 1)
        """
        return np.matmul(X, self.w) + self.b
        
    def backward(self, X: np.ndarray, y_pred: np.ndarray, y_true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute gradients with respect to weights (w) and bias (b) using MSE loss.
        Loss = (1/N) * sum((y_pred - y_true)^2)
        dL/dy_pred = (2/N) * (y_pred - y_true)
        dL/dw = X^T * dL/dy_pred
        dL/db = sum(dL/dy_pred)
        """
        N = X.shape[0]
        dy = (2.0 / N) * (y_pred - y_true)  # (N, 1)
        
        dw = np.matmul(X.T, dy)  # (D, 1)
        db = np.sum(dy, axis=0)  # (1,)
        
        return dw, db
