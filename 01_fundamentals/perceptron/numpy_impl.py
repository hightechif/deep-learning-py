import numpy as np

class NumPyPerceptron:
    """
    Classic Rosenblatt Perceptron implemented in NumPy.
    y_pred = step(Xw + b) where step(z) = 1.0 if z >= 0 else 0.0
    Uses the Perceptron Learning Rule:
    dw = - X^T @ (y_true - y_pred)
    db = - sum(y_true - y_pred)
    """
    def __init__(self, input_dim: int) -> None:
        self.w: np.ndarray = np.zeros((input_dim, 1), dtype=np.float32)
        self.b: np.ndarray = np.zeros((1,), dtype=np.float32)
        
    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Compute predictions: 1.0 if Xw + b >= 0 else 0.0
        """
        z = np.matmul(X, self.w) + self.b
        return np.where(z >= 0.0, 1.0, 0.0).astype(np.float32)
        
    def compute_updates(self, X: np.ndarray, y_pred: np.ndarray, y_true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute weight and bias updates according to Perceptron Learning Rule.
        """
        error = y_true - y_pred  # (N, 1)
        dw = -np.matmul(X.T, error)  # (D, 1)
        db = -np.sum(error, axis=0)  # (1,)
        return dw, db
