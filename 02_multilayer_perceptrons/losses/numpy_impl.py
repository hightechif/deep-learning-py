import numpy as np

class NumPyMSELoss:
    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        Compute Mean Squared Error loss.
        """
        self.y_pred = y_pred
        self.y_true = y_true
        return float(np.mean((y_pred - y_true) ** 2))
        
    def backward(self) -> np.ndarray:
        """
        Gradient of MSE: (2 / total_elements) * (y_pred - y_true)
        """
        num_elements = self.y_pred.size
        return (2.0 / num_elements) * (self.y_pred - self.y_true)

class NumPyCrossEntropyLoss:
    """
    Categorical Cross Entropy Loss for probability inputs (post-softmax).
    """
    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        # Clip probabilities to prevent log(0)
        self.y_pred = np.clip(y_pred, 1e-15, 1.0 - 1e-15)
        self.y_true = y_true
        return float(-np.sum(self.y_true * np.log(self.y_pred)) / y_pred.shape[0])
        
    def backward(self) -> np.ndarray:
        """
        Gradient of CE: -(y_true / (y_pred * N))
        """
        N = self.y_pred.shape[0]
        return -(self.y_true / (self.y_pred * N))
