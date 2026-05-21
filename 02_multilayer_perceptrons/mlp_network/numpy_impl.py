import numpy as np

class NumPyDense:
    """
    A single Fully Connected (Dense) Layer in NumPy.
    """
    def __init__(self, input_dim: int, output_dim: int) -> None:
        self.w: np.ndarray = np.zeros((input_dim, output_dim), dtype=np.float32)
        self.b: np.ndarray = np.zeros((output_dim,), dtype=np.float32)
        
        self.state_x: np.ndarray = np.array([])
        self.dw: np.ndarray = np.array([])
        self.db: np.ndarray = np.array([])
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.state_x = x
        return np.matmul(x, self.w) + self.b
        
    def backward(self, dout: np.ndarray) -> np.ndarray:
        """
        Compute gradients:
        dw = x^T @ dout
        db = sum(dout, axis=0)
        dx = dout @ w^T
        """
        self.dw = np.matmul(self.state_x.T, dout)
        self.db = np.sum(dout, axis=0)
        dx = np.matmul(dout, self.w.T)
        return dx

class NumPyReLU:
    def __init__(self) -> None:
        self.state_x: np.ndarray = np.array([])
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.state_x = x
        return np.maximum(0.0, x)
        
    def backward(self, dout: np.ndarray) -> np.ndarray:
        return dout * (self.state_x > 0.0)

class NumPyMLP:
    """
    A simple 2-layer MLP: Dense1 -> ReLU -> Dense2
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        self.fc1 = NumPyDense(input_dim, hidden_dim)
        self.relu = NumPyReLU()
        self.fc2 = NumPyDense(hidden_dim, output_dim)
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        x = self.fc1.forward(x)
        x = self.relu.forward(x)
        x = self.fc2.forward(x)
        return x
        
    def backward(self, dout: np.ndarray) -> np.ndarray:
        """
        Propagate gradients backward through fc2 -> relu -> fc1.
        """
        dout = self.fc2.backward(dout)
        dout = self.relu.backward(dout)
        dout = self.fc1.backward(dout)
        return dout
