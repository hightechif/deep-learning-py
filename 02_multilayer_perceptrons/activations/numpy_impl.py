import numpy as np

class NumPyReLU:
    def __init__(self) -> None:
        self.state_x: np.ndarray = np.array([])
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.state_x = x
        return np.maximum(0.0, x)
        
    def backward(self, dout: np.ndarray) -> np.ndarray:
        return dout * (self.state_x > 0.0)

class NumPySigmoid:
    def __init__(self) -> None:
        self.state_y: np.ndarray = np.array([])
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        # Clip to prevent overflow
        x_clipped = np.clip(x, -500.0, 500.0)
        self.state_y = 1.0 / (1.0 + np.exp(-x_clipped))
        return self.state_y
        
    def backward(self, dout: np.ndarray) -> np.ndarray:
        return dout * self.state_y * (1.0 - self.state_y)

class NumPySoftmax:
    def __init__(self) -> None:
        self.state_y: np.ndarray = np.array([])
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        # Numerically stable softmax
        x_max = np.max(x, axis=-1, keepdims=True)
        exp_x = np.exp(x - x_max)
        self.state_y = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
        return self.state_y
        
    def backward(self, dout: np.ndarray) -> np.ndarray:
        # Vectorized Softmax backward: y * (dout - sum(dout * y, axis=-1, keepdims=True))
        sum_dout_y = np.sum(dout * self.state_y, axis=-1, keepdims=True)
        return self.state_y * (dout - sum_dout_y)
