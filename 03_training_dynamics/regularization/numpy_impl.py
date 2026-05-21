import numpy as np

class NumPyDropout:
    """
    Dropout Layer in NumPy (Inverted Dropout).
    """
    def __init__(self, p: float = 0.5) -> None:
        self.p = p
        self.mode = "train"  # "train" or "eval"
        self.mask: np.ndarray = np.array([])
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        if self.mode == "train" and self.p > 0.0:
            # Generate mask (scaled by 1 / (1 - p))
            self.mask = (np.random.rand(*x.shape) >= self.p) / (1.0 - self.p)
            return x * self.mask
        else:
            self.mask = np.ones_like(x)
            return x
            
    def backward(self, dout: np.ndarray) -> np.ndarray:
        return dout * self.mask

class NumPyBatchNorm1d:
    """
    Batch Normalization 1D in NumPy.
    """
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1) -> None:
        self.eps = eps
        self.momentum = momentum
        self.mode = "train"  # "train" or "eval"
        
        # Learnable parameters
        self.gamma = np.ones((num_features,), dtype=np.float32)
        self.beta = np.zeros((num_features,), dtype=np.float32)
        
        # Running statistics
        self.running_mean = np.zeros((num_features,), dtype=np.float32)
        self.running_var = np.ones((num_features,), dtype=np.float32)
        
        # State saved for backward
        self.x_hat: np.ndarray = np.array([])
        self.var: np.ndarray = np.array([])
        self.mean: np.ndarray = np.array([])
        self.x: np.ndarray = np.array([])
        
        # Gradients
        self.dgamma: np.ndarray = np.array([])
        self.dbeta: np.ndarray = np.array([])
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        if self.mode == "train":
            # Batch mean and variance
            self.mean = np.mean(x, axis=0)
            self.var = np.var(x, axis=0)
            
            # Normalize
            self.x_hat = (x - self.mean) / np.sqrt(self.var + self.eps)
            
            # Update running stats using unbiased variance
            N = x.shape[0]
            unbiased_var = self.var * (N / (N - 1.0)) if N > 1 else self.var
            self.running_mean = (1.0 - self.momentum) * self.running_mean + self.momentum * self.mean
            self.running_var = (1.0 - self.momentum) * self.running_var + self.momentum * unbiased_var
        else:
            # Normalize using running stats
            self.x_hat = (x - self.running_mean) / np.sqrt(self.running_var + self.eps)
            
        # Scale and shift
        return self.gamma * self.x_hat + self.beta
        
    def backward(self, dout: np.ndarray) -> np.ndarray:
        """
        Backward pass for Batch Normalization using consolidated vectorized formulas.
        """
        N = dout.shape[0]
        
        # Gradients for learnable params
        self.dgamma = np.sum(dout * self.x_hat, axis=0)
        self.dbeta = np.sum(dout, axis=0)
        
        # Gradient with respect to x
        # Formula: (gamma / (N * sqrt(var + eps))) * (N * dout - dbeta - x_hat * dgamma)
        dx = (self.gamma / (N * np.sqrt(self.var + self.eps))) * (
            N * dout - self.dbeta - self.x_hat * self.dgamma
        )
        return dx
