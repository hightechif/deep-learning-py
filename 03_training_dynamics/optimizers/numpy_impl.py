import numpy as np

class NumPySGDMomentum:
    def __init__(self, lr: float = 0.01, momentum: float = 0.9) -> None:
        self.lr = lr
        self.momentum = momentum
        self.v: dict[str, np.ndarray] = {}
        
    def step(self, param_name: str, param: np.ndarray, grad: np.ndarray) -> np.ndarray:
        """
        PyTorch style SGD with Momentum:
        v = momentum * v + grad
        param = param - lr * v
        """
        if param_name not in self.v:
            self.v[param_name] = np.zeros_like(param)
            
        self.v[param_name] = self.momentum * self.v[param_name] + grad
        updated_param = param - self.lr * self.v[param_name]
        return updated_param

class NumPyAdam:
    def __init__(self, lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        
        self.m: dict[str, np.ndarray] = {}
        self.v: dict[str, np.ndarray] = {}
        self.t: dict[str, int] = {}
        
    def step(self, param_name: str, param: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if param_name not in self.m:
            self.m[param_name] = np.zeros_like(param)
            self.v[param_name] = np.zeros_like(param)
            self.t[param_name] = 0
            
        self.t[param_name] += 1
        t = self.t[param_name]
        
        # Update biased first moment estimate
        self.m[param_name] = self.beta1 * self.m[param_name] + (1.0 - self.beta1) * grad
        # Update biased second raw moment estimate
        self.v[param_name] = self.beta2 * self.v[param_name] + (1.0 - self.beta2) * (grad ** 2)
        
        # Compute bias-corrected first moment estimate
        m_hat = self.m[param_name] / (1.0 - self.beta1 ** t)
        # Compute bias-corrected second raw moment estimate
        v_hat = self.v[param_name] / (1.0 - self.beta2 ** t)
        
        # Update parameters
        updated_param = param - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return updated_param
