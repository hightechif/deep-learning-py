import numpy as np

class NumPyLayerNorm:
    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        self.eps = eps
        self.gamma = np.ones(normalized_shape, dtype=np.float32)
        self.beta = np.zeros(normalized_shape, dtype=np.float32)
        
        self.x: np.ndarray = np.array([])
        self.mean: np.ndarray = np.array([])
        self.var: np.ndarray = np.array([])
        self.x_hat: np.ndarray = np.array([])
        
        self.dgamma: np.ndarray = np.array([])
        self.dbeta: np.ndarray = np.array([])
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        self.mean = np.mean(x, axis=-1, keepdims=True)
        self.var = np.var(x, axis=-1, keepdims=True)
        self.x_hat = (x - self.mean) / np.sqrt(self.var + self.eps)
        return self.gamma * self.x_hat + self.beta
        
    def backward(self, dout: np.ndarray) -> np.ndarray:
        N, D = self.x.shape
        self.dgamma = np.sum(dout * self.x_hat, axis=0)
        self.dbeta = np.sum(dout, axis=0)
        
        d_xhat = dout * self.gamma
        dx = (1.0 / D) * (1.0 / np.sqrt(self.var + self.eps)) * (
            D * d_xhat - np.sum(d_xhat, axis=-1, keepdims=True) - 
            self.x_hat * np.sum(d_xhat * self.x_hat, axis=-1, keepdims=True)
        )
        return dx

class NumPyResidualBlock:
    def __init__(self, in_features: int, hidden_features: int, eps: float = 1e-5) -> None:
        self.in_features = in_features
        self.hidden_features = hidden_features
        
        # Branch parameters
        self.w1 = np.random.randn(in_features, hidden_features).astype(np.float32)
        self.b1 = np.random.randn(hidden_features).astype(np.float32)
        self.w2 = np.random.randn(hidden_features, in_features).astype(np.float32)
        self.b2 = np.random.randn(in_features).astype(np.float32)
        
        # LayerNorm layer
        self.ln = NumPyLayerNorm(in_features, eps=eps)
        
        # Cache variables
        self.x: np.ndarray = np.array([])
        self.z1: np.ndarray = np.array([])
        self.a1: np.ndarray = np.array([])
        self.z2: np.ndarray = np.array([])
        self.x_add: np.ndarray = np.array([])
        
        # Parameter gradients
        self.dw1: np.ndarray = np.array([])
        self.db1: np.ndarray = np.array([])
        self.dw2: np.ndarray = np.array([])
        self.db2: np.ndarray = np.array([])
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        
        # Layer 1
        self.z1 = np.dot(x, self.w1) + self.b1
        self.a1 = np.maximum(0, self.z1)  # ReLU
        
        # Layer 2
        self.z2 = np.dot(self.a1, self.w2) + self.b2
        
        # Skip connection addition
        self.x_add = self.z2 + x
        
        # LayerNorm
        out = self.ln.forward(self.x_add)
        return out
        
    def backward(self, dout: np.ndarray) -> np.ndarray:
        # 1. Backward through LayerNorm
        dx_add = self.ln.backward(dout)
        
        # 2. Additive gradient split (skip connection splits gradient equally)
        dskip = dx_add.copy()
        dz2 = dx_add.copy()
        
        # 3. Backward through Layer 2
        self.dw2 = np.dot(self.a1.T, dz2)
        self.db2 = np.sum(dz2, axis=0)
        da1 = np.dot(dz2, self.w2.T)
        
        # 4. Backward through ReLU
        dz1 = da1 * (self.z1 > 0)
        
        # 5. Backward through Layer 1
        self.dw1 = np.dot(self.x.T, dz1)
        self.db1 = np.sum(dz1, axis=0)
        dx_branch = np.dot(dz1, self.w1.T)
        
        # 6. Combined total input gradient
        dx = dx_branch + dskip
        return dx
