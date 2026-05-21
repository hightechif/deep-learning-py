import unittest
import numpy as np
import torch
import sys
import os

# Add root directory to path to import testing_utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from testing_utils import assert_parity, HAS_TF, tf

# Import Implementations
from numpy_impl import NumPyMaxPooling2D
from pytorch_impl import PyTorchMaxPooling2D
from tinygrad_impl import TinyGradMaxPooling2D

if HAS_TF:
    from tf_impl import TFMaxPooling2D
else:
    TFMaxPooling2D = None  # type: ignore

class TestMaxPoolingParity(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(42)
        torch.manual_seed(42)
        
        self.batch_size = 2
        self.channels = 3
        self.height = 6
        self.width = 6
        self.pool_size = 2
        self.stride = 2
        
        # Generate random input
        self.X_np = np.random.randn(self.batch_size, self.channels, self.height, self.width).astype(np.float32)
        
    def test_maxpooling_parity(self) -> None:
        """
        Verify forward predictions and backward gradients for MaxPooling2D match perfectly across frameworks.
        """
        # 1. Initialize models
        np_pool = NumPyMaxPooling2D(pool_size=self.pool_size, stride=self.stride)
        pt_pool = PyTorchMaxPooling2D(pool_size=self.pool_size, stride=self.stride)
        
        from tinygrad import Tensor as TG_Tensor
        tg_pool = TinyGradMaxPooling2D(pool_size=self.pool_size, stride=self.stride)
        
        # 2. Forward execution
        out_np = np_pool.forward(self.X_np)
        
        X_pt = torch.from_numpy(self.X_np).requires_grad_(True)
        out_pt = pt_pool(X_pt)
        
        X_tg = TG_Tensor(self.X_np, requires_grad=True)
        out_tg = tg_pool.forward(X_tg)
        
        # Generate random downstream gradient matching output shape
        dout_np = np.random.randn(*out_np.shape).astype(np.float32)
        
        # 3. Backward execution (run before assertions for TinyGrad tape stability)
        dx_np = np_pool.backward(dout_np)
        
        out_pt.backward(torch.from_numpy(dout_np))
        dx_pt = X_pt.grad
        assert dx_pt is not None
        
        out_tg.backward(TG_Tensor(dout_np))
        dx_tg = X_tg.grad
        assert dx_tg is not None
        
        # 4. Assertions
        # Forward pass output
        assert_parity(out_np, out_pt, name="MaxPooling Forward (NumPy vs PyTorch)")
        assert_parity(out_np, out_tg, name="MaxPooling Forward (NumPy vs TinyGrad)", rtol=1e-4)
        
        # Backward gradients: dx
        assert_parity(dx_np, dx_pt, name="MaxPooling dx (NumPy vs PyTorch)")
        assert_parity(dx_np, dx_tg, name="MaxPooling dx (NumPy vs TinyGrad)", rtol=1e-4)
        
        # 5. TF (if available)
        if HAS_TF and TFMaxPooling2D is not None:
            tf_pool = TFMaxPooling2D(pool_size=self.pool_size, stride=self.stride)
            out_tf = tf_pool.forward(self.X_np)
            assert_parity(out_np, out_tf, name="MaxPooling Forward (NumPy vs TF)")

if __name__ == "__main__":
    unittest.main()
