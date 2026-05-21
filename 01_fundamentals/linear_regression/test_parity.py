import unittest
import numpy as np
import torch
import sys
import os

# Add root directory to path to import testing_utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from testing_utils import assert_parity, to_numpy, HAS_TF, tf, HAS_TG, TG_Tensor

from numpy_impl import NumPyLinearRegression
from pytorch_impl import PyTorchLinearRegression
from tinygrad_impl import TinyGradLinearRegression

if HAS_TF:
    from tf_impl import TFLinearRegression
else:
    TFLinearRegression = None  # type: ignore

class TestLinearRegressionParity(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(42)
        torch.manual_seed(42)
        
        self.input_dim = 4
        self.batch_size = 8
        
        # Generate random inputs and outputs
        self.X_np = np.random.randn(self.batch_size, self.input_dim).astype(np.float32)
        self.y_np = np.random.randn(self.batch_size, 1).astype(np.float32)
        
        # Initial weights and bias
        self.init_w = np.random.randn(self.input_dim, 1).astype(np.float32)
        self.init_b = np.random.randn(1).astype(np.float32)
        
        # Initialize NumPy Model
        self.numpy_model = NumPyLinearRegression(self.input_dim)
        self.numpy_model.w = self.init_w.copy()
        self.numpy_model.b = self.init_b.copy()
        
        # Initialize PyTorch Model
        self.pytorch_model = PyTorchLinearRegression(self.input_dim)
        with torch.no_grad():
            self.pytorch_model.w.copy_(torch.from_numpy(self.init_w))
            self.pytorch_model.b.copy_(torch.from_numpy(self.init_b))
            
        # Initialize TinyGrad Model
        self.tinygrad_model = TinyGradLinearRegression(self.input_dim)
        from tinygrad import Tensor as TG_Tensor_real
        self.tinygrad_model.w.assign(TG_Tensor_real(self.init_w))
        self.tinygrad_model.b.assign(TG_Tensor_real(self.init_b))
        
        if HAS_TF and TFLinearRegression is not None:
            self.tf_model = TFLinearRegression(self.input_dim)
            self.tf_model.w.assign(self.init_w)
            self.tf_model.b.assign(self.init_b)
            
    def test_forward_parity(self) -> None:
        """
        Verify that all models compute the exact same forward pass outputs.
        """
        # NumPy Forward
        out_np = self.numpy_model.forward(self.X_np)
        
        # PyTorch Forward
        X_pt = torch.from_numpy(self.X_np)
        out_pt = self.pytorch_model.forward(X_pt)
        
        # TinyGrad Forward
        from tinygrad import Tensor as TG_Tensor_real
        X_tg = TG_Tensor_real(self.X_np)
        out_tg = self.tinygrad_model.forward(X_tg)
        
        # Assert parity
        assert_parity(out_np, out_pt, name="NumPy vs PyTorch Forward")
        assert_parity(out_np, out_tg, name="NumPy vs TinyGrad Forward")
        
        # TF Forward (if available)
        if HAS_TF and TFLinearRegression is not None:
            out_tf = self.tf_model.forward(self.X_np)
            assert_parity(out_np, out_tf, name="NumPy vs TensorFlow Forward")
            
    def test_backward_parity(self) -> None:
        """
        Verify that all models compute the exact same gradients.
        """
        # NumPy Backward
        y_pred_np = self.numpy_model.forward(self.X_np)
        dw_np, db_np = self.numpy_model.backward(self.X_np, y_pred_np, self.y_np)
        
        # PyTorch Backward
        X_pt = torch.from_numpy(self.X_np)
        y_pt = torch.from_numpy(self.y_np)
        dw_pt, db_pt = self.pytorch_model.compute_gradients(X_pt, y_pt)
        
        # TinyGrad Backward
        from tinygrad import Tensor as TG_Tensor_real
        X_tg = TG_Tensor_real(self.X_np)
        y_tg = TG_Tensor_real(self.y_np)
        dw_tg, db_tg = self.tinygrad_model.compute_gradients(X_tg, y_tg)
        
        # Assert parity for gradients
        assert_parity(dw_np, dw_pt, name="NumPy vs PyTorch Weight Gradients")
        assert_parity(db_np, db_pt, name="NumPy vs PyTorch Bias Gradients")
        
        assert_parity(dw_np, dw_tg, name="NumPy vs TinyGrad Weight Gradients", rtol=1e-4)
        assert_parity(db_np, db_tg, name="NumPy vs TinyGrad Bias Gradients", rtol=1e-4)
        
        # TF Backward (if available)
        if HAS_TF and TFLinearRegression is not None:
            dw_tf, db_tf = self.tf_model.compute_gradients(self.X_np, self.y_np)
            assert_parity(dw_np, dw_tf, name="NumPy vs TensorFlow Weight Gradients")
            assert_parity(db_np, db_tf, name="NumPy vs TensorFlow Bias Gradients")

if __name__ == "__main__":
    unittest.main()
