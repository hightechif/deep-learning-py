import unittest
import numpy as np
import torch
import sys
import os

# Add root directory to path to import testing_utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from testing_utils import assert_parity, HAS_TF, tf

from numpy_impl import NumPyPerceptron
from pytorch_impl import PyTorchPerceptron
from tinygrad_impl import TinyGradPerceptron

if HAS_TF:
    from tf_impl import TFPerceptron
else:
    TFPerceptron = None  # type: ignore

class TestPerceptronParity(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(42)
        torch.manual_seed(42)
        
        self.input_dim = 3
        self.batch_size = 5
        
        # Generate random inputs and binary target classes (0.0 or 1.0)
        self.X_np = np.random.randn(self.batch_size, self.input_dim).astype(np.float32)
        self.y_np = np.random.choice([0.0, 1.0], size=(self.batch_size, 1)).astype(np.float32)
        
        # Initial weights and bias
        self.init_w = np.random.randn(self.input_dim, 1).astype(np.float32)
        self.init_b = np.random.randn(1).astype(np.float32)
        
        # Initialize NumPy Model
        self.numpy_model = NumPyPerceptron(self.input_dim)
        self.numpy_model.w = self.init_w.copy()
        self.numpy_model.b = self.init_b.copy()
        
        # Initialize PyTorch Model
        self.pytorch_model = PyTorchPerceptron(self.input_dim)
        with torch.no_grad():
            self.pytorch_model.w.copy_(torch.from_numpy(self.init_w))
            self.pytorch_model.b.copy_(torch.from_numpy(self.init_b))
            
        # Initialize TinyGrad Model
        self.tinygrad_model = TinyGradPerceptron(self.input_dim)
        from tinygrad import Tensor as TG_Tensor_real
        self.tinygrad_model.w.assign(TG_Tensor_real(self.init_w))
        self.tinygrad_model.b.assign(TG_Tensor_real(self.init_b))
        
        if HAS_TF and TFPerceptron is not None:
            self.tf_model = TFPerceptron(self.input_dim)
            self.tf_model.w.assign(self.init_w)
            self.tf_model.b.assign(self.init_b)
            
    def test_forward_parity(self) -> None:
        """
        Verify that all models compute the exact same predictions (Rosenblatt Perceptron).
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
        
        # Assert prediction parity
        assert_parity(out_np, out_pt, name="NumPy vs PyTorch Perceptron Predictions")
        assert_parity(out_np, out_tg, name="NumPy vs TinyGrad Perceptron Predictions")
        
        # TF Forward (if available)
        if HAS_TF and TFPerceptron is not None:
            out_tf = self.tf_model.forward(self.X_np)
            assert_parity(out_np, out_tf, name="NumPy vs TensorFlow Perceptron Predictions")
            
    def test_update_parity(self) -> None:
        """
        Verify that all models compute the exact same Perceptron learning rule updates.
        """
        # NumPy Updates
        y_pred_np = self.numpy_model.forward(self.X_np)
        dw_np, db_np = self.numpy_model.compute_updates(self.X_np, y_pred_np, self.y_np)
        
        # PyTorch Updates
        X_pt = torch.from_numpy(self.X_np)
        y_pt = torch.from_numpy(self.y_np)
        y_pred_pt = self.pytorch_model.forward(X_pt)
        dw_pt, db_pt = self.pytorch_model.compute_updates(X_pt, y_pred_pt, y_pt)
        
        # TinyGrad Updates
        from tinygrad import Tensor as TG_Tensor_real
        X_tg = TG_Tensor_real(self.X_np)
        y_tg = TG_Tensor_real(self.y_np)
        y_pred_tg = self.tinygrad_model.forward(X_tg)
        dw_tg, db_tg = self.tinygrad_model.compute_updates(X_tg, y_pred_tg, y_tg)
        
        # Assert parity for learning updates
        assert_parity(dw_np, dw_pt, name="NumPy vs PyTorch Perceptron Weight Updates")
        assert_parity(db_np, db_pt, name="NumPy vs PyTorch Perceptron Bias Updates")
        
        assert_parity(dw_np, dw_tg, name="NumPy vs TinyGrad Perceptron Weight Updates")
        assert_parity(db_np, db_tg, name="NumPy vs TinyGrad Perceptron Bias Updates")
        
        # TF Updates (if available)
        if HAS_TF and TFPerceptron is not None:
            out_tf = self.tf_model.forward(self.X_np)
            dw_tf, db_tf = self.tf_model.compute_updates(self.X_np, out_tf, self.y_np)
            assert_parity(dw_np, dw_tf, name="NumPy vs TensorFlow Perceptron Weight Updates")
            assert_parity(db_np, db_tf, name="NumPy vs TensorFlow Perceptron Bias Updates")

if __name__ == "__main__":
    unittest.main()
