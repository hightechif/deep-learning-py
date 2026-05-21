import unittest
import numpy as np
import torch
import sys
import os

# Add root directory to path to import testing_utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from testing_utils import assert_parity, HAS_TF, tf

# Import Implementations
from numpy_impl import NumPyMLP
from pytorch_impl import PyTorchMLP
from tinygrad_impl import TinyGradMLP

if HAS_TF:
    from tf_impl import TFMLP
else:
    TFMLP = None  # type: ignore

class TestMLPParity(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(42)
        torch.manual_seed(42)
        
        self.input_dim = 6
        self.hidden_dim = 8
        self.output_dim = 3
        self.batch_size = 4
        
        # Generate random inputs and outputs
        self.X_np = np.random.randn(self.batch_size, self.input_dim).astype(np.float32)
        self.y_np = np.random.randn(self.batch_size, self.output_dim).astype(np.float32)
        
        # Generate initial weights and biases deterministically
        self.init_w1 = np.random.randn(self.input_dim, self.hidden_dim).astype(np.float32)
        self.init_b1 = np.random.randn(self.hidden_dim).astype(np.float32)
        self.init_w2 = np.random.randn(self.hidden_dim, self.output_dim).astype(np.float32)
        self.init_b2 = np.random.randn(self.output_dim).astype(np.float32)
        
        # Initialize NumPy Model
        self.numpy_model = NumPyMLP(self.input_dim, self.hidden_dim, self.output_dim)
        self.numpy_model.fc1.w = self.init_w1.copy()
        self.numpy_model.fc1.b = self.init_b1.copy()
        self.numpy_model.fc2.w = self.init_w2.copy()
        self.numpy_model.fc2.b = self.init_b2.copy()
        
        # Initialize PyTorch Model
        self.pytorch_model = PyTorchMLP(self.input_dim, self.hidden_dim, self.output_dim)
        with torch.no_grad():
            self.pytorch_model.w1.copy_(torch.from_numpy(self.init_w1))
            self.pytorch_model.b1.copy_(torch.from_numpy(self.init_b1))
            self.pytorch_model.w2.copy_(torch.from_numpy(self.init_w2))
            self.pytorch_model.b2.copy_(torch.from_numpy(self.init_b2))
            
        # Initialize TinyGrad Model
        self.tinygrad_model = TinyGradMLP(self.input_dim, self.hidden_dim, self.output_dim)
        from tinygrad import Tensor as TG_Tensor
        self.tinygrad_model.w1.assign(TG_Tensor(self.init_w1))
        self.tinygrad_model.b1.assign(TG_Tensor(self.init_b1))
        self.tinygrad_model.w2.assign(TG_Tensor(self.init_w2))
        self.tinygrad_model.b2.assign(TG_Tensor(self.init_b2))
        
        if HAS_TF and TFMLP is not None:
            self.tf_model = TFMLP(self.input_dim, self.hidden_dim, self.output_dim)
            self.tf_model.w1.assign(self.init_w1)
            self.tf_model.b1.assign(self.init_b1)
            self.tf_model.w2.assign(self.init_w2)
            self.tf_model.b2.assign(self.init_b2)
            
    def test_forward_parity(self) -> None:
        """
        Verify forward pass predictions are identical across all frameworks.
        """
        # NumPy
        out_np = self.numpy_model.forward(self.X_np)
        
        # PyTorch
        X_pt = torch.from_numpy(self.X_np)
        out_pt = self.pytorch_model.forward(X_pt)
        
        # TinyGrad
        from tinygrad import Tensor as TG_Tensor
        X_tg = TG_Tensor(self.X_np)
        out_tg = self.tinygrad_model.forward(X_tg)
        
        # Asserts
        assert_parity(out_np, out_pt, name="MLP Forward (NumPy vs PyTorch)")
        assert_parity(out_np, out_tg, name="MLP Forward (NumPy vs TinyGrad)")
        
        # TF (if available)
        if HAS_TF and TFMLP is not None:
            out_tf = self.tf_model.forward(self.X_np)
            assert_parity(out_np, out_tf, name="MLP Forward (NumPy vs TF)")
            
    def test_backward_parity(self) -> None:
        """
        Verify backward pass gradients for all parameters are identical across frameworks.
        """
        # NumPy Backward
        y_pred_np = self.numpy_model.forward(self.X_np)
        # Compute gradient of MSE Loss manually:
        # Loss = (1/(N * C)) * sum((y_pred - y_true)^2)
        # dL/dy_pred = (2 / (N * C)) * (y_pred - y_true)
        num_elements = y_pred_np.size
        dout_np = (2.0 / num_elements) * (y_pred_np - self.y_np)
        
        self.numpy_model.backward(dout_np)
        dw1_np = self.numpy_model.fc1.dw
        db1_np = self.numpy_model.fc1.db
        dw2_np = self.numpy_model.fc2.dw
        db2_np = self.numpy_model.fc2.db
        
        # PyTorch Backward
        X_pt = torch.from_numpy(self.X_np)
        y_pt = torch.from_numpy(self.y_np)
        dw1_pt, db1_pt, dw2_pt, db2_pt = self.pytorch_model.compute_gradients(X_pt, y_pt)
        
        # TinyGrad Backward
        from tinygrad import Tensor as TG_Tensor
        X_tg = TG_Tensor(self.X_np)
        y_tg = TG_Tensor(self.y_np)
        dw1_tg, db1_tg, dw2_tg, db2_tg = self.tinygrad_model.compute_gradients(X_tg, y_tg)
        
        # Asserts
        assert_parity(dw1_np, dw1_pt, name="MLP Layer 1 Weight Gradients (NumPy vs PyTorch)")
        assert_parity(db1_np, db1_pt, name="MLP Layer 1 Bias Gradients (NumPy vs PyTorch)")
        assert_parity(dw2_np, dw2_pt, name="MLP Layer 2 Weight Gradients (NumPy vs PyTorch)")
        assert_parity(db2_np, db2_pt, name="MLP Layer 2 Bias Gradients (NumPy vs PyTorch)")
        
        assert_parity(dw1_np, dw1_tg, name="MLP Layer 1 Weight Gradients (NumPy vs TinyGrad)", rtol=1e-4)
        assert_parity(db1_np, db1_tg, name="MLP Layer 1 Bias Gradients (NumPy vs TinyGrad)", rtol=1e-4)
        assert_parity(dw2_np, dw2_tg, name="MLP Layer 2 Weight Gradients (NumPy vs TinyGrad)", rtol=1e-4)
        assert_parity(db2_np, db2_tg, name="MLP Layer 2 Bias Gradients (NumPy vs TinyGrad)", rtol=1e-4)
        
        # TF (if available)
        if HAS_TF and TFMLP is not None:
            dw1_tf, db1_tf, dw2_tf, db2_tf = self.tf_model.compute_gradients(self.X_np, self.y_np)
            assert_parity(dw1_np, dw1_tf, name="MLP Layer 1 Weight Gradients (NumPy vs TF)")
            assert_parity(db1_np, db1_tf, name="MLP Layer 1 Bias Gradients (NumPy vs TF)")
            assert_parity(dw2_np, dw2_tf, name="MLP Layer 2 Weight Gradients (NumPy vs TF)")
            assert_parity(db2_np, db2_tf, name="MLP Layer 2 Bias Gradients (NumPy vs TF)")

if __name__ == "__main__":
    unittest.main()
