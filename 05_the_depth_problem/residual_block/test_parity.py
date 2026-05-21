import unittest
import numpy as np
import torch
import sys
import os

# Add root directory to path to import testing_utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from testing_utils import assert_parity, HAS_TF, tf

# Import Implementations
from numpy_impl import NumPyResidualBlock
from pytorch_impl import PyTorchResidualBlock
from tinygrad_impl import TinyGradResidualBlock

if HAS_TF:
    from tf_impl import TFResidualBlock
else:
    TFResidualBlock = None  # type: ignore

class TestResidualBlockParity(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(42)
        torch.manual_seed(42)
        
        self.batch_size = 4
        self.in_features = 5
        self.hidden_features = 8
        self.eps = 1e-5
        
        # Generate random inputs and gradient
        self.X_np = np.random.randn(self.batch_size, self.in_features).astype(np.float32)
        
        # Generate identical weights and biases for the branch
        self.w1_np = np.random.randn(self.in_features, self.hidden_features).astype(np.float32)
        self.b1_np = np.random.randn(self.hidden_features).astype(np.float32)
        self.w2_np = np.random.randn(self.hidden_features, self.in_features).astype(np.float32)
        self.b2_np = np.random.randn(self.in_features).astype(np.float32)
        
        # LayerNorm parameters
        self.gamma_np = np.random.randn(self.in_features).astype(np.float32)
        self.beta_np = np.random.randn(self.in_features).astype(np.float32)
        
    def test_residual_block_parity(self) -> None:
        """
        Verify forward predictions and backward gradients match perfectly across frameworks.
        """
        # 1. Initialize models
        np_block = NumPyResidualBlock(self.in_features, self.hidden_features, eps=self.eps)
        np_block.w1 = self.w1_np.copy()
        np_block.b1 = self.b1_np.copy()
        np_block.w2 = self.w2_np.copy()
        np_block.b2 = self.b2_np.copy()
        np_block.ln.gamma = self.gamma_np.copy()
        np_block.ln.beta = self.beta_np.copy()
        
        pt_block = PyTorchResidualBlock(self.in_features, self.hidden_features, eps=self.eps)
        with torch.no_grad():
            pt_block.fc1.weight.copy_(torch.from_numpy(self.w1_np.T))
            pt_block.fc1.bias.copy_(torch.from_numpy(self.b1_np))
            pt_block.fc2.weight.copy_(torch.from_numpy(self.w2_np.T))
            pt_block.fc2.bias.copy_(torch.from_numpy(self.b2_np))
            pt_block.ln.weight.copy_(torch.from_numpy(self.gamma_np))
            pt_block.ln.bias.copy_(torch.from_numpy(self.beta_np))
            
        from tinygrad import Tensor as TG_Tensor
        tg_block = TinyGradResidualBlock(self.in_features, self.hidden_features, eps=self.eps)
        tg_block.fc1.weight.assign(TG_Tensor(self.w1_np.T))
        if tg_block.fc1.bias is not None:
            tg_block.fc1.bias.assign(TG_Tensor(self.b1_np))
        tg_block.fc2.weight.assign(TG_Tensor(self.w2_np.T))
        if tg_block.fc2.bias is not None:
            tg_block.fc2.bias.assign(TG_Tensor(self.b2_np))
        if tg_block.ln.weight is not None:
            tg_block.ln.weight.assign(TG_Tensor(self.gamma_np))
        if tg_block.ln.bias is not None:
            tg_block.ln.bias.assign(TG_Tensor(self.beta_np))
            
        # 2. Forward execution
        out_np = np_block.forward(self.X_np)
        
        X_pt = torch.from_numpy(self.X_np).requires_grad_(True)
        out_pt = pt_block(X_pt)
        
        X_tg = TG_Tensor(self.X_np, requires_grad=True)
        out_tg = tg_block.forward(X_tg)
        
        # Generate downstream gradient
        dout_np = np.random.randn(*out_np.shape).astype(np.float32)
        
        # 3. Backward execution (run before assertions for TinyGrad tape stability)
        dx_np = np_block.backward(dout_np)
        
        out_pt.backward(torch.from_numpy(dout_np))
        dx_pt = X_pt.grad
        dw1_pt = pt_block.fc1.weight.grad
        db1_pt = pt_block.fc1.bias.grad
        dw2_pt = pt_block.fc2.weight.grad
        db2_pt = pt_block.fc2.bias.grad
        dgamma_pt = pt_block.ln.weight.grad
        dbeta_pt = pt_block.ln.bias.grad
        assert dx_pt is not None
        assert dw1_pt is not None
        assert db1_pt is not None
        assert dw2_pt is not None
        assert db2_pt is not None
        assert dgamma_pt is not None
        assert dbeta_pt is not None
        
        out_tg.backward(TG_Tensor(dout_np))
        dx_tg = X_tg.grad
        dw1_tg = tg_block.fc1.weight.grad
        db1_tg = tg_block.fc1.bias.grad if tg_block.fc1.bias is not None else None
        dw2_tg = tg_block.fc2.weight.grad
        db2_tg = tg_block.fc2.bias.grad if tg_block.fc2.bias is not None else None
        dgamma_tg = tg_block.ln.weight.grad if tg_block.ln.weight is not None else None
        dbeta_tg = tg_block.ln.bias.grad if tg_block.ln.bias is not None else None
        assert dx_tg is not None
        assert dw1_tg is not None
        assert dw2_tg is not None
        
        # 4. Assertions
        # Forward pass output
        assert_parity(out_np, out_pt, name="ResidualBlock Forward (NumPy vs PyTorch)")
        assert_parity(out_np, out_tg, name="ResidualBlock Forward (NumPy vs TinyGrad)", rtol=1e-4)
        
        # Backward gradients: dx
        assert_parity(dx_np, dx_pt, name="ResidualBlock dx (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(dx_np, dx_tg, name="ResidualBlock dx (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        
        # Backward gradients: weights & biases (Note: PyTorch & TinyGrad weights are transposed)
        assert_parity(np_block.dw1, dw1_pt.numpy().T, name="ResidualBlock dw1 (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_block.db1, db1_pt, name="ResidualBlock db1 (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_block.dw2, dw2_pt.numpy().T, name="ResidualBlock dw2 (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_block.db2, db2_pt, name="ResidualBlock db2 (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_block.ln.dgamma, dgamma_pt, name="ResidualBlock dgamma (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_block.ln.dbeta, dbeta_pt, name="ResidualBlock dbeta (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        
        assert_parity(np_block.dw1, dw1_tg.numpy().T, name="ResidualBlock dw1 (NumPy vs TinyGrad)", rtol=1e-4)
        if db1_tg is not None:
            assert_parity(np_block.db1, db1_tg, name="ResidualBlock db1 (NumPy vs TinyGrad)", rtol=1e-4)
        assert_parity(np_block.dw2, dw2_tg.numpy().T, name="ResidualBlock dw2 (NumPy vs TinyGrad)", rtol=1e-4)
        if db2_tg is not None:
            assert_parity(np_block.db2, db2_tg, name="ResidualBlock db2 (NumPy vs TinyGrad)", rtol=1e-4)
        if dgamma_tg is not None:
            assert_parity(np_block.ln.dgamma, dgamma_tg, name="ResidualBlock dgamma (NumPy vs TinyGrad)", rtol=1e-4)
        if dbeta_tg is not None:
            assert_parity(np_block.ln.dbeta, dbeta_tg, name="ResidualBlock dbeta (NumPy vs TinyGrad)", rtol=1e-4)
            
        # 5. TF (if available)
        if HAS_TF and TFResidualBlock is not None:
            tf_block = TFResidualBlock(self.in_features, self.hidden_features, eps=self.eps)
            tf_block.fc1.kernel.assign(self.w1_np)
            tf_block.fc1.bias.assign(self.b1_np)
            tf_block.fc2.kernel.assign(self.w2_np)
            tf_block.fc2.bias.assign(self.b2_np)
            tf_block.ln.gamma.assign(self.gamma_np)
            tf_block.ln.bias.assign(self.beta_np)
            
            X_tf = tf.Variable(self.X_np)
            with tf.GradientTape() as tape:
                out_tf = tf_block.forward(X_tf)
            
            assert_parity(out_np, out_tf, name="ResidualBlock Forward (NumPy vs TF)")

if __name__ == "__main__":
    unittest.main()
