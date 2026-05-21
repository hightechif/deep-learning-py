import unittest
import numpy as np
import torch
import sys
import os

# Add root directory to path to import testing_utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from testing_utils import assert_parity, HAS_TF, tf

# Import Implementations
from numpy_impl import NumPyScaledDotProductAttention
from pytorch_impl import PyTorchScaledDotProductAttention
from tinygrad_impl import TinyGradScaledDotProductAttention

if HAS_TF:
    from tf_impl import TFScaledDotProductAttention
else:
    TFScaledDotProductAttention = None  # type: ignore

class TestScaledDotProductAttentionParity(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(42)
        torch.manual_seed(42)
        
        self.batch_size = 2
        self.seq_len = 3
        self.dk = 4
        self.dv = 5
        
        # Generate random inputs
        self.Q_np = np.random.randn(self.batch_size, self.seq_len, self.dk).astype(np.float32)
        self.K_np = np.random.randn(self.batch_size, self.seq_len, self.dk).astype(np.float32)
        self.V_np = np.random.randn(self.batch_size, self.seq_len, self.dv).astype(np.float32)
        
    def test_attention_parity(self) -> None:
        """
        Verify forward predictions and backward gradients match perfectly across frameworks.
        """
        # 1. Initialize models
        np_model = NumPyScaledDotProductAttention()
        pt_model = PyTorchScaledDotProductAttention()
        tg_model = TinyGradScaledDotProductAttention()
        
        # 2. Forward execution
        out_np = np_model.forward(self.Q_np, self.K_np, self.V_np)
        
        Q_pt = torch.from_numpy(self.Q_np).requires_grad_(True)
        K_pt = torch.from_numpy(self.K_np).requires_grad_(True)
        V_pt = torch.from_numpy(self.V_np).requires_grad_(True)
        out_pt = pt_model(Q_pt, K_pt, V_pt)
        
        from tinygrad import Tensor as TG_Tensor
        Q_tg = TG_Tensor(self.Q_np, requires_grad=True)
        K_tg = TG_Tensor(self.K_np, requires_grad=True)
        V_tg = TG_Tensor(self.V_np, requires_grad=True)
        out_tg = tg_model.forward(Q_tg, K_tg, V_tg)
        
        # Generate downstream gradient
        dout_np = np.random.randn(*out_np.shape).astype(np.float32)
        
        # 3. Backward execution (run before assertions for TinyGrad tape stability)
        dq_np, dk_np, dv_np = np_model.backward(dout_np)
        
        out_pt.backward(torch.from_numpy(dout_np))
        dq_pt = Q_pt.grad
        dk_pt = K_pt.grad
        dv_pt = V_pt.grad
        assert dq_pt is not None
        assert dk_pt is not None
        assert dv_pt is not None
        
        out_tg.backward(TG_Tensor(dout_np))
        dq_tg = Q_tg.grad
        dk_tg = K_tg.grad
        dv_tg = V_tg.grad
        assert dq_tg is not None
        assert dk_tg is not None
        assert dv_tg is not None
        
        # 4. Assertions
        # Forward pass output
        assert_parity(out_np, out_pt, name="Attention Forward (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(out_np, out_tg, name="Attention Forward (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        
        # Backward gradients: dq, dk, dv
        assert_parity(dq_np, dq_pt, name="Attention dQ (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(dk_np, dk_pt, name="Attention dK (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(dv_np, dv_pt, name="Attention dV (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        
        assert_parity(dq_np, dq_tg, name="Attention dQ (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(dk_np, dk_tg, name="Attention dK (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(dv_np, dv_tg, name="Attention dV (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        
        # 5. TF (if available)
        if HAS_TF and TFScaledDotProductAttention is not None:
            tf_model = TFScaledDotProductAttention()
            Q_tf = tf.Variable(self.Q_np)
            K_tf = tf.Variable(self.K_np)
            V_tf = tf.Variable(self.V_np)
            with tf.GradientTape() as tape:
                out_tf = tf_model.forward(Q_tf, K_tf, V_tf)
            
            assert_parity(out_np, out_tf, name="Attention Forward (NumPy vs TF)")

if __name__ == "__main__":
    unittest.main()
