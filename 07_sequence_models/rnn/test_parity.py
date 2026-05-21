import unittest
import numpy as np
import torch
import sys
import os

# Add root directory to path to import testing_utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from testing_utils import assert_parity, HAS_TF, tf

# Import Implementations
from numpy_impl import NumPyRNN
from pytorch_impl import PyTorchRNN
from tinygrad_impl import TinyGradRNN

if HAS_TF:
    from tf_impl import TFRNN
else:
    TFRNN = None  # type: ignore

class TestRNNParity(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(42)
        torch.manual_seed(42)
        
        self.batch_size = 2
        self.seq_len = 3
        self.in_features = 4
        self.hidden_features = 5
        
        # Generate random input
        self.X_np = np.random.randn(self.batch_size, self.seq_len, self.in_features).astype(np.float32)
        self.h0_np = np.random.randn(self.batch_size, self.hidden_features).astype(np.float32)
        
        # Generate identical weights
        self.w_xh_np = np.random.randn(self.in_features, self.hidden_features).astype(np.float32)
        self.w_hh_np = np.random.randn(self.hidden_features, self.hidden_features).astype(np.float32)
        self.b_h_np = np.random.randn(self.hidden_features).astype(np.float32)
        
    def test_rnn_parity(self) -> None:
        """
        Verify forward predictions and backward gradients match perfectly across frameworks.
        """
        # 1. Initialize models
        np_rnn = NumPyRNN(self.in_features, self.hidden_features)
        np_rnn.w_xh = self.w_xh_np.copy()
        np_rnn.w_hh = self.w_hh_np.copy()
        np_rnn.b_h = self.b_h_np.copy()
        
        pt_rnn = PyTorchRNN(self.in_features, self.hidden_features)
        with torch.no_grad():
            pt_rnn.rnn.weight_ih_l0.copy_(torch.from_numpy(self.w_xh_np.T))
            pt_rnn.rnn.weight_hh_l0.copy_(torch.from_numpy(self.w_hh_np.T))
            # Split bias into input and hidden bias to match b_h_np
            # We can put all bias on bias_ih_l0 and zeros on bias_hh_l0
            pt_rnn.rnn.bias_ih_l0.copy_(torch.from_numpy(self.b_h_np))
            pt_rnn.rnn.bias_hh_l0.zero_()
            
        from tinygrad import Tensor as TG_Tensor
        tg_rnn = TinyGradRNN(self.in_features, self.hidden_features)
        tg_rnn.w_xh = TG_Tensor(self.w_xh_np, requires_grad=True)
        tg_rnn.w_hh = TG_Tensor(self.w_hh_np, requires_grad=True)
        tg_rnn.b_h = TG_Tensor(self.b_h_np, requires_grad=True)
        
        # 2. Forward execution
        out_np = np_rnn.forward(self.X_np, self.h0_np)
        
        X_pt = torch.from_numpy(self.X_np).requires_grad_(True)
        h0_pt = torch.from_numpy(self.h0_np)
        out_pt = pt_rnn(X_pt, h0_pt)
        
        X_tg = TG_Tensor(self.X_np, requires_grad=True)
        h0_tg = TG_Tensor(self.h0_np)
        out_tg = tg_rnn.forward(X_tg, h0_tg)
        
        # Generate downstream gradient
        dout_np = np.random.randn(*out_np.shape).astype(np.float32)
        
        # 3. Backward execution (run before assertions for TinyGrad tape stability)
        dx_np = np_rnn.backward(dout_np)
        
        out_pt.backward(torch.from_numpy(dout_np))
        dx_pt = X_pt.grad
        dw_xh_pt = pt_rnn.rnn.weight_ih_l0.grad
        dw_hh_pt = pt_rnn.rnn.weight_hh_l0.grad
        db_ih_pt = pt_rnn.rnn.bias_ih_l0.grad
        assert dx_pt is not None
        assert dw_xh_pt is not None
        assert dw_hh_pt is not None
        assert db_ih_pt is not None
        db_h_pt = db_ih_pt
        
        out_tg.backward(TG_Tensor(dout_np))
        dx_tg = X_tg.grad
        dw_xh_tg = tg_rnn.w_xh.grad
        dw_hh_tg = tg_rnn.w_hh.grad
        db_h_tg = tg_rnn.b_h.grad
        assert dx_tg is not None
        assert dw_xh_tg is not None
        assert dw_hh_tg is not None
        assert db_h_tg is not None
        
        # 4. Assertions
        # Forward pass output
        assert_parity(out_np, out_pt, name="RNN Forward (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(out_np, out_tg, name="RNN Forward (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        
        # Backward gradients: dx
        assert_parity(dx_np, dx_pt, name="RNN dx (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(dx_np, dx_tg, name="RNN dx (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        
        # Backward gradients: weights (PyTorch transposes weights)
        assert_parity(np_rnn.dw_xh, dw_xh_pt.numpy().T, name="RNN dw_xh (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_rnn.dw_hh, dw_hh_pt.numpy().T, name="RNN dw_hh (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_rnn.db_h, db_h_pt, name="RNN db_h (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        
        assert_parity(np_rnn.dw_xh, dw_xh_tg, name="RNN dw_xh (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(np_rnn.dw_hh, dw_hh_tg, name="RNN dw_hh (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(np_rnn.db_h, db_h_tg, name="RNN db_h (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        
        # 5. TF (if available)
        if HAS_TF and TFRNN is not None:
            tf_rnn = TFRNN(self.in_features, self.hidden_features)
            tf_rnn.rnn.cell.kernel.assign(self.w_xh_np)
            tf_rnn.rnn.cell.recurrent_kernel.assign(self.w_hh_np)
            tf_rnn.rnn.cell.bias.assign(self.b_h_np)
            
            X_tf = tf.Variable(self.X_np)
            h0_tf = tf.Variable(self.h0_np)
            with tf.GradientTape() as tape:
                out_tf = tf_rnn.forward(X_tf, h0_tf)
            
            assert_parity(out_np, out_tf, name="RNN Forward (NumPy vs TF)")

if __name__ == "__main__":
    unittest.main()
