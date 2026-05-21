import unittest
import numpy as np
import torch
import sys
import os

# Add root directory to path to import testing_utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from testing_utils import assert_parity, HAS_TF, tf

# Import Implementations
from numpy_impl import NumPyLSTM
from pytorch_impl import PyTorchLSTM
from tinygrad_impl import TinyGradLSTM

if HAS_TF:
    from tf_impl import TFLSTM
else:
    TFLSTM = None  # type: ignore

class TestLSTMParity(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(42)
        torch.manual_seed(42)
        
        self.batch_size = 2
        self.seq_len = 3
        self.in_features = 4
        self.hidden_features = 5
        H = self.hidden_features
        
        # Generate random input
        self.X_np = np.random.randn(self.batch_size, self.seq_len, self.in_features).astype(np.float32)
        self.h0_np = np.random.randn(self.batch_size, self.hidden_features).astype(np.float32)
        self.c0_np = np.random.randn(self.batch_size, self.hidden_features).astype(np.float32)
        
        # Generate identical weights and biases for the consolidated gates
        self.w_x_np = np.random.randn(self.in_features, 4 * H).astype(np.float32)
        self.w_h_np = np.random.randn(self.hidden_features, 4 * H).astype(np.float32)
        self.b_np = np.random.randn(4 * H).astype(np.float32)
        
    def test_lstm_parity(self) -> None:
        """
        Verify forward predictions and backward gradients match perfectly across frameworks.
        """
        # 1. Initialize models
        np_lstm = NumPyLSTM(self.in_features, self.hidden_features)
        np_lstm.w_x = self.w_x_np.copy()
        np_lstm.w_h = self.w_h_np.copy()
        np_lstm.b = self.b_np.copy()
        
        pt_lstm = PyTorchLSTM(self.in_features, self.hidden_features)
        with torch.no_grad():
            pt_lstm.lstm.weight_ih_l0.copy_(torch.from_numpy(self.w_x_np.T))
            pt_lstm.lstm.weight_hh_l0.copy_(torch.from_numpy(self.w_h_np.T))
            pt_lstm.lstm.bias_ih_l0.copy_(torch.from_numpy(self.b_np))
            pt_lstm.lstm.bias_hh_l0.zero_()
            
        from tinygrad import Tensor as TG_Tensor
        tg_lstm = TinyGradLSTM(self.in_features, self.hidden_features)
        tg_lstm.w_x = TG_Tensor(self.w_x_np, requires_grad=True)
        tg_lstm.w_h = TG_Tensor(self.w_h_np, requires_grad=True)
        tg_lstm.b = TG_Tensor(self.b_np, requires_grad=True)
        
        # 2. Forward execution
        out_np = np_lstm.forward(self.X_np, self.h0_np, self.c0_np)
        
        X_pt = torch.from_numpy(self.X_np).requires_grad_(True)
        h0_pt = torch.from_numpy(self.h0_np)
        c0_pt = torch.from_numpy(self.c0_np)
        out_pt = pt_lstm(X_pt, h0_pt, c0_pt)
        
        X_tg = TG_Tensor(self.X_np, requires_grad=True)
        h0_tg = TG_Tensor(self.h0_np)
        c0_tg = TG_Tensor(self.c0_np)
        out_tg = tg_lstm.forward(X_tg, h0_tg, c0_tg)
        
        # Generate downstream gradient
        dout_np = np.random.randn(*out_np.shape).astype(np.float32)
        
        # 3. Backward execution (run before assertions for TinyGrad tape stability)
        dx_np = np_lstm.backward(dout_np)
        
        out_pt.backward(torch.from_numpy(dout_np))
        dx_pt = X_pt.grad
        dw_x_pt = pt_lstm.lstm.weight_ih_l0.grad
        dw_h_pt = pt_lstm.lstm.weight_hh_l0.grad
        db_ih_pt = pt_lstm.lstm.bias_ih_l0.grad
        assert dx_pt is not None
        assert dw_x_pt is not None
        assert dw_h_pt is not None
        assert db_ih_pt is not None
        db_pt = db_ih_pt
        
        out_tg.backward(TG_Tensor(dout_np))
        dx_tg = X_tg.grad
        dw_x_tg = tg_lstm.w_x.grad
        dw_h_tg = tg_lstm.w_h.grad
        db_tg = tg_lstm.b.grad
        assert dx_tg is not None
        assert dw_x_tg is not None
        assert dw_h_tg is not None
        assert db_tg is not None
        
        # 4. Assertions
        # Forward pass output
        assert_parity(out_np, out_pt, name="LSTM Forward (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(out_np, out_tg, name="LSTM Forward (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        
        # Backward gradients: dx
        assert_parity(dx_np, dx_pt, name="LSTM dx (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(dx_np, dx_tg, name="LSTM dx (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        
        # Backward gradients: weights (PyTorch transposes weights)
        assert_parity(np_lstm.dw_x, dw_x_pt.numpy().T, name="LSTM dw_x (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_lstm.dw_h, dw_h_pt.numpy().T, name="LSTM dw_h (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_lstm.db, db_pt, name="LSTM db (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        
        assert_parity(np_lstm.dw_x, dw_x_tg, name="LSTM dw_x (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(np_lstm.dw_h, dw_h_tg, name="LSTM dw_h (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(np_lstm.db, db_tg, name="LSTM db (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        
        # 5. TF (if available)
        if HAS_TF and TFLSTM is not None:
            tf_lstm = TFLSTM(self.in_features, self.hidden_features)
            
            # TF LSTM orders weights as [input, cell, forget, output]
            # But wait, NumPy and PyTorch order as [input, forget, cell, output]
            # Let's permute the gates in tf_lstm weight matrix so that they align!
            # Permutation index: input=0, forget=1, cell=2, output=3
            # TF order: input=0, cell=1, forget=2, output=3
            # So:
            # TF gate 0 (input) <- NumPy gate 0
            # TF gate 1 (cell)  <- NumPy gate 2
            # TF gate 2 (forget)<- NumPy gate 1
            # TF gate 3 (output)<- NumPy gate 3
            # Let's map this permutation to assign the weights correctly!
            H = self.hidden_features
            perm = np.concatenate([
                np.arange(0, H),          # input gate (0)
                np.arange(2*H, 3*H),      # cell gate (2)
                np.arange(H, 2*H),        # forget gate (1)
                np.arange(3*H, 4*H)       # output gate (3)
            ])
            w_x_tf = self.w_x_np[:, perm]
            w_h_tf = self.w_h_np[:, perm]
            b_tf = self.b_np[perm]
            
            tf_lstm.lstm.cell.kernel.assign(w_x_tf)
            tf_lstm.lstm.cell.recurrent_kernel.assign(w_h_tf)
            tf_lstm.lstm.cell.bias.assign(b_tf)
            
            X_tf = tf.Variable(self.X_np)
            h0_tf = tf.Variable(self.h0_np)
            c0_tf = tf.Variable(self.c0_np)
            with tf.GradientTape() as tape:
                out_tf = tf_lstm.forward(X_tf, h0_tf, c0_tf)
            
            assert_parity(out_np, out_tf, name="LSTM Forward (NumPy vs TF)")

if __name__ == "__main__":
    unittest.main()
