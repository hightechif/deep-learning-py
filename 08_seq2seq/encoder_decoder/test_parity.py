import unittest
import numpy as np
import torch
import sys
import os

# Add root directory to path to import testing_utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from testing_utils import assert_parity, HAS_TF, tf

# Import Implementations
from numpy_impl import NumPySeq2Seq
from pytorch_impl import PyTorchSeq2Seq
from tinygrad_impl import TinyGradSeq2Seq

if HAS_TF:
    from tf_impl import TFSeq2Seq
else:
    TFSeq2Seq = None  # type: ignore

class TestSeq2SeqParity(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(42)
        torch.manual_seed(42)
        
        self.batch_size = 2
        self.seq_len_enc = 3
        self.seq_len_dec = 2
        self.in_features = 4
        self.hidden_features = 5
        
        # Generate random inputs
        self.X_enc_np = np.random.randn(self.batch_size, self.seq_len_enc, self.in_features).astype(np.float32)
        self.X_dec_np = np.random.randn(self.batch_size, self.seq_len_dec, self.in_features).astype(np.float32)
        
        # Generate identical encoder weights
        self.w_xh_enc_np = np.random.randn(self.in_features, self.hidden_features).astype(np.float32)
        self.w_hh_enc_np = np.random.randn(self.hidden_features, self.hidden_features).astype(np.float32)
        self.b_h_enc_np = np.random.randn(self.hidden_features).astype(np.float32)
        
        # Generate identical decoder weights
        self.w_xh_dec_np = np.random.randn(self.in_features, self.hidden_features).astype(np.float32)
        self.w_hh_dec_np = np.random.randn(self.hidden_features, self.hidden_features).astype(np.float32)
        self.b_h_dec_np = np.random.randn(self.hidden_features).astype(np.float32)
        
    def test_seq2seq_parity(self) -> None:
        """
        Verify forward predictions and backward gradients match perfectly across frameworks.
        """
        # 1. Initialize models
        np_model = NumPySeq2Seq(self.in_features, self.hidden_features)
        np_model.encoder.w_xh = self.w_xh_enc_np.copy()
        np_model.encoder.w_hh = self.w_hh_enc_np.copy()
        np_model.encoder.b_h = self.b_h_enc_np.copy()
        np_model.decoder.w_xh = self.w_xh_dec_np.copy()
        np_model.decoder.w_hh = self.w_hh_dec_np.copy()
        np_model.decoder.b_h = self.b_h_dec_np.copy()
        
        pt_model = PyTorchSeq2Seq(self.in_features, self.hidden_features)
        with torch.no_grad():
            # Encoder parameters
            pt_model.encoder.weight_ih_l0.copy_(torch.from_numpy(self.w_xh_enc_np.T))
            pt_model.encoder.weight_hh_l0.copy_(torch.from_numpy(self.w_hh_enc_np.T))
            pt_model.encoder.bias_ih_l0.copy_(torch.from_numpy(self.b_h_enc_np))
            pt_model.encoder.bias_hh_l0.zero_()
            
            # Decoder parameters
            pt_model.decoder.weight_ih_l0.copy_(torch.from_numpy(self.w_xh_dec_np.T))
            pt_model.decoder.weight_hh_l0.copy_(torch.from_numpy(self.w_hh_dec_np.T))
            pt_model.decoder.bias_ih_l0.copy_(torch.from_numpy(self.b_h_dec_np))
            pt_model.decoder.bias_hh_l0.zero_()
            
        from tinygrad import Tensor as TG_Tensor
        tg_model = TinyGradSeq2Seq(self.in_features, self.hidden_features)
        tg_model.encoder.w_xh = TG_Tensor(self.w_xh_enc_np, requires_grad=True)
        tg_model.encoder.w_hh = TG_Tensor(self.w_hh_enc_np, requires_grad=True)
        tg_model.encoder.b_h = TG_Tensor(self.b_h_enc_np, requires_grad=True)
        tg_model.decoder.w_xh = TG_Tensor(self.w_xh_dec_np, requires_grad=True)
        tg_model.decoder.w_hh = TG_Tensor(self.w_hh_dec_np, requires_grad=True)
        tg_model.decoder.b_h = TG_Tensor(self.b_h_dec_np, requires_grad=True)
        
        # 2. Forward execution
        out_np = np_model.forward(self.X_enc_np, self.X_dec_np)
        
        X_enc_pt = torch.from_numpy(self.X_enc_np).requires_grad_(True)
        X_dec_pt = torch.from_numpy(self.X_dec_np).requires_grad_(True)
        out_pt = pt_model(X_enc_pt, X_dec_pt)
        
        X_enc_tg = TG_Tensor(self.X_enc_np, requires_grad=True)
        X_dec_tg = TG_Tensor(self.X_dec_np, requires_grad=True)
        out_tg = tg_model.forward(X_enc_tg, X_dec_tg)
        
        # Generate downstream gradient
        dout_np = np.random.randn(*out_np.shape).astype(np.float32)
        
        # 3. Backward execution (run before assertions for TinyGrad tape stability)
        dx_enc_np, dx_dec_np = np_model.backward(dout_np)
        
        out_pt.backward(torch.from_numpy(dout_np))
        dx_enc_pt = X_enc_pt.grad
        dx_dec_pt = X_dec_pt.grad
        dw_xh_enc_pt = pt_model.encoder.weight_ih_l0.grad
        dw_hh_enc_pt = pt_model.encoder.weight_hh_l0.grad
        db_enc_pt = pt_model.encoder.bias_ih_l0.grad
        dw_xh_dec_pt = pt_model.decoder.weight_ih_l0.grad
        dw_hh_dec_pt = pt_model.decoder.weight_hh_l0.grad
        db_dec_pt = pt_model.decoder.bias_ih_l0.grad
        assert dx_enc_pt is not None
        assert dx_dec_pt is not None
        assert dw_xh_enc_pt is not None
        assert dw_hh_enc_pt is not None
        assert db_enc_pt is not None
        assert dw_xh_dec_pt is not None
        assert dw_hh_dec_pt is not None
        assert db_dec_pt is not None
        
        out_tg.backward(TG_Tensor(dout_np))
        dx_enc_tg = X_enc_tg.grad
        dx_dec_tg = X_dec_tg.grad
        dw_xh_enc_tg = tg_model.encoder.w_xh.grad
        dw_hh_enc_tg = tg_model.encoder.w_hh.grad
        db_enc_tg = tg_model.encoder.b_h.grad
        dw_xh_dec_tg = tg_model.decoder.w_xh.grad
        dw_hh_dec_tg = tg_model.decoder.w_hh.grad
        db_dec_tg = tg_model.decoder.b_h.grad
        assert dx_enc_tg is not None
        assert dx_dec_tg is not None
        assert dw_xh_enc_tg is not None
        assert dw_hh_enc_tg is not None
        assert db_enc_tg is not None
        assert dw_xh_dec_tg is not None
        assert dw_hh_dec_tg is not None
        assert db_dec_tg is not None
        
        # 4. Assertions
        # Forward pass output
        assert_parity(out_np, out_pt, name="Seq2Seq Forward (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(out_np, out_tg, name="Seq2Seq Forward (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        
        # Backward gradients: dx
        assert_parity(dx_enc_np, dx_enc_pt, name="Seq2Seq dx_enc (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(dx_dec_np, dx_dec_pt, name="Seq2Seq dx_dec (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        
        assert_parity(dx_enc_np, dx_enc_tg, name="Seq2Seq dx_enc (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(dx_dec_np, dx_dec_tg, name="Seq2Seq dx_dec (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        
        # Backward gradients: weights (PyTorch transposes weights)
        assert_parity(np_model.encoder.dw_xh, dw_xh_enc_pt.numpy().T, name="Seq2Seq dw_xh_enc (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.encoder.dw_hh, dw_hh_enc_pt.numpy().T, name="Seq2Seq dw_hh_enc (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.encoder.db_h, db_enc_pt, name="Seq2Seq db_enc (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        
        assert_parity(np_model.decoder.dw_xh, dw_xh_dec_pt.numpy().T, name="Seq2Seq dw_xh_dec (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.decoder.dw_hh, dw_hh_dec_pt.numpy().T, name="Seq2Seq dw_hh_dec (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.decoder.db_h, db_dec_pt, name="Seq2Seq db_dec (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        
        assert_parity(np_model.encoder.dw_xh, dw_xh_enc_tg, name="Seq2Seq dw_xh_enc (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.encoder.dw_hh, dw_hh_enc_tg, name="Seq2Seq dw_hh_enc (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.encoder.db_h, db_enc_tg, name="Seq2Seq db_enc (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        
        assert_parity(np_model.decoder.dw_xh, dw_xh_dec_tg, name="Seq2Seq dw_xh_dec (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.decoder.dw_hh, dw_hh_dec_tg, name="Seq2Seq dw_hh_dec (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.decoder.db_h, db_dec_tg, name="Seq2Seq db_dec (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        
        # 5. TF (if available)
        if HAS_TF and TFSeq2Seq is not None:
            tf_model = TFSeq2Seq(self.in_features, self.hidden_features)
            tf_model.encoder.cell.kernel.assign(self.w_xh_enc_np)
            tf_model.encoder.cell.recurrent_kernel.assign(self.w_hh_enc_np)
            tf_model.encoder.cell.bias.assign(self.b_h_enc_np)
            tf_model.decoder.cell.kernel.assign(self.w_xh_dec_np)
            tf_model.decoder.cell.recurrent_kernel.assign(self.w_hh_dec_np)
            tf_model.decoder.cell.bias.assign(self.b_h_dec_np)
            
            X_enc_tf = tf.Variable(self.X_enc_np)
            X_dec_tf = tf.Variable(self.X_dec_np)
            with tf.GradientTape() as tape:
                out_tf = tf_model.forward(X_enc_tf, X_dec_tf)
            
            assert_parity(out_np, out_tf, name="Seq2Seq Forward (NumPy vs TF)")

if __name__ == "__main__":
    unittest.main()
