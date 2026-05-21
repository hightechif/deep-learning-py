import unittest
import numpy as np
import torch
import sys
import os

# Add root directory to path to import testing_utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from testing_utils import assert_parity, HAS_TF, tf

# Import Implementations
from numpy_impl import NumPyMultiHeadAttention
from pytorch_impl import PyTorchMultiHeadAttention
from tinygrad_impl import TinyGradMultiHeadAttention

if HAS_TF:
    from tf_impl import TFMultiHeadAttention
else:
    TFMultiHeadAttention = None  # type: ignore

class TestMultiHeadAttentionParity(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(42)
        torch.manual_seed(42)
        
        self.batch_size = 2
        self.seq_len = 3
        self.embed_dim = 6
        self.num_heads = 2
        
        # Generate random inputs
        self.Q_np = np.random.randn(self.batch_size, self.seq_len, self.embed_dim).astype(np.float32)
        self.K_np = np.random.randn(self.batch_size, self.seq_len, self.embed_dim).astype(np.float32)
        self.V_np = np.random.randn(self.batch_size, self.seq_len, self.embed_dim).astype(np.float32)
        
        # Generate identical weights and biases for projections
        self.w_q_np = np.random.randn(self.embed_dim, self.embed_dim).astype(np.float32)
        self.b_q_np = np.random.randn(self.embed_dim).astype(np.float32)
        
        self.w_k_np = np.random.randn(self.embed_dim, self.embed_dim).astype(np.float32)
        self.b_k_np = np.random.randn(self.embed_dim).astype(np.float32)
        
        self.w_v_np = np.random.randn(self.embed_dim, self.embed_dim).astype(np.float32)
        self.b_v_np = np.random.randn(self.embed_dim).astype(np.float32)
        
        self.w_o_np = np.random.randn(self.embed_dim, self.embed_dim).astype(np.float32)
        self.b_o_np = np.random.randn(self.embed_dim).astype(np.float32)
        
    def test_mha_parity(self) -> None:
        """
        Verify forward predictions and backward gradients match perfectly across frameworks.
        """
        # 1. Initialize models
        np_model = NumPyMultiHeadAttention(self.embed_dim, self.num_heads)
        np_model.w_q = self.w_q_np.copy()
        np_model.b_q = self.b_q_np.copy()
        np_model.w_k = self.w_k_np.copy()
        np_model.b_k = self.b_k_np.copy()
        np_model.w_v = self.w_v_np.copy()
        np_model.b_v = self.b_v_np.copy()
        np_model.w_o = self.w_o_np.copy()
        np_model.b_o = self.b_o_np.copy()
        
        pt_model = PyTorchMultiHeadAttention(self.embed_dim, self.num_heads)
        with torch.no_grad():
            pt_model.q_proj.weight.copy_(torch.from_numpy(self.w_q_np.T))
            pt_model.q_proj.bias.copy_(torch.from_numpy(self.b_q_np))
            
            pt_model.k_proj.weight.copy_(torch.from_numpy(self.w_k_np.T))
            pt_model.k_proj.bias.copy_(torch.from_numpy(self.b_k_np))
            
            pt_model.v_proj.weight.copy_(torch.from_numpy(self.w_v_np.T))
            pt_model.v_proj.bias.copy_(torch.from_numpy(self.b_v_np))
            
            pt_model.out_proj.weight.copy_(torch.from_numpy(self.w_o_np.T))
            pt_model.out_proj.bias.copy_(torch.from_numpy(self.b_o_np))
            
        from tinygrad import Tensor as TG_Tensor
        tg_model = TinyGradMultiHeadAttention(self.embed_dim, self.num_heads)
        tg_model.w_q = TG_Tensor(self.w_q_np, requires_grad=True)
        tg_model.b_q = TG_Tensor(self.b_q_np, requires_grad=True)
        tg_model.w_k = TG_Tensor(self.w_k_np, requires_grad=True)
        tg_model.b_k = TG_Tensor(self.b_k_np, requires_grad=True)
        tg_model.w_v = TG_Tensor(self.w_v_np, requires_grad=True)
        tg_model.b_v = TG_Tensor(self.b_v_np, requires_grad=True)
        tg_model.w_o = TG_Tensor(self.w_o_np, requires_grad=True)
        tg_model.b_o = TG_Tensor(self.b_o_np, requires_grad=True)
        
        # 2. Forward execution
        out_np = np_model.forward(self.Q_np, self.K_np, self.V_np)
        
        Q_pt = torch.from_numpy(self.Q_np).requires_grad_(True)
        K_pt = torch.from_numpy(self.K_np).requires_grad_(True)
        V_pt = torch.from_numpy(self.V_np).requires_grad_(True)
        out_pt = pt_model(Q_pt, K_pt, V_pt)
        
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
        
        dw_q_pt = pt_model.q_proj.weight.grad
        db_q_pt = pt_model.q_proj.bias.grad
        dw_k_pt = pt_model.k_proj.weight.grad
        db_k_pt = pt_model.k_proj.bias.grad
        dw_v_pt = pt_model.v_proj.weight.grad
        db_v_pt = pt_model.v_proj.bias.grad
        dw_o_pt = pt_model.out_proj.weight.grad
        db_o_pt = pt_model.out_proj.bias.grad
        
        assert dq_pt is not None
        assert dk_pt is not None
        assert dv_pt is not None
        assert dw_q_pt is not None
        assert db_q_pt is not None
        assert dw_k_pt is not None
        assert db_k_pt is not None
        assert dw_v_pt is not None
        assert db_v_pt is not None
        assert dw_o_pt is not None
        assert db_o_pt is not None
        
        out_tg.backward(TG_Tensor(dout_np))
        dq_tg = Q_tg.grad
        dk_tg = K_tg.grad
        dv_tg = V_tg.grad
        
        dw_q_tg = tg_model.w_q.grad
        db_q_tg = tg_model.b_q.grad
        dw_k_tg = tg_model.w_k.grad
        db_k_tg = tg_model.b_k.grad
        dw_v_tg = tg_model.w_v.grad
        db_v_tg = tg_model.b_v.grad
        dw_o_tg = tg_model.w_o.grad
        db_o_tg = tg_model.b_o.grad
        
        assert dq_tg is not None
        assert dk_tg is not None
        assert dv_tg is not None
        assert dw_q_tg is not None
        assert db_q_tg is not None
        assert dw_k_tg is not None
        assert db_k_tg is not None
        assert dw_v_tg is not None
        assert db_v_tg is not None
        assert dw_o_tg is not None
        assert db_o_tg is not None
        
        # 4. Assertions
        # Forward pass output
        assert_parity(out_np, out_pt, name="MHA Forward (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(out_np, out_tg, name="MHA Forward (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        
        # Backward gradients: dq, dk, dv
        assert_parity(dq_np, dq_pt, name="MHA dQ (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(dk_np, dk_pt, name="MHA dK (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(dv_np, dv_pt, name="MHA dV (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        
        assert_parity(dq_np, dq_tg, name="MHA dQ (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(dk_np, dk_tg, name="MHA dK (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(dv_np, dv_tg, name="MHA dV (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        
        # Backward gradients: weights (PyTorch transposes weights)
        assert_parity(np_model.dw_q, dw_q_pt.numpy().T, name="MHA dw_q (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.db_q, db_q_pt, name="MHA db_q (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.dw_k, dw_k_pt.numpy().T, name="MHA dw_k (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.db_k, db_k_pt, name="MHA db_k (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.dw_v, dw_v_pt.numpy().T, name="MHA dw_v (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.db_v, db_v_pt, name="MHA db_v (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.dw_o, dw_o_pt.numpy().T, name="MHA dw_o (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.db_o, db_o_pt, name="MHA db_o (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        
        assert_parity(np_model.dw_q, dw_q_tg, name="MHA dw_q (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.db_q, db_q_tg, name="MHA db_q (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.dw_k, dw_k_tg, name="MHA dw_k (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.db_k, db_k_tg, name="MHA db_k (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.dw_v, dw_v_tg, name="MHA dw_v (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.db_v, db_v_tg, name="MHA db_v (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.dw_o, dw_o_tg, name="MHA dw_o (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.db_o, db_o_tg, name="MHA db_o (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        
        # 5. TF (if available)
        if HAS_TF and TFMultiHeadAttention is not None:
            tf_model = TFMultiHeadAttention(self.embed_dim, self.num_heads)
            tf_model.q_proj.kernel.assign(self.w_q_np)
            tf_model.q_proj.bias.assign(self.b_q_np)
            tf_model.k_proj.kernel.assign(self.w_k_np)
            tf_model.k_proj.bias.assign(self.b_k_np)
            tf_model.v_proj.kernel.assign(self.w_v_np)
            tf_model.v_proj.bias.assign(self.b_v_np)
            tf_model.out_proj.kernel.assign(self.w_o_np)
            tf_model.out_proj.bias.assign(self.b_o_np)
            
            Q_tf = tf.Variable(self.Q_np)
            K_tf = tf.Variable(self.K_np)
            V_tf = tf.Variable(self.V_np)
            with tf.GradientTape() as tape:
                out_tf = tf_model.forward(Q_tf, K_tf, V_tf)
            
            assert_parity(out_np, out_tf, name="MHA Forward (NumPy vs TF)")

if __name__ == "__main__":
    unittest.main()
