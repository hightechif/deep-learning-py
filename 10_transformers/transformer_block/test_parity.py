import unittest
import numpy as np
import torch
import sys
import os

# Add root directory to path to import testing_utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from testing_utils import assert_parity, HAS_TF, tf

# Import Implementations
from numpy_impl import NumPyTransformerBlock
from pytorch_impl import PyTorchTransformerBlock
from tinygrad_impl import TinyGradTransformerBlock

if HAS_TF:
    from tf_impl import TFTransformerBlock
else:
    TFTransformerBlock = None  # type: ignore

class TestTransformerBlockParity(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(42)
        torch.manual_seed(42)
        
        self.batch_size = 2
        self.seq_len = 3
        self.embed_dim = 6
        self.num_heads = 2
        self.dim_feedforward = 8
        
        # Generate random input
        self.X_np = np.random.randn(self.batch_size, self.seq_len, self.embed_dim).astype(np.float32)
        
        # Generate identical weights and biases for self-attention
        self.w_q_np = np.random.randn(self.embed_dim, self.embed_dim).astype(np.float32)
        self.b_q_np = np.random.randn(self.embed_dim).astype(np.float32)
        self.w_k_np = np.random.randn(self.embed_dim, self.embed_dim).astype(np.float32)
        self.b_k_np = np.random.randn(self.embed_dim).astype(np.float32)
        self.w_v_np = np.random.randn(self.embed_dim, self.embed_dim).astype(np.float32)
        self.b_v_np = np.random.randn(self.embed_dim).astype(np.float32)
        self.w_o_np = np.random.randn(self.embed_dim, self.embed_dim).astype(np.float32)
        self.b_o_np = np.random.randn(self.embed_dim).astype(np.float32)
        
        # LayerNorm parameters
        self.ln1_gamma_np = np.random.randn(self.embed_dim).astype(np.float32)
        self.ln1_beta_np = np.random.randn(self.embed_dim).astype(np.float32)
        self.ln2_gamma_np = np.random.randn(self.embed_dim).astype(np.float32)
        self.ln2_beta_np = np.random.randn(self.embed_dim).astype(np.float32)
        
        # MLP weights
        self.w1_np = np.random.randn(self.embed_dim, self.dim_feedforward).astype(np.float32)
        self.b1_np = np.random.randn(self.dim_feedforward).astype(np.float32)
        self.w2_np = np.random.randn(self.dim_feedforward, self.embed_dim).astype(np.float32)
        self.b2_np = np.random.randn(self.embed_dim).astype(np.float32)
        
    def test_transformer_block_parity(self) -> None:
        """
        Verify forward predictions and backward gradients match perfectly across frameworks.
        """
        # 1. Initialize models
        np_model = NumPyTransformerBlock(self.embed_dim, self.num_heads, self.dim_feedforward)
        # Set attention weights
        np_model.mha.w_q = self.w_q_np.copy()
        np_model.mha.b_q = self.b_q_np.copy()
        np_model.mha.w_k = self.w_k_np.copy()
        np_model.mha.b_k = self.b_k_np.copy()
        np_model.mha.w_v = self.w_v_np.copy()
        np_model.mha.b_v = self.b_v_np.copy()
        np_model.mha.w_o = self.w_o_np.copy()
        np_model.mha.b_o = self.b_o_np.copy()
        # Set LayerNorm weights
        np_model.ln1.gamma = self.ln1_gamma_np.copy()
        np_model.ln1.beta = self.ln1_beta_np.copy()
        np_model.ln2.gamma = self.ln2_gamma_np.copy()
        np_model.ln2.beta = self.ln2_beta_np.copy()
        # Set MLP weights
        np_model.w1 = self.w1_np.copy()
        np_model.b1 = self.b1_np.copy()
        np_model.w2 = self.w2_np.copy()
        np_model.b2 = self.b2_np.copy()
        
        pt_model = PyTorchTransformerBlock(self.embed_dim, self.num_heads, self.dim_feedforward)
        with torch.no_grad():
            pt_model.mha.q_proj.weight.copy_(torch.from_numpy(self.w_q_np.T))
            pt_model.mha.q_proj.bias.copy_(torch.from_numpy(self.b_q_np))
            pt_model.mha.k_proj.weight.copy_(torch.from_numpy(self.w_k_np.T))
            pt_model.mha.k_proj.bias.copy_(torch.from_numpy(self.b_k_np))
            pt_model.mha.v_proj.weight.copy_(torch.from_numpy(self.w_v_np.T))
            pt_model.mha.v_proj.bias.copy_(torch.from_numpy(self.b_v_np))
            pt_model.mha.out_proj.weight.copy_(torch.from_numpy(self.w_o_np.T))
            pt_model.mha.out_proj.bias.copy_(torch.from_numpy(self.b_o_np))
            
            pt_model.ln1.weight.copy_(torch.from_numpy(self.ln1_gamma_np))
            pt_model.ln1.bias.copy_(torch.from_numpy(self.ln1_beta_np))
            pt_model.ln2.weight.copy_(torch.from_numpy(self.ln2_gamma_np))
            pt_model.ln2.bias.copy_(torch.from_numpy(self.ln2_beta_np))
            
            pt_model.linear1.weight.copy_(torch.from_numpy(self.w1_np.T))
            pt_model.linear1.bias.copy_(torch.from_numpy(self.b1_np))
            pt_model.linear2.weight.copy_(torch.from_numpy(self.w2_np.T))
            pt_model.linear2.bias.copy_(torch.from_numpy(self.b2_np))
            
        from tinygrad import Tensor as TG_Tensor
        tg_model = TinyGradTransformerBlock(self.embed_dim, self.num_heads, self.dim_feedforward)
        tg_model.mha.w_q = TG_Tensor(self.w_q_np, requires_grad=True)
        tg_model.mha.b_q = TG_Tensor(self.b_q_np, requires_grad=True)
        tg_model.mha.w_k = TG_Tensor(self.w_k_np, requires_grad=True)
        tg_model.mha.b_k = TG_Tensor(self.b_k_np, requires_grad=True)
        tg_model.mha.w_v = TG_Tensor(self.w_v_np, requires_grad=True)
        tg_model.mha.b_v = TG_Tensor(self.b_v_np, requires_grad=True)
        tg_model.mha.w_o = TG_Tensor(self.w_o_np, requires_grad=True)
        tg_model.mha.b_o = TG_Tensor(self.b_o_np, requires_grad=True)
        
        tg_model.ln1.gamma = TG_Tensor(self.ln1_gamma_np, requires_grad=True)
        tg_model.ln1.beta = TG_Tensor(self.ln1_beta_np, requires_grad=True)
        tg_model.ln2.gamma = TG_Tensor(self.ln2_gamma_np, requires_grad=True)
        tg_model.ln2.beta = TG_Tensor(self.ln2_beta_np, requires_grad=True)
        
        tg_model.w1 = TG_Tensor(self.w1_np, requires_grad=True)
        tg_model.b1 = TG_Tensor(self.b1_np, requires_grad=True)
        tg_model.w2 = TG_Tensor(self.w2_np, requires_grad=True)
        tg_model.b2 = TG_Tensor(self.b2_np, requires_grad=True)
        
        # 2. Forward execution
        out_np = np_model.forward(self.X_np)
        
        X_pt = torch.from_numpy(self.X_np).requires_grad_(True)
        out_pt = pt_model(X_pt)
        
        X_tg = TG_Tensor(self.X_np, requires_grad=True)
        out_tg = tg_model.forward(X_tg)
        
        # Generate downstream gradient
        dout_np = np.random.randn(*out_np.shape).astype(np.float32)
        
        # 3. Backward execution (run before assertions for TinyGrad tape stability)
        dx_np = np_model.backward(dout_np)
        
        out_pt.backward(torch.from_numpy(dout_np))
        dx_pt = X_pt.grad
        
        out_tg.backward(TG_Tensor(dout_np))
        dx_tg = X_tg.grad
        
        # 4. Assertions
        # Forward pass output (use rtol=1e-4, atol=1e-5 to accommodate multi-layer float variance)
        assert_parity(out_np, out_pt, name="Block Forward (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(out_np, out_tg, name="Block Forward (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        
        # Backward gradients: dx
        assert_parity(dx_np, dx_pt, name="Block dX (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(dx_np, dx_tg, name="Block dX (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        
        # Backward gradients: MLP weights
        assert_parity(np_model.dw1, pt_model.linear1.weight.grad.numpy().T, name="Block dw1 (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.db1, pt_model.linear1.bias.grad.numpy(), name="Block db1 (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.dw2, pt_model.linear2.weight.grad.numpy().T, name="Block dw2 (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.db2, pt_model.linear2.bias.grad.numpy(), name="Block db2 (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        
        assert_parity(np_model.dw1, tg_model.w1.grad, name="Block dw1 (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.db1, tg_model.b1.grad, name="Block db1 (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.dw2, tg_model.w2.grad, name="Block dw2 (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.db2, tg_model.b2.grad, name="Block db2 (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        
        # Backward gradients: LayerNorm weights
        assert_parity(np_model.ln1.dgamma, pt_model.ln1.weight.grad.numpy(), name="Block LN1 dgamma (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.ln1.dbeta, pt_model.ln1.bias.grad.numpy(), name="Block LN1 dbeta (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.ln2.dgamma, pt_model.ln2.weight.grad.numpy(), name="Block LN2 dgamma (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.ln2.dbeta, pt_model.ln2.bias.grad.numpy(), name="Block LN2 dbeta (NumPy vs PyTorch)", rtol=1e-4, atol=1e-5)
        
        assert_parity(np_model.ln1.dgamma, tg_model.ln1.gamma.grad, name="Block LN1 dgamma (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.ln1.dbeta, tg_model.ln1.beta.grad, name="Block LN1 dbeta (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.ln2.dgamma, tg_model.ln2.gamma.grad, name="Block LN2 dgamma (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        assert_parity(np_model.ln2.dbeta, tg_model.ln2.beta.grad, name="Block LN2 dbeta (NumPy vs TinyGrad)", rtol=1e-4, atol=1e-5)
        
        # 5. TF (if available)
        if HAS_TF and TFTransformerBlock is not None:
            tf_model = TFTransformerBlock(self.embed_dim, self.num_heads, self.dim_feedforward)
            # Set weights
            tf_model.mha.q_proj.kernel.assign(self.w_q_np)
            tf_model.mha.q_proj.bias.assign(self.b_q_np)
            tf_model.mha.k_proj.kernel.assign(self.w_k_np)
            tf_model.mha.k_proj.bias.assign(self.b_k_np)
            tf_model.mha.v_proj.kernel.assign(self.w_v_np)
            tf_model.mha.v_proj.bias.assign(self.b_v_np)
            tf_model.mha.out_proj.kernel.assign(self.w_o_np)
            tf_model.mha.out_proj.bias.assign(self.b_o_np)
            
            tf_model.ln1.gamma.assign(self.ln1_gamma_np)
            tf_model.ln1.beta.assign(self.ln1_beta_np)
            tf_model.ln2.gamma.assign(self.ln2_gamma_np)
            tf_model.ln2.beta.assign(self.ln2_beta_np)
            
            tf_model.linear1.kernel.assign(self.w1_np)
            tf_model.linear1.bias.assign(self.b1_np)
            tf_model.linear2.kernel.assign(self.w2_np)
            tf_model.linear2.bias.assign(self.b2_np)
            
            X_tf = tf.Variable(self.X_np)
            with tf.GradientTape() as tape:
                out_tf = tf_model.forward(X_tf)
                
            assert_parity(out_np, out_tf, name="Block Forward (NumPy vs TF)", rtol=1e-4, atol=1e-5)

if __name__ == "__main__":
    unittest.main()
