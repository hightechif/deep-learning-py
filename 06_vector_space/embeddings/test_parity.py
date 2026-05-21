import unittest
import numpy as np
import torch
import sys
import os

# Add root directory to path to import testing_utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from testing_utils import assert_parity, HAS_TF, tf

# Import Implementations
from numpy_impl import NumPyEmbedding
from pytorch_impl import PyTorchEmbedding
from tinygrad_impl import TinyGradEmbedding

if HAS_TF:
    from tf_impl import TFEmbedding
else:
    TFEmbedding = None  # type: ignore

class TestEmbeddingParity(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(42)
        torch.manual_seed(42)
        
        self.batch_size = 2
        self.seq_len = 3
        self.vocab_size = 10
        self.embedding_dim = 6
        
        # Generate random discrete input token indices
        self.X_np = np.random.randint(0, self.vocab_size, size=(self.batch_size, self.seq_len))
        
        # Generate identical weights
        self.w_np = np.random.randn(self.vocab_size, self.embedding_dim).astype(np.float32)
        
    def test_embedding_parity(self) -> None:
        """
        Verify forward predictions and backward gradients match perfectly across frameworks.
        """
        # 1. Initialize models
        np_emb = NumPyEmbedding(self.vocab_size, self.embedding_dim)
        np_emb.weight = self.w_np.copy()
        
        pt_emb = PyTorchEmbedding(self.vocab_size, self.embedding_dim)
        with torch.no_grad():
            pt_emb.emb.weight.copy_(torch.from_numpy(self.w_np))
            
        from tinygrad import Tensor as TG_Tensor
        tg_emb = TinyGradEmbedding(self.vocab_size, self.embedding_dim)
        tg_emb.emb.weight.assign(TG_Tensor(self.w_np))
        
        # 2. Forward execution
        out_np = np_emb.forward(self.X_np)
        
        X_pt = torch.from_numpy(self.X_np)
        out_pt = pt_emb(X_pt)
        
        X_tg = TG_Tensor(self.X_np)
        out_tg = tg_emb.forward(X_tg)
        
        # Generate downstream gradient
        dout_np = np.random.randn(*out_np.shape).astype(np.float32)
        
        # 3. Backward execution (run before assertions for TinyGrad tape stability)
        np_emb.backward(dout_np)
        dw_np = np_emb.dw
        
        out_pt.backward(torch.from_numpy(dout_np))
        dw_pt = pt_emb.emb.weight.grad
        assert dw_pt is not None
        
        out_tg.backward(TG_Tensor(dout_np))
        dw_tg = tg_emb.emb.weight.grad
        assert dw_tg is not None
        
        # 4. Assertions
        # Forward pass output
        assert_parity(out_np, out_pt, name="Embedding Forward (NumPy vs PyTorch)")
        assert_parity(out_np, out_tg, name="Embedding Forward (NumPy vs TinyGrad)", rtol=1e-4)
        
        # Backward gradients: weights
        assert_parity(dw_np, dw_pt, name="Embedding dw (NumPy vs PyTorch)")
        assert_parity(dw_np, dw_tg, name="Embedding dw (NumPy vs TinyGrad)", rtol=1e-4)
        
        # 5. TF (if available)
        if HAS_TF and TFEmbedding is not None:
            tf_emb = TFEmbedding(self.vocab_size, self.embedding_dim)
            tf_emb.emb.embeddings.assign(self.w_np)
            
            X_tf = tf.Variable(self.X_np)
            with tf.GradientTape() as tape:
                out_tf = tf_emb.forward(X_tf)
            
            assert_parity(out_np, out_tf, name="Embedding Forward (NumPy vs TF)")

if __name__ == "__main__":
    unittest.main()
