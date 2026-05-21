import unittest
import numpy as np
import torch
import sys
import os

# Add root directory to path to import testing_utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from testing_utils import assert_parity, HAS_TF, tf

# Import Implementations
from numpy_impl import NumPyPositionalEncoding
from pytorch_impl import PyTorchPositionalEncoding
from tinygrad_impl import TinyGradPositionalEncoding

if HAS_TF:
    from tf_impl import TFPositionalEncoding
else:
    TFPositionalEncoding = None  # type: ignore

class TestPositionalEncodingParity(unittest.TestCase):
    def setUp(self) -> None:
        self.batch_size = 2
        self.seq_len = 5
        self.d_model = 8
        self.X_np = np.random.randn(self.batch_size, self.seq_len, self.d_model).astype(np.float32)
        
    def test_pe_parity(self) -> None:
        # Initialize
        np_model = NumPyPositionalEncoding(self.seq_len, self.d_model)
        pt_model = PyTorchPositionalEncoding(self.seq_len, self.d_model)
        
        from tinygrad import Tensor as TG_Tensor
        tg_model = TinyGradPositionalEncoding(self.seq_len, self.d_model)
        
        # Forward
        out_np = np_model.forward(self.X_np)
        
        X_pt = torch.from_numpy(self.X_np)
        out_pt = pt_model(X_pt)
        
        X_tg = TG_Tensor(self.X_np)
        out_tg = tg_model.forward(X_tg)
        
        # Parity
        assert_parity(out_np, out_pt, name="PE (NumPy vs PyTorch)")
        assert_parity(out_np, out_tg, name="PE (NumPy vs TinyGrad)")
        
        if HAS_TF and TFPositionalEncoding is not None:
            tf_model = TFPositionalEncoding(self.seq_len, self.d_model)
            X_tf = tf.Variable(self.X_np)
            out_tf = tf_model.forward(X_tf)
            assert_parity(out_np, out_tf, name="PE (NumPy vs TF)")

if __name__ == "__main__":
    unittest.main()
