import unittest
import numpy as np
import torch
import sys
import os

# Add root directory to path to import testing_utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from testing_utils import assert_parity, HAS_TF, tf

# Import Implementations
from numpy_impl import NumPyDropout, NumPyBatchNorm1d
from pytorch_impl import PyTorchDropout, PyTorchBatchNorm1d
from tinygrad_impl import TinyGradDropout, TinyGradBatchNorm1d

if HAS_TF:
    from tf_impl import TFDropout, TFBatchNorm1d
else:
    TFDropout, TFBatchNorm1d = None, None  # type: ignore

from tinygrad import Tensor as TG_Tensor

class TestRegularizationParity(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(42)
        torch.manual_seed(42)
        
        self.batch_size = 4
        self.num_features = 5
        
        self.X_np = np.random.randn(self.batch_size, self.num_features).astype(np.float32)
        self.dout_np = np.random.randn(self.batch_size, self.num_features).astype(np.float32)
        
    def test_dropout_eval_parity(self) -> None:
        """
        Verify that in evaluation mode, Dropout passes the input through unchanged across all frameworks.
        """
        p = 0.4
        
        # NumPy
        np_dropout = NumPyDropout(p=p)
        np_dropout.mode = "eval"
        out_np = np_dropout.forward(self.X_np)
        
        # PyTorch
        pt_dropout = PyTorchDropout(p=p)
        pt_dropout.eval()
        out_pt = pt_dropout(torch.from_numpy(self.X_np))
        
        # TinyGrad
        tg_dropout = TinyGradDropout(p=p)
        out_tg = tg_dropout.forward(TG_Tensor(self.X_np), training=False)
        
        # Asserts
        assert_parity(out_np, self.X_np, name="NumPy Dropout Eval Passthrough")
        assert_parity(out_pt, self.X_np, name="PyTorch Dropout Eval Passthrough")
        assert_parity(out_tg, self.X_np, name="TinyGrad Dropout Eval Passthrough")

    def test_batchnorm_training_parity(self) -> None:
        """
        Verify that in training mode, BatchNorm forward and backward matches perfectly.
        """
        eps = 1e-5
        momentum = 0.1
        
        # 1. Initialize models
        np_bn = NumPyBatchNorm1d(self.num_features, eps=eps, momentum=momentum)
        pt_bn = PyTorchBatchNorm1d(self.num_features, eps=eps, momentum=momentum)
        tg_bn = TinyGradBatchNorm1d(self.num_features, eps=eps, momentum=momentum)
        
        # 2. Forward pass
        out_np = np_bn.forward(self.X_np)
        
        X_pt = torch.from_numpy(self.X_np).requires_grad_(True)
        out_pt = pt_bn(X_pt)
        
        X_tg = TG_Tensor(self.X_np, requires_grad=True)
        out_tg = tg_bn.forward(X_tg, training=True)
        
        # 3. Backward pass (run before assertions so TinyGrad graph evaluation doesn't wipe gradients)
        # NumPy backward
        dx_np = np_bn.backward(self.dout_np)
        
        # PyTorch backward
        out_pt.backward(torch.from_numpy(self.dout_np))
        dx_pt = X_pt.grad
        assert dx_pt is not None
        
        # TinyGrad backward
        out_tg.backward(TG_Tensor(self.dout_np))
        dx_tg = X_tg.grad
        assert dx_tg is not None
        
        # 4. Assert forward parity
        assert_parity(out_np, out_pt, name="BatchNorm Training Forward (NumPy vs PyTorch)")
        assert_parity(out_np, out_tg, name="BatchNorm Training Forward (NumPy vs TinyGrad)", rtol=1e-4)
        
        # 5. Assert backward parity
        assert_parity(dx_np, dx_pt, name="BatchNorm Training Backward dx (NumPy vs PyTorch)")
        assert_parity(dx_np, dx_tg, name="BatchNorm Training Backward dx (NumPy vs TinyGrad)", rtol=1e-4)
        
        # Assert learned parameter gradients parity
        assert_parity(np_bn.dgamma, pt_bn.bn.weight.grad, name="BatchNorm dgamma (NumPy vs PyTorch)")
        assert_parity(np_bn.dbeta, pt_bn.bn.bias.grad, name="BatchNorm dbeta (NumPy vs PyTorch)")
        
        assert_parity(np_bn.dgamma, tg_bn.bn.weight.grad, name="BatchNorm dgamma (NumPy vs TinyGrad)", rtol=1e-4)
        assert_parity(np_bn.dbeta, tg_bn.bn.bias.grad, name="BatchNorm dbeta (NumPy vs TinyGrad)", rtol=1e-4)

    def test_batchnorm_eval_parity(self) -> None:
        """
        Verify that in evaluation mode, BatchNorm normalization matches perfectly using updated running statistics.
        """
        eps = 1e-5
        momentum = 0.1
        
        # Initialize
        np_bn = NumPyBatchNorm1d(self.num_features, eps=eps, momentum=momentum)
        pt_bn = PyTorchBatchNorm1d(self.num_features, eps=eps, momentum=momentum)
        tg_bn = TinyGradBatchNorm1d(self.num_features, eps=eps, momentum=momentum)
        
        # Train on multiple batches to update running stats
        for _ in range(3):
            batch = np.random.randn(self.batch_size, self.num_features).astype(np.float32)
            
            # NumPy update
            np_bn.mode = "train"
            _ = np_bn.forward(batch)
            
            # PyTorch update
            pt_bn.train()
            _ = pt_bn(torch.from_numpy(batch))
            
            # TinyGrad update
            _ = tg_bn.forward(TG_Tensor(batch), training=True)
            
        # Put in evaluation mode
        np_bn.mode = "eval"
        pt_bn.eval()
        
        # Test on a new batch
        test_batch = np.random.randn(self.batch_size, self.num_features).astype(np.float32)
        
        out_np = np_bn.forward(test_batch)
        out_pt = pt_bn(torch.from_numpy(test_batch))
        out_tg = tg_bn.forward(TG_Tensor(test_batch), training=False)
        
        # Assert evaluation parity
        assert_parity(out_np, out_pt, name="BatchNorm Eval Forward (NumPy vs PyTorch)")
        assert_parity(out_np, out_tg, name="BatchNorm Eval Forward (NumPy vs TinyGrad)", rtol=1e-4)

if __name__ == "__main__":
    unittest.main()
