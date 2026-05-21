import unittest
import numpy as np
import torch
import sys
import os

# Add root directory to path to import testing_utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from testing_utils import assert_parity, HAS_TF, tf

# Import Implementations
from numpy_impl import NumPySGDMomentum, NumPyAdam
from pytorch_impl import PyTorchSGDMomentum, PyTorchAdam
from tinygrad_impl import TinyGradSGDMomentum, TinyGradAdam

if HAS_TF:
    from tf_impl import TFSGDMomentum, TFAdam
else:
    TFSGDMomentum, TFAdam = None, None  # type: ignore

class TestOptimizersParity(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(42)
        
        self.shape = (3, 4)
        self.w_init = np.random.randn(*self.shape).astype(np.float32)
        
        # Gradients for step 1 and step 2
        self.grad1 = np.random.randn(*self.shape).astype(np.float32)
        self.grad2 = np.random.randn(*self.shape).astype(np.float32)
        
    def test_sgd_momentum_parity(self) -> None:
        """
        Verify that SGD with Momentum steps match exactly across frameworks.
        """
        lr = 0.05
        momentum = 0.85
        
        # NumPy
        np_opt = NumPySGDMomentum(lr=lr, momentum=momentum)
        w_np = self.w_init.copy()
        w_np = np_opt.step("w", w_np, self.grad1)
        w_np = np_opt.step("w", w_np, self.grad2)
        
        # PyTorch
        pt_w_init = torch.from_numpy(self.w_init)
        pt_opt = PyTorchSGDMomentum(pt_w_init, lr=lr, momentum=momentum)
        w_pt = pt_opt.step(torch.from_numpy(self.grad1))
        w_pt = pt_opt.step(torch.from_numpy(self.grad2))
        
        # TinyGrad
        from tinygrad import Tensor as TG_Tensor
        tg_w_init = TG_Tensor(self.w_init)
        tg_opt = TinyGradSGDMomentum(tg_w_init, lr=lr, momentum=momentum)
        w_tg = tg_opt.step(TG_Tensor(self.grad1))
        w_tg = tg_opt.step(TG_Tensor(self.grad2))
        
        # Asserts
        assert_parity(w_np, w_pt, name="SGD Momentum Step 2 (NumPy vs PyTorch)")
        assert_parity(w_np, w_tg, name="SGD Momentum Step 2 (NumPy vs TinyGrad)", rtol=1e-4)
        
        # TF (if available)
        if HAS_TF and TFSGDMomentum is not None:
            tf_opt = TFSGDMomentum(self.w_init, lr=lr, momentum=momentum)
            w_tf = tf_opt.step(self.grad1)
            w_tf = tf_opt.step(self.grad2)
            assert_parity(w_np, w_tf, name="SGD Momentum Step 2 (NumPy vs TF)")

    def test_adam_parity(self) -> None:
        """
        Verify that Adam steps match exactly across frameworks.
        """
        lr = 0.01
        beta1 = 0.9
        beta2 = 0.99
        eps = 1e-8
        
        # NumPy
        np_opt = NumPyAdam(lr=lr, beta1=beta1, beta2=beta2, eps=eps)
        w_np = self.w_init.copy()
        w_np = np_opt.step("w", w_np, self.grad1)
        w_np = np_opt.step("w", w_np, self.grad2)
        
        # PyTorch
        pt_w_init = torch.from_numpy(self.w_init)
        pt_opt = PyTorchAdam(pt_w_init, lr=lr, beta1=beta1, beta2=beta2, eps=eps)
        w_pt = pt_opt.step(torch.from_numpy(self.grad1))
        w_pt = pt_opt.step(torch.from_numpy(self.grad2))
        
        # TinyGrad
        from tinygrad import Tensor as TG_Tensor
        tg_w_init = TG_Tensor(self.w_init)
        tg_opt = TinyGradAdam(tg_w_init, lr=lr, beta1=beta1, beta2=beta2, eps=eps)
        w_tg = tg_opt.step(TG_Tensor(self.grad1))
        w_tg = tg_opt.step(TG_Tensor(self.grad2))
        
        # Asserts
        # Note: Adam has potential differences in float precision accumulation, so we use rtol=1e-4
        assert_parity(w_np, w_pt, name="Adam Step 2 (NumPy vs PyTorch)", rtol=1e-4)
        assert_parity(w_np, w_tg, name="Adam Step 2 (NumPy vs TinyGrad)", rtol=1e-3)
        
        # TF (if available)
        if HAS_TF and TFAdam is not None:
            tf_opt = TFAdam(self.w_init, lr=lr, beta1=beta1, beta2=beta2, eps=eps)
            w_tf = tf_opt.step(self.grad1)
            w_tf = tf_opt.step(self.grad2)
            assert_parity(w_np, w_tf, name="Adam Step 2 (NumPy vs TF)", rtol=1e-4)

if __name__ == "__main__":
    unittest.main()
