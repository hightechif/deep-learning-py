import unittest
import numpy as np
import torch
import sys
import os

# Add root directory to path to import testing_utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from testing_utils import assert_parity, HAS_TF, tf

# Import Implementations
from numpy_impl import NumPyMSELoss, NumPyCrossEntropyLoss
from pytorch_impl import PyTorchMSELoss, PyTorchCrossEntropyLoss, compute_pytorch_loss_grad
from tinygrad_impl import TinyGradMSELoss, TinyGradCrossEntropyLoss, compute_tinygrad_loss_grad

if HAS_TF:
    from tf_impl import TFMSELoss, TFCrossEntropyLoss, compute_tf_loss_grad
else:
    TFMSELoss, TFCrossEntropyLoss, compute_tf_loss_grad = None, None, None  # type: ignore

class TestLossesParity(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(42)
        torch.manual_seed(42)
        
        self.shape = (4, 3)  # Batch size 4, 3 classes
        
        # Random predictions (usually probability distributions post-softmax, so let's make them positive and sum to 1)
        logits = np.random.randn(*self.shape).astype(np.float32)
        exp_logits = np.exp(logits)
        self.y_pred_np = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
        
        # One-hot encoded ground truth target
        self.y_true_np = np.zeros(self.shape, dtype=np.float32)
        for i in range(self.shape[0]):
            idx = np.random.randint(0, self.shape[1])
            self.y_true_np[i, idx] = 1.0
            
    def test_mse_loss_parity(self) -> None:
        """
        Verify forward and backward parity for Mean Squared Error Loss.
        """
        # NumPy
        np_loss_fn = NumPyMSELoss()
        loss_np = np_loss_fn.forward(self.y_pred_np, self.y_true_np)
        grad_np = np_loss_fn.backward()
        
        # PyTorch
        y_pred_pt = torch.from_numpy(self.y_pred_np)
        y_true_pt = torch.from_numpy(self.y_true_np)
        pt_loss_fn = PyTorchMSELoss()
        loss_pt = pt_loss_fn.forward(y_pred_pt, y_true_pt)
        grad_pt = compute_pytorch_loss_grad(pt_loss_fn, y_pred_pt, y_true_pt)
        
        # TinyGrad
        from tinygrad import Tensor as TG_Tensor
        y_pred_tg = TG_Tensor(self.y_pred_np)
        y_true_tg = TG_Tensor(self.y_true_np)
        tg_loss_fn = TinyGradMSELoss()
        loss_tg = tg_loss_fn.forward(y_pred_tg, y_true_tg)
        grad_tg = compute_tinygrad_loss_grad(TinyGradMSELoss, y_pred_tg, y_true_tg)
        
        # Asserts
        self.assertAlmostEqual(loss_np, float(loss_pt.item()), places=6)
        self.assertAlmostEqual(loss_np, float(loss_tg.numpy()), places=6)
        assert_parity(grad_np, grad_pt, name="MSE Loss Gradient (NumPy vs PyTorch)")
        assert_parity(grad_np, grad_tg, name="MSE Loss Gradient (NumPy vs TinyGrad)")
        
        # TF (if available)
        if HAS_TF and TFMSELoss is not None:
            loss_tf = TFMSELoss().forward(self.y_pred_np, self.y_true_np)
            grad_tf = compute_tf_loss_grad(TFMSELoss, self.y_pred_np, self.y_true_np)
            self.assertAlmostEqual(loss_np, float(loss_tf.numpy()), places=6)
            assert_parity(grad_np, grad_tf, name="MSE Loss Gradient (NumPy vs TF)")
            
    def test_cross_entropy_loss_parity(self) -> None:
        """
        Verify forward and backward parity for Categorical Cross Entropy Loss.
        """
        # NumPy
        np_loss_fn = NumPyCrossEntropyLoss()
        loss_np = np_loss_fn.forward(self.y_pred_np, self.y_true_np)
        grad_np = np_loss_fn.backward()
        
        # PyTorch
        y_pred_pt = torch.from_numpy(self.y_pred_np)
        y_true_pt = torch.from_numpy(self.y_true_np)
        pt_loss_fn = PyTorchCrossEntropyLoss()
        loss_pt = pt_loss_fn.forward(y_pred_pt, y_true_pt)
        grad_pt = compute_pytorch_loss_grad(pt_loss_fn, y_pred_pt, y_true_pt)
        
        # TinyGrad
        from tinygrad import Tensor as TG_Tensor
        y_pred_tg = TG_Tensor(self.y_pred_np)
        y_true_tg = TG_Tensor(self.y_true_np)
        tg_loss_fn = TinyGradCrossEntropyLoss()
        loss_tg = tg_loss_fn.forward(y_pred_tg, y_true_tg)
        grad_tg = compute_tinygrad_loss_grad(TinyGradCrossEntropyLoss, y_pred_tg, y_true_tg)
        
        # Asserts
        self.assertAlmostEqual(loss_np, float(loss_pt.item()), places=6)
        self.assertAlmostEqual(loss_np, float(loss_tg.numpy()), places=6)
        assert_parity(grad_np, grad_pt, name="CE Loss Gradient (NumPy vs PyTorch)")
        assert_parity(grad_np, grad_tg, name="CE Loss Gradient (NumPy vs TinyGrad)")
        
        # TF (if available)
        if HAS_TF and TFCrossEntropyLoss is not None:
            loss_tf = TFCrossEntropyLoss().forward(self.y_pred_np, self.y_true_np)
            grad_tf = compute_tf_loss_grad(TFCrossEntropyLoss, self.y_pred_np, self.y_true_np)
            self.assertAlmostEqual(loss_np, float(loss_tf.numpy()), places=6)
            assert_parity(grad_np, grad_tf, name="CE Loss Gradient (NumPy vs TF)")

if __name__ == "__main__":
    unittest.main()
