import unittest
import numpy as np
import torch
import sys
import os

# Add root directory to path to import testing_utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from testing_utils import assert_parity, HAS_TF, tf

# Import Implementations
from numpy_impl import NumPyReLU, NumPySigmoid, NumPySoftmax
from pytorch_impl import PyTorchReLU, PyTorchSigmoid, PyTorchSoftmax, compute_pytorch_activation_grad
from tinygrad_impl import TinyGradReLU, TinyGradSigmoid, TinyGradSoftmax, compute_tinygrad_activation_grad

if HAS_TF:
    from tf_impl import TFReLU, TFSigmoid, TFSoftmax, compute_tf_activation_grad
else:
    TFReLU, TFSigmoid, TFSoftmax, compute_tf_activation_grad = None, None, None, None  # type: ignore

class TestActivationsParity(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(42)
        torch.manual_seed(42)
        
        # Test input shape: (batch_size, num_features)
        self.shape = (4, 5)
        self.X_np = np.random.randn(*self.shape).astype(np.float32)
        self.dout_np = np.random.randn(*self.shape).astype(np.float32)
        
    def test_relu_parity(self) -> None:
        """
        Verify forward and backward parity for ReLU activation.
        """
        # NumPy
        np_relu = NumPyReLU()
        out_np = np_relu.forward(self.X_np)
        grad_np = np_relu.backward(self.dout_np)
        
        # PyTorch
        X_pt = torch.from_numpy(self.X_np)
        dout_pt = torch.from_numpy(self.dout_np)
        pt_relu = PyTorchReLU()
        out_pt = pt_relu.forward(X_pt)
        grad_pt = compute_pytorch_activation_grad(pt_relu, X_pt, dout_pt)
        
        # TinyGrad
        from tinygrad import Tensor as TG_Tensor
        X_tg = TG_Tensor(self.X_np)
        dout_tg = TG_Tensor(self.dout_np)
        tg_relu = TinyGradReLU()
        out_tg = tg_relu.forward(X_tg)
        grad_tg = compute_tinygrad_activation_grad(TinyGradReLU, X_tg, dout_tg)
        
        # Asserts
        assert_parity(out_np, out_pt, name="ReLU Forward (NumPy vs PyTorch)")
        assert_parity(out_np, out_tg, name="ReLU Forward (NumPy vs TinyGrad)")
        assert_parity(grad_np, grad_pt, name="ReLU Backward (NumPy vs PyTorch)")
        assert_parity(grad_np, grad_tg, name="ReLU Backward (NumPy vs TinyGrad)")
        
        # TF (if available)
        if HAS_TF and TFReLU is not None:
            out_tf = TFReLU().forward(self.X_np)
            grad_tf = compute_tf_activation_grad(TFReLU, self.X_np, self.dout_np)
            assert_parity(out_np, out_tf, name="ReLU Forward (NumPy vs TF)")
            assert_parity(grad_np, grad_tf, name="ReLU Backward (NumPy vs TF)")

    def test_sigmoid_parity(self) -> None:
        """
        Verify forward and backward parity for Sigmoid activation.
        """
        # NumPy
        np_sigmoid = NumPySigmoid()
        out_np = np_sigmoid.forward(self.X_np)
        grad_np = np_sigmoid.backward(self.dout_np)
        
        # PyTorch
        X_pt = torch.from_numpy(self.X_np)
        dout_pt = torch.from_numpy(self.dout_np)
        pt_sigmoid = PyTorchSigmoid()
        out_pt = pt_sigmoid.forward(X_pt)
        grad_pt = compute_pytorch_activation_grad(pt_sigmoid, X_pt, dout_pt)
        
        # TinyGrad
        from tinygrad import Tensor as TG_Tensor
        X_tg = TG_Tensor(self.X_np)
        dout_tg = TG_Tensor(self.dout_np)
        tg_sigmoid = TinyGradSigmoid()
        out_tg = tg_sigmoid.forward(X_tg)
        grad_tg = compute_tinygrad_activation_grad(TinyGradSigmoid, X_tg, dout_tg)
        
        # Asserts
        assert_parity(out_np, out_pt, name="Sigmoid Forward (NumPy vs PyTorch)")
        assert_parity(out_np, out_tg, name="Sigmoid Forward (NumPy vs TinyGrad)")
        assert_parity(grad_np, grad_pt, name="Sigmoid Backward (NumPy vs PyTorch)")
        assert_parity(grad_np, grad_tg, name="Sigmoid Backward (NumPy vs TinyGrad)")
        
        # TF (if available)
        if HAS_TF and TFSigmoid is not None:
            out_tf = TFSigmoid().forward(self.X_np)
            grad_tf = compute_tf_activation_grad(TFSigmoid, self.X_np, self.dout_np)
            assert_parity(out_np, out_tf, name="Sigmoid Forward (NumPy vs TF)")
            assert_parity(grad_np, grad_tf, name="Sigmoid Backward (NumPy vs TF)")

    def test_softmax_parity(self) -> None:
        """
        Verify forward and backward parity for Softmax activation.
        """
        # NumPy
        np_softmax = NumPySoftmax()
        out_np = np_softmax.forward(self.X_np)
        grad_np = np_softmax.backward(self.dout_np)
        
        # PyTorch
        X_pt = torch.from_numpy(self.X_np)
        dout_pt = torch.from_numpy(self.dout_np)
        pt_softmax = PyTorchSoftmax()
        out_pt = pt_softmax.forward(X_pt)
        grad_pt = compute_pytorch_activation_grad(pt_softmax, X_pt, dout_pt)
        
        # TinyGrad
        from tinygrad import Tensor as TG_Tensor
        X_tg = TG_Tensor(self.X_np)
        dout_tg = TG_Tensor(self.dout_np)
        tg_softmax = TinyGradSoftmax()
        out_tg = tg_softmax.forward(X_tg)
        grad_tg = compute_tinygrad_activation_grad(TinyGradSoftmax, X_tg, dout_tg)
        
        # Asserts
        assert_parity(out_np, out_pt, name="Softmax Forward (NumPy vs PyTorch)")
        assert_parity(out_np, out_tg, name="Softmax Forward (NumPy vs TinyGrad)")
        assert_parity(grad_np, grad_pt, name="Softmax Backward (NumPy vs PyTorch)")
        assert_parity(grad_np, grad_tg, name="Softmax Backward (NumPy vs TinyGrad)", rtol=1e-4)
        
        # TF (if available)
        if HAS_TF and TFSoftmax is not None:
            out_tf = TFSoftmax().forward(self.X_np)
            grad_tf = compute_tf_activation_grad(TFSoftmax, self.X_np, self.dout_np)
            assert_parity(out_np, out_tf, name="Softmax Forward (NumPy vs TF)")
            assert_parity(grad_np, grad_tf, name="Softmax Backward (NumPy vs TF)")

if __name__ == "__main__":
    unittest.main()
