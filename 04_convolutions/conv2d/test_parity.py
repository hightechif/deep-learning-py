import unittest
import numpy as np
import torch
import sys
import os

# Add root directory to path to import testing_utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from testing_utils import assert_parity, HAS_TF, tf

# Import Implementations
from numpy_impl import NumPyConv2D
from pytorch_impl import PyTorchConv2D
from tinygrad_impl import TinyGradConv2D

if HAS_TF:
    from tf_impl import TFConv2D
else:
    TFConv2D = None  # type: ignore

class TestConv2DParity(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(42)
        torch.manual_seed(42)
        
        self.batch_size = 2
        self.in_channels = 3
        self.out_channels = 2
        self.height = 6
        self.width = 6
        self.kernel_size = 3
        self.stride = 1
        self.padding = 1
        
        # Generate random inputs and gradient
        self.X_np = np.random.randn(self.batch_size, self.in_channels, self.height, self.width).astype(np.float32)
        
        # Generate identical weights and biases
        self.w_np = np.random.randn(self.out_channels, self.in_channels, self.kernel_size, self.kernel_size).astype(np.float32)
        self.b_np = np.random.randn(self.out_channels).astype(np.float32)
        
    def test_conv2d_parity(self) -> None:
        """
        Verify forward predictions and backward gradients match perfectly across frameworks.
        """
        # 1. Initialize models
        np_conv = NumPyConv2D(self.in_channels, self.out_channels, self.kernel_size, stride=self.stride, padding=self.padding)
        np_conv.w = self.w_np.copy()
        np_conv.b = self.b_np.copy()
        
        pt_conv = PyTorchConv2D(self.in_channels, self.out_channels, self.kernel_size, stride=self.stride, padding=self.padding)
        with torch.no_grad():
            pt_conv.conv.weight.copy_(torch.from_numpy(self.w_np))
            pt_conv.conv.bias.copy_(torch.from_numpy(self.b_np))
            
        from tinygrad import Tensor as TG_Tensor
        tg_conv = TinyGradConv2D(self.in_channels, self.out_channels, self.kernel_size, stride=self.stride, padding=self.padding)
        tg_conv.conv.weight.assign(TG_Tensor(self.w_np))
        if tg_conv.conv.bias is not None:
            tg_conv.conv.bias.assign(TG_Tensor(self.b_np))
            
        # 2. Forward execution
        out_np = np_conv.forward(self.X_np)
        
        X_pt = torch.from_numpy(self.X_np).requires_grad_(True)
        out_pt = pt_conv(X_pt)
        
        X_tg = TG_Tensor(self.X_np, requires_grad=True)
        out_tg = tg_conv.forward(X_tg)
        
        # Generate random downstream gradient matching output shape
        dout_np = np.random.randn(*out_np.shape).astype(np.float32)
        
        # 3. Backward execution (run before assertions for TinyGrad tape stability)
        dx_np = np_conv.backward(dout_np)
        dw_np = np_conv.dw
        db_np = np_conv.db
        
        out_pt.backward(torch.from_numpy(dout_np))
        dx_pt = X_pt.grad
        dw_pt = pt_conv.conv.weight.grad
        db_pt = pt_conv.conv.bias.grad
        assert dx_pt is not None
        assert dw_pt is not None
        assert db_pt is not None
        
        out_tg.backward(TG_Tensor(dout_np))
        dx_tg = X_tg.grad
        dw_tg = tg_conv.conv.weight.grad
        db_tg = tg_conv.conv.bias.grad if tg_conv.conv.bias is not None else None
        assert dx_tg is not None
        assert dw_tg is not None
        
        # 4. Assertions
        # Forward pass output
        assert_parity(out_np, out_pt, name="Conv2D Forward (NumPy vs PyTorch)")
        assert_parity(out_np, out_tg, name="Conv2D Forward (NumPy vs TinyGrad)", rtol=1e-4)
        
        # Backward gradients: dx
        assert_parity(dx_np, dx_pt, name="Conv2D dx (NumPy vs PyTorch)")
        assert_parity(dx_np, dx_tg, name="Conv2D dx (NumPy vs TinyGrad)", rtol=1e-4)
        
        # Backward gradients: weights & biases
        assert_parity(dw_np, dw_pt, name="Conv2D dw (NumPy vs PyTorch)")
        assert_parity(db_np, db_pt, name="Conv2D db (NumPy vs PyTorch)")
        
        assert_parity(dw_np, dw_tg, name="Conv2D dw (NumPy vs TinyGrad)", rtol=1e-4)
        if db_tg is not None:
            assert_parity(db_np, db_tg, name="Conv2D db (NumPy vs TinyGrad)", rtol=1e-4)
            
        # 5. TF (if available)
        if HAS_TF and TFConv2D is not None:
            tf_conv = TFConv2D(self.in_channels, self.out_channels, self.kernel_size, stride=self.stride, padding=self.padding)
            # Reorder TF weights from NCHW to HWIO
            # tf weights shape: [kernel_height, kernel_width, in_channels, out_channels]
            w_tf = self.w_np.transpose(2, 3, 1, 0)
            tf_conv.conv.kernel.assign(w_tf)
            tf_conv.conv.bias.assign(self.b_np)
            
            X_tf = tf.Variable(self.X_np)
            with tf.GradientTape() as tape:
                out_tf = tf_conv.forward(X_tf)
            
            assert_parity(out_np, out_tf, name="Conv2D Forward (NumPy vs TF)")

if __name__ == "__main__":
    unittest.main()
