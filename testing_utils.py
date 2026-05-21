import numpy as np
from typing import Any, Union, Dict, List, Optional
import torch

try:
    import tensorflow as tf
    HAS_TF = True
except ImportError:
    HAS_TF = False
    tf = None  # type: ignore

try:
    from tinygrad import Tensor as TG_Tensor
    HAS_TG = True
except ImportError:
    HAS_TG = False
    TG_Tensor = None  # type: ignore

# Define type union for all tensor types
TensorLike = Union[np.ndarray, torch.Tensor, Any]

def to_numpy(x: TensorLike) -> np.ndarray:
    """
    Convert any framework tensor (PyTorch, TensorFlow, TinyGrad) to a NumPy array.
    """
    if isinstance(x, np.ndarray):
        return x
    
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    
    if HAS_TF and tf is not None and isinstance(x, tf.Tensor):
        return x.numpy() # type: ignore
    
    if HAS_TG and TG_Tensor is not None and isinstance(x, TG_Tensor):
        return x.numpy()
    
    if hasattr(x, "numpy") and callable(getattr(x, "numpy")):
        return x.numpy()
        
    raise TypeError(f"Unsupported tensor type for conversion to numpy: {type(x)}")

def assert_parity(
    x: TensorLike,
    y: TensorLike,
    rtol: float = 1e-5,
    atol: float = 1e-8,
    name: str = "tensors"
) -> None:
    """
    Assert that two tensors are equal within the given tolerance.
    """
    arr_x = to_numpy(x)
    arr_y = to_numpy(y)
    
    assert arr_x.shape == arr_y.shape, (
        f"Shape mismatch for {name}: {arr_x.shape} vs {arr_y.shape}"
    )
    
    assert np.allclose(arr_x, arr_y, rtol=rtol, atol=atol), (
        f"Value mismatch for {name}!\n"
        f"First (mean={arr_x.mean():.6f}):\n{arr_x}\n"
        f"Second (mean={arr_y.mean():.6f}):\n{arr_y}\n"
        f"Max difference: {np.max(np.abs(arr_x - arr_y))}"
    )
