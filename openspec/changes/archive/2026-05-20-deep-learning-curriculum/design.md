# Design: Deep Learning Curriculum Project

## Architecture

The project is structured as a series of standalone modules. Each module targets a specific deep learning concept and provides four distinct implementations. 

### Directory Structure Example
```text
01_fundamentals/
└── linear_regression/
    ├── numpy_impl.py
    ├── pytorch_impl.py
    ├── tf_impl.py
    ├── tinygrad_impl.py
    └── test_parity.py
```

### Module Interfaces
To facilitate parity testing, each implementation must expose an identical interface for initialization, forward pass, and backward pass where applicable.

- **NumPy**: Pure mathematical arrays, explicit derivation of Jacobians in `.backward()` methods.
- **PyTorch**: Subclassing `torch.nn.Module`, leveraging dynamic autograd.
- **TensorFlow**: Subclassing `tf.keras.layers.Layer`, utilizing `tf.GradientTape` for eager execution gradients.
- **TinyGrad**: Utilizing TinyGrad's minimal lazy Tensor engine.

## Parity Testing Strategy

The core engineering mechanism of this project is the `test_parity.py` suite included in every module folder.

**Test Flow:**
1. Generate deterministic random inputs (using a fixed seed for `np.random`).
2. Initialize the weights identically across all four frameworks.
3. Pass the input through `numpy_impl`, `pytorch_impl`, `tf_impl`, and `tinygrad_impl`.
4. Assert `np.allclose(out_numpy, out_pytorch)` (etc) to ensure forward pass parity.
5. Compute a mock loss (e.g., `y_pred.sum()`) and run backward propagation.
6. Extract gradients from all four frameworks and assert `np.allclose(grad_numpy, grad_pytorch)` to ensure backward pass parity.

## Dependencies
- Python 3.10+
- numpy
- torch
- tensorflow
- tinygrad
- pytest
- mypy
