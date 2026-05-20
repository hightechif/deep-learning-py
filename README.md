# From Scratch to Transformer: Parallel Deep Learning Framework Curriculum

Welcome to the ultimate **From Scratch to Transformer** deep learning learning repository! 

This project is a comprehensive, production-grade, mathematically rigorous curriculum designed to teach the internal mechanics of deep learning. Every single module and neural network layer is built **from scratch** using four parallel implementations, verifying correctness through strict mathematical parity unit tests:

1. **NumPy:** Pure Python and vectorized math (fully loop-free utilizing block matrices, `im2col`, and custom manual analytical gradients).
2. **PyTorch:** Industry-standard imperative autograd (`torch.nn` and tensor operations).
3. **TinyGrad:** The minimalist, modern, lazy-evaluation autograd engine by George Hotz.
4. **TensorFlow:** Conditionally integrated industrial-scale declarative graph computation.

---

## Repository Design Principles

- **Rigorous Mathematical Parity:** Every module contains a `test_parity.py` script. The script generates deterministic random inputs, initializes all framework parameters with identical values, runs forward passes, performs backward passes, and asserts using `np.allclose` that predictions, weights updates, and intermediate backpropagated gradients are **mathematically equivalent** up to float precision limit ($10^{-5}$).
- **No Explicit Loops for Vector Operations:** Wherever mathematically possible, all NumPy implementations prioritize vectorized operations (e.g. `np.dot`, broadcasting) over explicit `for` loops.
- **Strict Static Type Hinting:** Every Python file is 100% compliant with `mypy` static typing rules to enforce codebase hygiene and professional engineering practices.

---

## Curriculum Overview

The curriculum is divided into 10 progressive submodules, systematically bridging the gap between single-layer linear systems and modern multi-head transformer networks:

| Module | Submodule Name | Key Mathematical Concepts Covered | Status |
| :--- | :--- | :--- | :--- |
| **01** | [Fundamentals](./01_fundamentals) | MSE Loss derivative, manual gradient descent step, Rosenblatt Perceptron Learning Rule. | **Completed & Tested** |
| **02** | [Multilayer Perceptrons](./02_multilayer_perceptrons) | ReLU/Sigmoid/Softmax derivatives, Categorical Cross Entropy, analytical Multi-Layer Backpropagation. | **Completed & Tested** |
| **03** | [Training Dynamics](./03_training_dynamics) | SGD with Momentum, Adam bias corrections, Inverted Dropout, Bessel-corrected BatchNorm1D. | **Completed & Tested** |
| **04** | [Convolutions](./04_convolutions) | 2D Spatial Convolutions, Vectorized forward/backward via `im2col`/`col2im`, MaxPooling. | **Completed & Tested** |
| **05** | [The Depth Problem](./05_the_depth_problem) | Vanishing/exploding gradients, Residual skip connections, Add & Norm layers. | **Completed & Tested** |
| **06** | [Vector Space](./06_vector_space) | Character-level Tokenization, Byte-Pair Encoding (BPE), Embedding lookup tables and gradients. | **Completed & Tested** |
| **07** | [Sequence Models](./07_sequence_models) | Recurrent Neural Networks (RNN), Backpropagation Through Time (BPTT), LSTM gating mechanisms. | **Completed & Tested** |
| **08** | [Sequence-to-Sequence](./08_seq2seq) | RNN Encoder-Decoder architectures, auto-regressive decoding, teacher forcing. | **Completed & Tested** |
| **09** | [Attention Mechanisms](./09_attention_mechanisms) | Dot-Product Attention, Scaled Dot-Product Attention, Multi-Head Attention splitting/merging. | **Completed & Tested** |
| **10** | [Transformers](./10_transformers) | Sine/Cosine Positional Encoding, Unified Transformer Block, End-to-End integration. | **Completed & Tested** |

---

## Setup & Installation

This project is configured as a **[uv](https://github.com/astral-sh/uv) project** for unified package management and reproducible dependency resolution.

### 1. Environment Setup

To automatically download the correct Python version and sync all required project dependencies:

```bash
# Initialize and sync the virtual environment (.venv)
uv sync
```

To add new dependencies to the project:
```bash
uv add <package_name>
```

### 2. Running Parity Tests

Each submodule includes its own local mathematical parity unit test suite. You can run individual framework parity checks using `uv run`:

```bash
# Run a specific parity test via uv run
uv run python 09_attention_mechanisms/multi_head_attention/test_parity.py
uv run python 10_transformers/transformer_block/test_parity.py
```

To run all unit tests in the curriculum:
```bash
# Run all tests using pytest under uv
uv run pytest
```

---

## Framework Integration Secrets & Discoveries

Implementing parallel codebases revealed subtle differences in how framework backends operate:
1. **TinyGrad Lazy Evaluation:** TinyGrad evaluates tensors lazily. Triggering `.numpy()` or `.realize()` evaluates the active execution tape, which detaches the node from the active computational graph. Therefore, during parity testing, **all backward passes must run before checking forward outputs** to prevent gradient wipeouts.
2. **BatchNorm Bessel Correction:** PyTorch and TinyGrad update their running batch variance using Bessel's correction factor $\frac{N}{N-1}$ to maintain an unbiased estimator. To match this, our pure NumPy BatchNorm utilizes:
   $$\sigma^2_{running} \leftarrow (1 - \text{momentum}) \cdot \sigma^2_{running} + \text{momentum} \cdot \sigma^2_B \cdot \left(\frac{N}{N-1}\right)$$
3. **TinyGrad Dtype Safety:** TinyGrad enforces strict type boundaries during parameter assignment (`Tensor.assign`). Values passed from NumPy must be cast explicitly to `np.float32` beforehand to prevent double-to-float mismatch exceptions.
