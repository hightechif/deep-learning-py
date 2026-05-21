# Module 01: Deep Learning Fundamentals

This module establishes the core mathematical foundations of learning algorithms by building the simplest linear models from first principles. We explore two fundamental concepts: **Linear Regression** (continuous prediction using continuous optimization) and the **Rosenblatt Perceptron** (discrete binary classification using a custom discrete update rule).

---

## 1. Linear Regression

Linear Regression models a linear relationship between input features $X$ and continuous target outputs $Y$:
$$y_{pred} = Xw + b$$

Where:
- $X \in \mathbb{R}^{N \times D}$ is the input data matrix (batch size $N$, feature dimension $D$).
- $w \in \mathbb{R}^{D}$ is the learnable weight vector.
- $b \in \mathbb{R}$ is the learnable bias term.

### Mean Squared Error (MSE) Loss
To measure prediction quality, we utilize the Mean Squared Error:
$$L = \frac{1}{N} \sum_{i=1}^N (y_{pred, i} - y_{true, i})^2$$

### Analytical Gradient Calculus
To update parameters using Gradient Descent, we derive the exact analytical partial derivatives of the Loss function with respect to weights and bias:
$$\frac{\partial L}{\partial w} = \frac{2}{N} X^T (y_{pred} - y_{true})$$
$$\frac{\partial L}{\partial b} = \frac{2}{N} \sum_{i=1}^N (y_{pred, i} - y_{true, i})$$

In our pure NumPy implementation, we vectorize these formulas directly to avoid slow Python loops:
```python
dw = (2.0 / N) * np.dot(X.T, y_pred - y_true)
db = (2.0 / N) * np.sum(y_pred - y_true)
```

---

## 2. The Rosenblatt Perceptron

The Perceptron, proposed by Frank Rosenblatt in 1958, is the historic building block of modern neural network layers. It performs binary classification by mapping a real-valued vector to a discrete binary label:
$$z = Xw + b$$
$$y_{pred} = \text{Heaviside}(z) = \begin{cases} 1 & z \ge 0 \\ 0 & z < 0 \end{cases}$$

### The Perceptron Learning Update Rule
Unlike linear regression, the Heaviside step function has a gradient of $0$ everywhere (and is undefined at $0$). Therefore, standard backpropagation and gradient descent are mathematically impossible. Instead, we use the custom Perceptron Update Rule:
$$w \leftarrow w + \eta \cdot (y_{true} - y_{pred}) \cdot x$$
$$b \leftarrow b + \eta \cdot (y_{true} - y_{pred})$$

Where:
- $\eta$ is the learning rate.
- $(y_{true} - y_{pred})$ acts as a discrete error delta. Parameters are updated *only* when the prediction is incorrect.

---

## Module Structure

Each submodule inside this directory contains parallel implementations across the frameworks:
- `linear_regression/`
  - `numpy_impl.py`: Manual gradient descent and vectorized MSE calculation.
  - `pytorch_impl.py`: Linear layers using `nn.Linear` and built-in autograd.
  - `tf_impl.py`: Graph-based Variable gradients using `tf.GradientTape`.
  - `tinygrad_impl.py`: Minimalist Tensor autograd implementation.
  - `test_parity.py`: Verifies that forward prediction and gradient sweeps are identical up to float precision boundaries.
- `perceptron/`
  - Similar parallel implementations implementing Heaviside step classification and custom update steps.
