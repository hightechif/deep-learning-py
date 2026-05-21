# Module 02: Multilayer Perceptrons & Activations

This module moves beyond single-layer linear classifiers into non-linear vector spaces. By layering affine transformations and non-linear activation functions, we construct **Multilayer Perceptrons (MLPs)** capable of solving complex non-linear problems (such as XOR).

---

## 1. Non-linear Activation Functions

Activation functions inject non-linearity into neural networks, allowing them to learn arbitrary mathematical mappings. Here, we analyze the forward formulas and their analytical vectorized derivative formulas:

### A. Sigmoid
Clamps real values to probabilities in the range $(0, 1)$:
$$\sigma(x) = \frac{1}{1 + e^{-x}}$$

**Vectorized Derivative:**
$$\frac{d\sigma}{dx} = \sigma(x) \odot (1 - \sigma(x))$$

### B. Rectified Linear Unit (ReLU)
Solves the vanishing gradient problem for positive values by acting as an identity mapping for positive inputs and clamping negatives to zero:
$$\text{ReLU}(x) = \max(0, x)$$

**Vectorized Derivative:**
$$\frac{d\text{ReLU}}{dx} = \begin{cases} 1 & x > 0 \\ 0 & x \le 0 \end{cases}$$

### C. Softmax
Converts a vector of raw scores (logits) into a probability distribution summing to 1:
$$S(x)_i = \frac{e^{x_i - \max(x)}}{\sum_{j} e^{x_j - \max(x)}}$$

*Note: We subtract $\max(x)$ to prevent exponentiation overflow (numerical stability).*

**Vectorized Softmax Gradient:**
For a downstream gradient `dout`, backpropagating through Softmax requires calculating Jacobian-vector products. The loop-free vectorized derivative is:
$$\frac{\partial L}{\partial x} = S(x) \odot \left( \text{dout} - \sum (\text{dout} \odot S(x), \text{axis}=-1, \text{keepdims}=\text{True}) \right)$$

---

## 2. Loss Functions

Loss functions quantify the difference between predictions and targets.

### A. Mean Squared Error (MSE)
Typically used for continuous regression:
$$L = \frac{1}{N \cdot C} \sum_{i=1}^N \sum_{j=1}^C (\hat{y}_{ij} - y_{ij})^2$$
$$\frac{\partial L}{\partial \hat{y}} = \frac{2}{N \cdot C} (\hat{y} - y)$$

### B. Categorical Cross Entropy (CCE)
Measures the distance between discrete prediction probabilities $\hat{y}$ and true one-hot targets $y$:
$$L = -\frac{1}{N} \sum_{i=1}^N \sum_{j=1}^C y_{ij} \log(\hat{y}_{ij} + \epsilon)$$
$$\frac{\partial L}{\partial \hat{y}} = -\frac{1}{N} \left( \frac{y}{\hat{y} + \epsilon} \right)$$

---

## 3. Backpropagation in a 2-Layer MLP

We chain linear operations and activations into a functional MLP:
$$Z_1 = X W_1 + B_1$$
$$A_1 = \text{ReLU}(Z_1)$$
$$Z_2 = A_1 W_2 + B_2$$

Given incoming gradient `dout` ($dL/dZ_2$):

### Layer 2 Gradients:
$$\frac{\partial L}{\partial W_2} = A_1^T \cdot \text{dout}$$
$$\frac{\partial L}{\partial B_2} = \sum_{\text{axis}=0} \text{dout}$$
$$\frac{\partial L}{\partial A_1} = \text{dout} \cdot W_2^T$$

### Layer 1 Gradients (via Chain Rule):
$$\frac{\partial L}{\partial Z_1} = \frac{\partial L}{\partial A_1} \odot [Z_1 > 0]$$
$$\frac{\partial L}{\partial W_1} = X^T \cdot \frac{\partial L}{\partial Z_1}$$
$$\frac{\partial L}{\partial B_1} = \sum_{\text{axis}=0} \frac{\partial L}{\partial Z_1}$$

---

## Module Structure

- `activations/`: NumPy manual implementations of Sigmoid, ReLU, Softmax forward and vectorized derivatives compared with framework layers.
- `losses/`: Vectorized MSE and Categorical CrossEntropy losses.
- `mlp_network/`: Full modular implementation of dense fully connected layers and modular backpropagation.
