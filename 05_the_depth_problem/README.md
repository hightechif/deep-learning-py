# Module 05: Deep Networks & Residual Skip Connections

This module addresses the architectural limits of deep feedforward networks. While deep architectures can learn highly hierarchical abstractions, increasing depth historically degraded performance due to the **Depth Bottleneck**. We analyze this problem and implement **Residual Blocks** (ResNets) to resolve it.

---

## 1. The Depth Bottleneck

As networks grow deep, backpropagating gradients through successive layers requires repeatedly multiplying Jacobian matrices (according to the chain rule). This causes two catastrophic mathematical behaviors:

### A. Vanishing Gradients
If the eigenvalues of the weight matrices are less than 1, or if activation functions saturate (like Sigmoid or Tanh, whose derivatives are in $(0, 0.25]$), gradients decay exponentially as they propagate back towards early layers:
$$\lim_{L \to \infty} \frac{\partial L}{\partial a_1} \approx 0$$
As a result, early layers learn extremely slowly, and depth degrades representation quality.

### B. Exploding Gradients
Conversely, if weight eigenvalues are larger than 1, backpropagated gradients grow exponentially, causing numerical overflow (`NaN`), erratic weight updates, and training divergence.

---

## 2. Residual Skip Connections (He et al., 2015)

To allow networks to scale to hundreds of layers, residual networks introduce **skip connections** (shortcut connections) that bypass one or more non-linear layers:
$$y = F(x) + x$$

Where:
- $x$ is the input vector.
- $F(x)$ represents the non-linear transformations (e.g. `Weight -> ReLU -> Weight`).
- $+ x$ is the identity skip connection.

```mermaid
graph LR
    x((Input x)) --> F[Layer F x]
    x --> Add[+]
    F --> Add
    Add --> y((Output y))
```

### The Gradient Highway
The magic of residual skip connections lies in backpropagation. Applying the derivative with respect to the input $x$:
$$\frac{\partial y}{\partial x} = \frac{\partial F(x)}{\partial x} + I$$

Where $I$ is the Identity Matrix. 

This simple addition changes everything:
1. **Mathematical Gradient Highway:** Even if the gradient through the parameterized layers $\frac{\partial F(x)}{\partial x}$ approaches zero (due to vanishing gradients), the additive term $+ I$ guarantees that **gradients flow back completely unaltered** to earlier layers!
2. **Identity Optimization:** It is much easier for a network to learn to fit a residual mapping $F(x) = 0$ (such that $y = x$) than to learn an identity transformation from scratch using standard dense parameters.

---

## 3. Add & Norm Layers

Modern deep architectures (like ResNets and Transformers) encapsulate skip connections inside **Add & Norm** blocks:
$$y = \text{Norm}(F(x) + x)$$

### Layer Normalization (LayerNorm)
Unlike Batch Normalization (which normalizes across the batch dimension and depends on batch samples), **Layer Normalization** normalizes activation values across the feature dimension for each individual sample:
$$\mu_i = \frac{1}{D} \sum_{j=1}^D x_{ij}$$
$$\sigma_i^2 = \frac{1}{D} \sum_{j=1}^D (x_{ij} - \mu_i)^2$$
$$\text{LayerNorm}(x)_{ij} = \gamma_j \left( \frac{x_{ij} - \mu_i}{\sqrt{\sigma_i^2 + \epsilon}} \right) + \beta_j$$

LayerNorm is critical for sequence models and Transformers because it is completely independent of batch size and provides consistent normalization across varying sequence lengths.
