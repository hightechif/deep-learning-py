# Module 03: Training Dynamics, Optimizers & Regularization

This module covers the core dynamics of training modern deep neural networks. As networks grow, training becomes difficult due to optimization bottlenecks, vanishing gradients, overfitting, and internal covariate shift. We address these using **Optimizers**, **Dropout Regularization**, and **Batch Normalization**.

---

## 1. Advanced Optimizers

Optimizers adjust network parameters to minimize the loss function. We implement two standard algorithms:

### A. SGD with Momentum
Saves gradient history to accelerate descent in directions of low curvature and dampens oscillations:
$$v_t = \beta \cdot v_{t-1} + g_t$$
$$w_{t+1} = w_t - \eta \cdot v_t$$

Where:
- $\beta$ is the momentum coefficient (typically $0.9$).
- $\eta$ is the learning rate.
- $g_t$ is the current gradient.

### B. Adam (Adaptive Moment Estimation)
Maintains adaptive learning rates for each parameter by tracking both the first moment (mean) and second raw moment (uncentered variance) of gradients:
$$m_t = \beta_1 \cdot m_{t-1} + (1 - \beta_1) \cdot g_t$$
$$v_t = \beta_2 \cdot v_{t-1} + (1 - \beta_2) \cdot g_t^2$$

#### Bias Corrections:
Because $m_0$ and $v_0$ are initialized to zero, they are biased towards zero, especially during early steps. We correct this bias using:
$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}$$
$$\hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$

#### Update Step:
$$w_{t+1} = w_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \cdot \hat{m}_t$$

---

## 2. Regularization & Normalization Layers

### A. Inverted Dropout
Dropout prevents overfitting by randomly dropping neural activations with probability $p$. In modern deep learning, we use **Inverted Dropout** to keep scaling uniform across train and eval modes:

- **Training Mode:**
  $$mask = \frac{\text{RandomBool}(1 - p)}{1 - p}$$
  $$y = x \odot mask$$
  $$dx = \text{dout} \odot mask$$
- **Evaluation Mode:** Passes inputs through completely unchanged:
  $$y = x$$

### B. Batch Normalization 1D
Batch Normalization normalizes activation distributions across batch samples to reduce internal covariate shift and stabilize deep layers:

#### Forward Pass (Training):
1. **Mini-batch Mean:** $\mu_B = \frac{1}{N} \sum_{i=1}^N x_i$
2. **Mini-batch Variance:** $\sigma_B^2 = \frac{1}{N} \sum_{i=1}^N (x_i - \mu_B)^2$
3. **Normalize:** $\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}$
4. **Scale & Shift:** $y_i = \gamma \hat{x}_i + \beta$

#### Running Statistics updates:
To support deterministic evaluation, we track running stats. To match PyTorch and TinyGrad, running variance updates apply **Bessel's correction factor** $\frac{N}{N-1}$ to estimate unbiased variance:
$$\sigma^2_{running} \leftarrow (1 - \text{momentum}) \cdot \sigma^2_{running} + \text{momentum} \cdot \sigma^2_B \cdot \left(\frac{N}{N-1}\right)$$

#### Consolidated Vectorized Backward Pass:
Rather than building step-by-step intermediate derivative graphs, our pure NumPy backpropagation utilizes the highly optimized, loop-free consolidated analytical gradient:
$$\frac{\partial L}{\partial x} = \frac{\gamma}{N \sqrt{\sigma^2_B + \epsilon}} \left( N \cdot \text{dout} - d\beta - \hat{x} \odot d\gamma \right)$$

Where:
- $d\beta = \sum_{i=1}^N \text{dout}_i$
- $d\gamma = \sum_{i=1}^N \text{dout}_i \odot \hat{x}_i$

---

## Module Structure

- `optimizers/`: Pure NumPy, PyTorch, TF, and TinyGrad implementations of SGD with Momentum and Adam.
- `regularization/`: Vectorized Inverted Dropout and Bessel-corrected BatchNorm1D.
