# Module 07: Sequence Models, RNNs & LSTMs

This module explores sequence processing. Unlike spatial models (images) or static models (MLPs), sequential datasets (such as text, time series, or audio) have variable lengths and carry temporal dependencies. We implement **Recurrent Neural Networks (RNNs)** and **Long Short-Term Memory (LSTMs)** to process temporal patterns.

---

## 1. Vanilla Recurrent Neural Networks (RNN)

An RNN processes sequences step-by-step, maintaining a **hidden state vector** $h_t$ that acts as a recurrent memory:

### Forward Recurrent Step:
At time step $t$:
$$h_t = \tanh(x_t W_{xh} + h_{t-1} W_{hh} + b_h)$$

Where:
- $x_t \in \mathbb{R}^{B \times D}$ is the input at step $t$.
- $h_{t-1} \in \mathbb{R}^{B \times H}$ is the hidden state from the previous step.
- $W_{xh} \in \mathbb{R}^{D \times H}$ and $W_{hh} \in \mathbb{R}^{H \times H}$ are learnable weight matrices.

### Backpropagation Through Time (BPTT)
Because the state $h_t$ is recycled across time steps, gradients at step $t$ depend on subsequent step gradients. The backward pass propagates gradients backward through temporal steps:
$$dh_{t-1} = dh_{t-1, \; \text{incoming}} + dh_{t} \cdot \left( \frac{\partial h_t}{\partial h_{t-1}} \right)$$

Applying the derivative of $\tanh$:
$$dZ_t = dh_t \odot (1 - h_t^2)$$
$$\frac{\partial L}{\partial h_{t-1}} = dZ_t \cdot W_{hh}^T$$

If sequences are long, repeatedly multiplying by $W_{hh}^T$ over many time steps causes gradients to decay to zero (vanishing gradients) or grow to infinity (exploding gradients).

---

## 2. Long Short-Term Memory (LSTM) Networks

To solve the temporal vanishing gradient problem, Hochreiter & Schmidhuber proposed the **LSTM** in 1997. LSTMs introduce a continuous **Cell State** $c_t$ (the "constant error carousel") alongside the hidden state, regulating information flow using three mathematical **gates**:

```mermaid
graph TD
    x_t((Input x_t)) --> Gates
    h_prev((Hidden State h_t-1)) --> Gates
    subgraph Gates [LSTM Cell Gating]
        f[Forget Gate f_t]
        i[Input Gate i_t]
        c_tilde[Candidate c_tilde_t]
        o[Output Gate o_t]
    end
    c_prev((Cell State c_t-1)) --> Add
    f --> Mul1[*]
    c_prev --> Mul1
    Mul1 --> Add[+]
    i --> Mul2[*]
    c_tilde --> Mul2
    Mul2 --> Add
    Add --> c_t((Cell State c_t))
    c_t --> Tanh[tanh]
    o --> Mul3[*]
    Tanh --> Mul3
    Mul3 --> h_t((Hidden State h_t))
```

### A. Gate Calculations:
All gates project $[x_t, h_{t-1}]$ into activation spaces using the Sigmoid function (clamping output weights between $0$ and $1$):
- **Forget Gate (how much historical memory to keep):**
  $$f_t = \sigma(x_t W_{xf} + h_{t-1} W_{hf} + b_f)$$
- **Input Gate (how much new information to write):**
  $$i_t = \sigma(x_t W_{xi} + h_{t-1} W_{hi} + b_i)$$
- **Candidate State (the new information to write):**
  $$\tilde{c}_t = \tanh(x_t W_{xc} + h_{t-1} W_{hc} + b_c)$$
- **Output Gate (how much memory to output to the hidden state):**
  $$o_t = \sigma(x_t W_{xo} + h_{t-1} W_{ho} + b_o)$$

### B. Additive Cell State Update:
$$\mathbf{c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t}$$

### C. Output Hidden State:
$$h_t = o_t \odot \tanh(c_t)$$

---

## 3. Why LSTMs Prevent Vanishing Gradients

The cell state update formula is linear and additive:
$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$

Taking the partial derivative of $c_t$ with respect to the previous cell state $c_{t-1}$:
$$\frac{\partial c_t}{\partial c_{t-1}} = f_t$$

During backpropagation, the gradient flows through the cell state temporal chain:
$$\frac{\partial L}{\partial c_0} = \frac{\partial L}{\partial c_T} \prod_{t=1}^T f_t$$

If the forget gate is open ($f_t \approx 1$), **gradients flow back across hundreds of time steps completely unimpeded**, without decaying to zero! The forget gate acts like a dynamic, parameter-controlled residual skip connection in time.
