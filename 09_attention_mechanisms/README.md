# Module 09: Attention Mechanisms

This module covers **Attention Mechanisms**, one of the most significant breakthroughs in modern deep learning (Bahdanau et al., 2014; Vaswani et al., 2017). Classic Seq2Seq architectures compress entire source sequences into a single fixed-length context vector, creating an **Information Bottleneck** for long sequences. Attention resolves this by allowing models to dynamically focus on specific parts of the input sequence.

---

## 1. Queries, Keys, and Values (Q, K, V)

The Attention framework is analogous to a database lookup system:
- **Query ($Q$):** What you are looking for (e.g. the current decoder hidden state).
- **Keys ($K$):** The index of the available database entries (e.g. all encoder hidden states).
- **Values ($V$):** The actual content of the database entries (e.g. all encoder hidden states).

Attention calculates similarity scores between the Query and the Keys to construct a probability weight distribution. This distribution determines how much of each Value is retrieved.

---

## 2. Scaled Dot-Product Attention

The standard modern attention calculation is formulated as:
$$\text{Attention}(Q, K, V) = \text{Softmax}\left( \frac{Q K^T}{\sqrt{d_k}} \right) V$$

Where:
- $Q \in \mathbb{R}^{N \times T_q \times d_k}$
- $K \in \mathbb{R}^{N \times T_k \times d_k}$
- $V \in \mathbb{R}^{N \times T_k \times d_v}$
- $d_k$ is the feature dimension of queries and keys.

```mermaid
graph TD
    Q[Query Q] --> Mul1[Dot Product Q K^T]
    K[Key K] --> Mul1
    Mul1 --> Scale[Scale 1 / sqrt d_k]
    Scale --> Softmax[Softmax]
    Softmax --> Mul2[Weighted Sum * V]
    V[Value V] --> Mul2
    Mul2 --> Out[Output Context]
```

### Why Scale by $\frac{1}{\sqrt{d_k}}$?
For large key dimensions $d_k$, the dot product values $Q K^T$ grow large in magnitude. 
Assuming components of $q$ and $k$ are independent random variables with mean $0$ and variance $1$, their dot product has mean $0$ and variance $d_k$:
$$\text{Var}(q \cdot k) = d_k$$

For large $d_k$, the dot products are large, pushing the Softmax function into regions with extremely small gradients (the vanishing gradient problem). Dividing by $\sqrt{d_k}$ scales the variance back to $1$, stabilizing gradients during backpropagation:
$$\text{Var}\left( \frac{q \cdot k}{\sqrt{d_k}} \right) = 1$$

---

## 3. Multi-Head Attention (MHA)

Instead of performing a single attention function with $d$-dimensional queries, keys, and values, **Multi-Head Attention** projects queries, keys, and values $h$ times using different, learnable linear projections:

$$\text{head}_i = \text{Attention}(Q W_i^Q, \; K W_i^K, \; V W_i^V)$$
$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W^O$$

Where:
- $W_i^Q \in \mathbb{R}^{d_{model} \times d_k}$
- $W_i^K \in \mathbb{R}^{d_{model} \times d_k}$
- $W_i^V \in \mathbb{R}^{d_{model} \times d_v}$
- $W^O \in \mathbb{R}^{h \cdot d_v \times d_{model}}$

### The Power of Multiple Heads
Multi-Head Attention allows the model to jointly attend to information from different representation subspaces at different positions. A single attention head is forced to average over all details, whereas multiple heads can simultaneously track:
- Head 1: Syntactic dependencies (e.g. subject-verb agreement).
- Head 2: Pronoun references (e.g. resolving "it" in a sentence).
- Head 3: General context and topical relations.
