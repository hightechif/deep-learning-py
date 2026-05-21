# Module 10: Unified Transformer Blocks

This module synthesizes all concepts learned throughout this curriculum into a complete, functional **Transformer Block** (Vaswani et al., 2017). The Transformer architecture completely replaces recurrence (RNNs) and spatial sliding convolutions (CNNs) with Self-Attention, allowing models to process sequences in parallel with high efficiency.

---

## 1. Positional Encoding

Attention is a weighted bag-of-words operation: it has no inherent sense of word order or sequence positions. To give the model sequence order information, we add a deterministic **Positional Encoding** vector directly to the input word embeddings:

$$X_{input} = X_{embedding} + PE$$

To allow the model to learn and generalize to arbitrary sequence lengths, we use a series of sine and cosine functions of different frequencies:

$$PE_{(pos, \; 2i)} = \sin\left( \frac{pos}{10000^{2i / d_{model}}} \right)$$
$$PE_{(pos, \; 2i+1)} = \cos\left( \frac{pos}{10000^{2i / d_{model}}} \right)$$

Where:
- $pos$ is the position index in the sequence ($0, 1, 2, \dots, T-1$).
- $i$ is the feature dimension index ($0, 1, \dots, d_{model}/2 - 1$).
- $d_{model}$ is the total embedding dimension size.

Using these geometric sinusoidal coordinates, any relative offset position $PE_{pos+k}$ can be computed as a linear function of $PE_{pos}$, allowing the model to easily learn relative dependencies.

---

## 2. The Unified Transformer Block

A single Transformer Encoder Block consists of two primary sub-layer blocks wrapped in **Residual skip connections** and **Layer Normalization** (Add & Norm):

```mermaid
graph TD
    Input[Input x] --> MHA[Multi-Head Self-Attention]
    Input --> Add1[+]
    MHA --> Add1
    Add1 --> LN1[LayerNorm]
    LN1 --> FFN[Feed Forward Network]
    LN1 --> Add2[+]
    FFN --> Add2
    Add2 --> LN2[LayerNorm]
    LN2 --> Output[Output Representation]
```

### Sub-Layer 1: Multi-Head Self-Attention
The input representation $x$ is normalized and projected to Query, Key, and Value spaces to perform self-attention. The output is added back to the original input via a skip connection:
$$x^{(1)} = \text{LayerNorm}\left( x + \text{MultiHeadAttention}(x, x, x) \right)$$

### Sub-Layer 2: Position-Wise Feed Forward Network (FFN)
The representation is then projected to a higher-dimensional space (typically $4 \times d_{model}$), passed through a ReLU activation, projected back to the original dimension, and added back via a skip connection:
$$\text{FFN}(x^{(1)}) = \max\left(0, x^{(1)} W_1 + b_1\right) W_2 + b_2$$
$$y = \text{LayerNorm}\left( x^{(1)} + \text{FFN}(x^{(1)}) \right)$$

---

## 3. End-to-End Integration Parity

In this final integration stage, we instantiate:
1. `NumPyTransformerBlock`
2. `PyTorchTransformerBlock`
3. `TinyGradTransformerBlock`
4. `TFTransformerBlock` (conditionally)

We verify:
- **Forward Prediction Equivalence:** Passing identical token sequences through all four blocks produces identical floating-point prediction vectors.
- **Backward Gradient Equivalence:** Backpropagating gradients through the entire unified stack (Multi-Head Attention layers, projection matrices, FFN dense layers, LayerNorm scaling parameters, and residual highways) yields mathematically identical gradients for all parameters.
