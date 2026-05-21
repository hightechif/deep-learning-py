# Module 06: Vector Space, Tokenization & Embeddings

This module bridges the gap between raw human-readable natural text and parameterized numerical deep learning networks. We implement character-level **Tokenization** and an optimized **Embedding Layer** from first principles.

---

## 1. Tokenization

Computers cannot process letters, words, or sentences directly. We must first convert text strings into numerical representations.

### Character-level Tokenization
The simplest tokenizer maps every unique character in the dataset to a unique discrete integer index:
$$\text{"hello"} \rightarrow [8, 5, 12, 12, 15]$$

- **Vocabulary:** A unique list of characters of size $V$.
- **Encoder:** Converts a raw text string into a list of integers.
- **Decoder:** Converts a list of integers back into a readable string.

---

## 2. Word Embeddings: Continuous Vector Spaces

Discrete token integers (like `8` and `12`) do not represent semantic relations (e.g. `8` is not mathematically closer to `9` than to `900`). To give neural networks a geometric representation of meaning, we map discrete tokens into a continuous multi-dimensional **Vector Space**:
$$\mathbb{N} \rightarrow \mathbb{R}^D$$

Where $D$ is the embedding dimension (typically $256$, $512$, or $1024$). In this space, words with similar semantic contexts end up close together geometrically (measured by cosine similarity).

### The Embedding Layer
An Embedding Layer is equivalent to a large linear projection layer where the input is a discrete one-hot encoded vector:
$$E = X_{\text{one-hot}} \cdot W_E$$

In practice, multiplying sparse one-hot matrices is highly inefficient. Instead, we implement the Embedding Layer as an optimized **Index Lookup Table**:

#### Forward Pass:
Given a tensor of token indices $X \in \mathbb{N}^{N \times T}$ (batch size $N$, sequence length $T$) and a learnable embedding weight matrix $W_E \in \mathbb{R}^{V \times D}$:
$$y_{i, t} = W_{E, \; X_{i, t}}$$

Where $y \in \mathbb{R}^{N \times T \times D}$. We retrieve the row from $W_E$ corresponding to the index value in $X$.

#### Vectorized Backward Pass (Sparse Gradient Accumulation):
During the backward pass, we receive gradient `dout` of shape $(N, T, D)$. Since the index transformations are discrete, the analytical gradient with respect to the embedding weight matrix $dW_E$ is a sparse matrix of shape $(V, D)$. 

Instead of multiplying matrices, we construct $dW_E$ by **accumulating (summing) incoming gradients** at the specific token indices they were pulled from:
$$dW_{E, \; v} = \sum_{i=1}^N \sum_{t=1}^T \text{dout}_{i, t} \cdot [X_{i, t} == v]$$

In our pure NumPy implementation, we vectorize this accumulation efficiently using:
```python
dW_E = np.zeros_like(W_E)
np.add.at(dW_E, X, dout)
```
The `np.add.at` operation performs an in-place vectorized accumulation, correctly handling duplicate token indices within a single batch.
