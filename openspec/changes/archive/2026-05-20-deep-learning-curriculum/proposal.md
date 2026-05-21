# Proposal: Deep Learning Curriculum Project

## What
A comprehensive, step-by-step deep learning curriculum built in Python. The project will progress from foundational concepts like Perceptrons up through modern architectures like Transformers. 

## Why
To create an elite educational resource for deeply understanding the mathematics and implementation paradigms of deep learning. By implementing every concept across four distinct approaches—pure NumPy, TensorFlow, PyTorch, and TinyGrad—the project will serve as a "Rosetta Stone" for comparing how major frameworks handle computational graphs, vectorization, and gradients.

## Scope
The curriculum is divided into 10 modules:
1. Fundamentals (Perceptron, Linear/Logistic Regression)
2. MLPs (Dense Layers, Activations, Losses, Backprop)
3. Training Dynamics (Optimizers, Regularization)
4. Convolutions (Conv2D, Pooling)
5. The Depth Problem (Residual Connections)
6. Vector Space (Tokenization, Embeddings)
7. Sequence Models (RNNs, LSTMs)
8. Seq2Seq (Encoder-Decoder Architecture)
9. Attention Mechanisms (Scaled Dot-Product, Multi-Head)
10. Transformers (Positional Encoding, Full Block)

## Constraints & Rules
- Complete static type hinting (`mypy` compliant) for every Python file.
- Prioritize NumPy vectorization over explicit loops.
- Implement every concept in NumPy, PyTorch, TensorFlow, and TinyGrad.
- Require identical output parity tests across all four implementations.
