# Tasks: Deep Learning Curriculum Project

## Phase 1: Environment and Foundations
- [x] Initialize Python virtual environment with dependencies (`numpy`, `torch`, `tensorflow`, `tinygrad`, `pytest`, `mypy`).
- [x] Scaffold the project directory structure for the 10 modules.
- [x] Create a utility file `testing_utils.py` with helper functions for parity assertion across the 4 frameworks.
- [x] Implement `01_fundamentals/linear_regression` (NumPy, PyTorch, TF, TinyGrad) and `test_parity.py`.
- [x] Implement `01_fundamentals/perceptron` and `test_parity.py`.

## Phase 2: Multilayer Perceptrons & Training
- [x] Implement `02_multilayer_perceptrons/activations` (ReLU, Sigmoid, Softmax) across frameworks.
- [x] Implement `02_multilayer_perceptrons/losses` (MSE, CrossEntropy) across frameworks.
- [x] Implement `02_multilayer_perceptrons/mlp_network` (Dense layers, backward pass propagation) and `test_parity.py`.
- [x] Implement `03_training_dynamics/optimizers` (SGD with Momentum, Adam) and test step updates.
- [x] Implement `03_training_dynamics/regularization` (Dropout, BatchNorm) and verify train/eval mode parity.

## Phase 3: Spatial and Deep Networks
- [x] Implement `04_convolutions/conv2d` (forward and backward pass using im2col for NumPy) and `test_parity.py`.
- [x] Implement `04_convolutions/pooling` (MaxPooling).
- [x] Implement `05_the_depth_problem/residual_block` demonstrating Add & Norm skip connections.

## Phase 4: Sequence Models Preparation
- [x] Implement `06_vector_space/tokenization` (Basic BPE or character-level logic).
- [x] Implement `06_vector_space/embeddings` (Look-up tables and gradients).
- [x] Implement `07_sequence_models/rnn` (Vanilla RNN step and BPTT).
- [x] Implement `07_sequence_models/lstm` (Gates and cell states) and verify BPTT parity.

## Phase 5: Transformers
- [x] Implement `08_seq2seq/encoder_decoder` connecting an RNN encoder to an RNN decoder.
- [x] Implement `09_attention_mechanisms/scaled_dot_product` and `test_parity.py`.
- [x] Implement `09_attention_mechanisms/multi_head_attention` ensuring dimension splitting works correctly across frameworks.
- [x] Implement `10_transformers/positional_encoding` (Sine/Cosine generation).
- [x] Implement `10_transformers/transformer_block` (Combining Multi-Head Attention, Residuals, LayerNorm, and FeedForward layers).
- [x] Final end-to-end integration test validating a forward/backward pass of the full Transformer block across NumPy, PyTorch, TF, and TinyGrad.
