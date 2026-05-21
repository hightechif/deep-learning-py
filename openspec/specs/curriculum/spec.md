# curriculum Specification

## Purpose
TBD - created by archiving change deep-learning-curriculum. Update Purpose after archive.
## Requirements
### Requirement: Numerical Parity across Frameworks
The system MUST ensure that all mathematical operations (predictions, weight updates, backpropagated gradients) are mathematically equivalent across NumPy, PyTorch, TensorFlow, and TinyGrad up to a float precision limit of 1e-5.

#### Scenario: Running linear regression parity check
- **WHEN** inputs and parameters are identical across NumPy, PyTorch, TensorFlow, and TinyGrad
- **THEN** forward outputs and backward gradients match within 1e-5 tolerance

#### Scenario: Running perceptron parity check
- **WHEN** perceptron classification weights are updated
- **THEN** decision boundary updates match within 1e-5 tolerance

### Requirement: Multi-Layer Perceptrons and Activation Functions
The MLP layers and network MUST support ReLU, Sigmoid, and Softmax activation functions, alongside MSE and Categorical CrossEntropy losses.

#### Scenario: MLP activations and loss calculations
- **WHEN** MLP forward and backward passes are evaluated with activations and loss function
- **THEN** loss values and backpropagated gradients match across all four frameworks

### Requirement: Optimization and Regularization Dynamics
The training loop MUST support SGD with Momentum and Adam optimizer updates, along with Inverted Dropout and Bessel-corrected BatchNorm1D.

#### Scenario: Optimizers step updates
- **WHEN** weight updates are performed using SGD with Momentum or Adam
- **THEN** weights after each step match within 1e-5 tolerance

#### Scenario: BatchNorm1D and Dropout operations
- **WHEN** running in train or eval mode with BatchNorm1D and Dropout layers
- **THEN** mean, variance calculations, and outputs match across all frameworks

### Requirement: Spatial Convolutional Neural Networks
The convolution module MUST implement Conv2D (using im2col vectorization in NumPy) and MaxPooling layers.

#### Scenario: Conv2D forward and backward verification
- **WHEN** spatial dimensions, padding, stride, and kernels are initialized
- **THEN** output features and backpropagated gradients match within 1e-5 tolerance

#### Scenario: MaxPooling layer verification
- **WHEN** max-pooling is performed on spatial feature maps
- **THEN** pooled outputs and gradient masks match across all frameworks

### Requirement: Depth and Skip Connections
The depth-handling module MUST implement Residual skip connections and LayerNorm or Add & Norm layers.

#### Scenario: Residual block check
- **WHEN** signals pass through the residual block with skip connections
- **THEN** outputs and backward gradients match across all frameworks

### Requirement: Vector Space and Tokenization
The vector space module MUST implement BPE or character-level tokenization and embedding lookup tables with analytical gradient calculations.

#### Scenario: Embeddings gradients check
- **WHEN** input token indices are looked up in the embedding matrix
- **THEN** forward embeddings and backward lookup gradients match across frameworks

### Requirement: Recurrent Sequence Models
The sequence models module MUST implement vanilla RNN steps, LSTM gate structures, and Backpropagation Through Time (BPTT).

#### Scenario: RNN and LSTM cell state updates
- **WHEN** input sequences are processed sequentially through RNN or LSTM cells
- **THEN** outputs, hidden states, cell states, and BPTT gradients match within 1e-5 tolerance

### Requirement: Encoder-Decoder Architecture
The seq2seq module MUST implement a recurrent Encoder connected to a recurrent Decoder with teacher forcing support.

#### Scenario: Seq2seq autoregressive translation check
- **WHEN** source sequences are encoded and targets are decoded with teacher forcing
- **THEN** generated sequence probabilities match across frameworks

### Requirement: Scaled Dot-Product and Multi-Head Attention
The attention mechanism module MUST implement Scaled Dot-Product Attention and Multi-Head Attention with dimension splitting/merging.

#### Scenario: Multi-head attention forward and backward check
- **WHEN** query, key, and value vectors are projected and processed via multiple heads
- **THEN** attention weights, outputs, and projection gradients match across all frameworks

### Requirement: Complete Transformer Block
The Transformer block MUST combine Multi-Head Attention, Residual connections, LayerNorm, and FeedForward networks into a single, unified Transformer block with Positional Encoding.

#### Scenario: Full Transformer block end-to-end check
- **WHEN** positional encoded sequences are passed through the full Transformer block
- **THEN** forward representations and backward gradients match across NumPy, PyTorch, TensorFlow, and TinyGrad

