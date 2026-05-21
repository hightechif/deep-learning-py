# Module 04: Spatial Networks & 2D Convolutions

This module transitions from dense, flat multilayer networks into spatial networks capable of processing 2D structures (such as images). We explore the highly optimized mathematics behind **2D Convolutions** and **MaxPooling**.

---

## 1. Vectorized 2D Convolutions via `im2col` & `col2im`

Standard 2D convolutions slide a weight kernel matrix over spatial input dimensions. A naive nested loop implementation in Python is extremely slow. To achieve production-speed vectorized math in NumPy, we utilize the **`im2col`** (image-to-column) transformation.

### The `im2col` Concept
The `im2col` operation extracts all overlapping sliding spatial windows from an input tensor $X$ of shape $(N, C_{in}, H, W)$ and reshapes them into a single 2D matrix $X_{col}$ of shape:
$$\text{Shape}(X_{col}) = \left( C_{in} \cdot K_H \cdot K_W \;\;,\;\; N \cdot H_{out} \cdot W_{out} \right)$$

Where:
- $K_H, K_W$ are the spatial dimensions of the kernel.
- $H_{out}, W_{out}$ are output spatial dimensions:
  $$H_{out} = \frac{H - K_H + 2P}{S} + 1$$
  $$W_{out} = \frac{W - K_W + 2P}{S} + 1$$

### Fully Vectorized Forward Pass
Once $X$ is converted to $X_{col}$, the convolution kernels $W$ of shape $(C_{out}, C_{in}, K_H, K_W)$ are flattened into a matrix $W_{row}$ of shape:
$$\text{Shape}(W_{row}) = \left( C_{out} \;\;,\;\; C_{in} \cdot K_H \cdot K_W \right)$$

The entire spatial 2D convolution forward pass is computed using a **single, loop-free high-speed matrix multiplication**:
$$Y_{col} = W_{row} \cdot X_{col} + B$$

The resulting $Y_{col}$ of shape $(C_{out}, N \cdot H_{out} \cdot W_{out})$ is then reshaped back to the target spatial format $(N, C_{out}, H_{out}, W_{out})$.

---

## 2. Analytical Backward Pass via `col2im`

During backpropagation, we receive an incoming gradient `dout` of shape $(N, C_{out}, H_{out}, W_{out})$, which we flatten to $dY_{col}$ of shape $(C_{out}, N \cdot H_{out} \cdot W_{out})$.

### Vectorized Parameter Gradients:
$$dW_{row} = dY_{col} \cdot X_{col}^T$$
$$dB = \sum_{\text{axis}=1} dY_{col}$$

### Input Activation Gradient:
To propagate the gradient back to the input activations $X$, we first compute the column gradient matrix:
$$dX_{col} = W_{row}^T \cdot dY_{col}$$

We then apply **`col2im`** (column-to-image). The `col2im` operation sums overlapping sliding window gradient values from $dX_{col}$ back into their original spatial coordinates $(N, C_{in}, H, W)$. Summing over overlapping coordinates accounts for shared weight convolutions across overlapping receptive fields.

---

## 3. MaxPooling

MaxPooling downsamples spatial representations by keeping only the maximum activation within a sliding patch window.

### MaxPooling Backward Routing
Because max pooling is a non-differentiable selection operation, its backpropagation behaves as a **routing switch**:
- During the forward pass, we record the spatial coordinates of the maximum value within each window patch (the "argmax mask").
- During the backward pass, we route the incoming gradient `dout` **only** to those specific argmax coordinates, leaving all other non-maximal coordinates set to zero.
