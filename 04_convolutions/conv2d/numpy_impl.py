import numpy as np

def get_im2col_indices(x_shape: tuple[int, int, int, int], field_height: int, field_width: int, padding: int = 1, stride: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N, C, H, W = x_shape
    out_height = int((H + 2 * padding - field_height) / stride + 1)
    out_width = int((W + 2 * padding - field_width) / stride + 1)

    i0 = np.repeat(np.arange(field_height), field_width)
    i0 = np.tile(i0, C)
    i1 = stride * np.repeat(np.arange(out_height), out_width)
    j0 = np.tile(np.arange(field_width), field_height * C)
    j1 = stride * np.tile(np.arange(out_width), out_height)
    
    i = i0.reshape(-1, 1) + i1.reshape(1, -1)
    j = j0.reshape(-1, 1) + j1.reshape(1, -1)
    k = np.repeat(np.arange(C), field_height * field_width).reshape(-1, 1)
    return k, i, j

def im2col_indices(x: np.ndarray, field_height: int, field_width: int, padding: int = 1, stride: int = 1) -> np.ndarray:
    p = padding
    x_padded = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode='constant')
    k, i, j = get_im2col_indices(x.shape, field_height, field_width, padding, stride)
    cols = x_padded[:, k, i, j]
    C = x.shape[1]
    cols = cols.transpose(1, 2, 0).reshape(field_height * field_width * C, -1)
    return cols

def col2im_indices(cols: np.ndarray, x_shape: tuple[int, int, int, int], field_height: int = 3, field_width: int = 3, padding: int = 1, stride: int = 1) -> np.ndarray:
    N, C, H, W = x_shape
    H_padded, W_padded = H + 2 * padding, W + 2 * padding
    x_padded = np.zeros((N, C, H_padded, W_padded), dtype=cols.dtype)
    k, i, j = get_im2col_indices(x_shape, field_height, field_width, padding, stride)
    
    cols_reshaped = cols.reshape(C * field_height * field_width, -1, N)
    cols_reshaped = cols_reshaped.transpose(2, 0, 1)
    np.add.at(x_padded, (slice(None), k, i, j), cols_reshaped)
    
    if padding == 0:
        return x_padded
    return x_padded[:, :, padding:-padding, padding:-padding]

class NumPyConv2D:
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
        # Initialize parameters
        self.w = np.random.randn(out_channels, in_channels, kernel_size, kernel_size).astype(np.float32)
        self.b = np.random.randn(out_channels).astype(np.float32)
        
        self.x: np.ndarray = np.array([])
        self.x_col: np.ndarray = np.array([])
        
        self.dw: np.ndarray = np.array([])
        self.db: np.ndarray = np.array([])
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        N, C, H, W = x.shape
        out_h = int((H + 2 * self.padding - self.kernel_size) / self.stride + 1)
        out_w = int((W + 2 * self.padding - self.kernel_size) / self.stride + 1)
        
        # 1. Transform input image to columns
        self.x_col = im2col_indices(x, self.kernel_size, self.kernel_size, padding=self.padding, stride=self.stride)
        
        # 2. Reshape weights to row matrix
        w_row = self.w.reshape(self.out_channels, -1)
        
        # 3. Compute dot product (C_out, N * H_out * W_out)
        out = np.dot(w_row, self.x_col) + self.b.reshape(-1, 1)
        
        # 4. Reshape back to (C_out, H_out, W_out, N) and transpose to (N, C_out, H_out, W_out)
        out = out.reshape(self.out_channels, out_h, out_w, N)
        out = out.transpose(3, 0, 1, 2)
        return out
        
    def backward(self, dout: np.ndarray) -> np.ndarray:
        # dout shape: (N, C_out, H_out, W_out)
        # Transpose to (C_out, H_out, W_out, N) and flatten to (C_out, H_out * W_out * N)
        dout_reshaped = dout.transpose(1, 2, 3, 0).reshape(self.out_channels, -1)
        
        # Gradients for weights and biases
        self.dw = np.dot(dout_reshaped, self.x_col.T).reshape(self.w.shape)
        self.db = np.sum(dout_reshaped, axis=1)
        
        # Gradient with respect to x_col
        w_row = self.w.reshape(self.out_channels, -1)
        dx_col = np.dot(w_row.T, dout_reshaped)
        
        # Transform columns back to image format
        dx = col2im_indices(dx_col, self.x.shape, self.kernel_size, self.kernel_size, padding=self.padding, stride=self.stride)
        return dx
