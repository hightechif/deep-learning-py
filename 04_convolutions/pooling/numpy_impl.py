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

class NumPyMaxPooling2D:
    def __init__(self, pool_size: int = 2, stride: int = 2) -> None:
        self.pool_size = pool_size
        self.stride = stride
        
        self.x: np.ndarray = np.array([])
        self.x_col: np.ndarray = np.array([])
        self.argmax: np.ndarray = np.array([])
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        N, C, H, W = x.shape
        out_h = int((H - self.pool_size) / self.stride + 1)
        out_w = int((W - self.pool_size) / self.stride + 1)
        
        # 1. Reshape x to (N * C, 1, H, W) to treat channels independently
        x_reshaped = x.reshape(N * C, 1, H, W)
        
        # 2. Extract column representation: shape (pool_size * pool_size, N * C * out_h * out_w)
        self.x_col = im2col_indices(
            x_reshaped,
            self.pool_size,
            self.pool_size,
            padding=0,
            stride=self.stride
        )
        
        # 3. Compute Max forward and track argmax indices along rows
        self.argmax = np.argmax(self.x_col, axis=0)
        out = self.x_col[self.argmax, np.arange(self.x_col.shape[1])]
        
        # 4. Reshape out back to NCHW
        # The column layout for the second dimension is (out_h * out_w, N * C)
        out = out.reshape(out_h, out_w, N, C)
        out = out.transpose(2, 3, 0, 1)
        return out
        
    def backward(self, dout: np.ndarray) -> np.ndarray:
        N, C, H, W = self.x.shape
        
        # Initialize column gradient matrix with zeros
        dx_col = np.zeros_like(self.x_col)
        
        # Transpose and flatten dout to match columns layout: shape (out_h * out_w * N * C,)
        dout_flat = dout.transpose(2, 3, 0, 1).ravel()
        
        # Route gradients strictly to the argmax positions of the forward pass
        dx_col[self.argmax, np.arange(dx_col.shape[1])] = dout_flat
        
        # Transform column gradient back to spatial image shape (N * C, 1, H, W)
        dx = col2im_indices(
            dx_col,
            (N * C, 1, H, W),
            self.pool_size,
            self.pool_size,
            padding=0,
            stride=self.stride
        )
        
        # Reshape dx back to original input shape (N, C, H, W)
        dx = dx.reshape(N, C, H, W)
        return dx
