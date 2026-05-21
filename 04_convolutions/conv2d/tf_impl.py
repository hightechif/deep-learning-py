from typing import Any

try:
    import tensorflow as tf
except ImportError:
    tf = None  # type: ignore

class TFConv2D:
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0) -> None:
        if tf is not None:
            # Note: TF supports Conv2D with padding="valid" (0 padding) or "same" (same padding).
            # To support arbitrary integer padding, we can use tf.keras.layers.ZeroPadding2D or tf.pad.
            self.padding = padding
            self.stride = stride
            self.in_channels = in_channels
            self.out_channels = out_channels
            self.kernel_size = kernel_size
            
            # Create Conv2D layer (without pad internally, we will pad manually in forward)
            self.conv = tf.keras.layers.Conv2D(
                filters=out_channels,
                kernel_size=kernel_size,
                strides=stride,
                padding='valid',
                data_format='channels_first',
                use_bias=True
            )
            # Build layer weights on a dummy forward pass shape (N, C, H, W)
            self.conv.build((None, in_channels, None, None))
        else:
            self.conv = None
            
    def forward(self, x: Any) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        # Apply manual padding to NCHW input
        if self.padding > 0:
            # Pad dimensions: [Batch, Channel, Height, Width]
            # Pads only Height and Width:
            paddings = [[0, 0], [0, 0], [self.padding, self.padding], [self.padding, self.padding]]
            x = tf.pad(x, paddings, mode='CONSTANT')
        return self.conv(x)
