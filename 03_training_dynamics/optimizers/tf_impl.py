import typing
from typing import Any

try:
    import tensorflow as tf
except ImportError:
    tf = None  # type: ignore

class TFSGDMomentum:
    def __init__(self, w_init: Any, lr: float = 0.01, momentum: float = 0.9) -> None:
        if tf is not None:
            self.w = tf.Variable(w_init)
            self.optimizer = tf.keras.optimizers.SGD(learning_rate=lr, momentum=momentum)
        else:
            self.w, self.optimizer = None, None
            
    def step(self, grad: Any) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        self.optimizer.apply_gradients([(grad, self.w)])
        return self.w.read_value()

class TFAdam:
    def __init__(self, w_init: Any, lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        if tf is not None:
            self.w = tf.Variable(w_init)
            self.optimizer = tf.keras.optimizers.Adam(learning_rate=lr, beta_1=beta1, beta_2=beta2, epsilon=eps)
        else:
            self.w, self.optimizer = None, None
            
    def step(self, grad: Any) -> Any:
        if tf is None:
            raise ImportError("TensorFlow is not installed.")
        self.optimizer.apply_gradients([(grad, self.w)])
        return self.w.read_value()
