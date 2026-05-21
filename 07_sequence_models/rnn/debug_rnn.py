import numpy as np
from numpy_impl import NumPyRNN
from tinygrad_impl import TinyGradRNN
from tinygrad import Tensor as TG_Tensor

np.random.seed(42)

B = 2
T = 3
D = 4
H = 5

X_np = np.random.randn(B, T, D).astype(np.float32)
h0_np = np.random.randn(B, H).astype(np.float32)
w_xh_np = np.random.randn(D, H).astype(np.float32)
w_hh_np = np.random.randn(H, H).astype(np.float32)
b_h_np = np.random.randn(H).astype(np.float32)

# NumPy calculations
x_0_np = X_np[:, 0, :]
np_prod_x = np.dot(x_0_np, w_xh_np)
np_prod_h = np.dot(h0_np, w_hh_np)
np_sum = np_prod_x + np_prod_h + b_h_np
np_out = np.tanh(np_sum)

# TinyGrad calculations
tg_rnn = TinyGradRNN(D, H)
tg_rnn.w_xh.assign(TG_Tensor(w_xh_np))
tg_rnn.w_hh.assign(TG_Tensor(w_hh_np))
tg_rnn.b_h.assign(TG_Tensor(b_h_np))

x_0_tg = TG_Tensor(X_np)[:, 0, :]
h0_tg = TG_Tensor(h0_np)
tg_prod_x = x_0_tg.dot(tg_rnn.w_xh)
tg_prod_h = h0_tg.dot(tg_rnn.w_hh)
tg_sum = tg_prod_x + tg_prod_h + tg_rnn.b_h
tg_out = tg_sum.tanh()

print("--- INPUTS PARITY ---")
print("x_0 equal:", np.allclose(x_0_np, x_0_tg.numpy()))
print("w_xh equal:", np.allclose(w_xh_np, tg_rnn.w_xh.numpy()))
print("h0 equal:", np.allclose(h0_np, h0_tg.numpy()))
print("w_hh equal:", np.allclose(w_hh_np, tg_rnn.w_hh.numpy()))
print("b_h equal:", np.allclose(b_h_np, tg_rnn.b_h.numpy()))

print("\n--- PRODUCTS PARITY ---")
print("np_prod_x:\n", np_prod_x)
print("tg_prod_x:\n", tg_prod_x.numpy())
print("np_prod_h:\n", np_prod_h)
print("tg_prod_h:\n", tg_prod_h.numpy())

print("\n--- SUM PARITY ---")
print("np_sum:\n", np_sum)
print("tg_sum:\n", tg_sum.numpy())

print("\n--- OUTPUT PARITY ---")
print("np_out:\n", np_out)
print("tg_out:\n", tg_out.numpy())

# Let's run forward on tg_rnn and check step 0 output
tg_forward_out = tg_rnn.forward(TG_Tensor(X_np), h0_tg)
print("\ntg_forward_out step 0:\n", tg_forward_out.numpy()[:, 0, :])
