import torch
import torch.nn as nn

class PyTorchRNN(nn.Module):
    def __init__(self, in_features: int, hidden_features: int) -> None:
        super().__init__()
        # Use nn.RNN with batch_first=True
        self.rnn = nn.RNN(in_features, hidden_features, num_layers=1, nonlinearity='tanh', bias=True, batch_first=True)
        
    def forward(self, x: torch.Tensor, h0: torch.Tensor | None = None) -> torch.Tensor:
        # Note: nn.RNN expects h0 shape: (num_layers, batch, hidden)
        if h0 is not None:
            # Reshape h0 to (1, B, H)
            h0 = h0.unsqueeze(0)
        out, _ = self.rnn(x, h0)
        return out
