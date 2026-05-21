import torch
import torch.nn as nn

class PyTorchLSTM(nn.Module):
    def __init__(self, in_features: int, hidden_features: int) -> None:
        super().__init__()
        # Use nn.LSTM with batch_first=True
        self.lstm = nn.LSTM(in_features, hidden_features, num_layers=1, bias=True, batch_first=True)
        
    def forward(self, x: torch.Tensor, h0: torch.Tensor | None = None, c0: torch.Tensor | None = None) -> torch.Tensor:
        # nn.LSTM expects states as tuple of shape (1, B, H)
        states = None
        if h0 is not None and c0 is not None:
            states = (h0.unsqueeze(0), c0.unsqueeze(0))
        out, _ = self.lstm(x, states)
        return out
