import torch
import torch.nn as nn

class PyTorchSeq2Seq(nn.Module):
    def __init__(self, in_features: int, hidden_features: int) -> None:
        super().__init__()
        self.encoder = nn.RNN(in_features, hidden_features, num_layers=1, nonlinearity='tanh', bias=True, batch_first=True)
        self.decoder = nn.RNN(in_features, hidden_features, num_layers=1, nonlinearity='tanh', bias=True, batch_first=True)
        
    def forward(self, x_enc: torch.Tensor, x_dec: torch.Tensor) -> torch.Tensor:
        # Encoder
        _, h_enc = self.encoder(x_enc)  # h_enc shape: (1, B, H)
        
        # Decoder uses final encoder state h_enc as its initial state
        out_dec, _ = self.decoder(x_dec, h_enc)
        return out_dec
