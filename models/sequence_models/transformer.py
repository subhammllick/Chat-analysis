import torch.nn as nn

class TransformerModel(nn.Module):
    def __init__(self, dim):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=4)
        self.encoder = nn.TransformerEncoder(layer, 2)
        self.fc = nn.Linear(dim, 1)

    def forward(self, x):
        h = self.encoder(x)
        return self.fc(h.mean(dim=1))
