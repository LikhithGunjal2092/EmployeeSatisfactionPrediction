import torch
import torch.nn as nn

class MLPRegressor(nn.Module):
    def __init__(self, in_dim: int, hidden_dims=(256,128,64), dropout=0.2, use_batchnorm=True, output_activation=None):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)
        self.output_activation = output_activation  # e.g., torch.sigmoid if target in [0,1]
    def forward(self, x):
        out = self.net(x)
        if self.output_activation is not None:
            out = self.output_activation(out)
        return out
