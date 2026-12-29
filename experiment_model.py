"""Multivariate models, separate from the original univariate models."""
import torch
from torch import nn
from src.models.kan import KAN
from src.layers import KANLinear
from src.models.transformer import EncoderLayer, PositionalEncoding


class ForecastModel(nn.Module):
    def __init__(self, name, features, history=24, horizon=3, hidden=32,
                 target_indices=(0, 1), residual=False):
        super(ForecastModel, self).__init__()
        self.name, self.horizon, self.residual = name, horizon, residual
        self.register_buffer('target_indices', torch.tensor(target_indices, dtype=torch.long))
        if name == 'kan':
            self.network = KAN([features * history, hidden, horizon * 2])
        else:
            self.projection = nn.Linear(features, hidden)
            self.position = PositionalEncoding(hidden, history)
            self.encoder = EncoderLayer(hidden, 2, hidden * 2, 0.1)
            self.head = (KANLinear(hidden, horizon * 2) if name == 'kansformer'
                         else nn.Linear(hidden, horizon * 2))

    def forward(self, x):
        if self.name == 'kan':
            output = self.network(x.reshape(x.size(0), -1))
        else:
            encoded = self.position(self.projection(x).permute(1, 0, 2))
            # All input timestamps are observed history; no future inputs.
            mask = x.new_zeros(x.size(1), x.size(1))
            output = self.head(self.encoder(encoded, mask)[-1])
        output = output.reshape(x.size(0), self.horizon, 2)
        if self.residual:
            last_target = torch.index_select(x[:, -1, :], -1, self.target_indices)
            output = output + last_target.unsqueeze(1)
        return output
