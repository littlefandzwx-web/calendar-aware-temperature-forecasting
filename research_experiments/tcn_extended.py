"""Three causal layers, with contiguous lag coverage from 0 to 26."""
from torch import nn
from torch.nn import functional as F


class TCNExtended(nn.Module):
    dilations = (1, 3, 9)
    receptive_field = 1 + 2 * sum(dilations)

    def __init__(self, features, hidden=64, horizon=3):
        super().__init__()
        self.horizon = horizon
        self.layers = nn.ModuleList([
            nn.Conv1d(features if i == 0 else hidden, hidden, 3, dilation=d)
            for i, d in enumerate(self.dilations)
        ])
        self.head = nn.Linear(hidden, horizon * 2)

    def encode(self, x):
        z = x.transpose(1, 2)
        for conv in self.layers:
            left = (conv.kernel_size[0] - 1) * conv.dilation[0]
            z = F.relu(conv(F.pad(z, (left, 0))))
        return z

    def forward(self, x):
        return self.head(self.encode(x)[:, :, -1]).reshape(x.size(0), self.horizon, 2)

