"""CPU-friendly XGBoost-compatible, LSTM and TCN baselines."""
import torch
from torch import nn
import torch.nn.functional as F


class LSTM(nn.Module):
    def __init__(self, features, hidden=64, horizon=3):
        super(LSTM, self).__init__()
        self.horizon = horizon
        self.rnn = nn.LSTM(features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, horizon * 2)

    def forward(self, x):
        return self.head(self.rnn(x)[0][:, -1]).reshape(x.size(0), self.horizon, 2)


class TCN(nn.Module):
    def __init__(self, features, hidden=64, horizon=3):
        super(TCN, self).__init__()
        self.horizon = horizon
        self.c1 = nn.Conv1d(features, hidden, 3, padding=1)
        self.c2 = nn.Conv1d(hidden, hidden, 3, padding=2, dilation=2)
        self.c3 = nn.Conv1d(hidden, hidden, 3, padding=4, dilation=4)
        self.head = nn.Linear(hidden, horizon * 2)

    def forward(self, x):
        z = x.transpose(1, 2)
        z = F.relu(self.c1(z))
        z = F.relu(self.c2(z)[:, :, :x.size(1)])
        z = F.relu(self.c3(z)[:, :, :x.size(1)])
        return self.head(z[:, :, -1]).reshape(x.size(0), self.horizon, 2)
