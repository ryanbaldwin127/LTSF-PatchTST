
import torch
from torch import nn, Tensor
from typing import NamedTuple

class LTSFLinearParams(NamedTuple):
    num_channels: int  # Number of individual time series in multivariate series.
    lookback_size: int=512
    prediction_size: int=96

    def __str__(self):
        return f"Lin(M={self.num_channels}, L={self.lookback_size}," \
            + f" T={self.prediction_size}"


class LTSFLinearPerChannel(nn.Module):
    """Linear layer per channel."""
    def __init__(self, args: LTSFLinearParams):
        super().__init__()
        self.args = args
        self.linears = nn.ModuleList([
            nn.Linear(args.lookback_size, args.prediction_size) for i in range(args.num_channels)
        ])

    def forward(self, X: Tensor):
        """
        Input: (batch, num_channels, lookback_size)
        Output: (batch, num_channels, prediction_size)

        Each channel is one time series from the multivariate series.
        """
        outputs = [self.linears[i](X[:, i, :]) for i in range(X.shape[1])]
        return torch.stack(outputs, dim=1)


class LTSFLinear(nn.Module):
    """
    One shared linear layer for all channels. This is the basic linear projection
    described in the "Embarrassingly Simple Baseline for LTSF" section of
    Are Transformers Effective for Time Series Forecasting?.
    """
    def __init__(self, args: LTSFLinearParams):
        super().__init__()
        self.args = args
        self.linear = nn.Linear(args.lookback_size, args.prediction_size)

    def forward(self, X: Tensor):
        """
        Input: (batch, num_channels, lookback_size)
        Output: (batch, num_channels, prediction_size)

        Each channel is one time series from the multivariate series.
        """
        return self.linear(X)
