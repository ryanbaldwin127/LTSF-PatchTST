import torch
from torch import nn, Tensor
from typing import NamedTuple

class NLinearParams(NamedTuple):
    num_channels: int  # Number of individual time series in multivariate series.
    lookback_size: int=512
    prediction_size: int=96

    def __str__(self):
        return f"NLin(M={self.num_channels}, L={self.lookback_size}," \
            + f" T={self.prediction_size})"


class NLinear(nn.Module):
    """
    One shared linear layer for all channels, wrapped in a simple normalization.
    This is the NLinear model described in the "Embarrassingly Simple Baseline for
    LTSF" section of Are Transformers Effective for Time Series Forecasting?.

    To handle distribution shift, each input series is first shifted by subtracting
    its last value, so the linear layer only sees the series relative to where it
    currently is. The subtracted value is added back to the prediction.
    """
    def __init__(self, args: NLinearParams):
        super().__init__()
        self.args = args
        self.linear = nn.Linear(args.lookback_size, args.prediction_size)

    def forward(self, X: Tensor):
        """
        Input: (batch, num_channels, lookback_size)
        Output: (batch, num_channels, prediction_size)

        Each channel is one time series from the multivariate series.
        """
        last_value = X[:, :, -1:].detach()  # (batch, num_channels, 1)
        return self.linear(X - last_value) + last_value
