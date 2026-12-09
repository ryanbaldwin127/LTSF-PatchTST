import torch
from torch import nn, Tensor
from typing import NamedTuple

from revin import RevIN

class RLinearParams(NamedTuple):
    num_channels: int  # Number of individual time series in multivariate series.
    lookback_size: int=512
    prediction_size: int=96

    def __str__(self):
        return f"RLin(M={self.num_channels}, L={self.lookback_size}," \
            + f" T={self.prediction_size})"


class RLinear(nn.Module):
    """
    One shared linear layer for all channels, wrapped in RevIN. This is the RLinear
    model described in Revisiting Long-term Time Series Forecasting: An
    Investigation on Linear Mapping (Li et al., 2023).

    To handle distribution shift, each input series is normalized by its own mean
    and standard deviation over the lookback window, so the linear layer only sees
    the series' shape. The prediction is then de-normalized with the same
    statistics.

    RevIN uses affine=False to match PatchTST, so the two models normalize exactly
    the same way.
    """
    def __init__(self, args: RLinearParams):
        super().__init__()
        self.args = args
        self.norm = RevIN(num_features=args.num_channels, affine=False)
        self.linear = nn.Linear(args.lookback_size, args.prediction_size)

    def forward(self, X: Tensor):
        """
        Input: (batch, num_channels, lookback_size)
        Output: (batch, num_channels, prediction_size)

        Each channel is one time series from the multivariate series.
        """
        predictions = self.linear(self.norm(X, mode="norm"))
        return self.norm(predictions, mode="denorm")


class RLinearPerChannel(nn.Module):
    """
    Linear layer per channel, wrapped in RevIN. Combines the two fixes for
    LTSFLinear: RevIN for distribution shift (as in RLinear) and separate
    weights for channels with different characteristics (as in
    LTSFLinearPerChannel).
    """
    def __init__(self, args: RLinearParams):
        super().__init__()
        self.args = args
        self.norm = RevIN(num_features=args.num_channels, affine=False)
        self.linears = nn.ModuleList([
            nn.Linear(args.lookback_size, args.prediction_size) for i in range(args.num_channels)
        ])

    def forward(self, X: Tensor):
        """
        Input: (batch, num_channels, lookback_size)
        Output: (batch, num_channels, prediction_size)

        Each channel is one time series from the multivariate series.
        """
        X = self.norm(X, mode="norm")
        outputs = [self.linears[i](X[:, i, :]) for i in range(X.shape[1])]
        return self.norm(torch.stack(outputs, dim=1), mode="denorm")
