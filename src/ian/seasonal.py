import math
import torch
from torch import nn, Tensor

class SeasonalNaive(nn.Module):
    """
    Seasonal naive baseline: predicted series are the last observed
    season (period), repeated.

    Step t of the forecast equals the value from `period` steps before it,
    so a period of 24h repeats the last day and 168h repeats the last week.
    """
    def __init__(self, periods: int | list[int], prediction_size: int):
        super().__init__()
        self.periods = periods
        self.prediction_size = prediction_size

    def forward(self, X: Tensor) -> Tensor:
        """
        Input:  (batch, num_channels, lookback_size)
        Output: (batch, num_channels, prediction_size)
        """
        if isinstance(self.periods, list):
            prediction_series = []
            for channel, period in enumerate(self.periods):
                last_season = X[:, channel, -period:]
                reps = math.ceil(self.prediction_size / period)
                channel_prediction = last_season.tile((reps,))[..., :self.prediction_size]
                prediction_series.append(channel_prediction)

            return torch.stack(prediction_series).transpose(0, 1)
        else:
            last_season = X[..., -self.periods:]
            reps = math.ceil(self.prediction_size / self.periods)
            return last_season.tile((reps,))[..., :self.prediction_size]
