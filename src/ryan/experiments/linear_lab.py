"""Small, fast tools for linear-forecasting experiments.

Linear models trained with mean squared error have a closed-form solution
(least squares), so every fit here takes seconds and needs no GPU. The models
are the same as LTSF-Linear / NLinear; only the training method differs from
the papers (which use gradient descent).

Conventions follow the papers and src/ltsf_data.py:
  * chronological train / validation / test split from `ts.split_ratios`
  * test windows may take their look-back from the end of the validation period
  * each channel is scaled with its *training* mean and standard deviation
  * errors are MSE in those scaled units, the papers' metric
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def fit_linear(X, Y, ridge=1e-3):
    """Least-squares fit of Y ≈ [X, 1] W, with a tiny ridge for numerical stability."""
    Xb = np.c_[X, np.ones(len(X))]
    A = Xb.T @ Xb
    A[np.diag_indices_from(A)] += ridge * len(X)
    return np.linalg.solve(A, Xb.T @ Y)


def apply_linear(W, X):
    return np.c_[X, np.ones(len(X))] @ W


def split_bounds(ts):
    """Row indices where validation and test start."""
    n = len(ts.values)
    a = int(n * ts.split_ratios[0])
    return a, a + int(n * ts.split_ratios[1])


def channel_windows(ts, channel, L, T, train_frac=1.0):
    """Train and test windows for one channel, scaled with training statistics.

    train_frac < 1 keeps only the most recent fraction of the training split,
    so the test set stays the same while the amount of training data shrinks.
    """
    x = ts.channel(channel).astype(np.float64)
    n_train, n_test = split_bounds(ts)
    mean, std = x[:n_train].mean(), x[:n_train].std()
    z = (x - mean) / std
    start = int(n_train * (1 - train_frac))
    tr = sliding_window_view(z[start:n_train], L + T)
    te = sliding_window_view(z[n_test - L:], L + T)
    return tr[:, :L], tr[:, L:], te[:, :L], te[:, L:]


def forecast_mse(Xtr, Ytr, Xte, Yte, method="nlinear", ridge=1e-3):
    """Test MSE of a linear model. method: 'linear' or 'nlinear' (subtract the last value)."""
    if method == "nlinear":
        ltr, lte = Xtr[:, -1:], Xte[:, -1:]
        W = fit_linear(Xtr - ltr, Ytr - ltr, ridge)
        P = apply_linear(W, Xte - lte) + lte
    else:
        W = fit_linear(Xtr, Ytr, ridge)
        P = apply_linear(W, Xte)
    return ((P - Yte) ** 2).mean()


def baseline_mse(Xte, Yte, period=None):
    """Test MSE of a no-learning baseline: repeat the last value, or repeat the last `period` steps."""
    T = Yte.shape[1]
    if period is None:
        P = np.repeat(Xte[:, -1:], T, axis=1)
    else:
        reps = -(-T // period)
        P = np.tile(Xte[:, -period:], reps)[:, :T]
    return ((P - Yte) ** 2).mean()
