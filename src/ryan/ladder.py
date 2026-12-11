"""Models and data for the "model ladder" experiment: Linear -> vanilla transformer ->
NLinear / DLinear -> PatchTST.

Linear, NLinear and PatchTST are Ian's modules (src/ian/). This file adds the two that
were missing, DLinear and a vanilla transformer, a synthetic data generator with one knob
per property (trend, period dilation), and a shared training loop.
"""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parents[1] / "ian"))
from linear import LTSFLinear, LTSFLinearParams          # noqa: E402  (Ian's)
from n_linear import NLinear, NLinearParams              # noqa: E402  (Ian's)
from patch_tst import PatchTST, PatchTSTParams           # noqa: E402  (Ian's)
from token_designs import TokenTransformer               # noqa: E402


class DLinear(nn.Module):
    """Zeng et al.'s DLinear: split the look-back into a moving-average trend and the
    remainder, apply one linear layer to each (shared across channels), and add them."""

    def __init__(self, L, T, kernel=25):
        super().__init__()
        self.kernel = kernel
        self.trend = nn.Linear(L, T)
        self.seasonal = nn.Linear(L, T)

    def forward(self, x):                                       # (B, M, L) -> (B, M, T)
        B, M, L = x.shape
        pad = (self.kernel - 1) // 2
        z = F.pad(x.reshape(B * M, 1, L), (pad, self.kernel - 1 - pad), mode="replicate")
        trend = F.avg_pool1d(z, self.kernel, stride=1).reshape(B, M, L)
        return self.trend(trend) + self.seasonal(x - trend)


def make_model(name, M, L, T, small=False):
    """The five models of the ladder. small=True uses the paper's reduced PatchTST for small
    datasets (H = 4, D = 16, F = 128; Nie et al., Appendix A.1.4)."""
    D, heads, ffn = (16, 4, 128) if small else (128, 16, 256)
    if name == "Linear":
        return LTSFLinear(LTSFLinearParams(num_channels=M, lookback_size=L, prediction_size=T))
    if name == "NLinear":
        return NLinear(NLinearParams(num_channels=M, lookback_size=L, prediction_size=T))
    if name == "DLinear":
        return DLinear(L, T)
    if name == "Vanilla transformer":
        # one token per time step holding all channels, no normalization: the pre-PatchTST design.
        # Smaller than PatchTST (2 blocks, D = 64) because attention over all L steps is slow.
        return TokenTransformer("step", M, L, T, D=min(D, 64), heads=min(heads, 8), blocks=2,
                                ffn=min(ffn, 128), dropout=0.2)
    if name == "PatchTST":
        return PatchTST(PatchTSTParams(num_channels=M, lookback_size=L, prediction_size=T,
                                       num_hiddens=D, num_heads=heads, ffn_num_hiddens=ffn))
    raise ValueError(name)


MODELS = ["Linear", "Vanilla transformer", "NLinear", "DLinear", "PatchTST"]


def synthetic(n_steps=20000, M=3, trend=0.0, shift=0.0, dilation=0.0, noise=0.3, seed=0):
    """M channels of a repeating daily shape (period 24, random harmonics) plus noise.

    trend:    the level rises steadily by this much over the whole series (in units of the
              shape's std), so training already shows a moving level.
    shift:    the level jumps up by this much (in units of the shape's std) where validation
              starts, so the training data never shows a change of level at all.
    dilation: how far the clock speed swings (0 = a fixed period). The period stretches and
              shrinks slowly, between 24 / (1 + dilation) and 24 / (1 - dilation) steps.
    Returns an object with .values (n_steps, M) and .split_ratios, like ltsf_data.load().
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps)
    rate = 1 + dilation * np.sin(2 * np.pi * t / (40 * 24))           # one swing every ~40 days
    tau = np.cumsum(rate)                                              # the warped clock
    cols = []
    for _ in range(M):
        phase = 2 * np.pi * (tau / 24 + rng.uniform())
        coef = rng.normal(size=(3, 2)) / np.array([1, 2, 3])[:, None]
        shape = sum(c[0] * np.sin(k * phase) + c[1] * np.cos(k * phase) for k, c in zip((1, 2, 3), coef))
        level = trend * t / n_steps + np.where(t >= int(0.7 * n_steps), shift, 0.0)
        cols.append(shape / shape.std() + level + noise * rng.standard_normal(n_steps))
    return SimpleNamespace(values=np.stack(cols, 1).astype(np.float32), split_ratios=(0.7, 0.1, 0.2))


def _tensor(a):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))


@torch.no_grad()
def test_mse(model, X, Y, device, batch_size=256):
    model.eval()
    err = 0.0
    for i in range(0, len(X), batch_size):
        err += F.mse_loss(model(_tensor(X[i:i + batch_size]).to(device)),
                          _tensor(Y[i:i + batch_size]).to(device), reduction="sum").item()
    return err / Y.size


def fit(model, data, device, epochs=30, batch_size=64, lr=1e-3, patience=4, seed=0, max_batches=None):
    """Adam on MSE with early stopping on validation; returns the model with its best weights.
    max_batches caps the batches per epoch (a random subset each epoch) for large datasets."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr, Ytr = data["train"]
    best, best_state, wait = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        batches = np.array_split(rng.permutation(len(Xtr)), max(1, len(Xtr) // batch_size))
        for idx in batches[:max_batches]:
            loss = F.mse_loss(model(_tensor(Xtr[idx]).to(device)), _tensor(Ytr[idx]).to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = test_mse(model, *data["val"], device)
        if v < best:
            best, best_state, wait = v, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model


def run_ladder(datasets, device, L=336, cache=None, log=print):
    """Train every model on every dataset; returns {dataset: {model: (test MSE, example forecast)}}.

    datasets: {name: (ts, T, small, train_kwargs)}. Results are stored in the JSON file `cache`
    (if given) so a rerun only trains what is missing. The example forecast is channel 0 of the
    first test window, kept for plotting.
    """
    import json
    results = json.load(open(cache)) if cache and Path(cache).exists() else {}
    from patchtst import split_windows
    for dname, (ts, T, small, kw) in datasets.items():
        data = None
        for name in MODELS:
            if name in results.get(dname, {}):
                continue
            data = data or split_windows(ts, L, T)
            M = ts.values.shape[1]
            lr = 1e-4 if name in ("PatchTST", "Vanilla transformer") and not ts_is_synthetic(ts) else 1e-3
            model = fit(make_model(name, M, L, T, small=small), data, device, lr=lr, **kw)
            X, Y = data["test"]
            with torch.no_grad():
                example = model(_tensor(X[:1]).to(device))[0, 0].cpu().numpy().tolist()
            results.setdefault(dname, {})[name] = [test_mse(model, X, Y, device), example]
            log(f"{dname:18s} {name:20s} {results[dname][name][0]:.3f}")
            if cache:
                Path(cache).parent.mkdir(exist_ok=True)
                json.dump(results, open(cache, "w"))
    return results


def ts_is_synthetic(ts):
    return isinstance(ts, SimpleNamespace)
