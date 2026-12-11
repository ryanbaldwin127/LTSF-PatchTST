"""Small transformers that differ only in how they make tokens from M channels.

  independent : a token is a patch of one channel; each channel is its own sequence (PatchTST)
  step        : a token is one time step of all channels; one sequence of L tokens (Informer-style)
  patch       : a token is a patch of one channel; all channels' patches in ONE sequence,
                with a learned channel embedding (the design in Ian's animation)

Everything else is shared: Ian's TransformerEncoderBlock (from patchtst.py), the model
width, depth and training loop. No RevIN, since the synthetic data is already standardized
and per-window normalization would blur the exact cross-channel sums we want to learn.
"""
import copy

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from patchtst import TransformerEncoderBlock
from pretrain import sincos_positions


class TokenTransformer(nn.Module):
    def __init__(self, design, M, L, T, P=16, S=8, D=64, heads=4, blocks=2, ffn=128, dropout=0.1):
        super().__init__()
        self.design, self.M, self.P, self.S, self.T = design, M, P, S, T
        if design == "step":
            n_tokens = L
            self.W_in = nn.Linear(M, D)                         # all channels' values at one step
            self.head = nn.Linear(L * D, M * T)
        else:
            n_tokens = (L - P) // S + 1                         # patches per channel
            self.W_in = nn.Linear(P, D)                         # one channel's patch
            self.head = nn.Linear(n_tokens * D, T)              # shared by every channel
            if design == "patch":
                self.channel = nn.Parameter(torch.randn(M, D))  # tells the channels apart
        self.pos = nn.Parameter(sincos_positions(n_tokens, D))
        self.blks = nn.ModuleList([TransformerEncoderBlock(D, ffn, heads, dropout) for _ in range(blocks)])

    def encode(self, h):
        for blk in self.blks:
            h = blk(h)
        return h

    def forward(self, x):                                       # x: (B, M, L) -> (B, M, T)
        B, M, _ = x.shape
        if self.design == "step":
            h = self.encode(self.W_in(x.transpose(1, 2)) + self.pos)          # (B, L, D)
            return self.head(h.flatten(1)).reshape(B, M, self.T)
        p = x.unfold(-1, self.P, self.S)                                      # (B, M, N, P)
        h = self.W_in(p) + self.pos                                           # (B, M, N, D)
        N, D = h.shape[2], h.shape[3]
        if self.design == "independent":
            h = self.encode(h.reshape(B * M, N, D)).reshape(B, M, N * D)      # channels folded into batch
        else:
            h = h + self.channel[:, None, :]
            h = self.encode(h.reshape(B, M * N, D)).reshape(B, M, N * D)      # one sequence per window
        return self.head(h)


def n_attention_scores(design, M, L, P=16, S=8):
    """Attention scores per window, per head and layer."""
    N = (L - P) // S + 1
    return {"independent": M * N * N, "step": L * L, "patch": (M * N) ** 2}[design]


def fit(model, train, val, device, n_eval, epochs=40, batch_size=64, lr=1e-3, patience=5, seed=0):
    """Adam on the MSE of the first n_eval channels; keeps the best validation weights."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr, Ytr = (torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)) for a in train)
    best, best_state, wait = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        for idx in np.array_split(rng.permutation(len(Xtr)), max(1, len(Xtr) // batch_size)):
            xb, yb = Xtr[idx].to(device), Ytr[idx, :n_eval].to(device)
            loss = F.mse_loss(model(xb)[:, :n_eval], yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = channel_mse(model, *val, device, n_eval).mean()
        if v < best:
            best, best_state, wait = v, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def channel_mse(model, X, Y, device, n_eval, batch_size=512):
    """Test MSE of each of the first n_eval channels."""
    model.eval()
    err = np.zeros(n_eval)
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch_size], dtype=np.float32)).to(device)
        pred = model(xb)[:, :n_eval].cpu().numpy()
        err += ((pred - Y[i:i + batch_size, :n_eval]) ** 2).mean(-1).sum(0)
    return err / len(X)
