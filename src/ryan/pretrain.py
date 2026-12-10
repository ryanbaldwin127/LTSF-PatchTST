"""Masked self-supervised pretraining for PatchTST (Nie et al., ICLR 2023, §3.2 and §4.2).

Built from the same blocks as Ian's model (imported from patchtst.py): RevIN, the patch
embedding and the transformer encoder. What is new here:

  * non-overlapping patches (stride = patch length), as the paper uses for pretraining
  * random masking of whole patches with zeros, and a reconstruction head (D -> P)
  * a forecasting head (flatten + linear, as in supervised PatchTST) that can be trained
    on top of the pretrained encoder, frozen ("linear probing") or not ("fine-tuning")

Every series here is univariate: channels are handled by folding them into the batch,
exactly as in channel-independent PatchTST.
"""
import copy

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from patchtst import RevIN, PatchPositionalEmbedding, TransformerEncoderBlock


def sincos_positions(N, D):
    """The original transformer's sine/cosine position encoding, shape (N, D)."""
    pos = torch.arange(N)[:, None]
    angle = pos / 10000 ** (torch.arange(0, D, 2) / D)
    pe = torch.zeros(N, D)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(angle), torch.cos(angle)
    return pe


class PatchEncoder(nn.Module):
    """RevIN -> non-overlapping patches -> patch embedding -> transformer encoder.

    The learned position embedding starts from sine/cosine values instead of Ian's
    uniform(-0.02, 0.02): masked patches are all zeros, so their position is the only thing
    that tells them apart, and with tiny initial values pretraining barely gets started."""

    def __init__(self, L, P, D=128, heads=16, blocks=3, ffn=256, dropout=0.2, sincos_init=True):
        super().__init__()
        self.L, self.P, self.N = L, P, L // P
        self.norm = RevIN(num_features=1, affine=False)
        self.embedding = PatchPositionalEmbedding(self.N, P, D)
        if sincos_init:
            with torch.no_grad():
                self.embedding.W_position.copy_(sincos_positions(self.N, D))
        self.dropout = nn.Dropout(dropout)
        self.blks = nn.ModuleList([TransformerEncoderBlock(D, ffn, heads, dropout) for _ in range(blocks)])

    def patches(self, x):
        """(B, L) -> normalized patches (B, N, P). Keeps the RevIN statistics for denorm."""
        z = self.norm(x[:, None, :], mode="norm")[:, 0]
        return z.unfold(-1, self.P, self.P)

    def encode(self, patches):
        """(B, N, P) -> tokens (B, N, D)."""
        h = self.dropout(self.embedding(patches))
        for blk in self.blks:
            h = blk(h)
        return h


class MaskedPretrainer(nn.Module):
    """Encoder + reconstruction head: hide some patches, predict their values."""

    def __init__(self, encoder, mask_ratio=0.4):
        super().__init__()
        self.encoder, self.mask_ratio = encoder, mask_ratio
        self.recon = nn.Linear(encoder.embedding.W_patch.out_features, encoder.P)   # D -> P

    def forward(self, x, mask=None):
        """Returns (patches, mask, reconstruction), all (B, N, P) except mask (B, N)."""
        p = self.encoder.patches(x)
        if mask is None:
            mask = torch.rand(p.shape[:2], device=p.device) < self.mask_ratio
        visible = p.masked_fill(mask[..., None], 0.0)        # masked patches become zeros
        return p, mask, self.recon(self.encoder.encode(visible))

    def loss(self, x):
        p, mask, rec = self(x)
        return ((rec - p) ** 2)[mask].mean()                  # error on the hidden patches only


class Forecaster(nn.Module):
    """Encoder + flatten-and-linear head: the supervised PatchTST forecaster."""

    def __init__(self, encoder, T):
        super().__init__()
        self.encoder = encoder
        D = encoder.embedding.W_patch.out_features
        self.head = nn.Sequential(nn.Flatten(start_dim=-2), nn.Linear(encoder.N * D, T))

    def forward(self, x):
        y = self.head(self.encoder.encode(self.encoder.patches(x)))      # normalized units
        return self.encoder.norm(y[:, None, :], mode="denorm")[:, 0]     # back to the input's scale


def _batches(n, batch_size, rng):
    idx = rng.permutation(n)
    for i in range(0, n, batch_size):
        yield idx[i:i + batch_size]


def pretrain(model, X, device, steps=3000, batch_size=256, lr=1e-3, seed=0, log_every=500):
    """Masked pretraining on look-back windows X (n, L). Returns the loss history."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    history = []
    for step in range(steps):
        xb = torch.from_numpy(X[rng.integers(0, len(X), batch_size)]).to(device)
        loss = model.loss(xb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        history.append(loss.item())
        if log_every and (step + 1) % log_every == 0:
            print(f"step {step + 1:5d}  masked-patch MSE {np.mean(history[-log_every:]):.3f}")
    return history


@torch.no_grad()
def mse(model, X, Y, device, batch_size=1024):
    model.eval()
    err = 0.0
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(device)
        yb = torch.from_numpy(Y[i:i + batch_size]).to(device)
        err += F.mse_loss(model(xb), yb, reduction="sum").item()
    return err / Y.size


def fit_forecaster(model, train, val, device, freeze_encoder=False, epochs=30, batch_size=64, lr=1e-4,
                   patience=5, seed=0):
    """Train a Forecaster on MSE and keep the best validation weights.

    freeze_encoder=True is linear probing: only the head learns, and the encoder stays in
    eval mode so its dropout and BatchNorm statistics do not change either."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model.to(device)
    for p in model.encoder.parameters():
        p.requires_grad_(not freeze_encoder)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    (X, Y), best, best_state, wait = train, float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        if freeze_encoder:
            model.encoder.eval()
        for idx in _batches(len(X), batch_size, rng):
            xb, yb = torch.from_numpy(X[idx]).to(device), torch.from_numpy(Y[idx]).to(device)
            loss = F.mse_loss(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = mse(model, *val, device)
        if v < best:
            best, best_state, wait = v, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return best
