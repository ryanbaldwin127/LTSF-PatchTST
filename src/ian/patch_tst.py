import math

import torch
from torch import nn, Tensor
import torch.nn.functional as F
from typing import NamedTuple

from revin import RevIN


def attention(Q, K, V):
    """Scaled dot product attention (notebook 3); broadcasts over any
    leading batch axes."""
    d = Q.shape[-1]
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d)
    weights = F.softmax(scores, dim=-1)
    return weights @ V, weights


class MultiHeadAttention(nn.Module):
    """Multi-head attention with learned projections (notebook 4)."""
    def __init__(self, num_hiddens: int, num_heads: int):
        super().__init__()

        self.num_heads = num_heads
        self.W_q = nn.Linear(num_hiddens, num_hiddens, bias=True)
        self.W_k = nn.Linear(num_hiddens, num_hiddens, bias=True)
        self.W_v = nn.Linear(num_hiddens, num_hiddens, bias=True)
        self.W_o = nn.Linear(num_hiddens, num_hiddens, bias=True)

    def split_heads(self, X: Tensor):
        """(batch, seq, num_hiddens) -> (batch, heads, seq, num_hiddens/heads)"""
        b, seq, _ = X.shape
        return X.reshape(b, seq, self.num_heads, -1).transpose(1, 2)

    def merge_heads(self, X: Tensor):
        """(batch, heads, seq, d_head) -> (batch, seq, num_hiddens)"""
        b, h, seq, d_head = X.shape
        return X.transpose(1, 2).reshape(b, seq, h * d_head)

    def forward(self, queries: Tensor, keys: Tensor, values: Tensor):
        """
        Input: (batch, seq, num_hiddens)
        Output: (batch, seq, num_hiddens)
        """
        # project, then split into heads: each is (batch, heads, seq, d_head)
        Q = self.split_heads(self.W_q(queries))   # (batch, heads, seq, d_head)
        K = self.split_heads(self.W_k(keys))
        V = self.split_heads(self.W_v(values))
        output, self.attention_weights = attention(Q, K, V)
        return self.W_o(self.merge_heads(output))


class PositionWiseFFN(nn.Module):
    """
    The same two-layer MLP applied at every position from class,
    but this time with GELU activation and dropout applied in the FFN.
    """
    def __init__(self, num_hiddens: int, ffn_num_hiddens: int, dropout: float):
        super().__init__()

        # nn.Linear acts on the last dimension, i.e., on each position separately.
        self.net = nn.Sequential(
            nn.Linear(num_hiddens, ffn_num_hiddens),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_num_hiddens, num_hiddens))


    def forward(self, X: Tensor):
        """
        Input: (batch, seq, num_hiddens)
        Output: (batch, seq, num_hiddens)
        """
        return self.net(X)


class AddNorm(nn.Module):
    def __init__(self, num_hiddens, dropout):
        super().__init__()

        # NOTE: the use of BatchNorm here instead of LayerNorm.
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.BatchNorm1d(num_hiddens)

    def forward(self, X: Tensor, Y: Tensor):
        """
        Input: X (batch, seq, num_hiddens),
               Y (batch, seq, num_hiddens)
        Output: (batch, seq, num_hiddens)
        """
        # X: the sublayer's input; Y: the sublayer's output
        residual_update = self.dropout(Y) + X
        return self.norm(residual_update.transpose(1, 2)).transpose(1, 2)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, num_hiddens: int, ffn_num_hiddens: int, num_heads: int, dropout: float):
        super().__init__()
        self.attention = MultiHeadAttention(num_hiddens, num_heads)
        self.addnorm1 = AddNorm(num_hiddens, dropout)
        self.ffn = PositionWiseFFN(num_hiddens, ffn_num_hiddens, dropout)
        self.addnorm2 = AddNorm(num_hiddens, dropout)

    def forward(self, X: Tensor):
        """
        Input/Output: (batch * num_channels, num_patches, num_hiddens)
        """
        Y = self.addnorm1(X, self.attention(X, X, X))
        return self.addnorm2(Y, self.ffn(Y))


class PatchPositionalEmbedding(nn.Module):
    """
    Produce 'embeddings' of patches through:
    - A linear project that maps patches in dimension `p` to dimension `d = num_hiddens`.
    - A trained lookup matrix that encodes position of `N` patches.

    Output of this layer is flattened in the (batch x channel) dimension so input into
    MultiHeadAttention is the standard (samples, sequence, embed_d) shape.
    """
    def __init__(self, num_patches: int, patch_size: int, num_hiddens: int):
        super().__init__()
        self.W_patch = nn.Linear(patch_size, num_hiddens, bias=True)

        W_position = torch.empty((num_patches, num_hiddens))
        nn.init.uniform_(W_position, -0.02, 0.02)
        self.W_position = nn.Parameter(W_position)

    def forward(self, X: Tensor):
        """
        Input: (batch * num_channels, num_patches, patch_size)
        Output: (batch * num_channels, num_patches, num_hiddens)
        """
        return self.W_patch(X) + self.W_position


class Patcher(nn.Module):
    def __init__(self, patch_size: int, stride: int):
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride
        self.padding = nn.ReplicationPad1d((0, stride))

    def forward(self, X: Tensor):
        """
        Input: (batch, num_channels, lookback_size)
        Output: (batch, num_channels, num_patches, patch_size)
        """
        return self.padding(X).unfold(dimension=-1, size=self.patch_size, step=self.stride)


class PatchTSTParams(NamedTuple):
    num_channels: int  # Number of individual time series in multivariate series.
    patch_size: int=16
    stride: int=8
    lookback_size: int=512
    prediction_size: int=96
    num_hiddens: int=128
    ffn_num_hiddens: int=256
    num_heads: int=16
    num_blocks: int=3
    dropout: float=0.2
    use_revin: bool=True  # False disables RevIN normalization, e.g. for ablations.

    def __str__(self):
        revin = "" if self.use_revin else ", RevIN=off"
        return f"PatchTST(M={self.num_channels}, L={self.lookback_size}," \
            + f" T={self.prediction_size}, P={self.patch_size}, S={self.stride}{revin})"


class PatchTST(nn.Module):
    """
    PatchTST architecture. Default parameter values are from the original paper.

    The default lookback window size of 512 time steps produces 64 patches with the
    default patch size of 16 and stride of 8. Another common variant is a
    lookback size of 336, producing 42 patches.

    The original paper tests models over prediction time horizons of 96, 192, 336,
    and 720. In the official source code, dropout is applied after positional encoding
    and in the transformer encoder block.
    """
    def __init__(self, args: PatchTSTParams):
        super().__init__()
        self.args = args
        self.num_patches = int((args.lookback_size - args.patch_size) / args.stride) + 2

        # Normalization layer standardizes each channel individually. None when disabled.
        self.norm = RevIN(num_features=args.num_channels, affine=False) if args.use_revin else None
        self.patch = Patcher(args.patch_size, args.stride)
        self.embedding = PatchPositionalEmbedding(self.num_patches, args.patch_size, args.num_hiddens)
        self.dropout = nn.Dropout(args.dropout)

        self.blks = nn.ModuleList([
            TransformerEncoderBlock(args.num_hiddens, args.ffn_num_hiddens, args.num_heads, args.dropout)
            for _ in range(args.num_blocks)
        ])

        self.decoder = nn.Sequential(
            nn.Flatten(start_dim=-2),
            nn.Linear(self.num_patches * args.num_hiddens, args.prediction_size))

    def forward(self, X: Tensor):
        """
        Input: (batch, num_channels, lookback_size)
        Output: (batch, num_channels, prediction_size)

        Each channel is one time series from the multivariate series.
        """
        batch, num_channels, _ = X.shape

        # (batch, num_channels, num_patches, patch_size)
        if self.norm is not None:
            X = self.norm(X, mode="norm")
        patched_X = self.patch(X)
        assert self.num_patches == patched_X.shape[2], \
            f"Expected num patches = {self.num_patches}. Actual = {patched_X.shape[2]}"

        # (batch * num_channels, num_patches, num_hiddens)
        # Batch and channels flattened together.
        X_batch_channel_flattened = patched_X.flatten(start_dim=0, end_dim=1)
        patch_embeds: Tensor = self.dropout(self.embedding(X_batch_channel_flattened))

        for blk in self.blks:
            patch_embeds = blk(patch_embeds)

        # (batch, num_channels, num_patches, num_hiddens)
        # NOTE: The official code transposes the last two dimensions before feeding into
        # the decoder head. It shouldn't matter, but perhaps worth investigating if this
        # doesn't perform...
        patch_embeds = patch_embeds.unflatten(dim=0, sizes=(batch, num_channels))
        predictions = self.decoder(patch_embeds)
        if self.norm is not None:
            predictions = self.norm(predictions, mode="denorm")
        return predictions
