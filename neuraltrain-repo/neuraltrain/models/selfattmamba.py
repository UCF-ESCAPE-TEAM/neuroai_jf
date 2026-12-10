"""Per-electrode CNN + electrode self-attention + bidirectional Mamba (SelfAttMamba).

    EMG (B, C, T)
      --> WindowNorm            z-score of every electrode over the window (no parameters)
      --> ElectrodeStem         the SAME small 1-D CNN on every electrode separately
                                (weights shared), 2 kHz -> 50 Hz; electrodes are NOT mixed
                                -> one token per electrode and per frame   (B, T', C, E)
      --> ElectrodeAttention    multi-head self-attention ACROSS the C electrode tokens of
                                each frame (not across time), with a circular relative
                                position bias                               (B, T', C, E)
      --> merge                 "concat"  : keep every electrode's slot     (B, C*E, T')
                                "attnpool": learned weight per electrode    (B, E,   T')
                                "mean"    : plain average over electrodes   (B, E,   T')
      --> MambaEncoder          n_layers bidirectional Mamba blocks over time (B, d, T')
      --> MLP head              per frame: d -> head_hidden -> n_outputs   (B, J, T')
      --> linear upsample       (B, T, n_outputs), time-major as NeuralBench expects

Division of labour: Mamba models time, attention models the relation between
electrodes. This is the difference from CaEmgMamba, whose first convolution
mixes all electrodes at once and whose SE gate then rescales *feature* channels.
Here the attention weights are per electrode and can be read as such
(``attention_maps`` and, for ``merge: attnpool``, ``electrode_weights``).

Why a circular relative position bias
-------------------------------------
The 16 electrodes sit on a ring around the wrist. ``att_rel_pos: circular`` adds
one learned bias per head for every offset ``(j - i) mod C`` and no absolute
electrode embedding. Rolling the electrodes (a rotated band; NeuralBench's
BandRotation augmentation) then only rolls the tokens: the attention stage is
exactly equivariant to rotation. With ``merge: attnpool`` or ``mean`` the whole
model is rotation-invariant; with ``merge: concat`` (default) the absolute slot of
each electrode is kept for the encoder, which the pose may need (which muscle
is under which electrode). ``att_abs_pos: true`` adds a learned absolute
embedding and gives the equivariance up.

Identity at initialisation
--------------------------
The output projection of every attention block and the last layer of its MLP
start at zero, so the attention stage is the identity at step 0 and the model
starts as "per-electrode CNN -> Mamba". (The query/key weights therefore get
their first gradient at step 2; this is the usual zero-init residual behaviour.)

What is deliberately lost
-------------------------
There is no convolution across electrodes any more, so the learned spatial
filters of CaEmgMamba's first layer (differences between neighbours) are gone;
the attention stage has to learn them. The stem control for an ablation is
``att_layers: 0`` (per-electrode stem, no attention).

The Mamba blocks are imported from ``ca_emgmamba`` unchanged.
"""

import math
import typing as tp

import torch
import torch.nn.functional as F
from torch import nn

from .base import BaseBrainModelConfig
from .ca_emgmamba import MambaEncoder, WindowNorm


# =============================================================================
# Config
# =============================================================================
class SelfAttMamba(BaseBrainModelConfig):
    """Config for :class:`SelfAttMambaModel`; fields are listed in ``MODEL_FIELDS``."""

    sfreq: float = 2000.0
    # ---- per-window normalisation ----
    norm_eps: float = 1e-12
    # ---- per-electrode 1-D CNN (shared weights; one entry per stage) ----
    stem_channels: tuple[int, ...] = (16, 32, 48)     # last entry = electrode token size E
    stem_kernels: tuple[int, ...] = (31, 9, 5)        # samples at each stage's own input rate
    stem_strides: tuple[int, ...] = (5, 4, 2)         # 2000 -> 400 -> 100 -> 50 Hz
    stem_groups: int = 8                              # GroupNorm groups
    stem_dropout: float = 0.1
    # ---- self-attention across electrodes (per frame) ----
    att_layers: int = 2                               # 0 = no attention (stem control)
    att_heads: int = 4
    att_mlp_ratio: float = 2.0
    att_dropout: float = 0.1
    att_rel_pos: tp.Literal["circular", "none"] = "circular"
    att_abs_pos: bool = False                         # learned absolute electrode embedding
    # ---- electrodes -> one vector per frame ----
    merge: tp.Literal["concat", "attnpool", "mean"] = "concat"
    # ---- Mamba temporal encoder ----
    d_model: int = 192
    n_layers: int = 4
    d_state: int = 16
    expand: int = 2
    d_conv: int = 4
    dt_rank: int = 0                                  # 0 = ceil(d_model / 16)
    bidirectional: bool = True
    enc_dropout: float = 0.1
    scan_impl: tp.Literal["torch", "auto"] = "auto"
    scan_checkpoint: bool = True                      # pure-PyTorch scan only, when training
    # ---- MLP head ----
    head_hidden: int = 192                            # 0 = linear readout
    head_dropout: float = 0.1

    def build(self, n_spatial_locations: int, n_outputs: int | None) -> nn.Module:
        assert n_outputs is not None, "SelfAttMamba requires n_outputs"
        kwargs = {k: getattr(self, k) for k in SelfAttMambaModel.MODEL_FIELDS}
        return SelfAttMambaModel(n_in_channels=n_spatial_locations, n_outputs=n_outputs,
                                 sfreq=self.sfreq, **kwargs)


# =============================================================================
# Per-electrode CNN
# =============================================================================
class ElectrodeStem(nn.Module):
    """One CNN applied to every electrode on its own: ``(B, C, T) -> (B, T', C, E)``.

    Each stage is Conv1d (strided) -> GroupNorm -> GELU -> Dropout. The electrodes
    are folded into the batch axis, so no weight ever sees two electrodes.
    """

    def __init__(self, channels, kernels, strides, groups: int, dropout: float):
        super().__init__()
        if not len(channels) == len(kernels) == len(strides):
            raise ValueError("stem_channels, stem_kernels and stem_strides must have the same length")
        if any(k % 2 == 0 for k in kernels):
            raise ValueError("stem_kernels must be odd")
        dims = (1, *channels)
        layers: list[nn.Module] = []
        for i in range(len(channels)):
            if dims[i + 1] % groups:
                raise ValueError(f"stem_channels {dims[i + 1]} not divisible by stem_groups {groups}")
            layers += [nn.Conv1d(dims[i], dims[i + 1], kernels[i], stride=strides[i],
                                 padding=kernels[i] // 2),
                       nn.GroupNorm(groups, dims[i + 1]), nn.GELU(), nn.Dropout(dropout)]
        self.net = nn.Sequential(*layers)
        self.out_channels = channels[-1]
        self.downsample = math.prod(strides)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        z = self.net(x.reshape(B * C, 1, T))                     # (B*C, E, T')
        return z.reshape(B, C, z.shape[1], z.shape[2]).permute(0, 3, 1, 2)   # (B, T', C, E)


# =============================================================================
# Self-attention across electrodes
# =============================================================================
class ElectrodeAttentionLayer(nn.Module):
    """Pre-norm Transformer block whose sequence axis is the electrode axis."""

    def __init__(self, dim: int, n_heads: int, mlp_ratio: float, dropout: float,
                 n_electrodes: int, rel_pos: str):
        super().__init__()
        if dim % n_heads:
            raise ValueError(f"token size {dim} not divisible by att_heads {n_heads}")
        if rel_pos not in ("circular", "none"):
            raise ValueError(f"att_rel_pos must be 'circular' or 'none', got {rel_pos!r}")
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = max(int(round(dim * mlp_ratio)), 1)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, dim))
        self.drop = nn.Dropout(dropout)
        # one bias per head and per circular offset (j - i) mod C; zero = no preference
        if rel_pos == "circular":
            self.rel_bias = nn.Parameter(torch.zeros(n_heads, n_electrodes))
            idx = torch.arange(n_electrodes)
            self.register_buffer("rel_index", (idx[None, :] - idx[:, None]) % n_electrodes,
                                 persistent=False)                # (C, C): [i, j] -> offset
        else:
            self.rel_bias = None
        with torch.no_grad():                                     # identity at initialisation
            for last in (self.proj, self.mlp[-1]):
                last.weight.zero_()
                last.bias.zero_()

    def attention(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``x`` (N, C, E) -> attended tokens (N, C, E) and weights (N, heads, C, C).

        ``weights[n, h, i, j]`` is how much electrode ``i`` reads from electrode ``j``.
        """
        N, C, E = x.shape
        q, k, v = (self.qkv(x).reshape(N, C, 3, self.n_heads, self.head_dim)
                   .permute(2, 0, 3, 1, 4))                      # each (N, heads, C, head_dim)
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if self.rel_bias is not None:
            if C != self.rel_index.shape[0]:
                raise ValueError(f"model built for {self.rel_index.shape[0]} electrodes, got {C}")
            logits = logits + self.rel_bias[:, self.rel_index]   # (heads, C, C)
        w = logits.softmax(dim=-1)
        y = (self.drop(w) @ v).transpose(1, 2).reshape(N, C, E)
        return self.proj(y), w

    def forward(self, x: torch.Tensor, need_weights: bool = False):
        y, w = self.attention(self.norm1(x))
        x = x + self.drop(y)
        x = x + self.drop(self.mlp(self.norm2(x)))
        return (x, w) if need_weights else x


class ElectrodeAttention(nn.Module):
    """``att_layers`` attention blocks over the electrode tokens of every frame."""

    def __init__(self, dim: int, n_layers: int, n_heads: int, mlp_ratio: float, dropout: float,
                 n_electrodes: int, rel_pos: str, abs_pos: bool):
        super().__init__()
        self.abs_pos = nn.Parameter(torch.zeros(n_electrodes, dim)) if abs_pos else None
        if abs_pos:
            nn.init.normal_(self.abs_pos, std=0.02)
        self.layers = nn.ModuleList(
            ElectrodeAttentionLayer(dim, n_heads, mlp_ratio, dropout, n_electrodes, rel_pos)
            for _ in range(n_layers)
        )

    def forward(self, tok: torch.Tensor, need_weights: bool = False):
        """``tok`` (B, T', C, E). With ``need_weights`` also returns the maps
        averaged over frames, ``(layers, B, heads, C, C)``."""
        B, Tp, C, E = tok.shape
        x = tok.reshape(B * Tp, C, E)
        if self.abs_pos is not None:
            x = x + self.abs_pos
        maps = []
        for layer in self.layers:
            if need_weights:
                x, w = layer(x, need_weights=True)
                maps.append(w.reshape(B, Tp, *w.shape[1:]).mean(dim=1))
            else:
                x = layer(x)
        x = x.reshape(B, Tp, C, E)
        if need_weights:
            return x, (torch.stack(maps) if maps else x.new_zeros(0, B, 1, C, C))
        return x


# =============================================================================
# Electrodes -> one vector per frame
# =============================================================================
class ElectrodeMerge(nn.Module):
    """``(B, T', C, E) -> (B, F, T')`` with F = C*E ("concat") or E ("attnpool", "mean")."""

    def __init__(self, kind: str, dim: int, n_electrodes: int):
        super().__init__()
        if kind not in ("concat", "attnpool", "mean"):
            raise ValueError(f"merge must be 'concat', 'attnpool' or 'mean', got {kind!r}")
        self.kind = kind
        self.out_channels = dim * n_electrodes if kind == "concat" else dim
        if kind == "attnpool":
            self.norm = nn.LayerNorm(dim)
            self.score = nn.Linear(dim, 1)
            with torch.no_grad():                                 # uniform weights at init
                self.score.weight.zero_()
                self.score.bias.zero_()

    def weights(self, tok: torch.Tensor) -> torch.Tensor:        # (B, T', C, E) -> (B, T', C)
        if self.kind != "attnpool":
            raise RuntimeError("electrode weights exist only for merge='attnpool'")
        return self.score(self.norm(tok)).squeeze(-1).softmax(dim=-1)

    def forward(self, tok: torch.Tensor) -> torch.Tensor:
        if self.kind == "concat":
            z = tok.flatten(2)                                   # (B, T', C*E)
        elif self.kind == "mean":
            z = tok.mean(dim=2)                                  # (B, T', E)
        else:
            z = (tok * self.weights(tok).unsqueeze(-1)).sum(dim=2)
        return z.transpose(1, 2)                                 # (B, F, T')


# =============================================================================
# Head
# =============================================================================
class MlpHead(nn.Module):
    """Per-frame MLP: one absolute joint-angle vector per frame."""

    def __init__(self, d_model: int, n_outputs: int, hidden: int, dropout: float):
        super().__init__()
        if hidden > 0:
            self.net = nn.Sequential(nn.Conv1d(d_model, hidden, 1), nn.GELU(), nn.Dropout(dropout),
                                     nn.Conv1d(hidden, n_outputs, 1))
        else:
            self.net = nn.Conv1d(d_model, n_outputs, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:          # (B, d, T') -> (B, J, T')
        return self.net(z)


# =============================================================================
# Full model
# =============================================================================
class SelfAttMambaModel(nn.Module):
    MODEL_FIELDS = (
        "norm_eps",
        "stem_channels", "stem_kernels", "stem_strides", "stem_groups", "stem_dropout",
        "att_layers", "att_heads", "att_mlp_ratio", "att_dropout", "att_rel_pos", "att_abs_pos",
        "merge",
        "d_model", "n_layers", "d_state", "expand", "d_conv", "dt_rank",
        "bidirectional", "enc_dropout", "scan_impl", "scan_checkpoint",
        "head_hidden", "head_dropout",
    )

    def __init__(
        self,
        n_in_channels: int,
        n_outputs: int,
        sfreq: float = 2000.0,
        norm_eps: float = 1e-12,
        stem_channels=(16, 32, 48), stem_kernels=(31, 9, 5), stem_strides=(5, 4, 2),
        stem_groups: int = 8, stem_dropout: float = 0.1,
        att_layers: int = 2, att_heads: int = 4, att_mlp_ratio: float = 2.0,
        att_dropout: float = 0.1, att_rel_pos: str = "circular", att_abs_pos: bool = False,
        merge: str = "concat",
        d_model: int = 192, n_layers: int = 4, d_state: int = 16, expand: int = 2,
        d_conv: int = 4, dt_rank: int = 0, bidirectional: bool = True,
        enc_dropout: float = 0.1, scan_impl: str = "auto", scan_checkpoint: bool = True,
        head_hidden: int = 192, head_dropout: float = 0.1,
    ):
        super().__init__()
        if att_layers < 0:
            raise ValueError(f"att_layers must be >= 0, got {att_layers}")
        self.n_electrodes = n_in_channels
        self.norm = WindowNorm(norm_eps)
        self.stem = ElectrodeStem(tuple(stem_channels), tuple(stem_kernels), tuple(stem_strides),
                                  stem_groups, stem_dropout)
        dim = self.stem.out_channels
        self.attention = ElectrodeAttention(dim, att_layers, att_heads, att_mlp_ratio, att_dropout,
                                            n_in_channels, att_rel_pos, att_abs_pos)
        self.merge = ElectrodeMerge(merge, dim, n_in_channels)
        self.encoder = MambaEncoder(self.merge.out_channels, d_model, n_layers, d_state, d_conv,
                                    expand, dt_rank, bidirectional, enc_dropout, scan_impl,
                                    scan_checkpoint)
        self.head = MlpHead(d_model, n_outputs, head_hidden, head_dropout)
        self.feature_rate = sfreq / self.stem.downsample

    # ---- stages, exposed for tests and analysis ------------------------------------
    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        """EMG ``(B, C, T)`` -> electrode tokens before attention ``(B, T', C, E)``."""
        return self.stem(self.norm(x))

    @torch.no_grad()
    def attention_maps(self, x: torch.Tensor) -> torch.Tensor:
        """Attention between electrodes, averaged over the frames of each window:
        ``(att_layers, B, heads, C, C)``; ``[l, b, h, i, j]`` = electrode i reads from j."""
        return self.attention(self.tokens(x), need_weights=True)[1]

    @torch.no_grad()
    def electrode_weights(self, x: torch.Tensor) -> torch.Tensor:
        """``merge: attnpool`` only: the weight of every electrode per frame, ``(B, T', C)``."""
        return self.merge.weights(self.attention(self.tokens(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """EMG ``(B, C, T)`` -> joint angles ``(B, T, n_outputs)``."""
        n_samples = x.shape[-1]
        tok = self.tokens(x)               # (B, T', C, E)  one token per electrode and frame
        tok = self.attention(tok)          # (B, T', C, E)  electrodes exchange information
        z = self.merge(tok)                # (B, F, T')     one vector per frame
        z = self.encoder(z)                # (B, d, T')     context over time
        y = self.head(z)                   # (B, J, T')     one pose per frame
        y = F.interpolate(y, size=n_samples, mode="linear", align_corners=False)
        return y.transpose(1, 2)           # (B, T, J)
