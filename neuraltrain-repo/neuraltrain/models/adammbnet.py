"""AdaMMBNet for EMG-to-pose: sliding sub-window CNN + Mamba regressor + RSD alignment.

Replication of

    K. Kim and J. Kang, "Subject-Independent sEMG-Based Prosthetic Control Using
    MAMBA2 with Domain Adaptation", IROS 2025, pp. 16673-16679,

adapted from one wrist angle on Ninapro DB2 to 20 joint angles on emg2pose.

    EMG (B, 16, 10000) @ 2 kHz
     -> WindowNorm            z-score per electrode over the window   [not in the paper]
     -> sub-windows           1000 samples long, one every 10 samples (paper: 200 / 10)
     -> CNN feature extractor three Conv-BN-ReLU-Pool stages on each (16 x 1000)
                              sub-window -> one feature vector of 36 values
                              => sequence (B, 36, 1000 tokens) at 200 Hz
     -> Mamba -> BN -> ReLU   x2 (AdaMMBNet) or x1 (AdaMMBNet-Light)
     -> MLP per token         -> 20 joint angles per token
     -> linear upsample x10   -> (B, 10000, 20), time-major

What follows the paper
----------------------
* Secondary segmentation into overlapping sub-windows with a step of 10 samples.
* A 2-D CNN (electrodes x time) with three Conv-BN-Pool stages that turns each
  sub-window into a 1 x 36 feature vector.
* Mamba -> BatchNorm -> ReLU blocks (two, or one for the Light variant), then an MLP.
* Loss = regression loss + beta * RSD + gamma * BMP, computed on CNN features
  (Representation Subspace Distance, Chen et al., ICML 2021).

What is changed, and why
------------------------
* Output. The paper predicts one wrist angle per 900 ms window, the angle at the
  frame after the window. Here every sub-window predicts the pose at its own end,
  and the input is zero-padded on the left by ``sub_window - sub_step`` samples so
  that there is one prediction every ``sub_step`` samples from the first one on
  (``align: causal``; ``align: center`` centres the sub-window on its frame).
* Sub-window length 1000 instead of 200, for the 10000-sample window.
* CNN layout. The paper gives only the map sizes (12 x 200 -> 10 x 39 -> 6 x 6 ->
  36); kernel sizes, filter counts and the pooling type are not stated. The CNN
  here keeps the electrode-axis reduction 16 -> 14 -> 10 with unpadded kernels
  (3, 6) and (5, 4), pools time by 5 and by 2, and ends with a 3 x 3 convolution
  to 36 filters averaged over the sub-window. These are this file's choices.
* Mamba version. The paper uses Mamba-2. ``mamba: mamba1`` (default) uses the
  Mamba block of ``ca_emgmamba`` (pure PyTorch, or the ``mamba_ssm`` CUDA scan when
  installed); ``mamba: mamba2`` uses ``mamba_ssm.Mamba2`` and needs that package
  and a GPU. The Mamba-2 path could not be run where this file was written.
* Domain adaptation. The paper aligns one labeled source subject with unlabeled
  data of the target subject. Zero-shot evaluation has no target data, so RSD and
  BMP are computed between two user-disjoint halves of each training batch. This
  aligns feature subspaces across training users; it is not the paper's UDA.
  The subspaces are the ``rsd_rank`` leading singular directions of each group's
  feature matrix: with 36 features and hundreds of feature vectors, the full
  bases of the paper's Eq. 2 span the whole space and RSD would be 0.
  ``rsd_weight: 0`` and ``bmp_weight: 0`` give the paper's model without adaptation.
* Per-window z-score at the input (repository rule; the paper feeds raw sEMG).

One pass instead of 1000 CNN calls
----------------------------------
Running the CNN on 1000 overlapping (16 x 1000) sub-windows per window would need
tens of GB per batch. Because the convolutions are unpadded along time and
``sub_step`` is a multiple of the total pooling stride, the stage outputs of
sub-window ``i`` are exact slices of the stage outputs of the whole window, and
its 36 features are the mean of a slice. ``cnn_impl: shared`` therefore runs the
CNN once on the whole (padded) window and takes a sliding mean. In eval mode this
equals ``cnn_impl: explicit`` (cut every sub-window, run the CNN on each) to
float precision; in training the only difference is that BatchNorm statistics are
taken over the window instead of over the overlapping sub-windows.
"""

from __future__ import annotations

import math
import typing as tp

import torch
import torch.nn.functional as F
from torch import nn

from .base import BaseBrainModelConfig
from .ca_emgmamba import MambaBlock, WindowNorm


# =============================================================================
# Config
# =============================================================================
class AdaMMBNet(BaseBrainModelConfig):
    """Config for :class:`AdaMMBNetModel`; fields are listed in ``MODEL_FIELDS``."""

    sfreq: float = 2000.0
    norm_eps: float = 1e-12
    # ---- secondary segmentation ----
    sub_window: int = 1000                            # samples per sub-window (paper: 200)
    sub_step: int = 10                                # samples between sub-windows (paper: 10)
    align: tp.Literal["causal", "center"] = "causal"  # frame at the end / middle of its sub-window
    # ---- CNN feature extractor (electrodes x time) ----
    cnn_channels: tuple[int, int] = (16, 32)          # filters of stages 1 and 2
    cnn_kernels: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] = ((3, 6), (5, 4), (3, 3))
    cnn_pools: tuple[int, int] = (5, 2)               # time pooling of stages 1 and 2
    feature_dim: int = 36                             # paper: 1 x 36 per sub-window
    cnn_dropout: float = 0.0
    cnn_impl: tp.Literal["shared", "explicit"] = "shared"
    # ---- Mamba regressor ----
    mamba: tp.Literal["mamba1", "mamba2"] = "mamba1"  # paper: mamba2 (needs mamba_ssm + GPU)
    n_layers: int = 2                                 # 2 = AdaMMBNet, 1 = AdaMMBNet-Light
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    mamba2_headdim: int = 12                          # must divide expand * feature_dim
    mamba2_chunk_size: int = 250
    scan_impl: tp.Literal["torch", "auto"] = "auto"   # mamba1 only
    scan_checkpoint: bool = True                      # mamba1, pure-PyTorch scan, training
    mlp_hidden: int = 64
    dropout: float = 0.0
    # ---- RSD / BMP alignment between user groups (training only) ----
    rsd_weight: float = 1e-3                          # beta
    bmp_weight: float = 1e-5                          # gamma
    rsd_tokens: int = 512                             # feature vectors sampled per user group
    rsd_rank: int = 8                                 # leading feature directions compared (< feature_dim)

    def build(self, n_spatial_locations: int, n_outputs: int | None) -> nn.Module:
        assert n_outputs is not None, "AdaMMBNet requires n_outputs"
        kwargs = {k: getattr(self, k) for k in AdaMMBNetModel.MODEL_FIELDS}
        return AdaMMBNetModel(n_in_channels=n_spatial_locations, n_outputs=n_outputs,
                              sfreq=self.sfreq, **kwargs)


# =============================================================================
# CNN feature extractor
# =============================================================================
class SubWindowCnn(nn.Module):
    """Three Conv-BN-ReLU(-Pool) stages; one ``feature_dim`` vector per sub-window.

    Stages 1 and 2 use unpadded kernels and max-pool along time; stage 3 is
    padded along electrodes, unpadded along time, and is averaged over the whole
    map. ``forward`` takes single sub-windows; ``sliding`` takes a whole window
    and returns the features of every sub-window in one pass.
    """

    def __init__(self, n_electrodes: int, channels: tp.Sequence[int], kernels, pools: tp.Sequence[int],
                 feature_dim: int, dropout: float = 0.0):
        super().__init__()
        (kh1, kw1), (kh2, kw2), (kh3, kw3) = kernels
        if kh3 % 2 == 0:
            raise ValueError("the electrode kernel of stage 3 must be odd")
        c1, c2 = channels
        self.kernels_t, self.pools = (kw1, kw2, kw3), tuple(pools)
        self.stage1 = nn.Sequential(nn.Conv2d(1, c1, (kh1, kw1), bias=False), nn.BatchNorm2d(c1), nn.ReLU(),
                                    nn.MaxPool2d((1, pools[0])))
        self.stage2 = nn.Sequential(nn.Conv2d(c1, c2, (kh2, kw2), bias=False), nn.BatchNorm2d(c2), nn.ReLU(),
                                    nn.MaxPool2d((1, pools[1])))
        self.stage3 = nn.Sequential(nn.Conv2d(c2, feature_dim, (kh3, kw3), padding=(kh3 // 2, 0), bias=False),
                                    nn.BatchNorm2d(feature_dim), nn.ReLU())
        self.drop = nn.Dropout(dropout)
        self.stride = pools[0] * pools[1]                         # time stride of the stage-3 map
        if n_electrodes - kh1 - kh2 + 2 < 1:
            raise ValueError(f"{n_electrodes} electrodes are too few for kernels {kernels}")

    def map_length(self, n_samples: int) -> int:
        """Time length of the stage-3 map for an input of ``n_samples``."""
        kw1, kw2, kw3 = self.kernels_t
        n = (n_samples - kw1 + 1) // self.pools[0]
        n = (n - kw2 + 1) // self.pools[1]
        return n - kw3 + 1

    def maps(self, x: torch.Tensor) -> torch.Tensor:              # (N, C, T) -> (N, F, H, L)
        return self.stage3(self.stage2(self.stage1(x.unsqueeze(1))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:           # (N, C, sub_window) -> (N, F)
        return self.drop(self.maps(x).mean(dim=(2, 3)))

    def sliding(self, x: torch.Tensor, sub_window: int, sub_step: int) -> torch.Tensor:
        """Features of every sub-window of ``x`` (B, C, T) -> (B, F, K), in one pass."""
        m = self.maps(x).mean(dim=2)                              # (B, F, L) electrode mean
        feats = F.avg_pool1d(m, self.map_length(sub_window), stride=sub_step // self.stride)
        return self.drop(feats)


# =============================================================================
# Mamba regressor
# =============================================================================
class MambaBnRelu(nn.Module):
    """Mamba -> BatchNorm -> ReLU on ``(B, d, K)`` (paper Fig. 3, no residual)."""

    def __init__(self, d_model: int, kind: str, d_state: int, d_conv: int, expand: int,
                 headdim: int, chunk_size: int, scan_impl: str, scan_checkpoint: bool):
        super().__init__()
        if kind == "mamba2":
            try:
                from mamba_ssm import Mamba2
            except Exception as e:  # noqa: BLE001
                raise ImportError("mamba: mamba2 needs the mamba_ssm package (and a GPU); "
                                  "use mamba: mamba1 otherwise") from e
            if (expand * d_model) % headdim:
                raise ValueError(f"mamba2_headdim {headdim} must divide expand * feature_dim "
                                 f"= {expand * d_model}")
            self.mixer = Mamba2(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand,
                                headdim=headdim, chunk_size=chunk_size)
        else:
            self.mixer = MambaBlock(d_model, d_state, d_conv, expand, scan_impl=scan_impl,
                                    scan_checkpoint=scan_checkpoint)
        self.bn = nn.BatchNorm1d(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:           # (B, d, K)
        y = self.mixer(x.transpose(1, 2)).transpose(1, 2)
        return F.relu(self.bn(y))


# =============================================================================
# Representation Subspace Distance (Chen et al., ICML 2021)
# =============================================================================
def rsd_bmp(feat_a: torch.Tensor, feat_b: torch.Tensor, rank: int = 0,
            eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """RSD and BMP between two feature matrices ``(n_a, d)`` and ``(n_b, d)``.

        F_a^T = U_a S_a V_a^T,  F_b^T = U_b S_b V_b^T          (bases of the two feature subspaces)
        U_a^T U_b = P_a diag(cos theta) P_b^T                  (principal angles theta)
        RSD = || sin theta ||_1          BMP = || |P_a| - |P_b| ||_F^2

    Both are 0 when the two matrices span the same subspace with the same basis.
    The scale of the features does not enter either term.

    ``rank`` keeps the first ``rank`` columns of ``U_a`` and ``U_b`` (the directions
    with the largest singular values); 0 keeps all ``min(n, d)``. With ``n >= d``
    and no truncation both bases span the whole feature space, every principal
    angle is 0 and RSD is identically 0, so a rank below ``d`` is needed whenever
    more feature vectors than feature dimensions are compared.
    """
    u_a = torch.linalg.svd(feat_a.float().T, full_matrices=False).U      # (d, min(n_a, d))
    u_b = torch.linalg.svd(feat_b.float().T, full_matrices=False).U
    if rank:
        u_a, u_b = u_a[:, :rank], u_b[:, :rank]
    p_a, cos, p_bh = torch.linalg.svd(u_a.T @ u_b, full_matrices=False)
    sin = torch.sqrt((1.0 - cos.clamp(max=1.0) ** 2).clamp_min(eps))     # eps: finite gradient at 0
    rsd = (sin - math.sqrt(eps)).clamp_min(0.0).sum()
    bmp = (p_a.abs() - p_bh.T.abs()).pow(2).sum()
    return rsd, bmp


def split_users(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Boolean masks of two user-disjoint halves of a batch, or ``None`` with < 2 users."""
    users = ids.unique()
    if users.numel() < 2:
        return None
    users = users[torch.randperm(users.numel(), device=users.device)]
    in_a = torch.isin(ids, users[: users.numel() // 2])
    return in_a, ~in_a


# =============================================================================
# Full model
# =============================================================================
class AdaMMBNetModel(nn.Module):
    MODEL_FIELDS = (
        "norm_eps", "sub_window", "sub_step", "align", "cnn_channels", "cnn_kernels", "cnn_pools",
        "feature_dim", "cnn_dropout", "cnn_impl", "mamba", "n_layers", "d_state", "d_conv",
        "expand", "mamba2_headdim", "mamba2_chunk_size", "scan_impl", "scan_checkpoint",
        "mlp_hidden", "dropout", "rsd_weight", "bmp_weight", "rsd_tokens", "rsd_rank",
    )

    def __init__(
        self, n_in_channels: int, n_outputs: int, sfreq: float = 2000.0, norm_eps: float = 1e-12,
        sub_window: int = 1000, sub_step: int = 10, align: str = "causal",
        cnn_channels: tp.Sequence[int] = (16, 32), cnn_kernels=((3, 6), (5, 4), (3, 3)),
        cnn_pools: tp.Sequence[int] = (5, 2), feature_dim: int = 36, cnn_dropout: float = 0.0,
        cnn_impl: str = "shared", mamba: str = "mamba1", n_layers: int = 2, d_state: int = 16,
        d_conv: int = 4, expand: int = 2, mamba2_headdim: int = 12, mamba2_chunk_size: int = 250,
        scan_impl: str = "auto", scan_checkpoint: bool = True, mlp_hidden: int = 64,
        dropout: float = 0.0, rsd_weight: float = 1e-3, bmp_weight: float = 1e-5,
        rsd_tokens: int = 512, rsd_rank: int = 8,
    ):
        super().__init__()
        self.norm = WindowNorm(norm_eps)
        self.cnn = SubWindowCnn(n_in_channels, cnn_channels, cnn_kernels, cnn_pools, feature_dim,
                                cnn_dropout)
        if sub_step % self.cnn.stride:
            raise ValueError(f"sub_step {sub_step} must be a multiple of the CNN time stride "
                             f"{self.cnn.stride} (product of cnn_pools)")
        if self.cnn.map_length(sub_window) < 1:
            raise ValueError(f"sub_window {sub_window} is too short for the CNN")
        k1, p1 = self.cnn.kernels_t[0], self.cnn.pools[0]
        k2, p2 = self.cnn.kernels_t[1], self.cnn.pools[1]
        if (sub_window - k1 + 1) % p1 or ((sub_window - k1 + 1) // p1 - k2 + 1) % p2:
            raise ValueError(f"sub_window {sub_window} must leave no remainder in the pooling stages "
                             f"(kernels {self.cnn.kernels_t}, pools {self.cnn.pools}); e.g. 1000 or 200")
        if align not in ("causal", "center"):
            raise ValueError(f"align must be 'causal' or 'center', got {align!r}")
        self.sub_window, self.sub_step, self.align, self.cnn_impl = sub_window, sub_step, align, cnn_impl
        self.blocks = nn.ModuleList(
            MambaBnRelu(feature_dim, mamba, d_state, d_conv, expand, mamba2_headdim,
                        mamba2_chunk_size, scan_impl, scan_checkpoint)
            for _ in range(n_layers)
        )
        self.mlp = nn.Sequential(nn.Conv1d(feature_dim, mlp_hidden, 1), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Conv1d(mlp_hidden, n_outputs, 1))
        self.feature_rate = sfreq / sub_step
        if not 0 < rsd_rank < feature_dim:
            raise ValueError(f"rsd_rank must be in 1..feature_dim-1 = {feature_dim - 1}, got {rsd_rank}")
        self.rsd_weight, self.bmp_weight = float(rsd_weight), float(bmp_weight)
        self.rsd_tokens, self.rsd_rank = rsd_tokens, rsd_rank
        # batch in flight (plain attributes, never in the state dict)
        self._subject_ids: torch.Tensor | None = None
        self._feats: torch.Tensor | None = None
        self._stats: dict[str, float] = {}
        self.last_mix_stats: dict[str, float] = {}

    # ---- sub-window features ---------------------------------------------------
    def _pad(self, x: torch.Tensor) -> torch.Tensor:
        """Zero-pad so that there is one sub-window per ``sub_step`` input samples."""
        total = self.sub_window - self.sub_step
        left = total if self.align == "causal" else total // 2
        tail = -x.shape[-1] % self.sub_step                       # length not a multiple of the step
        return F.pad(x, (left, total - left + tail))

    def features(self, x: torch.Tensor, impl: str | None = None) -> torch.Tensor:
        """EMG ``(B, C, T)`` -> CNN features ``(B, feature_dim, K)``, ``K = ceil(T / sub_step)``."""
        x = self._pad(self.norm(x))
        if (impl or self.cnn_impl) == "shared":
            return self.cnn.sliding(x, self.sub_window, self.sub_step)
        B = x.shape[0]
        sub = x.unfold(-1, self.sub_window, self.sub_step)        # (B, C, K, sub_window)
        K = sub.shape[2]
        sub = sub.permute(0, 2, 1, 3).reshape(B * K, x.shape[1], self.sub_window)
        out = torch.cat([self.cnn(chunk) for chunk in sub.split(256)], dim=0)
        return out.reshape(B, K, -1).transpose(1, 2)

    # ---- NeuralBench training hooks ---------------------------------------------
    def train_batch_transform(self, neuro, target, subject_ids=None):
        """Keep the user ids of this batch for ``auxiliary_losses``; the data are unchanged."""
        self._subject_ids = None if subject_ids is None else subject_ids.reshape(-1).long()
        self.last_mix_stats = dict(self._stats)                   # previous step's, for logging
        return neuro, target

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """EMG ``(B, C, T)`` -> joint angles ``(B, T, n_outputs)``."""
        n_samples = x.shape[-1]
        f = self.features(x)                                      # (B, 36, K)
        self._feats = f if self.training else None
        h = f
        for block in self.blocks:
            h = block(h)
        y = self.mlp(h)                                           # (B, J, K)
        y = F.interpolate(y, size=n_samples, mode="linear", align_corners=False)
        return y.transpose(1, 2)                                  # (B, T, J)

    def auxiliary_losses(self, target: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """``beta * RSD`` and ``gamma * BMP`` between two user-disjoint halves of the batch.

        Call right after ``forward`` on the same training batch (``target`` is unused).
        Returns zeros when the batch has fewer than two users or no ids were given,
        and ``{}`` when ``forward`` was not run in training mode.
        """
        feats, self._feats = self._feats, None
        ids, self._subject_ids = self._subject_ids, None
        if feats is None:
            return {}
        zero = feats.sum() * 0.0
        out = {"rsd": zero, "bmp": zero}
        stats = {"rsd_users_in_batch": 0.0}
        if ids is not None and ids.shape[0] == feats.shape[0] and (self.rsd_weight or self.bmp_weight):
            ids = ids.to(feats.device)
            stats["rsd_users_in_batch"] = float(ids.unique().numel())
            masks = split_users(ids)
            if masks is not None:
                d = feats.shape[1]
                rows = [feats[m].float().transpose(1, 2).reshape(-1, d) for m in masks]   # (n, 36)
                rows = [r[torch.randperm(r.shape[0], device=r.device)[: self.rsd_tokens]] for r in rows]
                rsd, bmp = rsd_bmp(*rows, rank=self.rsd_rank)
                out = {"rsd": self.rsd_weight * rsd, "bmp": self.bmp_weight * bmp}
                stats["rsd_raw"], stats["bmp_raw"] = rsd.item(), bmp.item()
        self._stats = stats
        return out
