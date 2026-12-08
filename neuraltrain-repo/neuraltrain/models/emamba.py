"""EMamba for EMG-to-pose: feature-heatmap image + ResNet-SSM (VMamba SS2D) backbone.

Replication of the model in

    K. Zhang, Y. Liu, M. Ferre, F. J. Badesa, "EMamba: A Mamba-based framework
    for EMG gesture recognition via discriminative heatmap representations",
    Biomedical Signal Processing and Control 121 (2026) 110296.

adapted from gesture classification to continuous pose regression (emg2pose).

    EMG (B, 16, 10000) @ 2 kHz
     -> FeatureHeatmap   per-channel z-score, then RMS / MAV / STD in sliding
                         windows, min-max scaled per feature -> image
                         (B, 3, electrodes, frames) = (B, 3, 16, 250) at 50 Hz
                         [optional bicubic resize, e.g. 224 x 224 as in the paper]
     -> PatchEmbed       patch_size conv + LayerNorm, 2-D layout kept
     -> 4 stages of ResNet-SSM blocks with patch merging in between
                         block: split channels -> [3x3 conv ResNet branch |
                         VMamba SS2D branch] -> concat -> channel shuffle -> + x
     -> TemporalFPN      every stage: mean over the electrode axis, project,
                         upsample to the frame rate, sum          [not in the paper]
     -> head             pose (absolute angles) or vel (position + velocity fusion)
     -> linear upsample to the input length -> (B, T, n_outputs), time-major

What follows the paper
----------------------
* The image: RMS, MAV and STD per channel per window (Eq. 5-7), min-max scaled
  per feature (Eq. 9), after a per-channel z-score (Eq. 21).
* The backbone: patch embedding, four hierarchical stages, patch merging,
  depths [2, 2, 2, 2] and dims [128, 256, 512, 1024] (Fig. 4), the ResNet-SSM
  block (Fig. 6) and the four-direction 2-D selective scan (Fig. 5, Alg. 1).

What is changed, and why
------------------------
* Image layout. The paper flattens the feature tensor, zero-pads it to a square
  and resizes it to 224 x 224 (Eq. 12-16), which does not keep electrodes and
  time on separate axes. Regression needs the time axis, so here rows are
  electrodes, columns are time frames and the three features are the three
  image channels. ``image_size: [224, 224]`` restores the paper's resolution
  with that layout.
* Window step. The paper uses non-overlapping 100-250 ms windows (4-10 frames
  per second). Pose needs a higher frame rate, so ``hop_ms`` (20 ms = 50 Hz) is
  separate from ``window_ms``; set them equal for the paper's segmentation.
* Output. The classifier (pooling + linear) is replaced by a temporal decoder
  that fuses the four stages back to the frame rate and by the pose / velocity
  heads used in ``ca_emgmamba``.
* No band-pass filter and no image flip / rotation augmentation (a flip
  reverses time or reorders electrodes, which changes the regression target).

Scan implementation
-------------------
``scan_impl: auto`` uses the ``mamba_ssm`` CUDA kernel when it is installed and
the tensors are on a GPU, and a pure-PyTorch loop otherwise (same weights). The
loop is one Python step per token, so training without ``mamba_ssm`` is slow:
the default grid has 8 x 125 = 1000 tokens in stage 1, the 224 x 224 variant
56 x 56 = 3136.
"""

from __future__ import annotations

import math
import typing as tp

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .base import BaseBrainModelConfig

try:  # optional fast kernel; the model never requires it
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _fast_scan
except Exception:  # noqa: BLE001  (ImportError, or a broken CUDA build)
    _fast_scan = None

FEATURE_NAMES = ("rms", "mav", "std", "wl", "zc")


# =============================================================================
# Config
# =============================================================================
class EMamba(BaseBrainModelConfig):
    """Config for :class:`EMambaModel`; fields are listed in ``MODEL_FIELDS``."""

    sfreq: float = 2000.0
    # ---- EMG -> feature heatmap ----
    channel_zscore: bool = True                       # paper Eq. 21, per electrode per window
    norm_eps: float = 1e-12
    window_ms: float = 100.0                          # feature window (paper: 100-250 ms)
    hop_ms: float = 20.0                              # frame step; = window_ms for the paper's non-overlap
    features: tuple[str, ...] = ("rms", "mav", "std")  # paper default; also "wl", "zc"
    feat_norm: tp.Literal["minmax", "zscore"] = "minmax"   # paper Eq. 9 = minmax
    image_size: tuple[int, int] | None = None         # (H, W) bicubic resize; paper: (224, 224)
    # ---- ResNet-SSM backbone ----
    patch_size: tuple[int, int] = (2, 2)              # paper: (4, 4) on a 224 x 224 image
    dims: tuple[int, ...] = (128, 256, 512, 1024)     # paper Dim B
    depths: tuple[int, ...] = (2, 2, 2, 2)            # paper default
    d_state: int = 16
    ssm_expand: float = 2.0
    dt_rank: int = 0                                  # 0 = ceil(branch_dim / 16)
    ssm_conv: int = 3                                 # depth-wise conv kernel inside SS2D
    dropout: float = 0.1
    scan_impl: tp.Literal["torch", "auto"] = "auto"
    scan_checkpoint: bool = True                      # pure-PyTorch scan only, when training
    # ---- temporal decoder + head ----
    dec_dim: int = 256
    head: tp.Literal["pose", "vel"] = "pose"
    position_steps: int = 12                          # vel: frames read as position first
    vel_scale: float = 0.02                           # vel: rad per frame per unit readout
    fuse_gain: float = 0.1                            # vel: pull towards the position readout

    def build(self, n_spatial_locations: int, n_outputs: int | None) -> nn.Module:
        assert n_outputs is not None, "EMamba requires n_outputs"
        kwargs = {k: getattr(self, k) for k in EMambaModel.MODEL_FIELDS}
        return EMambaModel(n_in_channels=n_spatial_locations, n_outputs=n_outputs,
                           sfreq=self.sfreq, **kwargs)


# =============================================================================
# EMG -> feature heatmap
# =============================================================================
class FeatureHeatmap(nn.Module):
    """Sliding-window time-domain features as an image ``(B, D, C, K)``.

    Rows are electrodes, columns are frames, the D features are the image
    channels. No parameters. The output does not depend on the input amplitude
    unit (per-channel z-score, then per-feature scaling), which the challenge
    server requires.
    """

    def __init__(self, sfreq: float, window_ms: float = 100.0, hop_ms: float = 20.0,
                 features: tp.Sequence[str] = ("rms", "mav", "std"), feat_norm: str = "minmax",
                 channel_zscore: bool = True, eps: float = 1e-12):
        super().__init__()
        unknown = [f for f in features if f not in FEATURE_NAMES]
        if unknown or not features:
            raise ValueError(f"features must be a non-empty subset of {FEATURE_NAMES}, got {features}")
        self.window = max(1, round(window_ms * sfreq / 1000.0))
        self.hop = max(1, round(hop_ms * sfreq / 1000.0))
        self.pad = max(0, (self.window - self.hop) // 2)
        self.features, self.feat_norm = tuple(features), feat_norm
        self.channel_zscore, self.eps = channel_zscore, eps
        self.frame_rate = sfreq / self.hop

    def n_frames(self, n_samples: int) -> int:
        return (n_samples + 2 * self.pad - self.window) // self.hop + 1

    def _pool(self, v: torch.Tensor) -> torch.Tensor:              # (B, C, T) -> (B, C, K)
        return F.avg_pool1d(v, self.window, self.hop, padding=self.pad, count_include_pad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:            # (B, C, T)
        x = x.float()
        if self.channel_zscore:
            x = x - x.mean(dim=-1, keepdim=True)
            x = x / (x.std(dim=-1, keepdim=True) + self.eps)
        mean_sq = self._pool(x * x)
        maps = []
        for name in self.features:
            if name == "rms":
                f = torch.sqrt(mean_sq)
            elif name == "mav":
                f = self._pool(x.abs())
            elif name == "std":
                f = torch.sqrt((mean_sq - self._pool(x) ** 2).clamp_min(0.0))
            elif name == "wl":
                f = self._pool(F.pad((x[..., 1:] - x[..., :-1]).abs(), (1, 0)))
            else:  # "zc": share of sign changes in the window
                f = self._pool(F.pad((x[..., 1:] * x[..., :-1] < 0).float(), (1, 0)))
            maps.append(f)
        img = torch.stack(maps, dim=1)                             # (B, D, C, K)
        flat = img.flatten(2)
        if self.feat_norm == "minmax":                             # per sample, per feature
            lo = flat.min(dim=-1).values[..., None, None]
            hi = flat.max(dim=-1).values[..., None, None]
            return (img - lo) / (hi - lo).clamp_min(torch.finfo(img.dtype).tiny)
        mu = flat.mean(dim=-1)[..., None, None]
        sd = flat.std(dim=-1)[..., None, None]
        return (img - mu) / sd.clamp_min(torch.finfo(img.dtype).tiny)


# =============================================================================
# 2-D selective scan (VMamba SS2D)
# =============================================================================
def selective_scan_torch(u, delta, A, B, C, D):
    """Reference selective scan for K scan directions at once.

    u, delta : (K, N, L, d)   input and (already softplus-ed) step size
    A        : (K, d, n)      negative decay rates
    B, C     : (K, N, L, n)   input-dependent input / output maps
    D        : (K, d)         skip gain
    returns  : (K, N, L, d)

        h_t = exp(delta_t * A) * h_{t-1} + delta_t * B_t * u_t
        y_t = <h_t, C_t> + D * u_t
    """
    K, N, L, d = u.shape
    h = u.new_zeros(K, N, d, A.shape[-1])
    A = A[:, None]                                                 # (K, 1, d, n)
    ys = []
    for t in range(L):
        dt = delta[:, :, t, :, None]                               # (K, N, d, 1)
        h = torch.exp(dt * A) * h + dt * B[:, :, t, None, :] * u[:, :, t, :, None]
        ys.append((h * C[:, :, t, None, :]).sum(-1))               # (K, N, d)
    return torch.stack(ys, dim=2) + u * D[:, None, None, :]


def cross_scan(u: torch.Tensor) -> torch.Tensor:
    """``(B, d, H, W)`` -> four sequences ``(4, B, H*W, d)``:
    row-major, column-major, and both reversed (VMamba cross-scan)."""
    s_hw = u.flatten(2).transpose(1, 2)                            # index = h * W + w
    s_wh = u.transpose(2, 3).flatten(2).transpose(1, 2)            # index = w * H + h
    return torch.stack([s_hw, s_wh, s_hw.flip(1), s_wh.flip(1)], dim=0)


def cross_merge(y: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """Inverse of :func:`cross_scan`, summed over directions: ``(4, B, H*W, d)`` -> ``(B, H, W, d)``."""
    B, d = y.shape[1], y.shape[-1]
    y_hw = (y[0] + y[2].flip(1)).reshape(B, H, W, d)
    y_wh = (y[1] + y[3].flip(1)).reshape(B, W, H, d).transpose(1, 2)
    return y_hw + y_wh


class SS2D(nn.Module):
    """VMamba 2-D selective scan on a channels-last map ``(B, H, W, C)``."""

    K = 4

    def __init__(self, d_model: int, d_state: int = 16, expand: float = 2.0, dt_rank: int = 0,
                 d_conv: int = 3, dt_min: float = 1e-3, dt_max: float = 0.1,
                 scan_impl: str = "auto", scan_checkpoint: bool = False):
        super().__init__()
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = dt_rank if dt_rank else math.ceil(d_model / 16)
        self.scan_impl, self.scan_checkpoint = scan_impl, scan_checkpoint
        K, d, R, n = self.K, self.d_inner, self.dt_rank, d_state

        self.in_proj = nn.Linear(d_model, 2 * d, bias=False)
        self.conv2d = nn.Conv2d(d, d, d_conv, padding=d_conv // 2, groups=d)
        bound = d ** -0.5
        self.x_proj_weight = nn.Parameter(torch.empty(K, R + 2 * n, d).uniform_(-bound, bound))
        std = R ** -0.5
        self.dt_projs_weight = nn.Parameter(torch.empty(K, d, R).uniform_(-std, std))
        # step size: softplus(bias) log-uniform in [dt_min, dt_max] at init
        dt = torch.exp(torch.rand(K, d) * (math.log(dt_max) - math.log(dt_min))
                       + math.log(dt_min)).clamp(min=1e-4)
        self.dt_projs_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))   # inverse softplus
        # decay rates 1..d_state for every inner channel (stored as log, used as -exp)
        A = torch.arange(1, n + 1, dtype=torch.float32).repeat(K, d, 1)
        self.A_logs = nn.Parameter(torch.log(A))
        self.Ds = nn.Parameter(torch.ones(K, d))
        self.out_norm = nn.LayerNorm(d)
        self.out_proj = nn.Linear(d, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:            # (B, H, W, C)
        _, H, W, _ = x.shape
        u, z = self.in_proj(x).chunk(2, dim=-1)                    # (B, H, W, d) each
        u = F.silu(self.conv2d(u.permute(0, 3, 1, 2)))             # (B, d, H, W)
        seq = cross_scan(u).float()                                # (4, B, L, d)
        proj = torch.einsum("kbld,kcd->kblc", seq, self.x_proj_weight.float())
        dt, Bm, Cm = torch.split(proj, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        A = -torch.exp(self.A_logs.float())                        # (4, d, n)
        dt = torch.einsum("kblr,kdr->kbld", dt, self.dt_projs_weight.float())
        if self.scan_impl == "auto" and _fast_scan is not None and x.is_cuda:
            with torch.autocast(device_type="cuda", enabled=False):
                y = torch.stack([
                    _fast_scan(
                        seq[k].transpose(1, 2).contiguous(),       # (B, d, L)
                        dt[k].transpose(1, 2).contiguous(),
                        A[k],
                        Bm[k].transpose(1, 2).contiguous(),        # (B, n, L)
                        Cm[k].transpose(1, 2).contiguous(),
                        self.Ds[k].float(),
                        z=None,
                        delta_bias=self.dt_projs_bias[k].float(),
                        delta_softplus=True,
                    ).transpose(1, 2)
                    for k in range(self.K)
                ], dim=0)
        else:
            delta = F.softplus(dt + self.dt_projs_bias.float()[:, None, None, :])
            args = (seq, delta, A, Bm, Cm, self.Ds.float())
            if self.scan_checkpoint and self.training and torch.is_grad_enabled():
                y = checkpoint(selective_scan_torch, *args, use_reentrant=False)
            else:
                y = selective_scan_torch(*args)
        y = cross_merge(y, H, W).to(x.dtype)                       # (B, H, W, d)
        return self.out_proj(self.out_norm(y) * F.silu(z))


# =============================================================================
# ResNet-SSM block (paper Fig. 6)
# =============================================================================
class ConvBranch(nn.Module):
    """ResNet basic block on a channels-last map."""

    def __init__(self, dim: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False), nn.BatchNorm2d(dim), nn.ReLU(),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False), nn.BatchNorm2d(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:            # (B, H, W, C)
        y = x.permute(0, 3, 1, 2)
        return F.relu(y + self.body(y)).permute(0, 2, 3, 1)


class SsmBranch(nn.Module):
    """LayerNorm -> SS2D -> residual."""

    def __init__(self, dim: int, dropout: float, **ss2d):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ss2d = SS2D(dim, **ss2d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.ss2d(self.norm(x)))


def channel_shuffle(x: torch.Tensor, groups: int = 2) -> torch.Tensor:
    """Interleave the channel groups of a channels-last map."""
    B, H, W, C = x.shape
    return x.reshape(B, H, W, groups, C // groups).transpose(3, 4).reshape(B, H, W, C)


class ResNetSsmBlock(nn.Module):
    """Split channels in two, convolve one half and scan the other, shuffle, add the input."""

    def __init__(self, dim: int, dropout: float = 0.0, **ss2d):
        super().__init__()
        if dim % 2:
            raise ValueError(f"ResNet-SSM block needs an even width, got {dim}")
        self.conv = ConvBranch(dim // 2)
        self.ssm = SsmBranch(dim // 2, dropout, **ss2d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:            # (B, H, W, C)
        a, b = x.chunk(2, dim=-1)
        return x + channel_shuffle(torch.cat([self.conv(a), self.ssm(b)], dim=-1))


class PatchEmbed(nn.Module):
    """Image ``(B, D, H, W)`` -> channels-last tokens ``(B, H/ph, W/pw, dim)``."""

    def __init__(self, in_ch: int, dim: int, patch: tuple[int, int]):
        super().__init__()
        self.patch = tuple(patch)
        self.proj = nn.Conv2d(in_ch, dim, self.patch, stride=self.patch)
        self.norm = nn.LayerNorm(dim)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        ph, pw = self.patch
        H, W = img.shape[-2:]
        if H % ph or W % pw:                                       # pad bottom / right
            img = F.pad(img, (0, -W % pw, 0, -H % ph), mode="replicate")
        return self.norm(self.proj(img).permute(0, 2, 3, 1))


class PatchMerging(nn.Module):
    """Halve the map and change the width: concat neighbours -> LayerNorm -> Linear.

    ``merge_h=False`` merges along time only; used once the electrode axis is
    down to one row.
    """

    def __init__(self, dim: int, out_dim: int, merge_h: bool = True):
        super().__init__()
        self.kh = 2 if merge_h else 1
        self.norm = nn.LayerNorm(self.kh * 2 * dim)
        self.reduction = nn.Linear(self.kh * 2 * dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:            # (B, H, W, C)
        if self.kh == 2 and x.shape[1] % 2:
            x = torch.cat([x, x[:, -1:]], dim=1)
        if x.shape[2] % 2:
            x = torch.cat([x, x[:, :, -1:]], dim=2)
        parts = [x[:, i::self.kh, j::2] for i in range(self.kh) for j in range(2)]
        return self.reduction(self.norm(torch.cat(parts, dim=-1)))


# =============================================================================
# Temporal decoder and heads
# =============================================================================
class TemporalFPN(nn.Module):
    """Fuse the stage outputs into one feature sequence at the frame rate.

    Each stage map ``(B, H_i, W_i, C_i)`` is averaged over the electrode axis,
    projected to ``dec_dim``, linearly upsampled to ``n_frames`` and summed.
    """

    def __init__(self, dims: tp.Sequence[int], dec_dim: int, dropout: float = 0.0):
        super().__init__()
        self.lateral = nn.ModuleList([nn.Linear(c, dec_dim) for c in dims])
        self.smooth = nn.Sequential(
            nn.Conv1d(dec_dim, dec_dim, 3, padding=1), nn.GroupNorm(8, dec_dim), nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, feats: tp.Sequence[torch.Tensor], n_frames: int) -> torch.Tensor:
        z = 0.0
        for lat, f in zip(self.lateral, feats):
            s = lat(f.mean(dim=1)).transpose(1, 2)                 # (B, dec, W_i)
            z = z + F.interpolate(s, size=n_frames, mode="linear", align_corners=False)
        return self.smooth(z)                                      # (B, dec, K)


class PoseHead(nn.Module):
    """One absolute joint-angle vector per frame."""

    def __init__(self, d_model: int, n_outputs: int):
        super().__init__()
        self.pos = nn.Conv1d(d_model, n_outputs, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:            # (B, d, K) -> (B, J, K)
        return self.pos(z)


class VelocityHead(nn.Module):
    """Position + velocity readouts, integrated and fused (same maths as ``ca_emgmamba``).

        pose_t = position_t                                          t <  position_steps
        pose_t = (1-g) * (pose_{t-1} + vel_scale * velocity_t) + g * position_t   otherwise
    """

    def __init__(self, d_model: int, n_outputs: int, position_steps: int = 12,
                 vel_scale: float = 0.02, fuse_gain: float = 0.1):
        super().__init__()
        if not 0.0 <= fuse_gain <= 1.0:
            raise ValueError(f"fuse_gain must be in [0, 1], got {fuse_gain}")
        self.position_steps, self.vel_scale, self.fuse_gain = position_steps, vel_scale, fuse_gain
        self.pos = nn.Conv1d(d_model, n_outputs, 1)
        self.vel = nn.Conv1d(d_model, n_outputs, 1)
        with torch.no_grad():
            self.vel.weight.zero_()
            self.vel.bias.zero_()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        pos, vel = self.pos(z), self.vel(z)
        T = pos.shape[-1]
        k = min(self.position_steps, T)
        if k == T:
            return pos
        step = vel[..., k:] * self.vel_scale
        if self.fuse_gain == 0.0:
            return torch.cat([pos[..., :k], pos[..., k - 1:k] + torch.cumsum(step, dim=-1)], dim=-1)
        g = self.fuse_gain
        prev, out = pos[..., k - 1], []
        for t in range(T - k):
            prev = (1.0 - g) * (prev + step[..., t]) + g * pos[..., k + t]
            out.append(prev)
        return torch.cat([pos[..., :k], torch.stack(out, dim=-1)], dim=-1)


# =============================================================================
# Full model
# =============================================================================
class EMambaModel(nn.Module):
    MODEL_FIELDS = (
        "channel_zscore", "norm_eps", "window_ms", "hop_ms", "features", "feat_norm",
        "image_size", "patch_size", "dims", "depths", "d_state", "ssm_expand", "dt_rank",
        "ssm_conv", "dropout", "scan_impl", "scan_checkpoint",
        "dec_dim", "head", "position_steps", "vel_scale", "fuse_gain",
    )

    def __init__(
        self, n_in_channels: int, n_outputs: int, sfreq: float = 2000.0,
        channel_zscore: bool = True, norm_eps: float = 1e-12,
        window_ms: float = 100.0, hop_ms: float = 20.0,
        features: tp.Sequence[str] = ("rms", "mav", "std"), feat_norm: str = "minmax",
        image_size: tp.Sequence[int] | None = None, patch_size: tp.Sequence[int] = (2, 2),
        dims: tp.Sequence[int] = (128, 256, 512, 1024), depths: tp.Sequence[int] = (2, 2, 2, 2),
        d_state: int = 16, ssm_expand: float = 2.0, dt_rank: int = 0, ssm_conv: int = 3,
        dropout: float = 0.1, scan_impl: str = "auto", scan_checkpoint: bool = True,
        dec_dim: int = 256, head: str = "pose", position_steps: int = 12,
        vel_scale: float = 0.02, fuse_gain: float = 0.1,
    ):
        super().__init__()
        if len(dims) != len(depths):
            raise ValueError(f"dims and depths must have the same length, got {dims} and {depths}")
        self.heatmap = FeatureHeatmap(sfreq, window_ms, hop_ms, features, feat_norm,
                                      channel_zscore, norm_eps)
        self.image_size = tuple(image_size) if image_size is not None else None
        self.patch_embed = PatchEmbed(len(features), dims[0], tuple(patch_size))
        ss2d = dict(d_state=d_state, expand=ssm_expand, dt_rank=dt_rank, d_conv=ssm_conv,
                    scan_impl=scan_impl, scan_checkpoint=scan_checkpoint)
        self.stages = nn.ModuleList([
            nn.Sequential(*[ResNetSsmBlock(dim, dropout, **ss2d) for _ in range(depth)])
            for dim, depth in zip(dims, depths)
        ])
        # electrode-axis size after the patch embedding, then after every merge
        rows = self.image_size[0] if self.image_size else n_in_channels
        rows = math.ceil(rows / patch_size[0])
        self.stage_rows, merges = [rows], []
        for i in range(len(dims) - 1):
            merges.append(PatchMerging(dims[i], dims[i + 1], merge_h=rows > 1))
            rows = math.ceil(rows / 2) if rows > 1 else 1
            self.stage_rows.append(rows)
        self.merges = nn.ModuleList(merges)
        self.decoder = TemporalFPN(dims, dec_dim, dropout)
        self.head = (PoseHead(dec_dim, n_outputs) if head == "pose"
                     else VelocityHead(dec_dim, n_outputs, position_steps, vel_scale, fuse_gain))
        self.feature_rate = self.heatmap.frame_rate

    def image(self, x: torch.Tensor) -> torch.Tensor:
        """EMG ``(B, C, T)`` -> heatmap image ``(B, D, H, W)`` as the backbone sees it."""
        img = self.heatmap(x)
        if self.image_size is not None:
            img = F.interpolate(img, size=self.image_size, mode="bicubic", align_corners=False)
            if self.heatmap.feat_norm == "minmax":
                img = img.clamp(0.0, 1.0)                          # bicubic overshoot
        return img

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """EMG ``(B, C, T)`` -> joint angles ``(B, T, n_outputs)``."""
        n_samples = x.shape[-1]
        n_frames = self.heatmap.n_frames(n_samples)
        f = self.patch_embed(self.image(x))                        # (B, H, W, dims[0])
        feats = []
        for i, stage in enumerate(self.stages):
            f = stage(f)
            feats.append(f)
            if i < len(self.merges):
                f = self.merges[i](f)
        z = self.decoder(feats, n_frames)                          # (B, dec, K) at the frame rate
        y = self.head(z)                                           # (B, J, K)
        y = F.interpolate(y, size=n_samples, mode="linear", align_corners=False)
        return y.transpose(1, 2)                                   # (B, T, J)
