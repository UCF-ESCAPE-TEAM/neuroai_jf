"""Per-electrode CNN + conventional channel attention + bidirectional Mamba (ChanAttMamba).

The comparison arm for SelfAttMamba's electrode self-attention: everything is
SelfAttMamba (same file, same classes) except that the block between the stem
and the Mamba encoder is the squeeze-and-excitation / ECA gate of CaEmgMamba.

    EMG (B, C, T)
      --> WindowNorm            as SelfAttMamba
      --> ElectrodeStem         as SelfAttMamba: one token per electrode and frame (B, T', C, E)
      --> [ElectrodeAttention]  off by default (``att_layers: 0``)
      --> channel attention     ``ca_axis: electrode`` -> one gain per electrode       (B, C)
      --> merge                 as SelfAttMamba                                    (B, F, T')
      --> channel attention     ``ca_axis: feature``   -> one gain per merged channel  (B, F)
      --> MambaEncoder          as SelfAttMamba
      --> MLP head, upsample    as SelfAttMamba

So the three arms of the ablation share the stem, the merge, the encoder and the head:

    selfattmamba.yaml   (att_layers 0)   no attention
    chanattmamba.yaml                    channel attention (this file)
    selfattmamba_w.yaml (att_layers 2)   electrode self-attention

The gate (``ChannelAttention``, imported from ``ca_emgmamba`` unchanged)
---------------------------------------------------------------------
squeeze: mean over the window -> excite: ``se`` bottleneck MLP or ``eca`` 1-D conv
across the channel axis -> ``2 * sigmoid`` -> one gain in (0, 2) per channel and
per window. Its last layer starts at zero, so every gain is exactly 1 at
initialisation and the model then equals SelfAttMamba with ``att_layers: 0``.

``ca_axis`` decides what a "channel" is:

    "feature"    the F channels of the merged frame vector, the same place the gate
                 has in CaEmgMamba (feature channels in front of the encoder). With
                 ``merge: concat`` F = C * E, i.e. one gain per (electrode, feature)
                 pair. Default.
    "electrode"  the C electrodes: the descriptor of an electrode is the mean of its
                 tokens over time and features, and the gain rescales all of that
                 electrode's tokens. This is "channel attention" in the sense most
                 EMG papers use it (channel = electrode).

What this gate cannot do, and the electrode self-attention can
-----------------------------------------------------------------
* It rescales; it never moves information from one electrode to another.
* It is one gain per window (5 s), not per frame.
* It has no notion of the ring: the SE MLP and the ECA conv (zero-padded, not
  circular) are not equivariant to a rotated band.

Capacity
--------
With the default sizes (16 electrodes, E = 48, merge concat -> F = 768) the SE gate
at ``ca_reduction: 32`` has 37,656 parameters; the two electrode-attention blocks of
selfattmamba_w.yaml have 38,048. ``eca`` and ``ca_axis: electrode`` are far smaller.
"""

import typing as tp

import torch
import torch.nn.functional as F
from torch import nn

from .ca_emgmamba import ChannelAttention
from .selfattmamba import SelfAttMamba, SelfAttMambaModel


class ChanAttMamba(SelfAttMamba):
    """Config for :class:`ChanAttMambaModel` (SelfAttMamba fields plus the ``ca_*`` ones)."""

    att_layers: int = 0                                # electrode self-attention off
    ca_kind: tp.Literal["se", "eca", "none"] = "se"
    ca_axis: tp.Literal["feature", "electrode"] = "feature"
    ca_reduction: int = 32                             # SE bottleneck = channels / ca_reduction (min 4)
    ca_eca_k: int = 0                                  # ECA kernel; 0 = adaptive (ECA paper, Eq. 12)

    def build(self, n_spatial_locations: int, n_outputs: int | None) -> nn.Module:
        assert n_outputs is not None, "ChanAttMamba requires n_outputs"
        kwargs = {k: getattr(self, k) for k in ChanAttMambaModel.MODEL_FIELDS}
        return ChanAttMambaModel(n_in_channels=n_spatial_locations, n_outputs=n_outputs,
                                 sfreq=self.sfreq, **kwargs)


class ChanAttMambaModel(SelfAttMambaModel):
    MODEL_FIELDS = SelfAttMambaModel.MODEL_FIELDS + (
        "ca_kind", "ca_axis", "ca_reduction", "ca_eca_k",
    )

    def __init__(
        self,
        n_in_channels: int,
        n_outputs: int,
        sfreq: float = 2000.0,
        ca_kind: str = "se",
        ca_axis: str = "feature",
        ca_reduction: int = 32,
        ca_eca_k: int = 0,
        att_layers: int = 0,
        **selfatt_kwargs,
    ):
        super().__init__(n_in_channels, n_outputs, sfreq=sfreq, att_layers=att_layers,
                         **selfatt_kwargs)
        if ca_axis not in ("feature", "electrode"):
            raise ValueError(f"ca_axis must be 'feature' or 'electrode', got {ca_axis!r}")
        if ca_kind not in ("se", "eca", "none"):
            raise ValueError(f"ca_kind must be 'se', 'eca' or 'none', got {ca_kind!r}")
        self.ca_axis = ca_axis
        n_ch = self.merge.out_channels if ca_axis == "feature" else n_in_channels
        self.gate = (None if ca_kind == "none"
                     else ChannelAttention(n_ch, ca_kind, ca_reduction, ca_eca_k))

    # ---- the gate on either axis ---------------------------------------------------
    def _electrode_gains(self, tok: torch.Tensor) -> torch.Tensor:   # (B, T', C, E) -> (B, C)
        return self.gate.gains(tok.permute(0, 2, 1, 3).flatten(2))   # squeeze over time and features

    def _gate_tokens(self, tok: torch.Tensor) -> torch.Tensor:
        if self.gate is None or self.ca_axis != "electrode":
            return tok
        return tok * self._electrode_gains(tok)[:, None, :, None]

    def _gate_merged(self, z: torch.Tensor) -> torch.Tensor:         # (B, F, T')
        if self.gate is None or self.ca_axis != "feature":
            return z
        return self.gate(z)

    @torch.no_grad()
    def channel_gains(self, x: torch.Tensor) -> torch.Tensor:
        """The gains of every window: ``(B, C)`` for ``ca_axis: electrode``, ``(B, F)`` for
        ``feature`` (with ``merge: concat`` reshape to ``(B, C, E)``: electrode-major)."""
        if self.gate is None:
            raise RuntimeError("no gains: the model was built with ca_kind='none'")
        tok = self.attention(self.tokens(x))
        if self.ca_axis == "electrode":
            return self._electrode_gains(tok)
        return self.gate.gains(self.merge(tok))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """EMG ``(B, C, T)`` -> joint angles ``(B, T, n_outputs)``."""
        n_samples = x.shape[-1]
        tok = self.tokens(x)               # (B, T', C, E)  one token per electrode and frame
        tok = self.attention(tok)          # identity unless att_layers > 0
        tok = self._gate_tokens(tok)       # ca_axis: electrode
        z = self.merge(tok)                # (B, F, T')
        z = self._gate_merged(z)           # ca_axis: feature
        z = self.encoder(z)                # (B, d, T')
        y = self.head(z)                   # (B, J, T')
        y = F.interpolate(y, size=n_samples, mode="linear", align_corners=False)
        return y.transpose(1, 2)           # (B, T, J)
