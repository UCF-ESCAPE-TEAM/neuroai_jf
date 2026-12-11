"""SelfAttMamba with a learned user-conditioning pathway (REACT-style FiLM).

    EMG (B, C, T) --> WindowNorm --> ElectrodeStem --> tokens (B, T', C, E)
                                                         |
          [cond_position: tokens]   FiLM(gamma, beta) ---+
                                                         v
                                                  ElectrodeAttention
          [cond_position: merged]   FiLM(gamma, beta) ---+
                                                         v
                                          merge --> MambaEncoder --> MLP head

    calibration clips of the SAME user (EMG only, no pose labels)
        --> the same stem (no gradient) --> one summary per clip:
            mean and std over time of every electrode token      (C, 2E)
        --> ClipEncoder (MLP, one vector per clip)               (D,)
        --> masked mean over the k clips + MLP = user embedding z (D,)
            (k = 0: a learned fallback embedding z0)
        --> gamma = 1 + W_g z,  beta = W_b z                     (C, E) each

The idea is the one of REACT (Xie and Cheung, arXiv 2605.30127): the model is
trained to read a user from a few of their clips and to turn that into a scale
and a shift of its features; for a new user this is one forward pass, with no
gradient step and no labels. W_g and W_b start at zero, so the model equals
SelfAttMamba at initialisation.

Differences from REACT (stated so nobody reads this as a replication)
-----------------------------------------------------------------------
* Backbone: SelfAttMamba, not vemg2pose. The FiLM acts on the (electrode,
  feature) tokens, before or after the electrode attention, i.e. earlier than
  REACT's single point between encoder and decoder.
* Per-clip encoder: time statistics + MLP, not CNN + bidirectional GRU.
  Set aggregation: masked mean + MLP, not a transformer.
* Where the calibration clips come from in training. NeuralBench gives a model
  the user id of every training window (``train_batch_transform``) but no way
  to request other recordings of that user. The model therefore keeps a small
  memory bank: the detached clip summaries of the last ``bank_size`` windows it
  saw from every training user. For each training window it draws k of that
  user's stored summaries (k uniform in 0..available) as the calibration set,
  then stores the window's own summary. A window is never its own calibration
  clip, but stored clips can come from the same recording (REACT uses other
  sessions). The bank is not saved in checkpoints.
* Training is single-phase (everything trains together from scratch or from a
  SelfAttMamba checkpoint); REACT trains the pathway first on a frozen backbone.

Evaluation
----------
NeuralBench's validation and test loops call ``model(x)`` with no user ids, so
there the model uses the fallback embedding: ``val/*`` and ``test/*`` are
ZERO-CALIBRATION numbers. Calibrated evaluation needs a script that groups the
test windows by user and calls, for every user::

    model.set_calibration(clips)      # (k, C, T) EMG of that user, other recordings
    pred = model(x)                   # every window of that user
    model.clear_calibration()

``set_calibration`` keeps one (gamma, beta) and applies it to every input until
it is cleared; it is ignored in training mode.
"""

import typing as tp

import torch
from torch import nn

from .selfattmamba import SelfAttMamba, SelfAttMambaModel


class SelfAttMambaCond(SelfAttMamba):
    """Config for :class:`SelfAttMambaCondModel` (SelfAttMamba fields plus the ones below)."""

    cond_position: tp.Literal["tokens", "merged"] = "tokens"   # before / after electrode attention
    cond_dim: int = 64                 # size of the clip vectors and of the user embedding
    cond_hidden: int = 128             # hidden width of the clip encoder
    cond_dropout: float = 0.1
    n_subjects: int = 256              # upper bound on the training user index
    bank_size: int = 16                # clip summaries kept per training user
    cond_max_clips: int = 16           # at most this many clips per calibration set

    def build(self, n_spatial_locations: int, n_outputs: int | None) -> nn.Module:
        assert n_outputs is not None, "SelfAttMambaCond requires n_outputs"
        kwargs = {k: getattr(self, k) for k in SelfAttMambaCondModel.MODEL_FIELDS}
        return SelfAttMambaCondModel(n_in_channels=n_spatial_locations, n_outputs=n_outputs,
                                     sfreq=self.sfreq, **kwargs)


class UserEncoder(nn.Module):
    """Clip summaries ``(N, K, C, 2E)`` + mask ``(N, K)`` -> FiLM ``gamma, beta`` ``(N, C, E)``."""

    def __init__(self, n_electrodes: int, token_dim: int, dim: int, hidden: int, dropout: float):
        super().__init__()
        self.n_electrodes, self.token_dim = n_electrodes, token_dim
        in_dim = n_electrodes * 2 * token_dim
        self.clip = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, dim))
        self.user = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU())
        self.fallback = nn.Parameter(torch.zeros(dim))            # z0: no calibration clip
        nn.init.normal_(self.fallback, std=0.02)
        self.film = nn.Linear(dim, 2 * n_electrodes * token_dim)
        with torch.no_grad():                                     # identity at initialisation
            self.film.weight.zero_()
            self.film.bias.zero_()

    def embed(self, summaries: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """User embedding ``(N, D)``; rows whose mask is all False get the fallback."""
        N, K = mask.shape
        v = self.clip(summaries.reshape(N, K, -1))                # (N, K, D)
        m = mask.unsqueeze(-1).to(v.dtype)
        pooled = (v * m).sum(1) / m.sum(1).clamp(min=1.0)         # masked mean over clips
        z = self.user(pooled)
        has_clip = mask.any(dim=1, keepdim=True)
        return torch.where(has_clip, z, self.fallback.expand_as(z))

    def forward(self, summaries: torch.Tensor, mask: torch.Tensor):
        z = self.embed(summaries, mask)
        g, b = self.film(z).reshape(-1, 2, self.n_electrodes, self.token_dim).unbind(1)
        return 1.0 + g, b                                         # (N, C, E) each


def clip_summary(tok: torch.Tensor) -> torch.Tensor:
    """Tokens ``(N, T', C, E)`` -> mean and std over time ``(N, C, 2E)``."""
    return torch.cat([tok.mean(dim=1), tok.std(dim=1)], dim=-1)


class SelfAttMambaCondModel(SelfAttMambaModel):
    MODEL_FIELDS = SelfAttMambaModel.MODEL_FIELDS + (
        "cond_position", "cond_dim", "cond_hidden", "cond_dropout",
        "n_subjects", "bank_size", "cond_max_clips",
    )

    def __init__(self, n_in_channels: int, n_outputs: int, sfreq: float = 2000.0,
                 cond_position: str = "tokens", cond_dim: int = 64, cond_hidden: int = 128,
                 cond_dropout: float = 0.1, n_subjects: int = 256, bank_size: int = 16,
                 cond_max_clips: int = 16, **kwargs):
        super().__init__(n_in_channels, n_outputs, sfreq=sfreq, **kwargs)
        if cond_position not in ("tokens", "merged"):
            raise ValueError(f"cond_position must be 'tokens' or 'merged', got {cond_position!r}")
        if bank_size < 1 or cond_max_clips < 1 or n_subjects < 1:
            raise ValueError("bank_size, cond_max_clips and n_subjects must be >= 1")
        self.cond_position = cond_position
        self.n_subjects, self.bank_size, self.cond_max_clips = n_subjects, bank_size, cond_max_clips
        E = self.stem.out_channels
        self.user_encoder = UserEncoder(n_in_channels, E, cond_dim, cond_hidden, cond_dropout)
        # memory bank of clip summaries, per training user; never saved
        self.register_buffer("bank", torch.zeros(n_subjects, bank_size, n_in_channels, 2 * E),
                             persistent=False)
        self.register_buffer("bank_count", torch.zeros(n_subjects, dtype=torch.long),
                             persistent=False)
        self._subject_ids: torch.Tensor | None = None
        self._calibration: tuple[torch.Tensor, torch.Tensor] | None = None
        self._cond_stats: dict[str, float] = {}
        self.last_mix_stats: dict[str, float] = {}

    # ---- NeuralBench hook: the only place the user ids reach the model ---------------
    def train_batch_transform(self, neuro, target, subject_ids=None):
        self._subject_ids = None if subject_ids is None else subject_ids.reshape(-1).long()
        self.last_mix_stats = dict(self._cond_stats)              # previous step's
        return neuro, target

    # ---- calibration for evaluation ----------------------------------------------------
    @torch.no_grad()
    def set_calibration(self, clips: torch.Tensor) -> None:
        """Fix (gamma, beta) from ``clips`` ``(k, C, T)`` of one user; used in eval mode
        for every input until :meth:`clear_calibration`. ``k = 0`` gives the fallback."""
        was_training = self.training
        self.eval()
        try:
            dev = self.user_encoder.fallback.device
            if clips.shape[0] == 0:
                s = self.bank.new_zeros(1, 1, *self.bank.shape[2:])
                mask = torch.zeros(1, 1, dtype=torch.bool, device=dev)
            else:
                s = clip_summary(self.tokens(clips.to(dev))).unsqueeze(0)      # (1, k, C, 2E)
                mask = torch.ones(1, s.shape[1], dtype=torch.bool, device=dev)
            self._calibration = self.user_encoder(s, mask)
        finally:
            self.train(was_training)

    def clear_calibration(self) -> None:
        self._calibration = None

    # ---- training-time calibration sets from the bank ----------------------------------
    def _draw_from_bank(self, ids: torch.Tensor):
        """For every window: up to ``cond_max_clips`` stored summaries of its user.

        Returns summaries ``(B, K, C, 2E)`` and mask ``(B, K)``; k is uniform in
        0..available per window, so the model also practises k = 0.
        """
        valid = (ids >= 0) & (ids < self.n_subjects)
        safe = ids.clamp(0, self.n_subjects - 1)
        K = min(self.bank_size, self.cond_max_clips)
        avail = torch.where(valid, self.bank_count[safe].clamp(max=self.bank_size),
                            torch.zeros_like(safe))                # (B,)
        # random order of the bank slots, filled slots first
        order = torch.rand(ids.shape[0], self.bank_size, device=ids.device)
        order = order + (torch.arange(self.bank_size, device=ids.device) >= avail[:, None]).float()
        slots = order.argsort(dim=1)[:, :K]                        # (B, K)
        k = (torch.rand(ids.shape[0], device=ids.device) * (avail.clamp(max=K) + 1)).floor().long()
        mask = torch.arange(K, device=ids.device)[None, :] < k[:, None]
        summaries = self.bank[safe[:, None], slots]                # (B, K, C, 2E)
        return summaries, mask

    @torch.no_grad()
    def _store_in_bank(self, ids: torch.Tensor, summaries: torch.Tensor) -> None:
        for i in range(ids.shape[0]):                              # B is small; order matters
            u = int(ids[i])
            if 0 <= u < self.n_subjects:
                self.bank[u, int(self.bank_count[u]) % self.bank_size] = summaries[i]
                self.bank_count[u] += 1

    def _film(self, tok: torch.Tensor) -> torch.Tensor:
        """Apply the user's scale and shift to tokens ``(B, T', C, E)``."""
        B = tok.shape[0]
        ids = self._subject_ids
        if self.training and ids is not None and ids.shape[0] == B:
            ids = ids.to(tok.device)
            summaries, mask = self._draw_from_bank(ids)
            gamma, beta = self.user_encoder(summaries, mask)
            self._cond_stats = {
                "cond_clips": float(mask.sum(1).float().mean()),
                "cond_gamma_dev": float((gamma.detach() - 1).abs().mean()),
                "cond_beta_abs": float(beta.detach().abs().mean()),
            }
            self._pending = (ids, clip_summary(self._raw_tokens.detach()))
        elif not self.training and self._calibration is not None:
            gamma, beta = self._calibration
        else:                                                      # no user information
            s = self.bank.new_zeros(1, 1, *self.bank.shape[2:])
            gamma, beta = self.user_encoder(s, torch.zeros(1, 1, dtype=torch.bool, device=tok.device))
        return tok * gamma.unsqueeze(1) + beta.unsqueeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """EMG ``(B, C, T)`` -> joint angles ``(B, T, n_outputs)``."""
        n_samples = x.shape[-1]
        self._pending = None
        tok = self.tokens(x)                                       # (B, T', C, E)
        self._raw_tokens = tok                                     # summaries use unconditioned tokens
        if self.cond_position == "tokens":
            tok = self.attention(self._film(tok))
        else:
            tok = self._film(self.attention(tok))
        self._raw_tokens = None
        if self._pending is not None:                              # store AFTER use: never self-calibrate
            self._store_in_bank(*self._pending)
            self._pending = None
        self._subject_ids = None                                   # ids are valid for one forward
        z = self.encoder(self.merge(tok))
        y = self.head(z)
        y = torch.nn.functional.interpolate(y, size=n_samples, mode="linear", align_corners=False)
        return y.transpose(1, 2)
