"""CaEmgMamba with a subject head and task/subject decorrelation (CaEmgMambaSubj).

Same trunk as :class:`CaEmgMambaModel` (WindowNorm -> ConvStem -> MambaEncoder ->
head -> upsample). Two things are added, following the feature-decoupling part of
PTSM (Jing et al., IEEE Trans. Consumer Electronics 2026, "TSFD"):

    z = encoder(stem(norm(x)))                       (B, d, T')   as in CaEmgMamba
    f_task = task_proj(z)                            (B, d, T')   1x1 conv, identity at init
    pose   = head(f_task) -> upsample                (B, T, J)    the only path used at inference

    training only:
    f_subj = subj_proj(mean_t z)                     (B, d)       one vector per window
    logits = subj_clf(f_subj)                        (B, n_subjects)

    loss = pose loss (neuralbench)
         + subj_weight * CE(logits, user id)                      f_subj must carry who it is
         + cov_weight  * mean(corr(mean_t f_task, f_subj) ** 2)   batch cross-correlation -> 0
         + orth_weight * mean_i |cos(mean_t f_task_i, f_subj_i)|  per-window orthogonality

The subject head gives user identity a place to live; the two decorrelation terms
make it costly for the pose features to vary along the same directions. The aim is
pose features that depend less on who wears the band, for users never seen in
training. Nothing here guarantees that: only linear dependence is penalised.

Differences from PTSM
---------------------
* Regression, not classification: the task loss is the pose loss, and there is no
  contrastive (NT-Xent) term, which needs class labels.
* The cross-covariance term is the mean squared cross-*correlation* (each feature
  standardised over the batch), so it is bounded in [0, 1] and cannot be lowered
  by shrinking the features. PTSM's variance-maximisation term ("mutual
  information") exists to stop that shrinking and is unbounded; it is left out.
* No input masks (PTSM's STAP); the stem's channel attention already gates channels.
* ``subj_grad_to_encoder: false`` turns the subject head into a probe: its
  cross-entropy no longer shapes the encoder (PTSM lets it).

How the user id reaches the model
---------------------------------
NeuralBench calls ``train_batch_transform(neuro, target, subject_ids)`` before
``forward`` and ``auxiliary_losses(target)`` after it (pl_module, training only).
The ids are stored in the first, the features in ``forward``, and both are used
and cleared in ``auxiliary_losses``. ``forward`` keeps the signature ``forward(x)``.
Ids are the LabelEncoder indices of the task (0 .. number of users - 1); ids
outside ``[0, n_subjects)`` are ignored by the cross-entropy.

Each batch must contain several users for the decorrelation to mean anything;
``train/subj_users_in_batch`` logs how many it had (one step late, like
``train/subj_acc``, because NeuralBench logs model stats before ``forward``).

Inference and checkpoints
-------------------------
``subj_proj`` and ``subj_clf`` are unused at inference and can be dropped from a
checkpoint. ``task_proj`` is part of the pose path and must be kept, so a
checkpoint does not load into the plain ``CaEmgMamba`` submission unchanged.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .ca_emgmamba import CaEmgMamba, CaEmgMambaModel


class CaEmgMambaSubj(CaEmgMamba):
    """Config: all CaEmgMamba fields plus the subject-decoupling ones (training only)."""

    n_subjects: int = 256                 # size of the subject classifier (>= number of encoded users)
    subj_hidden: int = 192                # hidden width of the subject projection MLP
    subj_dropout: float = 0.1
    subj_weight: float = 0.1              # cross-entropy on the user id
    cov_weight: float = 1.0               # batch cross-correlation between task and subject features
    orth_weight: float = 0.1              # per-window |cosine| between task and subject features
    subj_grad_to_encoder: bool = True     # False: subject CE does not shape the encoder (probe)

    def build(self, n_spatial_locations: int, n_outputs: int | None) -> nn.Module:
        assert n_outputs is not None, "CaEmgMambaSubj requires n_outputs"
        kwargs = {k: getattr(self, k)
                  for k in CaEmgMambaModel.MODEL_FIELDS + CaEmgMambaSubjModel.SUBJ_FIELDS}
        return CaEmgMambaSubjModel(n_in_channels=n_spatial_locations, n_outputs=n_outputs,
                                   sfreq=self.sfreq, **kwargs)


def cross_correlation_loss(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Mean squared cross-correlation between the columns of ``a`` (B, Da) and ``b`` (B, Db).

    Every column is standardised over the batch first, so the value is in [0, 1],
    0 when no column of ``a`` is linearly related to any column of ``b``.
    Returns 0 for batches of fewer than 2 rows.
    """
    if a.shape[0] < 2:
        return a.sum() * 0.0
    a = (a - a.mean(0)) / (a.std(0) + eps)
    b = (b - b.mean(0)) / (b.std(0) + eps)
    corr = a.T @ b / (a.shape[0] - 1)                              # (Da, Db)
    return corr.pow(2).mean()


class CaEmgMambaSubjModel(CaEmgMambaModel):
    SUBJ_FIELDS = ("n_subjects", "subj_hidden", "subj_dropout", "subj_weight", "cov_weight",
                   "orth_weight", "subj_grad_to_encoder")

    def __init__(self, *args, n_subjects: int = 256, subj_hidden: int = 192,
                 subj_dropout: float = 0.1, subj_weight: float = 0.1, cov_weight: float = 1.0,
                 orth_weight: float = 0.1, subj_grad_to_encoder: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        if n_subjects < 2:
            raise ValueError(f"n_subjects must be >= 2, got {n_subjects}")
        d = self.encoder.norm.normalized_shape[0]          # d_model
        self.n_subjects = int(n_subjects)
        self.subj_weight, self.cov_weight = float(subj_weight), float(cov_weight)
        self.orth_weight, self.subj_grad_to_encoder = float(orth_weight), bool(subj_grad_to_encoder)
        # task projection: on the pose path; starts as the identity so the model
        # is exactly CaEmgMamba at initialisation
        self.task_proj = nn.Conv1d(d, d, 1)
        with torch.no_grad():
            self.task_proj.weight.copy_(torch.eye(d).unsqueeze(-1))
            self.task_proj.bias.zero_()
        # subject projection + classifier: training only
        self.subj_proj = nn.Sequential(nn.Linear(d, subj_hidden), nn.GELU(),
                                       nn.Dropout(subj_dropout), nn.Linear(subj_hidden, d))
        self.subj_clf = nn.Linear(d, self.n_subjects)
        # batch in flight (plain attributes, never buffers -> never in the state dict)
        self._subject_ids: torch.Tensor | None = None
        self._feats: tuple[torch.Tensor, torch.Tensor] | None = None
        self._subj_stats: dict[str, float] = {}

    # ---- NeuralBench training hooks -------------------------------------------
    def train_batch_transform(self, neuro, target, subject_ids=None):
        """Keep the user ids of this batch for ``auxiliary_losses``; time-stretch as in the base."""
        neuro, target = super().train_batch_transform(neuro, target, subject_ids)
        self._subject_ids = None if subject_ids is None else subject_ids.reshape(-1).long()
        self.last_mix_stats = {**self.last_mix_stats, **self._subj_stats}   # previous step's
        return neuro, target

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """EMG ``(B, C, T)`` -> joint angles ``(B, T, n_outputs)``."""
        n_samples = x.shape[-1]
        x = self._after_norm(self.norm(x))
        z = self.encoder(self.stem(x))                 # (B, d, T')
        f_task = self.task_proj(z)                     # (B, d, T')
        self._feats = (z, f_task) if self.training else None
        y = self.head(f_task)                          # (B, J, T')
        y = F.interpolate(y, size=n_samples, mode="linear", align_corners=False)
        return y.transpose(1, 2)                       # (B, T, J)

    def auxiliary_losses(self, target: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Subject cross-entropy and the two decorrelation terms, already weighted.

        Call right after ``forward`` on the same training batch. ``target`` is unused
        (the signature is NeuralBench's). Returns ``{}`` when ``forward`` was not run
        in training mode.
        """
        feats, self._feats = self._feats, None
        ids, self._subject_ids = self._subject_ids, None
        if feats is None:
            return {}
        z, f_task = (t.float() for t in feats)
        pooled = z.mean(dim=-1)                                            # (B, d)
        f_subj = self.subj_proj(pooled if self.subj_grad_to_encoder else pooled.detach())
        logits = self.subj_clf(f_subj)                                     # (B, n_subjects)
        ft = f_task.mean(dim=-1)                                           # (B, d)

        zero = logits.sum() * 0.0                       # keeps every parameter in the graph
        loss_subj, stats = zero, {}
        if ids is not None and ids.shape[0] == logits.shape[0]:
            ids = ids.to(logits.device)
            valid = (ids >= 0) & (ids < self.n_subjects)
            if valid.any():
                loss_subj = F.cross_entropy(logits[valid], ids[valid])
                stats["subj_acc"] = (logits[valid].argmax(-1) == ids[valid]).float().mean().item()
            stats["subj_users_in_batch"] = float(ids.unique().numel())
            stats["subj_ids_out_of_range"] = float((~valid).sum().item())
        loss_cov = cross_correlation_loss(ft, f_subj)
        loss_orth = F.cosine_similarity(ft, f_subj, dim=-1).abs().mean()
        stats["subj_cov_raw"], stats["subj_orth_raw"] = loss_cov.item(), loss_orth.item()
        self._subj_stats = stats
        return {"subj": self.subj_weight * loss_subj + zero,
                "subj_cov": self.cov_weight * loss_cov,
                "subj_orth": self.orth_weight * loss_orth}
