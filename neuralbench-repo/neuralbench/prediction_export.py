"""Opt-in export of test predictions and targets into the run's result folder.

Switched on from the experiment YAML (typically an ``*_eval.yaml`` that sets
``eval_only: true`` and ``pretrained_weights_fname``)::

    export:
      enabled: true
      decimate: 40          # optional: keep every 40th frame (2 kHz -> 50 Hz)

With ``enabled: false`` (the default) nothing here runs: no callback is added,
the cache key of the run is unchanged, and evaluation behaves exactly as before.

With ``enabled: true`` the files go to ``<result folder>/export/``, where the
result folder is the run's own directory (``infra.uid_folder()``: the one that
holds ``config.yaml``, the logs and ``metrics.csv``; its path is logged as
"UID folder" at the start of the run and repeated when the export finishes).
The ``export`` folder is created automatically and receives plain files,
readable without neuralbench:

    y_pred.npy     float array (n_windows, n_frames, n_outputs), model output
    y_true.npy     same shape, the target the metrics were computed against
    metadata.csv   one row per window, aligned with axis 0 of the arrays
    info.json      shapes, decimation, checkpoint, and the test metrics

Both arrays are exactly what ``BrainModule.test_step`` scored: time-major, in
the target's units (radians for emg/pose), with unlabelled frames (IK failures)
set to NaN in ``y_true`` and in ``y_pred``. Use ``np.nanmean`` or mask on
``np.isfinite(y_true)``.

Unlike ``save_test_predictions`` (``WindowPredictionCollector``), which streams
flattened chunks into the run's cache folder for ``Experiment.test_predictions``,
this writes plain ``.npy`` / ``.csv`` files, restores the (frames, outputs) axes
and records which user / stage / side / time span each window came from.
"""

import json
import logging
import typing as tp
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import pydantic
import torch
from lightning.pytorch.callbacks import Callback

LOGGER = logging.getLogger(__name__)

_SCALARS = (str, int, float, bool, np.integer, np.floating, np.bool_)


class PredictionExport(pydantic.BaseModel):
    """``export:`` block of the experiment config."""

    model_config = pydantic.ConfigDict(extra="forbid")

    # Master switch. False: evaluation runs exactly as without this block.
    enabled: bool = False
    # Keep every n-th frame of each window. 1 = every frame. At 2 kHz, 40 gives
    # 50 Hz and files 40x smaller (full rate: ~0.8 MB per window and array).
    decimate: int = pydantic.Field(default=1, ge=1)
    # Storage type of the two arrays.
    dtype: tp.Literal["float32", "float16", "float64"] = "float32"

    # Name of the sub-folder created inside the run's result folder.
    SUBFOLDER: tp.ClassVar[str] = "export"

    def build(self, result_folder: str | Path) -> "PredictionExporter":
        """Exporter writing to ``<result_folder>/export`` (created on first use)."""
        return PredictionExporter(
            folder=Path(result_folder) / self.SUBFOLDER,
            decimate=self.decimate,
            dtype=self.dtype,
        )


class PredictionExporter(Callback):
    """Write ``test_step``'s (prediction, target) pairs and window metadata to ``folder``.

    Arrays are written batch by batch into ``.npy`` memory maps sized from the
    test set, so RAM use stays at one batch whatever the export size.
    """

    def __init__(
        self, folder: str | Path, decimate: int = 1, dtype: str = "float32"
    ) -> None:
        self.folder = Path(folder).expanduser()
        self.decimate = int(decimate)
        self.dtype = np.dtype(dtype)
        self._reset()

    def _reset(self) -> None:
        self._active = False
        self._pred: np.ndarray | None = None
        self._true: np.ndarray | None = None
        self._n_expected: int | None = None
        self._n_written = 0
        self._rows: list[dict[str, tp.Any]] = []
        self._full_frames: int | None = None
        self._shape: tuple[int, ...] | None = None

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _n_test_windows(trainer: pl.Trainer, dataloader_idx: int) -> int | None:
        loaders = getattr(trainer, "test_dataloaders", None)
        if loaders is None:
            return None
        if isinstance(loaders, (list, tuple)):
            if dataloader_idx >= len(loaders):
                return None
            loaders = loaders[dataloader_idx]
        try:
            return len(loaders.dataset)
        except (AttributeError, TypeError):
            return None

    @staticmethod
    def _unflatten(y: torch.Tensor, batch: tp.Any) -> np.ndarray:
        """(B, T * C) as returned by ``test_step`` -> (B, T, C); other shapes pass through."""
        arr = y.detach().float().cpu().numpy()
        target = batch.data.get("target") if hasattr(batch, "data") else None
        if arr.ndim == 2 and target is not None and target.ndim == 3:
            n_outputs = target.shape[1]  # extracted targets are (B, C, T)
            if n_outputs > 0 and arr.shape[1] % n_outputs == 0:
                arr = arr.reshape(arr.shape[0], -1, n_outputs)
        return arr

    @staticmethod
    def _window_row(segment: tp.Any) -> dict[str, tp.Any]:
        row: dict[str, tp.Any] = {
            "timeline": getattr(segment, "timeline", None),
            "start": getattr(segment, "start", None),
            "duration": getattr(segment, "duration", None),
        }
        trigger = getattr(segment, "trigger", None)
        if trigger is not None:
            for name in ("subject", "session"):
                value = getattr(trigger, name, None)
                if isinstance(value, _SCALARS):
                    row[name] = value
            # Study-specific fields (emg2pose: user, stage, side, generalization, split)
            for name, value in (getattr(trigger, "extra", None) or {}).items():
                if isinstance(value, _SCALARS) and name not in row:
                    row[name] = value
        return row

    def _allocate(self, name: str, n: int, shape: tuple[int, ...]) -> np.ndarray:
        return np.lib.format.open_memmap(
            self.folder / f"{name}.npy", mode="w+", dtype=self.dtype, shape=(n, *shape)
        )

    # -------------------------------------------------------------------- hooks
    def on_test_epoch_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        self._reset()
        if not trainer.is_global_zero:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        self._active = True

    def on_test_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: tp.Any,
        batch: tp.Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        if not self._active:
            return
        if dataloader_idx != 0:
            raise NotImplementedError(
                "PredictionExporter handles a single test dataloader."
            )
        y_pred, y_true = outputs
        pred = self._unflatten(y_pred, batch)
        true = self._unflatten(y_true, batch)
        if pred.ndim == 3:
            self._full_frames = pred.shape[1]
            pred = pred[:, :: self.decimate]
            true = true[:, :: self.decimate]
        n = pred.shape[0]

        if self._pred is None:
            expected = self._n_test_windows(trainer, dataloader_idx)
            self._n_expected = max(expected or 0, n)
            self._pred = self._allocate("y_pred", self._n_expected, pred.shape[1:])
            self._true = self._allocate("y_true", self._n_expected, true.shape[1:])
        assert self._pred is not None and self._true is not None
        stop = self._n_written + n
        if stop > self._pred.shape[0]:  # test set larger than announced: grow
            self._pred = self._grow("y_pred", self._pred, stop)
            self._true = self._grow("y_true", self._true, stop)
        self._pred[self._n_written : stop] = pred
        self._true[self._n_written : stop] = true

        segments = getattr(batch, "segments", None) or [None] * n
        subject_id = batch.data.get("subject_id") if hasattr(batch, "data") else None
        if subject_id is not None:
            subject_id = subject_id.detach().cpu().reshape(-1).tolist()
        for i, segment in enumerate(segments):
            row: dict[str, tp.Any] = {"index": self._n_written + i}
            if segment is not None:
                row.update(self._window_row(segment))
            if subject_id is not None and len(subject_id) == n:
                row["subject_id"] = subject_id[i]
            self._rows.append(row)
        self._n_written = stop

    def _grow(self, name: str, old: np.ndarray, n: int) -> np.ndarray:
        data = np.array(old[: self._n_written])
        del old
        new = self._allocate(name, max(n, 2 * data.shape[0]), data.shape[1:])
        new[: data.shape[0]] = data
        return new

    def _finalise(self, name: str, arr: np.ndarray) -> tuple[int, ...]:
        """Flush; drop unused rows (e.g. ``limit_test_batches``)."""
        arr.flush()  # type: ignore[attr-defined]
        shape = (self._n_written, *arr.shape[1:])
        if self._n_written != arr.shape[0]:
            data = np.array(arr[: self._n_written])
            del arr
            np.save(self.folder / f"{name}.npy", data)
        return shape

    def on_test_epoch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        if not self._active or self._pred is None or self._true is None:
            return
        pred, true = self._pred, self._true
        self._pred = self._true = None
        shape = self._finalise("y_pred", pred)
        self._finalise("y_true", true)
        del pred, true
        pd.DataFrame(self._rows).to_csv(self.folder / "metadata.csv", index=False)

        self._shape = shape

    def on_test_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        # After the module's own ``on_test_epoch_end``, so the test metrics are logged.
        if not self._active or self._shape is None:
            return
        metrics = {}
        for key, value in trainer.callback_metrics.items():
            try:
                metrics[key] = float(value)
            except (TypeError, ValueError):
                continue
        shape = self._shape
        info = {
            "n_windows": self._n_written,
            "shape": list(shape),
            "axes": ["window", "frame", "output"][: len(shape)],
            "dtype": str(self.dtype),
            "decimate": self.decimate,
            "frames_per_window_before_decimation": self._full_frames,
            "unlabelled_frames": "NaN in y_true and y_pred",
            "target_scaler_applied": getattr(pl_module, "target_scaler", None)
            is not None,
            "checkpoint": str(getattr(trainer, "ckpt_path", None) or ""),
            # Metrics are computed on every frame, whatever ``decimate`` is.
            "metrics": metrics,
        }
        (self.folder / "info.json").write_text(json.dumps(info, indent=2))
        LOGGER.info(
            "Exported %d test windows %s to %s", self._n_written, shape, self.folder
        )
        self._active = False
