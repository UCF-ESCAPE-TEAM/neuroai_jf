# Tests for the opt-in ``export:`` block (prediction_export.py).

import json
import typing as tp
from types import SimpleNamespace

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import pydantic
import pytest
import torch
import torchmetrics
from torch import nn
from torch.utils.data import DataLoader

from neuraltrain.optimizers import LightningOptimizer

from .pl_module import BrainModule
from .prediction_export import PredictionExport, PredictionExporter

N_WINDOWS, N_FRAMES, N_OUT = 10, 40, 3


def _windows() -> list[dict[str, tp.Any]]:
    gen = torch.Generator().manual_seed(0)
    windows = []
    for i in range(N_WINDOWS):
        target = torch.randn(N_OUT, N_FRAMES, generator=gen)  # channel-major (C, T)
        if i == 2:
            target[:, 5:9] = float("nan")  # unlabelled frames (IK failure)
        windows.append(
            {
                # Identity model: the "prediction" is the time-major input (T, C)
                "neuro": torch.randn(N_FRAMES, N_OUT, generator=gen),
                "target": target,
                "subject_id": torch.tensor([i % 2]),
                "segment": SimpleNamespace(
                    timeline=f"rec{i // 4}",
                    start=5.0 * (i % 4),
                    duration=5.0,
                    trigger=SimpleNamespace(
                        subject=f"user{i % 2}",
                        extra={"stage": "pinch", "side": "left", "nested": [1, 2]},
                    ),
                ),
            }
        )
    return windows


def _collate(items: list[dict[str, tp.Any]]) -> SimpleNamespace:
    return SimpleNamespace(
        data={k: torch.stack([it[k] for it in items]) for k in ("neuro", "target", "subject_id")},
        segments=[it["segment"] for it in items],
    )


def _run(tmp_path, **trainer_kwargs: tp.Any) -> tuple[list[dict[str, tp.Any]], tp.Any]:
    windows = _windows()
    module = BrainModule(
        model=nn.Identity(),
        loss=nn.L1Loss(),
        metrics={"mae": torchmetrics.MeanAbsoluteError()},
        lightning_optimizer_config=tp.cast(LightningOptimizer, object()),
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[trainer_kwargs.pop("exporter")],
        **trainer_kwargs,
    )
    results = trainer.test(
        module, dataloaders=DataLoader(windows, batch_size=4, collate_fn=_collate)  # type: ignore[arg-type]
    )
    return windows, results[0]


def test_export_matches_what_was_scored(tmp_path) -> None:
    folder = tmp_path / "out"
    windows, results = _run(tmp_path, exporter=PredictionExporter(folder))

    y_pred, y_true = np.load(folder / "y_pred.npy"), np.load(folder / "y_true.npy")
    assert y_pred.shape == y_true.shape == (N_WINDOWS, N_FRAMES, N_OUT)
    assert y_pred.dtype == np.float32
    # same order as the loader, time-major, target's own values
    for i, w in enumerate(windows):
        np.testing.assert_array_equal(y_true[i], w["target"].T.numpy())
    valid = np.isfinite(y_true)
    np.testing.assert_array_equal(y_pred[valid], np.stack([w["neuro"].numpy() for w in windows])[valid])
    # unlabelled frames are NaN in both arrays, and only there
    assert (~valid).sum() == 4 * N_OUT and np.isnan(y_pred[~valid]).all()
    # the exported arrays reproduce the logged metric
    mae = np.abs(y_pred - y_true)[valid].mean()
    assert mae == pytest.approx(results["test/mae"], rel=1e-5)

    meta = pd.read_csv(folder / "metadata.csv")
    assert len(meta) == N_WINDOWS and meta["index"].tolist() == list(range(N_WINDOWS))
    assert meta["subject"].tolist() == [f"user{i % 2}" for i in range(N_WINDOWS)]
    assert meta["start"].tolist() == [5.0 * (i % 4) for i in range(N_WINDOWS)]
    assert {"timeline", "duration", "stage", "side", "subject_id"} <= set(meta.columns)
    assert "nested" not in meta.columns

    info = json.loads((folder / "info.json").read_text())
    assert info["shape"] == [N_WINDOWS, N_FRAMES, N_OUT]
    assert info["metrics"]["test/mae"] == pytest.approx(results["test/mae"])


def test_decimate_and_dtype(tmp_path) -> None:
    folder = tmp_path / "out"
    windows, _ = _run(tmp_path, exporter=PredictionExporter(folder, decimate=8, dtype="float16"))
    y_true = np.load(folder / "y_true.npy")
    assert y_true.shape == (N_WINDOWS, N_FRAMES // 8, N_OUT) and y_true.dtype == np.float16
    np.testing.assert_allclose(
        y_true[0], windows[0]["target"].T.numpy()[::8].astype(np.float16)
    )
    info = json.loads((folder / "info.json").read_text())
    assert info["decimate"] == 8 and info["frames_per_window_before_decimation"] == N_FRAMES


def test_partial_test_set_is_truncated(tmp_path) -> None:
    folder = tmp_path / "out"
    _run(tmp_path, exporter=PredictionExporter(folder), limit_test_batches=2)
    assert np.load(folder / "y_pred.npy").shape[0] == 8
    assert len(pd.read_csv(folder / "metadata.csv")) == 8


def test_rerun_overwrites(tmp_path) -> None:
    folder = tmp_path / "out"
    _run(tmp_path, exporter=PredictionExporter(folder, decimate=2))
    _run(tmp_path, exporter=PredictionExporter(folder))
    assert np.load(folder / "y_pred.npy").shape == (N_WINDOWS, N_FRAMES, N_OUT)


def test_config_block(tmp_path) -> None:
    assert not PredictionExport().enabled
    with pytest.raises(pydantic.ValidationError):
        PredictionExport(enabled=True, decimate=0)
    with pytest.raises(pydantic.ValidationError):  # the destination is not configurable
        PredictionExport(enabled=True, folder="/x")  # type: ignore[call-arg]
    exporter = PredictionExport(enabled=True, decimate=40).build(tmp_path)
    assert isinstance(exporter, PredictionExporter) and exporter.decimate == 40
    assert exporter.folder == tmp_path / "export"


def test_export_folder_is_created_inside_the_result_folder(tmp_path) -> None:
    result_folder = tmp_path / "run"
    result_folder.mkdir()
    _run(tmp_path, exporter=PredictionExport(enabled=True).build(result_folder))
    assert sorted(p.name for p in (result_folder / "export").iterdir()) == [
        "info.json",
        "metadata.csv",
        "y_pred.npy",
        "y_true.npy",
    ]
