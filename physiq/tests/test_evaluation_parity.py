"""Compare per-view metrics and reported scores with evaluator commit cf6adf8."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from physiq.calculate_and_write_metrics_to_csv import (
    ViewFrames,
    compute_view_metrics,
    mse_per_frame,
)
from physiq.calculate_iq_score import calculate_iq_score
from physiq.calculate_iq_score_stable import IQTable

# Allow floating-point roundoff well below the precision of reported scores.
ABS_TOL = 1e-12


def reference_inputs(view_index: int) -> ViewFrames:
    """Create three decoded RGB frames and motion masks for one camera view."""
    pixels = np.arange(12).reshape(3, 2, 2)
    real = np.repeat((pixels / 16)[..., None], 3, axis=3)
    return ViewFrames(
        real_v1=real,
        real_v2=np.roll(real, 1, axis=0),
        generated=np.roll(real, view_index + 1, axis=1) + 1 / 32,
        mask_v1=pixels % 3 == 0,
        mask_v2=(pixels % 3 == 0) | (pixels == 1),
        mask_generated=(pixels + view_index) % 4 == 1,
    )


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
def test_frame_mse_matches_full_array_expression(dtype) -> None:
    # Reversed rows exercise non-contiguous input. The uint8 difference can
    # be negative, and float64 operands must round before subtraction.
    rng = np.random.default_rng(29)
    videos = []
    for _ in range(2):
        frames = rng.integers(0, 256, size=(11, 17, 23, 3), dtype=np.uint8)
        if dtype != np.uint8:
            frames = (frames / 255.0).astype(dtype)
        frames.setflags(write=False)
        videos.append(frames[:, ::-1])
    left, right = videos
    diff = left.astype(np.float32) - right.astype(np.float32)
    expected = (diff**2).mean(axis=(1, 2, 3)).tolist()
    assert mse_per_frame(left, right) == expected
    assert mse_per_frame(left[:0], right[:0]) == []


def test_metrics_match_previous_evaluator(tmp_path: Path) -> None:
    expected = json.loads(
        (Path(__file__).parent / "fixtures/evaluation_cf6adf8.json").read_text()
    )
    rows = {"scenario": "scene.mp4"}
    for index, view in enumerate(IQTable.views):
        metrics = compute_view_metrics(reference_inputs(index))
        baseline = expected["views"][view]
        assert metrics.keys() == baseline.keys()
        for key, value in metrics.items():
            assert value == pytest.approx(baseline[key], rel=0, abs=ABS_TOL), (
                view,
                key,
            )
        rows.update({f"{key}_{view}": value for key, value in metrics.items()})

    csv_path = tmp_path / "run.csv"
    pd.DataFrame([rows]).to_csv(csv_path, index=False)
    scores = IQTable.from_csv(str(csv_path)).get_output_dict()
    scores["final_score_origround"] = calculate_iq_score(str(csv_path))[0]
    assert scores == pytest.approx(expected["scores"], rel=0, abs=ABS_TOL)
