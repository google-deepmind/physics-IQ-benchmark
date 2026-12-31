"""Retry the normal evaluator on a tiny scene with both takes and all three views."""

import csv
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from physiq import calculate_and_write_metrics_to_csv as metrics
from physiq import run_physics_iq as evaluator
from physiq import utils

VIEWS = ["perspective-left", "perspective-center", "perspective-right"]


def clip(path: Path, fps: int, offset: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (48, 48))
    assert writer.isOpened()
    try:
        for i in range(5 * fps):
            img = np.zeros((48, 48, 3), dtype=np.uint8)
            x = (i + offset) % 30
            img[8:24, x : x + 12] = 230
            writer.write(img)
    finally:
        writer.release()


def inputs(root: Path, original: bool) -> tuple[list[str], Path, Path]:
    benchmark = "physics-IQ-benchmark" if original else "physics-IQ-benchmark-verified"
    data = root / "data" / benchmark
    run = root / "inputs" / "run_01"
    desc = root / "descriptions.csv"
    root.mkdir(parents=True)
    with desc.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scenario"])
        for take in (1, 2):
            for i, view in enumerate(VIEWS, 1):
                prefix = f"{i + 3 * (take - 1):04d}"
                suffix = f"{view}_take-{take}_scene.mp4"
                writer.writerow([f"{prefix}_{suffix}"])
                clip(
                    data
                    / "split-videos/testing/30FPS"
                    / f"{prefix}_testing-videos_30FPS_{suffix}",
                    30,
                    i + take,
                )
                if take == 1:
                    clip(run / f"{prefix}_sample.mp4", 8, i)
    args = [
        "evaluate",
        "--input_folders",
        str(run),
        "--descriptions_file",
        str(desc),
        "--benchmark_base_folder",
        str(data.parent),
        "--output_folder",
        str(root / "output"),
    ]
    if original:
        args.append("--original_physics_iq")
    return args, data, root / "output" / benchmark / "results"


def test_duplicate_view_check_is_scoped_to_one_scene_and_take(tmp_path):
    names = {
        "0001_testing-videos_30FPS_perspective-left_take-1_scene.mp4",
        "0002_testing-videos_30FPS_perspective-right_take-1_scene.mp4",
        "0003_testing-videos_30FPS_perspective-right_take-2_scene.mp4",
        "0004_testing-videos_30FPS_perspective-center_take-1_other.mp4",
    }
    for name in names:
        # Equal file sizes alone do not establish a match.
        (tmp_path / name).write_bytes(b"clip" if name.startswith("0002") else b"same")
    evaluator.validate_distinct_views(tmp_path, names)


@pytest.mark.parametrize("original", [False, True])
def test_duplicate_view_check_precedes_mask_generation(tmp_path, monkeypatch, original):
    args, data, results = inputs(tmp_path / "evaluation", original)
    run = Path(args[args.index("--input_folders") + 1])
    for i in range(1, 4):
        clip(run / f"{i:04d}_sample.mp4", 30, i)

    sources = data / "split-videos/testing/30FPS"
    center = next(sources.glob("*center_take-2*"))
    right = next(sources.glob("*right_take-2*"))
    right.write_bytes(center.read_bytes())

    monkeypatch.setattr(sys, "argv", [*args, "--check_duplicate_views"])
    with pytest.raises(ValueError, match="Duplicate camera views") as error:
        evaluator.main()
    assert center.name in str(error.value)
    assert right.name in str(error.value)
    assert not (data / "video-masks").exists()
    assert not list(results.glob("*.csv"))
    assert right.read_bytes() == center.read_bytes()


def published_media(data: Path) -> dict[Path, int]:
    return {
        p: p.stat().st_mtime_ns
        for p in data.rglob("*.mp4")
        if "30FPS" not in p.parts
        and not any(d.startswith(".pending-") for d in p.parts)
    }


@pytest.mark.ffmpeg
@pytest.mark.parametrize(
    "stage,original,workers",
    [
        ("fps", False, 0),
        ("mask", True, 0),
        ("metrics", True, 2),
        ("worker", False, 0),
        ("report", False, 0),
    ],
)
def test_retry_matches_clean_evaluation(
    tmp_path, monkeypatch, stage, original, workers
):
    validate = evaluator.validate_generations
    monkeypatch.setattr(
        evaluator,
        "validate_generations",
        lambda input_folder: validate(input_folder, 3),
    )
    clean_args, _, clean = inputs(tmp_path / "clean", original)
    args, data, results = inputs(tmp_path / "retry", original)
    monkeypatch.setattr(sys, "argv", clean_args)
    evaluator.main()
    monkeypatch.setattr(sys, "argv", args + ["--n_process", str(workers)])

    publish = utils.atomic_output
    calls = 0

    @contextmanager
    def interrupted_publish(path: str | Path) -> Iterator[Path]:
        nonlocal calls
        path = Path(path)
        with publish(path) as temp:
            yield temp
            selected = {
                "fps": path.suffix == ".mp4" and "testing" in path.parts,
                "mask": path.suffix == ".mp4" and "video-masks" in path.parts,
                "metrics": path.name == "run_01.csv",
                "worker": False,
                "report": path.name.endswith("_metrics.json"),
            }
            if selected[stage]:
                calls += 1
                if calls == (2 if stage in ("fps", "mask") else 1):
                    raise KeyboardInterrupt

    with monkeypatch.context() as fault:
        if stage == "worker":
            compute = metrics.process_view

            def interrupt_second_view(*args):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise KeyboardInterrupt
                return compute(*args)

            fault.setattr(metrics, "process_view", interrupt_second_view)
        for module in (utils, evaluator, metrics):
            fault.setattr(module, "atomic_output", interrupted_publish)
        with pytest.raises(KeyboardInterrupt):
            evaluator.main()
    complete = published_media(data)
    assert complete
    # A left-over result from a different, interrupted submission must be ignored.
    (results / "abandoned.csv").write_text("scenario\nscene.mp4\n")
    if stage == "report":
        monkeypatch.setattr(
            evaluator,
            "process_videos",
            lambda **kwargs: pytest.fail("Recomputed complete CSV"),
        )
    evaluator.main()
    assert all(p.stat().st_mtime_ns == timestamp for p, timestamp in complete.items())
    pd.testing.assert_frame_equal(
        pd.read_csv(results / "run_01.csv").sort_index(axis=1),
        pd.read_csv(clean / "run_01.csv").sort_index(axis=1),
    )
    assert json.loads((results / "run_01_metrics.json").read_text()) == json.loads(
        (clean / "run_01_metrics.json").read_text()
    )
    assert not (results / "abandoned_metrics.json").exists()


def test_bad_legacy_csv_and_empty_mask_folder(tmp_path):
    expected = {"0001_perspective-left_take-1_scene.mp4"}
    path = tmp_path / "run.csv"
    for text in ("", 'scenario\n"unterminated', "scenario\nscene.mp4\n"):
        path.write_text(text)
        assert not evaluator.is_csv_complete(path, expected, 40)
    with pytest.raises(FileNotFoundError):
        evaluator.validate_folder_files_exist(tmp_path, {"missing.mp4"}, "masks")


def test_mask_recovery_and_source_identity(tmp_path):
    name = "0001_perspective-left_scene.mp4"
    a = tmp_path / "a/run_01"
    b = tmp_path / "b/run_01"
    for offset, folder in enumerate([a, b]):
        clip(folder / name, 8, offset * 10)

    def ensure(folder: Path) -> Path:
        return next(
            Path(
                evaluator.ensure_binary_mask_structure(
                    folder, 8, {name}, False, tmp_path
                )
            ).glob("*.mp4")
        )

    mask = ensure(a)

    def scored_mask(path: Path) -> np.ndarray:
        """Decode the five-second fixture at scoring resolution and binarize it."""
        frames = metrics.load_and_resize_video(
            str(path), 0, 40, (12, 12), normalize=False
        )
        return frames[..., 0] > 127

    first = scored_mask(mask)
    mask.write_bytes(mask.read_bytes()[:40])
    np.testing.assert_array_equal(scored_mask(ensure(a)), first)
    other = ensure(b)
    assert other != mask
    second = scored_mask(other)
    assert not np.array_equal(first, second)
    shutil.copyfile(b / name, a / name)
    np.testing.assert_array_equal(scored_mask(ensure(a)), second)
    (a / name).write_bytes(b"damaged source")
    with pytest.raises(ValueError, match=name):
        ensure(a)


def test_abrupt_process_exit_preserves_result_and_releases_lock(tmp_path):
    path = tmp_path / "run.csv"
    path.write_bytes(b"previous complete result")
    script = """
import os, sys
from pathlib import Path
from physiq.utils import atomic_output, evaluation_lock
path = Path(sys.argv[1])
with evaluation_lock(path.parent), atomic_output(path) as temporary:
    temporary.write_bytes(b'interrupted')
    os._exit(42)
"""
    child = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        cwd=Path(__file__).resolve().parents[2],
    )
    assert child.returncode == 42
    assert path.read_bytes() == b"previous complete result"
    assert list(tmp_path.glob("*.csv")) == [path]
    with utils.evaluation_lock(tmp_path):
        with pytest.raises(RuntimeError, match="writing results"):
            with utils.evaluation_lock(tmp_path):
                pytest.fail("Accepted concurrent writer")


def test_missing_view_and_truncated_metric_lists(tmp_path):
    from physiq.tests.conftest import make_csv

    path = make_csv(tmp_path, n_scenarios=1, n_frames=40)
    df = pd.read_csv(path)
    df["scenario"] = "scene.mp4"
    for key in [
        *evaluator.IQTable.get_list_keys(),
        *evaluator.IQTable.get_scalar_keys(),
    ]:
        if "v1" in key:
            for view in VIEWS:
                df[f"{key.replace('v1', 'v2')}_{view}"] = df[f"{key}_{view}"]
    df.to_csv(path, index=False)
    assert evaluator.is_csv_complete(path, {"scene.mp4"}, 40)
    df.at[0, "v1_mse_perspective-center"] = "[0.1]"
    df.to_csv(path, index=False)
    assert not evaluator.is_csv_complete(path, {"scene.mp4"}, 40)
    df.drop(columns=["variance_mse_perspective-right"]).to_csv(path, index=False)
    assert not evaluator.is_csv_complete(path, {"scene.mp4"}, 40)


def test_fractional_cache_cannot_alias_ground_truth():
    assert evaluator.fps_directory(30.0) == "30FPS"
    assert evaluator.fps_directory(29.999999) != "30FPS"


@pytest.mark.ffmpeg
def test_reused_results_directory_and_damaged_ground_truth(tmp_path, monkeypatch):
    args, data, results = inputs(tmp_path / "evaluation", False)
    validate = evaluator.validate_generations
    monkeypatch.setattr(
        evaluator,
        "validate_generations",
        lambda input_folder: validate(input_folder, 3),
    )
    monkeypatch.setattr(sys, "argv", args)
    evaluator.main()
    csv_path = results / "run_01.csv"
    previous = utils.read_record(evaluator.result_record(csv_path))
    new_run = tmp_path / "other/run_01"
    for i in range(1, 4):
        clip(new_run / f"{i:04d}_new.mp4", 8, i + 15)
    args[args.index("--input_folders") + 1] = str(new_run)
    evaluator.main()
    current = utils.read_record(evaluator.result_record(csv_path))
    assert current["inputs"] != previous["inputs"]
    assert current["csv"] != previous["csv"]

    source = next((data / "split-videos/testing/30FPS").glob("*.mp4"))
    source.write_bytes(b"truncated")
    with pytest.raises(ValueError, match=source.name):
        evaluator.main()
    assert source.read_bytes() == b"truncated"


@pytest.mark.parametrize("suffix", [os.sep, os.sep + "."])
def test_folder_suffix_keeps_run_names(tmp_path, monkeypatch, suffix):
    args, _, results = inputs(tmp_path / "evaluation", True)
    monkeypatch.setattr(evaluator, "validate_generations", lambda input_folder: None)
    position = args.index("--input_folders") + 1
    runs = [Path(args[position]), Path(args[position]).with_name("run_02")]
    for offset, run in enumerate(runs):
        for i in range(1, 4):
            clip(run / f"{i:04d}_sample.mp4", 30, i + 10 * offset)
    args[position : position + 1] = [f"{run}{suffix}" for run in runs]
    monkeypatch.setattr(sys, "argv", args)
    evaluator.main()
    assert {p.name for p in results.glob("*.csv")} == {"run_01.csv", "run_02.csv"}
