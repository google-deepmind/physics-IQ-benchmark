"""Validate and publish evaluation videos, cache records, and scoring results."""

import errno
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import cv2
import pandas as pd

from physiq.calculate_iq_score_stable import IQTable


@contextmanager
def atomic_output(destination: str | Path) -> Iterator[Path]:
    """Yield a temporary path and replace the destination after successful exit."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Keep unfinished artifacts outside the directories scanned for CSVs or videos.
    with tempfile.TemporaryDirectory(
        dir=destination.parent, prefix=".pending-"
    ) as directory:
        temporary = Path(directory) / destination.name
        yield temporary
        os.replace(temporary, destination)


def file_digest(path: str | Path) -> str:
    """Return the SHA-256 digest of the file’s current contents."""
    path = Path(path)
    stat = path.stat()
    return _file_digest(
        path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
    )


@lru_cache(maxsize=8192)
def _file_digest(path: Path, *file_version: int) -> str:
    """Include file identity and modification times in the digest cache key."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_record(path: str | Path) -> dict[str, object]:
    """Read a JSON cache record, returning an empty mapping if missing or invalid."""
    try:
        record = json.loads(Path(path).read_text())
    except (FileNotFoundError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def write_record(path: str | Path, record: Mapping[str, object]) -> None:
    """Atomically publish a JSON cache record."""
    with atomic_output(path) as temporary:
        temporary.write_text(json.dumps(dict(record), sort_keys=True))


def video_properties(path: str | Path) -> tuple[float, int, int, int]:
    """Return the frame rate in FPS, frame count, width, and height in pixels."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        return (
            cap.get(cv2.CAP_PROP_FPS),
            int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        cap.release()


def validate_video(
    path: str | Path, fps: float, frames: int, width: int, height: int
) -> None:
    """Decode every frame and check the frame rate, count, and pixel dimensions.

    Raises:
        ValueError: If the video cannot be decoded with the expected properties.
    """
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or not math.isclose(
            cap.get(cv2.CAP_PROP_FPS), fps, abs_tol=0.01
        ):
            raise ValueError(f"Unreadable video or unexpected frame rate: {path}")
        for index in range(frames):
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (height, width):
                raise ValueError(
                    f"Missing or invalid frame {index + 1} of {frames}: {path}"
                )
        if cap.grab():
            raise ValueError(f"Unexpected extra frames: {path}")
    finally:
        cap.release()


def remember_validation(path: str | Path, record: Mapping[str, object]) -> None:
    """Save validation results when the benchmark cache is writable."""
    try:
        write_record(path, record)
    except OSError as exc:
        # Precomputed benchmark assets may be mounted read-only.
        if exc.errno not in {errno.EROFS, errno.EACCES, errno.EPERM}:
            raise


def validate_source_video(path: str | Path, fps: float, frames: int) -> tuple[int, int]:
    """Validate a source video, reusing a record when its bytes and settings match.

    Returns:
        Width and height in pixels, in that order.
    """
    path = Path(path)
    record_path = path.parent / ".verified" / (path.name + ".source.json")
    record = {"source": file_digest(path), "fps": fps, "frames": frames}
    _, _, width, height = video_properties(path)
    if read_record(record_path) != record:
        validate_video(path, fps, frames, width, height)
        remember_validation(record_path, record)
    return width, height


@contextmanager
def video_writer(
    path: str | Path,
    codec: str,
    fps: float,
    frames: int,
    width: int,
    height: int,
    *,
    color: bool = True,
) -> Iterator[cv2.VideoWriter]:
    """Publish the video after the closed output passes full-frame validation.

    Yields:
        An OpenCV writer for the temporary video with the given pixel dimensions.
    """
    with atomic_output(path) as temporary:
        writer = cv2.VideoWriter(
            str(temporary),
            cv2.VideoWriter_fourcc(*codec),
            fps,
            (width, height),
            isColor=color,
        )
        try:
            if not writer.isOpened():
                raise ValueError(f"Cannot create {codec} video: {path}")
            yield writer
        finally:
            writer.release()
        validate_video(temporary, fps, frames, width, height)


def ensure_derived_video(
    source: str | Path,
    output: str | Path,
    settings: Sequence[str | float | int],
    properties: tuple[float, int, int, int],
    build: Callable[[], None],
    *,
    accept_distributed: bool,
) -> None:
    """Reuse a verified video or rebuild it from its source.

    Args:
        source: Video used to create the output.
        output: Destination of the converted video or mask.
        settings: Processing version and parameters recorded with the source digest.
        properties: Expected FPS, frame count, width and height in pixels.
        build: Callback that writes and validates the replacement video.
        accept_distributed: Allow a precomputed benchmark video without a cache
            record after checking its frame rate, dimensions and decoded frame count.
    """
    output = Path(output)
    record_path = output.parent / ".verified" / (output.name + ".json")
    inputs = [file_digest(source), *settings]
    record = read_record(record_path)
    if output.is_file():
        digest = file_digest(output)
        if record == {"inputs": inputs, "output": digest}:
            return
        if accept_distributed and not record_path.exists():
            try:
                validate_video(output, *properties)
            except (ValueError, cv2.error):
                pass
            else:
                remember_validation(record_path, {"inputs": inputs, "output": digest})
                return
    build()
    # Writers validate their closed files before publishing them.
    write_record(record_path, {"inputs": inputs, "output": file_digest(output)})


@contextmanager
def evaluation_lock(directory: Path) -> Iterator[None]:
    """Serialize report publication. The OS releases the lock on process exit."""
    lock_path = directory / ".evaluation.lock"
    with lock_path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(
                    f"An evaluation is writing results in {directory}"
                ) from exc
        else:
            import fcntl

            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(
                    f"An evaluation is writing results in {directory}"
                ) from exc
        yield


def is_csv_complete(
    csv_file_path: str | Path,
    expected_scenarios: Iterable[str],
    frames: int | None = None,
) -> bool:
    """Check scene coverage and every metric produced for the three views.

    Args:
        csv_file_path: Evaluator CSV to validate.
        expected_scenarios: Benchmark filenames or scene names expected in the CSV.
        frames: Required length of each per-frame metric. If omitted, infer it
            from the first list and require the same length throughout the CSV.

    Returns:
        True if every expected scene has a complete row of finite metrics.
    """
    expected = {name.split("_")[-1] for name in expected_scenarios}
    try:
        df = pd.read_csv(csv_file_path)
        if len(df) != len(expected) or set(df["scenario"]) != expected or not expected:
            return False
        for view in IQTable.views:
            for key in [
                *IQTable.get_scalar_keys(),
                "spatial_iou_v2",
                "weighted_spatial_iou_v2",
            ]:
                if not all(math.isfinite(v) for v in df[f"{key}_{view}"]):
                    return False
            for key in [*IQTable.get_list_keys(), "spatiotemporal_iou_v2", "v2_mse"]:
                for cell in df[f"{key}_{view}"]:
                    values = json.loads(cell)
                    if (
                        not isinstance(values, list)
                        or not values
                        or not all(
                            type(v) in (int, float) and math.isfinite(v) for v in values
                        )
                    ):
                        return False
                    if frames is None:
                        frames = len(values)
                    if len(values) != frames:
                        return False
    except (FileNotFoundError, ValueError, KeyError, TypeError, OverflowError):
        return False
    return True


def result_record(path: str | Path) -> Path:
    """Return the cache record path for a per-run metrics CSV."""
    path = Path(path)
    return path.parent / ".verified" / (path.name + ".json")


def valid_report_input(
    path: str | Path, expected_scenarios: Iterable[str] | None = None
) -> bool:
    """Check a CSV and its recorded digest before reporting or aggregating scores."""
    if not Path(path).is_file():
        return False
    record_path = result_record(path)
    record = read_record(record_path)
    if record_path.exists() and record.get("csv") != file_digest(path):
        return False
    if expected_scenarios is None:
        from physiq.dataset import get_benchmark

        expected_scenarios = get_benchmark().to_dataframe()["scenario"]
    frames = record.get("frames")
    if frames is not None and not isinstance(frames, int):
        return False
    return is_csv_complete(path, expected_scenarios, frames)
