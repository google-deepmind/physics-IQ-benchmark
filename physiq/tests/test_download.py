# Copyright 2026 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

from pathlib import Path

import cv2
import download_physics_iq_data as dl
import numpy as np
import pytest

from physiq.utils import video_properties


def test_fps_without_pre_computed_copy_is_never_synced(monkeypatch, tmp_path):
    """A requested FPS the bucket does not hold is generated, not downloaded."""
    synced = []
    downsampled = []
    monkeypatch.setattr(
        dl,
        "download_directory",
        lambda remote_path, local_path: synced.append(remote_path),
    )
    monkeypatch.setattr(
        dl,
        "change_video_fps",
        lambda **kwargs: downsampled.append(kwargs["fps_new"]),
    )

    dl.download_physics_iq_data([12], str(tmp_path), verified=False)

    for path in synced:
        segment = path.rsplit("/", 1)[-1]
        if segment.endswith("FPS"):
            assert segment == "30FPS", path
    assert set(downsampled) == {12}


def test_pre_computed_fps_is_synced(monkeypatch, tmp_path):
    synced = []
    monkeypatch.setattr(
        dl,
        "download_directory",
        lambda remote_path, local_path: synced.append(remote_path),
    )
    monkeypatch.setattr(dl, "change_video_fps", lambda **kwargs: None)

    dl.download_physics_iq_data([8], str(tmp_path), verified=False)

    assert "gs://physics-iq-benchmark/full-videos/take-1/8FPS" in synced
    assert "gs://physics-iq-benchmark/full-videos/take-1/30FPS" in synced


@pytest.mark.ffmpeg
def test_generated_fps_keeps_video_length(monkeypatch, tmp_path):
    seconds = {
        "full-videos/take-1": 8,
        "full-videos/take-2": 8,
        "split-videos/conditioning": 3,
        "split-videos/testing": 5,
    }

    def sync(remote_path, local_path):
        folder = remote_path.removeprefix("gs://physics-iq-benchmark/")
        folder = folder.removesuffix("/30FPS")
        if folder not in seconds:
            return
        Path(local_path).mkdir(parents=True)
        writer = cv2.VideoWriter(
            f"{local_path}/0001_30FPS.mp4",
            cv2.VideoWriter_fourcc(*"mp4v"),
            30,
            (48, 48),
        )
        for i in range(30 * seconds[folder]):
            writer.write(np.full((48, 48, 3), i, dtype=np.uint8))
        writer.release()

    monkeypatch.setattr(dl, "download_directory", sync)

    dl.download_physics_iq_data([12], str(tmp_path), verified=False)

    data = tmp_path / "physics-IQ-benchmark"
    for folder, length in seconds.items():
        path = data / folder / "12FPS/0001_12FPS.mp4"
        fps, count, _, _ = video_properties(path)
        assert (fps, count) == (12, 12 * length), folder
        cap = cv2.VideoCapture(str(path))
        last = [cap.read()[1] for _ in range(count)][-1]
        cap.release()
        assert last.mean() == pytest.approx(30 * length, abs=10), folder
