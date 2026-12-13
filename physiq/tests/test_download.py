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

import pytest

import download_physics_iq_data as dl


def test_download_fps_for_keeps_only_pre_computed_values():
    assert dl.download_fps_for([30]) == [30]
    assert dl.download_fps_for([12]) == [30]
    assert dl.download_fps_for([8, 12]) == [8, 30]
    assert dl.download_fps_for([8, 16, 24, 30]) == [8, 16, 24, 30]


def test_download_fps_for_rejects_out_of_range_fps():
    with pytest.raises(AssertionError, match="FPS must be in"):
        dl.download_fps_for([0])
    with pytest.raises(AssertionError, match="FPS must be in"):
        dl.download_fps_for([31])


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
            assert int(segment.removesuffix("FPS")) in dl.PRE_COMPUTED_FPS, path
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
