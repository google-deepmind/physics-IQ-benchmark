# Copyright 2025 DeepMind Technologies Limited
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

import os
from pathlib import Path

import cv2
import numpy as np

from physiq.utils import video_properties, video_writer


def change_video_fps(input_folder: str, output_folder: str, fps_new: float) -> None:
    """
    Changes the FPS of videos in a folder, keeps their full length,
    and saves them in the output folder.

    Args:
        input_folder: Path to the folder containing input videos.
        output_folder: Path to the folder where output videos will be saved.
        fps_new: New frames per second (FPS) value.
    """
    os.makedirs(output_folder, exist_ok=True)
    files = sorted(Path(input_folder).glob("*.mp4"))
    if not files:
        raise ValueError(f"No MP4 files found in {input_folder}")
    for source in files:
        fps_original, _, _, _ = video_properties(source)
        name = source.name.replace(f"{int(fps_original)}FPS", f"{int(fps_new)}FPS")
        convert_video(source, Path(output_folder) / name, fps_new, float("inf"))


def convert_video(
    source: str | Path, destination: str | Path, fps_new: float, max_seconds: float = 5
) -> None:
    """Linearly resample up to max_seconds of source video at the target FPS."""
    fps_original, count, width, height = video_properties(source)
    if fps_original <= 0 or count <= 0:
        raise ValueError(f"Invalid source video: {source}")
    duration = min(max_seconds, count / fps_original)
    source_count = int(duration * fps_original)
    target_count = int(duration * fps_new)
    if source_count < 1 or target_count < 1:
        raise ValueError(f"No frames available for conversion: {source}")
    cap = cv2.VideoCapture(str(source))

    def read_frame() -> np.ndarray:
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Incomplete source video: {source}")
        return frame.astype(np.float32)

    try:
        index = 0
        first = read_frame()
        second = read_frame() if source_count > 1 else first
        with video_writer(
            destination, "avc1", fps_new, target_count, width // 2 * 2, height // 2 * 2
        ) as writer:
            for j in range(target_count):
                position = j * (source_count - 1) / max(target_count - 1, 1)
                while index < int(position):
                    index += 1
                    first = second
                    if index + 1 < source_count:
                        second = read_frame()
                alpha = position - index
                writer.write(((1 - alpha) * first + alpha * second).astype(np.uint8))
    finally:
        cap.release()
