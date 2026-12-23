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


import argparse
import os
from pathlib import Path

import cv2
import numpy as np

from physiq.utils import video_writer


def mask_name(filename: str, fps: float, is_real: bool) -> str:
    """Return the mask filename for a ground-truth or generated input video."""
    if is_real:
        return filename.replace("_testing-videos_", "_video-masks_", 1)
    identifier, view, scene = filename.split("_", 2)
    return f"{identifier}_video-masks_{int(fps)}FPS_{view}_take-1_{scene}"


def generate_mask(
    in_path: str | Path,
    out_video_path: str | Path,
    is_real: bool,
    threshold_value: int = 10,
) -> None:
    """Generate a binary motion mask for each frame of a video.

    Args:
        in_path: Source video.
        out_video_path: Output directory and source filename used to derive the mask name.
        is_real: Whether the source is a ground-truth video.
        threshold_value: Minimum background difference, in grayscale intensity units.

    Raises:
        ValueError: If the input or the completed mask cannot be decoded as expected.
    """
    cap = cv2.VideoCapture(str(in_path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {in_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2 * 2
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) // 2 * 2
        destination = Path(out_video_path)
        destination = destination.with_name(mask_name(destination.name, fps, is_real))
        with video_writer(
            destination, "mp4v", fps, frames, width, height, color=False
        ) as out:
            _write_mask_frames(cap, out, threshold_value, in_path, frames)
    finally:
        cap.release()


def _write_mask_frames(
    cap: cv2.VideoCapture,
    out: cv2.VideoWriter,
    threshold_value: int,
    in_path: str | Path,
    frames: int,
) -> None:
    # Read and initialize background model with first real frame
    ret, prev_frame = cap.read()
    if not ret:
        raise ValueError(f"Cannot read first frame: {in_path}")

    # Process the first frame immediately
    gray_frame = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    gray_frame = cv2.GaussianBlur(gray_frame, (5, 5), 0)
    avg_frame = gray_frame.astype("float")

    # Write the first frame's mask
    first_mask = np.zeros_like(gray_frame, dtype=np.uint8)
    out.write(first_mask)
    generated_frame_count = 1  # Account for the first written frame

    kernel = np.ones((5, 5), np.uint8)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_frame = cv2.GaussianBlur(gray_frame, (5, 5), 0)

        cv2.accumulateWeighted(gray_frame, avg_frame, 0.3)
        avg_gray_frame = cv2.convertScaleAbs(avg_frame)

        frame_diff = cv2.absdiff(gray_frame, avg_gray_frame)

        _, binary_frame = cv2.threshold(
            frame_diff, threshold_value, 255, cv2.THRESH_BINARY
        )

        binary_frame = cv2.morphologyEx(binary_frame, cv2.MORPH_OPEN, kernel)
        binary_frame = cv2.morphologyEx(binary_frame, cv2.MORPH_CLOSE, kernel)
        out.write(binary_frame)
        generated_frame_count += 1

    if generated_frame_count != frames:
        raise ValueError(f"Incomplete source video: {in_path}")


def generate_binary_masks(
    input_parent_directory: str,
    output_parent_directory: str,
    is_real: bool,
    threshold_value: int = 10,
) -> None:
    """
    Generates binary masks for all videos in the input directory.

    Args:
        input_parent_directory: Path to the parent directory containing input videos.
        output_parent_directory: Path to the parent directory for saving output videos.
        is_real: Boolean indicating whether the video is real.
        threshold_value: Threshold value for binary segmentation.
    """

    if not os.path.exists(output_parent_directory):
        os.makedirs(output_parent_directory)

    for root, directories, files in os.walk(input_parent_directory):
        directories[:] = [
            name for name in directories if not name.startswith(".pending-")
        ]
        relative_path = os.path.relpath(root, input_parent_directory)
        output_directory = os.path.join(output_parent_directory, relative_path)
        os.makedirs(output_directory, exist_ok=True)

        for filename in files:
            if filename.endswith(".mp4"):
                input_path = os.path.join(root, filename)
                output_video_path = os.path.join(output_directory, filename)
                print(f"Generating mask for: {filename}")
                generate_mask(input_path, output_video_path, is_real, threshold_value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process videos for binary segmentation."
    )
    parser.add_argument(
        "--input_parent_directory",
        type=str,
        required=True,
        help="Path to the parent directory containing input videos.",
    )
    parser.add_argument(
        "--output_parent_directory",
        type=str,
        required=True,
        help="Path to the parent directory for saving output videos.",
    )
    parser.add_argument(
        "--threshold_value",
        type=int,
        default=10,
        help="Threshold value for binary segmentation.",
    )
    args = parser.parse_args()

    generate_binary_masks(
        args.input_parent_directory,
        args.output_parent_directory,
        True,
        args.threshold_value,
    )
