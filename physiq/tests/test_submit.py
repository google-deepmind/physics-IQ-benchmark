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
"""Tests for _validate_card, _validate_run_dir, and _validate_descriptions in submit.py.

Performance note: session-scoped fixtures create 4 real videos via ffmpeg
(correct, wrong-fps, wrong-resolution, wrong-duration). All run directories
are populated with hard links to those videos, so only OS metadata operations
are needed per test — no additional ffmpeg calls.
"""

import csv
import subprocess
from pathlib import Path

import pytest
import yaml

from physiq.submit_verified import (
    CURRENT_TERMS_VERSION,
    EXPECTED_VIDEO_COUNT,
    NON_API_REQUIRED_CARD_FIELDS,
    NON_API_UPSAMPLING_REQUIRED_CARD_FIELDS,
    UPSAMPLING_REQUIRED_CARD_FIELDS,
    _validate_card,
    _validate_descriptions,
    _validate_run_dir,
    main,
)

CARD_FPS = 24.0
CARD_RES = "64x36"
CARD_W, CARD_H = 64, 36


# ── helpers ───────────────────────────────────────────────────────────────────

def _make_video(path: Path, *, fps=CARD_FPS, width=CARD_W, height=CARD_H, duration=5.0):
    subprocess.run(
        [
            "ffmpeg", "-f", "lavfi",
            "-i", f"color=c=black:s={width}x{height}:r={fps}",
            "-t", str(duration),
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "51",
            "-y", str(path),
        ],
        check=True,
        capture_output=True,
    )


def _populate_run(dest: Path, base_video: Path, overrides: dict[int, Path] | None = None):
    """
    Create a run directory with EXPECTED_VIDEO_COUNT correctly-named MP4s using
    hard links. overrides maps 1-based slot index → source path for bad videos.
    """
    overrides = overrides or {}
    for i in range(1, EXPECTED_VIDEO_COUNT + 1):
        source = overrides.get(i, base_video)
        (dest / f"{i:04d}_video.mp4").hardlink_to(source)


# ── session-scoped source videos (ffmpeg called exactly 4 times total) ────────

@pytest.fixture(scope="session")
def correct_video(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("src") / "correct.mp4"
    _make_video(p)
    return p


@pytest.fixture(scope="session")
def wrong_fps_video(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("src_fps") / "wrong_fps.mp4"
    _make_video(p, fps=30)
    return p


@pytest.fixture(scope="session")
def wrong_res_video(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("src_res") / "wrong_res.mp4"
    _make_video(p, width=128, height=128)
    return p


@pytest.fixture(scope="session")
def wrong_dur_video(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("src_dur") / "wrong_dur.mp4"
    _make_video(p, duration=3.0)
    return p


# ── tests ─────────────────────────────────────────────────────────────────────

@pytest.mark.ffmpeg
class TestValidRun:
    def test_passes_with_no_errors(self, tmp_path, correct_video):
        _populate_run(tmp_path, correct_video)
        assert _validate_run_dir(tmp_path, CARD_FPS, CARD_RES) == []


@pytest.mark.ffmpeg
class TestVideoCount:
    def test_too_few_videos(self, tmp_path, correct_video):
        for i in range(1, 3):  # 2 videos
            (tmp_path / f"{i:04d}_video.mp4").hardlink_to(correct_video)
        errors = _validate_run_dir(tmp_path, CARD_FPS, CARD_RES)
        assert len(errors) == 1
        assert "found 2" in errors[0]
        assert "198" in errors[0]

    def test_too_many_videos(self, tmp_path, correct_video):
        for i in range(1, 200):  # 199 videos
            (tmp_path / f"{i:04d}_video.mp4").hardlink_to(correct_video)
        errors = _validate_run_dir(tmp_path, CARD_FPS, CARD_RES)
        assert len(errors) == 1
        assert "found 199" in errors[0]

    def test_count_error_skips_further_checks(self, tmp_path, correct_video):
        # only 1 video — should return exactly one error and stop
        (tmp_path / "0001_video.mp4").hardlink_to(correct_video)
        errors = _validate_run_dir(tmp_path, CARD_FPS, CARD_RES)
        assert len(errors) == 1


@pytest.mark.ffmpeg
class TestNaming:
    def test_wrong_prefix_caught(self, tmp_path, correct_video):
        # 198 files but slot 5 has a bad prefix
        for i in range(1, EXPECTED_VIDEO_COUNT + 1):
            name = f"{i:04d}_video.mp4" if i != 5 else "0005wrong_video.mp4"
            (tmp_path / name).hardlink_to(correct_video)
        errors = _validate_run_dir(tmp_path, CARD_FPS, CARD_RES)
        assert any("0005_" in e for e in errors)

    def test_correct_naming_produces_no_naming_errors(self, tmp_path, correct_video):
        _populate_run(tmp_path, correct_video)
        errors = _validate_run_dir(tmp_path, CARD_FPS, CARD_RES)
        assert not any("must start with" in e for e in errors)


@pytest.mark.ffmpeg
class TestFPS:
    def test_all_wrong_fps_caught(self, tmp_path, wrong_fps_video):
        # all 198 videos at 30 fps, card says 24
        _populate_run(tmp_path, wrong_fps_video)
        errors = _validate_run_dir(tmp_path, CARD_FPS, CARD_RES)
        assert any("fps" in e.lower() for e in errors)
        assert any("30." in e for e in errors)

    def test_inconsistent_fps_caught(self, tmp_path, correct_video, wrong_fps_video):
        # 197 videos at 24 fps + 1 at 30 fps
        _populate_run(tmp_path, correct_video, overrides={1: wrong_fps_video})
        errors = _validate_run_dir(tmp_path, CARD_FPS, CARD_RES)
        assert any("inconsistent" in e for e in errors)


@pytest.mark.ffmpeg
class TestResolution:
    def test_wrong_resolution_caught(self, tmp_path, correct_video, wrong_res_video):
        _populate_run(tmp_path, correct_video, overrides={1: wrong_res_video})
        errors = _validate_run_dir(tmp_path, CARD_FPS, CARD_RES)
        assert any("128x128" in e for e in errors)
        assert any(CARD_RES in e for e in errors)

    def test_error_names_the_offending_file(self, tmp_path, correct_video, wrong_res_video):
        _populate_run(tmp_path, correct_video, overrides={7: wrong_res_video})
        errors = _validate_run_dir(tmp_path, CARD_FPS, CARD_RES)
        assert any("0007_video.mp4" in e for e in errors)


@pytest.mark.ffmpeg
class TestDuration:
    def test_wrong_duration_caught(self, tmp_path, correct_video, wrong_dur_video):
        _populate_run(tmp_path, correct_video, overrides={1: wrong_dur_video})
        errors = _validate_run_dir(tmp_path, CARD_FPS, CARD_RES)
        assert any("is 3." in e for e in errors)
        assert any("5.0s" in e for e in errors)

    def test_error_names_the_offending_file(self, tmp_path, correct_video, wrong_dur_video):
        _populate_run(tmp_path, correct_video, overrides={42: wrong_dur_video})
        errors = _validate_run_dir(tmp_path, CARD_FPS, CARD_RES)
        assert any("0042_video.mp4" in e for e in errors)


# ── card validation tests ─────────────────────────────────────────────────────

def _valid_card() -> dict:
    """Minimal fully-valid card dict."""
    return {
        "public_info": {
            "organization": "TestCo",
            "model": "TestModel",
            "model_version": "test-v1",
            "input_type": "t2v",
            "fps": 24,
            "resolution": "1280x720",
            "bon_sampling": 1,
            "prompt_upsampling": False,
            "descriptions": "op",
            "availability": "api",
            "model_source": "https://example.com",
            "date": "2026-07-02",
            "upsample_cost": 0.0,
            "upsample_gpu": "H100",
            "upsample_ngpu": 8,
            "upsample_time": 5.0,
            "generation_cost": 0.45,
            "generation_gpu": "100",
            "generation_ngpu": 8,
            "generation_time": 42.5,
        },
        "reported_scores": {
            "physiq_mean": 0.81,
            "physiq_std": 0.03,
            "spatial_iou_mean": 0.76,
            "spatial_iou_std": 0.04,
            "weighted_spatial_iou_mean": 0.77,
            "weighted_spatial_iou_std": 0.04,
            "spatiotemporal_iou_mean": 0.70,
            "spatiotemporal_iou_std": 0.05,
            "mse_mean": 0.018,
            "mse_std": 0.002,
        },
        "terms": {
            "terms_version": CURRENT_TERMS_VERSION,
            "terms_accepted": True,
            "accepted_on_behalf_of": "TestCo",
            "accepted_at": "2026-07-02T10:00:00Z",
        },
        "warranties": {
            "has_rights_to_submit": True,
            "no_ip_infringement": True,
            "permitted_by_provider_tos": True,
            "no_personal_data_in_content": True,
            "metadata_accurate": True,
        },
    }


class TestCardValidation:
    def test_valid_card_passes(self):
        assert _validate_card(_valid_card()) == []

    @pytest.mark.parametrize("agent_use", [False, True])
    @pytest.mark.parametrize("pre_rendering", [False, True])
    def test_optional_techniques(self, agent_use, pre_rendering):
        card = _valid_card()
        card["public_info"].update(
            agent_use=agent_use,
            agent_use_method="Agent revised prompts after viewing prior videos" if agent_use else None,
            pre_rendering=pre_rendering,
            pre_rendering_method="Used simulated trajectories to guide generation" if pre_rendering else None,
        )
        assert _validate_card(card) == []

    def test_legacy_image_upsampling_card_passes(self):
        card = _valid_card()
        card["public_info"].update(
            image_upsampling=True,
            image_upsampling_method="Enhanced the starting frame",
        )
        assert _validate_card(card) == []

    @pytest.mark.parametrize("flag", ["agent_use", "pre_rendering", "image_upsampling"])
    @pytest.mark.parametrize("value", ["false", 1, None])
    def test_technique_flag_requires_boolean(self, flag, value):
        card = _valid_card()
        card["public_info"][flag] = value
        assert any(f"public_info.{flag} " in error for error in _validate_card(card))

    @pytest.mark.parametrize("flag", ["agent_use", "pre_rendering", "image_upsampling"])
    @pytest.mark.parametrize("details", [{}, {"method": None}, {"method": "  "}, {"method": 1}])
    def test_enabled_technique_requires_method(self, flag, details):
        card = _valid_card()
        card["public_info"][flag] = True
        if "method" in details:
            card["public_info"][f"{flag}_method"] = details["method"]
        assert any(f"public_info.{flag}_method" in error for error in _validate_card(card))

    def test_missing_required_metadata_field(self):
        card = _valid_card()
        del card["public_info"]["organization"]
        errors = _validate_card(card)
        assert any("organization" in e for e in errors)

    def test_empty_required_metadata_field(self):
        card = _valid_card()
        card["public_info"]["model"] = ""
        errors = _validate_card(card)
        assert any("model" in e for e in errors)

    def test_missing_required_reported_score_field(self):
        card = _valid_card()
        del card["reported_scores"]["physiq_mean"]
        errors = _validate_card(card)
        assert any("reported_scores.physiq_mean" in e for e in errors)

    def test_empty_required_reported_score_field(self):
        card = _valid_card()
        card["reported_scores"]["mse_std"] = ""
        errors = _validate_card(card)
        assert any("reported_scores.mse_std" in e for e in errors)

    def test_missing_reported_scores_block_rejected(self):
        card = _valid_card()
        del card["reported_scores"]
        errors = _validate_card(card)
        assert len([e for e in errors if "reported_scores." in e]) == 10

    def test_empty_required_cost_field(self):
        card = _valid_card()
        card["public_info"]["generation_cost"] = ""
        errors = _validate_card(card)
        assert any("public_info.generation_cost" in e for e in errors)

    def test_gpu_fields_not_required_for_api_model(self):
        card = _valid_card()
        assert card["public_info"]["availability"] == "api"
        for field in NON_API_REQUIRED_CARD_FIELDS:
            card["public_info"][field] = None
        errors = _validate_card(card)
        for field in NON_API_REQUIRED_CARD_FIELDS:
            assert not any(f"public_info.{field}" in e for e in errors)

    def test_gpu_fields_required_for_non_api_model(self):
        card = _valid_card()
        card["public_info"]["availability"] = "public"
        for field in NON_API_REQUIRED_CARD_FIELDS:
            card["public_info"][field] = None
        errors = _validate_card(card)
        for field in NON_API_REQUIRED_CARD_FIELDS:
            assert any(f"public_info.{field}" in e for e in errors)

    def test_upsampling_fields_not_required_when_no_upsampling(self):
        card = _valid_card()
        card["public_info"]["prompt_upsampling"] = False
        card["public_info"]["availability"] = "public"  # would otherwise require them
        for field in UPSAMPLING_REQUIRED_CARD_FIELDS + NON_API_UPSAMPLING_REQUIRED_CARD_FIELDS:
            card["public_info"][field] = None
        errors = _validate_card(card)
        for field in UPSAMPLING_REQUIRED_CARD_FIELDS + NON_API_UPSAMPLING_REQUIRED_CARD_FIELDS:
            assert not any(f"public_info.{field}" in e for e in errors)

    def test_upsample_cost_required_when_upsampling_performed(self):
        card = _valid_card()
        card["public_info"]["prompt_upsampling"] = True
        card["public_info"]["upsample_cost"] = None
        errors = _validate_card(card)
        assert any("public_info.upsample_cost" in e for e in errors)

    def test_upsampling_gpu_fields_not_required_for_api_model(self):
        card = _valid_card()
        card["public_info"]["prompt_upsampling"] = True
        assert card["public_info"]["availability"] == "api"
        for field in NON_API_UPSAMPLING_REQUIRED_CARD_FIELDS:
            card["public_info"][field] = None
        errors = _validate_card(card)
        for field in NON_API_UPSAMPLING_REQUIRED_CARD_FIELDS:
            assert not any(f"public_info.{field}" in e for e in errors)

    def test_upsampling_gpu_fields_required_for_non_api_model(self):
        card = _valid_card()
        card["public_info"]["prompt_upsampling"] = True
        card["public_info"]["availability"] = "public"
        for field in NON_API_UPSAMPLING_REQUIRED_CARD_FIELDS:
            card["public_info"][field] = None
        errors = _validate_card(card)
        for field in NON_API_UPSAMPLING_REQUIRED_CARD_FIELDS:
            assert any(f"public_info.{field}" in e for e in errors)

    def test_terms_accepted_null_rejected(self):
        card = _valid_card()
        card["terms"]["terms_accepted"] = None
        errors = _validate_card(card)
        assert any("terms_accepted" in e for e in errors)

    def test_terms_accepted_false_rejected(self):
        card = _valid_card()
        card["terms"]["terms_accepted"] = False
        errors = _validate_card(card)
        assert any("terms_accepted" in e for e in errors)

    def test_wrong_terms_version_rejected(self):
        card = _valid_card()
        card["terms"]["terms_version"] = "0.9"
        errors = _validate_card(card)
        assert any("terms_version" in e for e in errors)
        assert any(CURRENT_TERMS_VERSION in e for e in errors)

    def test_missing_terms_version_rejected(self):
        card = _valid_card()
        card["terms"]["terms_version"] = None
        errors = _validate_card(card)
        assert any("terms_version" in e for e in errors)

    def test_empty_accepted_on_behalf_of_rejected(self):
        card = _valid_card()
        card["terms"]["accepted_on_behalf_of"] = ""
        errors = _validate_card(card)
        assert any("accepted_on_behalf_of" in e for e in errors)

    def test_empty_accepted_at_rejected(self):
        card = _valid_card()
        card["terms"]["accepted_at"] = ""
        errors = _validate_card(card)
        assert any("accepted_at" in e for e in errors)

    def test_single_warranty_false_rejected(self):
        card = _valid_card()
        card["warranties"]["no_ip_infringement"] = False
        errors = _validate_card(card)
        assert any("no_ip_infringement" in e for e in errors)

    def test_all_warranties_false_produces_five_errors(self):
        card = _valid_card()
        for field in card["warranties"]:
            card["warranties"][field] = False
        errors = _validate_card(card)
        warranty_errors = [e for e in errors if "warranties." in e]
        assert len(warranty_errors) == 5

    def test_missing_terms_block_rejected(self):
        card = _valid_card()
        del card["terms"]
        errors = _validate_card(card)
        assert any("terms_accepted" in e for e in errors)

    def test_missing_warranties_block_rejected(self):
        card = _valid_card()
        del card["warranties"]
        errors = _validate_card(card)
        assert len([e for e in errors if "warranties." in e]) == 5


# ── descriptions validation tests ────────────────────────────────────────────

def _make_descriptions_csv(
    dest_dir: Path,
    run_dir: Path,
    *,
    omit_col: str | None = None,
    drop_entries: int = 0,
) -> Path:
    """Write a minimal descriptions.csv covering all mp4s in run_dir."""
    mp4s = sorted(run_dir.glob("*.mp4"))
    rows = [
        {
            "scenario": f"scenario_{mp4.stem}.mp4",
            "description": f"Description for {mp4.stem}",
            "generated_video_name": mp4.name,
        }
        for mp4 in mp4s[: len(mp4s) - drop_entries]
    ]
    fieldnames = ["scenario", "description", "generated_video_name"]
    if omit_col:
        fieldnames = [c for c in fieldnames if c != omit_col]
        for row in rows:
            row.pop(omit_col, None)

    path = dest_dir / "descriptions.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.mark.ffmpeg
class TestDescriptionsValidation:
    def test_valid_csv_passes(self, tmp_path, correct_video):
        run_dir = tmp_path / "run_01"
        run_dir.mkdir()
        _populate_run(run_dir, correct_video)
        desc = _make_descriptions_csv(tmp_path, run_dir)
        assert _validate_descriptions(desc, [run_dir]) == []

    def test_missing_required_column(self, tmp_path, correct_video):
        run_dir = tmp_path / "run_01"
        run_dir.mkdir()
        _populate_run(run_dir, correct_video)
        desc = _make_descriptions_csv(tmp_path, run_dir, omit_col="generated_video_name")
        errors = _validate_descriptions(desc, [run_dir])
        assert any("generated_video_name" in e for e in errors)

    def test_missing_description_column(self, tmp_path, correct_video):
        run_dir = tmp_path / "run_01"
        run_dir.mkdir()
        _populate_run(run_dir, correct_video)
        desc = _make_descriptions_csv(tmp_path, run_dir, omit_col="description")
        errors = _validate_descriptions(desc, [run_dir])
        assert any("description" in e for e in errors)

    def test_video_not_in_descriptions_reported_per_file(self, tmp_path, correct_video):
        run_dir = tmp_path / "run_01"
        run_dir.mkdir()
        _populate_run(run_dir, correct_video)
        desc = _make_descriptions_csv(tmp_path, run_dir, drop_entries=5)
        errors = _validate_descriptions(desc, [run_dir])
        assert len(errors) == 5

    def test_unparseable_csv_returns_single_error(self, tmp_path, correct_video):
        run_dir = tmp_path / "run_01"
        desc = tmp_path / "descriptions.csv"
        desc.write_bytes(b"\xff\xfe bad binary content \x00\x01")
        errors = _validate_descriptions(desc, [run_dir])
        assert len(errors) == 1
        assert "could not be parsed" in errors[0]

    def test_multiple_run_dirs_checked(self, tmp_path, correct_video):
        run_a = tmp_path / "run_01"
        run_b = tmp_path / "run_02"
        run_a.mkdir()
        run_b.mkdir()
        _populate_run(run_a, correct_video)
        _populate_run(run_b, correct_video)
        # descriptions missing 3 entries — each missing filename errors for both runs
        desc = _make_descriptions_csv(tmp_path, run_a, drop_entries=3)
        errors = _validate_descriptions(desc, [run_a, run_b])
        assert len(errors) == 6  # 3 missing × 2 runs
        assert any("run_01" in e for e in errors)
        assert any("run_02" in e for e in errors)


@pytest.fixture(scope="module")
def first_scenario_prompts():
    from physiq.dataset import get_benchmark
    from physiq.templater import REGISTRY

    frame = get_benchmark().to_dataframe()
    first = frame.iloc[0]
    prompts = {"OP": first["description"]}
    for name, cls in REGISTRY.items():
        prompts[f"BPP ({name})"] = cls(frame).generate_prompt(first["scenario"])
    return prompts


def _check_submitted_prompts(tmp_path, prompts, *, unused=(), enabled=True):
    run_dir = tmp_path / "run_01"
    run_dir.mkdir()
    for name, _ in prompts:
        (run_dir / name).touch()
    path = tmp_path / "descriptions.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scenario", "description", "generated_video_name"])
        for name, prompt in [*unused, *reversed(prompts)]:
            writer.writerow(["scenario", prompt, name])
    return _validate_descriptions(path, [run_dir], prompt_upsampling=enabled)


@pytest.mark.parametrize("variant", ["OP", "BPP (base)", "BPP (sora2)", "BPP (pvideo)"])
def test_one_baseline_prompt_blocks_submission(tmp_path, first_scenario_prompts, variant):
    prompt = first_scenario_prompts[variant].upper().replace(" ", "!  ")
    errors = _check_submitted_prompts(tmp_path, [
        ("0001_custom.mp4", prompt),
        ("0002_custom.mp4", "Follow the moving objects from release until contact with the cushions."),
    ])
    assert len(errors) == 1
    assert "0001_custom.mp4" in errors[0]
    assert f"100.0% word-sequence similarity to {variant}" in errors[0]


@pytest.mark.parametrize("edits, rejected", [(4, True), (5, False)])
def test_similarity_cutoff_is_inclusive(tmp_path, first_scenario_prompts, edits, rejected):
    # The first OP has 40 words. Replacing four leaves 36/40 matching words.
    words = first_scenario_prompts["OP"].split()
    assert len(words) == 40
    words[:edits] = ["replacement"] * edits
    errors = _check_submitted_prompts(tmp_path, [("0001_custom.mp4", " ".join(words))])
    if rejected:
        assert len(errors) == 1
        assert "90.0% word-sequence similarity to OP" in errors[0]
    else:
        assert errors == []


def test_unused_baseline_rows_are_ignored(tmp_path, first_scenario_prompts):
    errors = _check_submitted_prompts(
        tmp_path, [("0001_used.mp4", "Follow the shadows cast by both falling objects until impact.")],
        unused=[("0001_unused.mp4", first_scenario_prompts["OP"])],
    )
    assert errors == []


def test_original_prompts_allowed_without_upsampling(tmp_path, first_scenario_prompts):
    assert _check_submitted_prompts(
        tmp_path, [("0001_custom.mp4", first_scenario_prompts["OP"])], enabled=False
    ) == []


@pytest.mark.parametrize("name,prompt,reason", [
    ("0001_custom.mp4", "", "missing prompt text"),
    ("9999_custom.mp4", "Some text", "cannot resolve"),
])
def test_uncheckable_upsampled_prompt(tmp_path, name, prompt, reason):
    errors = _check_submitted_prompts(tmp_path, [(name, prompt)])
    assert len(errors) == 1
    assert name in errors[0] and reason in errors[0]


@pytest.mark.parametrize("total,count,rejected", [(20, 1, False), (198, 9, False), (198, 10, True)])
def test_near_match_allowance(tmp_path, capsys, total, count, rejected):
    from physiq.dataset import get_benchmark

    frame = get_benchmark().to_dataframe().iloc[:total]
    prompts = [
        (row.generated_video_name, row.description + " Slowly." if row.id <= count else "A rewritten prompt.")
        for row in frame.itertuples()
    ]
    # A second file for the same benchmark ID still counts as one scenario.
    prompts.append(("0001_repeat.mp4", prompts[0][1]))
    errors = _check_submitted_prompts(tmp_path, prompts)
    warning = capsys.readouterr().err
    summary = f"{count} of {total} submitted scenarios"
    if rejected:
        assert len(errors) == 1 and summary in errors[0]
    else:
        assert errors == []
        assert "WARNING:" in warning and summary in warning
        assert prompts[0][0] in warning


def test_exact_match_blocks_even_within_allowance(tmp_path, first_scenario_prompts):
    prompts = [(f"{i:04d}_custom.mp4", "A rewritten prompt.") for i in range(1, 21)]
    prompts[0] = ("0001_custom.mp4", first_scenario_prompts["OP"])
    errors = _check_submitted_prompts(tmp_path, prompts)
    assert len(errors) == 1 and "Exact baseline match" in errors[0]


# ── packaging tests ──────────────────────────────────────────────────────────

def _submit_args(tmp_path: Path, runs: list[str]) -> list[str]:
    """Create one small file per run directory and return the command line."""
    for run in dict.fromkeys(runs):
        run_dir = tmp_path / run
        run_dir.mkdir(parents=True)
        (run_dir / "0001_video.mp4").write_text(run)
    card = tmp_path / "submission.yaml"
    card.write_text(yaml.safe_dump(_valid_card()))
    descriptions = _make_descriptions_csv(tmp_path, tmp_path / runs[0])
    return [
        "submit_verified.py",
        "--run", "testco__test-model__2026-07-02",
        "--card", str(card),
        "--descriptions", str(descriptions),
        "--runs", *(str(tmp_path / run) for run in runs),
        "--skip-validation",
    ]


@pytest.mark.parametrize("runs", [
    ["seed0/videos", "seed1/videos"],
    ["run_01", "run_01"],
    ["seed0/Run_01", "seed1/run_01"],
])
@pytest.mark.parametrize("mode", ["package", "upload", "validate-only"])
def test_runs_with_the_same_folder_name_are_rejected(tmp_path, monkeypatch, runs, mode):
    dest = tmp_path / "package"
    extra = {"package": ["--dest", str(dest)], "upload": [], "validate-only": ["--validate-only"]}
    monkeypatch.setattr(
        "physiq.submit_verified._require_boto3", lambda: pytest.fail("upload started")
    )
    monkeypatch.setattr("sys.argv", _submit_args(tmp_path, runs) + extra[mode])
    with pytest.raises(SystemExit) as exc:
        main()
    message = str(exc.value)
    assert "distinct names" in message
    assert all(str(tmp_path / run) in message for run in runs)
    assert not dest.exists()


def test_runs_with_distinct_folder_names_are_all_packaged(tmp_path, monkeypatch):
    runs = ["seed0/run_01", "seed1/run_02"]
    dest = tmp_path / "package"
    monkeypatch.setattr("sys.argv", _submit_args(tmp_path, runs) + ["--dest", str(dest)])
    main()
    packaged = {p.parent.name: p.read_text() for p in dest.glob("runs/*/*.mp4")}
    assert packaged == {"run_01": "seed0/run_01", "run_02": "seed1/run_02"}
