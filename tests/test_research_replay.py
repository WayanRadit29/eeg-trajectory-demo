"""Exercise package-2 conventions without distributing research data."""

import json
from zipfile import ZipFile

import numpy as np
import pytest

from trajdemo.bundle import research
from trajdemo.bundle.loader import BundleLoader
from trajdemo.playback.controller import PlaybackController
from trajdemo.ui.replay_payloads import ReplayPayloadAdapter


@pytest.fixture
def source_trial():
    display = np.arange(-199, 281)
    model = np.arange(-329, 251)
    score = np.arange(-25, 212)
    full = np.arange(-130, 281)

    def traces(ticks):
        return np.sin(ticks[None, :] / 10 + np.arange(32)[:, None]).astype(np.float32)

    def xyz(ticks):
        return ((ticks[:, None] - 25) * np.array([0.1, -0.2, 0.3])).astype(np.float32)

    meta = {
        "name": "P11_trial199", "subject": "P11", "fs_hz": 100, "weight_g": 660,
        "eeg_channels": [f"channel-{number}" for number in range(32)],
        "checkpoint": "models/loso_P11.pt", "why_selected": "fixture",
        "fold": {"test": ["P11"], "train": ["P1"], "val": ["P2"]},
        "events_s_since_led": {"LEDOn": 0.0, "onset": 0.246, "tFirstDigitTouch": 0.691,
                               "tLiftOff": 1.1, "tReplace": 1.8, "tHandStop": 2.116},
    }
    source = {
        "model_eeg": traces(model), "model_eog": traces(model)[:2], "eeg_uv": 20 * traces(display),
        "window_t_led": display.astype(np.float32) / 100, "t_led": score.astype(np.float32) / 100,
        "full_t_led": full.astype(np.float32) / 100, "model_out_idx": score + 149,
        "wrist_abs_cm": xyz(display) + np.array([10, 20, 30], np.float32), "y_true": xyz(score),
        "y_template": xyz(score) + 1, "y_direct": xyz(score) - 2,
        "y_phasewarp": xyz(score) + 3, "full_y_phasewarp": xyz(full) + 3,
        "sigma_phasewarp": np.full((len(score), 3), 2, np.float32),
        "phi_phasewarp": np.linspace(0, 1, len(score), dtype=np.float32),
    }
    return meta, source


def test_source_alignment_and_units(source_trial):
    meta, source = source_trial
    arrays, report = research.align_trial(meta, source)
    assert report["bundle_led_ticks_inclusive"] == [-189, 250]
    assert report["source_input_offset"] == 140
    assert report["full_predictions_outside_complete_common_patches"] == 30
    assert arrays["warmup_end"] == 40
    start, end = report["score_indices_half_open"]
    assert (start, end) == (164, 401)
    assert dict(zip(arrays["events"]["name"], arrays["events"]["sample"]))["onset"] == 214
    np.testing.assert_array_equal(arrays["eeg_model"], source["model_eeg"][:, 140:])
    np.testing.assert_array_equal(arrays["eeg_display"], source["eeg_uv"][:, 10:450])
    for output, source_key in (("true_xyz", "y_true"), ("pred_phasewarp_P11", "y_phasewarp"),
                               ("pred_template_P11", "y_template"), ("pred_direct_P11", "y_direct"),
                               ("sigma_phasewarp_P11", "sigma_phasewarp")):
        np.testing.assert_array_equal(arrays[output][start:end], source[source_key] / np.float32(100))
    np.testing.assert_array_equal(arrays["sample_phase_phasewarp_P11"][start:end], source["phi_phasewarp"])
    assert arrays["valid_phasewarp_P11"][59] and not arrays["valid_phasewarp_P11"][58]
    assert np.isnan(arrays["sigma_phasewarp_P11"][59]).all()
    assert not arrays["valid_direct_P11"][:start].any()


@pytest.mark.parametrize("problem", ["index", "display", "origin", "coverage"])
def test_rejects_misaligned_research_input(source_trial, problem):
    meta, source = source_trial
    if problem == "index":
        source["model_out_idx"] += 1
        expected = "model_out_idx"
    elif problem == "display":
        source["eeg_uv"] = np.roll(source["eeg_uv"], 1, axis=1)
        expected = "EEG display/model"
    elif problem == "origin":
        source["y_true"][3] += 1
        expected = "constant scored offset"
    else:
        source["model_eeg"] = source["model_eeg"][:, :-60]
        source["model_eog"] = source["model_eog"][:, :-60]
        expected = "complete scoring region"
    with pytest.raises(ValueError, match=expected):
        research.align_trial(meta, source)


def test_converted_bundle_releases_patch_and_filters_unavailable_uncertainty(source_trial, tmp_path, monkeypatch):
    meta, source = source_trial
    source_zip = tmp_path / "fixture.zip"
    trial_npz = tmp_path / "trial.npz"
    np.savez(trial_npz, **source)
    with ZipFile(source_zip, "w") as archive:
        archive.writestr("demo-package/trials/index.json", json.dumps([meta]))
        archive.writestr("demo-package/trials/P11_trial199.json", json.dumps(meta))
        archive.writestr("demo-package/trials/P11_trial199.npz", trial_npz.read_bytes())
        archive.writestr("demo-package/models/loso_P11.pt", b"fixture marker, not a checkpoint")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        research.convert_package(source_zip, tmp_path / "rejected", [meta["name"]])
    monkeypatch.setattr(research, "PACKAGE_SHA256", research.hashlib.sha256(source_zip.read_bytes()).hexdigest())
    destination = tmp_path / "bundle"
    research.convert_package(source_zip, destination, [meta["name"]])
    loader = BundleLoader()
    bundle = loader.load_manifest(destination)
    trial = loader.load_trial(meta["name"])
    model = bundle.models[0]
    assert bundle.phase_classes == () and bundle.created_from_commit is None
    assert model.file is None and model.source_checkpoint == meta["checkpoint"]
    assert bundle.models[1].source_checkpoint is None
    assert list(destination.rglob("*.pt")) == []
    controller = PlaybackController()
    controller.load_trial(trial, model, "replay")
    adapter = ReplayPayloadAdapter(bundle, controller)
    controller.seek(59)
    assert adapter.scene_frame().pred_xyz is None
    controller.step()
    frame = adapter.scene_frame()
    assert controller.snapshot.current_sample == 60 and frame.sample_index == 59
    assert frame.pred_xyz is not None and frame.sigma is None and frame.phase is None
    assert adapter.step_outputs()[-1].sigma_xyz is None
    controller.seek(180)
    frame = adapter.scene_frame()
    assert frame.sample_index == 179 and frame.phase is not None
    np.testing.assert_array_equal(frame.sigma, np.full(3, 0.02, np.float32))
