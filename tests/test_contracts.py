"""Contract examples, safe event serialization, and documentation consistency."""

import io
import json
import re
from dataclasses import fields
from pathlib import Path
from typing import get_type_hints

import numpy as np
import pytest

from trajdemo.bundle.schema import (
    BUNDLE_VERSION,
    EEG_CHANNELS,
    EVENT_DTYPE,
    FS,
    HISTORY_PATCHES,
    OCULAR_CHANNELS,
    PATCH_SAMPLES,
    BundleMetadata,
    EventMarker,
    ModelMetadata,
    PrecomputedOutput,
    TrialData,
    TrialMetadata,
)
from trajdemo.inference.session import DecoderSession, StepOutput
from trajdemo.playback.interface import (
    PatchRequest,
    PlaybackController,
    PlaybackSnapshot,
    StepResult,
)
from trajdemo.scene.base import Scene, SceneFrame
from trajdemo.ui.contracts import EEGFrame, EEGPanel, StatePanel, TransportBar

DOCS = Path(__file__).resolve().parents[1] / "docs"


@pytest.fixture
def metadata():
    """Use the documented JSON example as the fixture, avoiding a second manifest."""
    document = (DOCS / "data-contract.md").read_text(encoding="utf-8")
    example = re.search(r"```json\n(.*?)\n```", document, re.DOTALL)
    assert example is not None
    raw = json.loads(example.group(1))
    raw["trials"] = tuple(TrialMetadata(**entry) for entry in raw["trials"])
    models = []
    for entry in raw["models"]:
        for key in ("inputs", "outputs"):
            entry[key] = {name: tuple(shape) for name, shape in entry[key].items()}
        models.append(ModelMetadata(**entry))
    raw["models"] = tuple(models)
    for key in ("channels", "ocular_channels", "events", "phase_classes"):
        raw[key] = tuple(raw[key])
    return BundleMetadata(**raw)


def test_manifest_example_matches_contract(metadata):
    assert metadata.bundle_version == BUNDLE_VERSION
    assert (metadata.fs, metadata.patch_samples, metadata.history_patches) == (
        FS, PATCH_SAMPLES, HISTORY_PATCHES,
    )
    assert len(set(metadata.channels)) == EEG_CHANNELS
    assert len(metadata.ocular_channels) == OCULAR_CHANNELS
    assert len(metadata.phase_classes) == 5
    assert metadata.synthetic and metadata.created_from_commit == "synthetic"
    model = metadata.models[0]
    assert model.trained_fold == metadata.trials[0].fold_test_subject
    assert set(model.input_dtypes) == set(model.inputs)
    assert set(model.output_dtypes) == set(model.outputs)
    assert model.inputs[model.input_bindings["eeg_patch"]] == (1, 32, 20)
    assert model.inputs[model.input_bindings["ocular_patch"]] == (1, 2, 20)
    assert model.outputs[model.output_bindings["pred_xyz"]] == (1, 20, 3)
    for state_out, state_in in model.state_map.items():
        assert model.outputs[state_out] == model.inputs[state_in]
        assert model.output_dtypes[state_out] == model.input_dtypes[state_in]
    assert model.state_init_mode == "zeros" and model.state_init is None


def test_required_metadata_fields():
    required = {"id", "file", "subject", "weight_g", "fold_test_subject"}
    assert required <= {item.name for item in fields(TrialMetadata)}
    with pytest.raises(TypeError, match="fold_test_subject"):
        TrialMetadata(id="example", file="trials/example.npz", subject="SYN", weight_g=330)


def test_trial_and_optional_replay_arrays(metadata):
    total = 400
    patches = total // PATCH_SAMPLES
    replay = PrecomputedOutput(
        pred_xyz=np.zeros((total, 3), dtype=np.float32),
        valid=np.ones(total, dtype=np.bool_),
    )
    trial = TrialData(
        meta=metadata.trials[0],
        eeg_model=np.zeros((32, total), dtype=np.float32),
        ocular_model=np.zeros((2, total), dtype=np.float32),
        eeg_display=np.zeros((32, total), dtype=np.float32),
        true_xyz=np.zeros((total, 3), dtype=np.float32),
        events=(
            EventMarker(name="led_on", sample=200),
            EventMarker(name="onset", sample=250),
            EventMarker(name="hand_stop", sample=399),
        ),
        score_start=200, score_end=400, warmup_end=200,
        predictions={metadata.models[0].id: replay},
    )
    assert trial.eeg_model.shape == trial.eeg_display.shape == (32, total)
    assert trial.ocular_model.shape == (2, total)
    assert trial.true_xyz.shape == replay.pred_xyz.shape == (total, 3)
    assert replay.sigma_xyz is None and replay.phase is None
    assert replay.phase_class_probs is None and replay.mixture_weights is None
    assert replay.amplitude is None
    full = PrecomputedOutput(
        pred_xyz=replay.pred_xyz, valid=replay.valid,
        sigma_xyz=np.ones((total, 3), dtype=np.float32),
        phase=np.zeros(patches, dtype=np.float32),
        phase_class_probs=np.full((patches, 5), 0.2, dtype=np.float32),
        mixture_weights=np.full((patches, 3), 1 / 3, dtype=np.float32),
        amplitude=np.ones((patches, 3), dtype=np.float32),
    )
    assert full.phase.shape == (patches,)
    assert full.phase_class_probs.shape == (patches, 5)
    assert full.mixture_weights.shape == full.amplitude.shape == (patches, 3)


@pytest.mark.parametrize("rows", [[], [("led_on", 200), ("onset", 250), ("hand_stop", 399)]])
def test_event_serialization_is_pickle_free(rows):
    events = np.array(rows, dtype=EVENT_DTYPE)
    buffer = io.BytesIO()
    np.savez(buffer, events=events, score_start=np.array(200, dtype=np.int64))
    buffer.seek(0)
    with np.load(buffer, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["events"], events)
        assert not archive["events"].dtype.hasobject
        assert archive["score_start"].shape == ()
        assert archive["score_start"].dtype == np.int64


def test_step_and_visualization_handoff(metadata):
    output = StepOutput(
        t_index=np.arange(200, 220, dtype=np.int64),
        pred_xyz=np.zeros((20, 3), dtype=np.float32),
        valid=np.ones(20, dtype=np.bool_), latency_ms=1.5,
    )
    assert output.phase is None and output.sigma_xyz is None
    assert output.phase_class_probs is None and output.mixture_weights is None
    assert output.amplitude is None
    request = PatchRequest(generation=2, patch_index=10)
    result = StepResult(generation=request.generation, output=output)
    snapshot = PlaybackSnapshot(
        generation=2, trial_id=metadata.trials[0].id, model_id=metadata.models[0].id,
        mode="live", current_sample=220, total_samples=240, inference_end=220,
        speed=1.0, playing=False, seeking=False, lagging=False,
    )
    scene = SceneFrame(
        sample_index=219, true_xyz=np.zeros(3, dtype=np.float32),
        pred_xyz=result.output.pred_xyz[-1],
    )
    eeg = EEGFrame(
        start_sample=200, stop_sample=220, current_sample=snapshot.current_sample,
        fs=FS, channels=metadata.channels, ocular_channels=metadata.ocular_channels,
        ocular_units=metadata.units["ocular_model"],
        eeg_display=np.zeros((32, 20), dtype=np.float32),
        ocular_model=np.zeros((2, 20), dtype=np.float32), events=(),
    )
    assert scene.sample_index == output.t_index[-1] == snapshot.inference_end - 1
    assert scene.pred_xyz.shape == (3,)
    assert eeg.stop_sample - eeg.start_sample == eeg.eeg_display.shape[1]
    assert output.t_index[0] == request.patch_index * PATCH_SAMPLES


def test_public_protocol_annotations_resolve():
    for protocol in (DecoderSession, PlaybackController, Scene, EEGPanel, TransportBar, StatePanel):
        assert protocol.__module__.startswith("trajdemo.")
    assert get_type_hints(DecoderSession.reset)["trial_meta"] is TrialMetadata
    assert get_type_hints(DecoderSession.step)["return"] is StepOutput
    assert get_type_hints(Scene.update)["frame"] is SceneFrame
    assert get_type_hints(EEGPanel.update)["frame"] is EEGFrame


@pytest.mark.parametrize(
    ("key", "dtype", "shape"),
    [
        ("eeg_model", "float32", "(32, T)"),
        ("ocular_model", "float32", "(2, T)"),
        ("eeg_display", "float32", "(32, T)"),
        ("true_xyz", "float32", "(T, 3)"),
        ("score_start", "int64", "()"),
        ("score_end", "int64", "()"),
        ("warmup_end", "int64", "()"),
        ("pred_<model_id>", "float32", "(T, 3)"),
        ("valid_<model_id>", "bool", "(T,)"),
        ("sigma_<model_id>", "float32", "(T, 3)"),
        ("phase_<model_id>", "float32", "(K,)"),
        ("phase_class_probs_<model_id>", "float32", "(K, 5)"),
        ("mixture_weights_<model_id>", "float32", "(K, 3)"),
        ("amplitude_<model_id>", "float32", "(K, 3)"),
    ],
)
def test_documented_trial_dimensions(key, dtype, shape):
    document = (DOCS / "data-contract.md").read_text(encoding="utf-8")
    assert f"| `{key}` | {dtype} | `{shape}` |" in document
