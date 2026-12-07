"""Exercise the replay path with generated data and a caller-controlled clock."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from trajdemo.bundle.loader import BundleError, BundleLoader
from trajdemo.bundle.synthetic import MODEL_ID, TRIAL_ID, generate_bundle
from trajdemo.inference.replay_session import ReplayDecoderSession
from trajdemo.playback.controller import SUPPORTED_SPEEDS, PlaybackController
from trajdemo.ui.replay_payloads import ReplayPayloadAdapter


@pytest.fixture
def bundle(tmp_path):
    return generate_bundle(tmp_path / "bundle")


def load(bundle):
    loader = BundleLoader()
    metadata = loader.load_manifest(bundle)
    return metadata, loader.load_trial(TRIAL_ID)


@pytest.fixture
def replay(bundle):
    return load(bundle)


def configure(replay, dispatch=None):
    metadata, trial = replay
    controller = PlaybackController(dispatch)
    controller.load_trial(trial, metadata.models[0], "replay")
    return controller, ReplayPayloadAdapter(metadata, controller)


def edit_manifest(bundle, edit):
    path = bundle / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    edit(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def edit_arrays(bundle, edit):
    path = bundle / "trials" / f"{TRIAL_ID}.npz"
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    edit(arrays)
    np.savez_compressed(path, **arrays)


def test_synthetic_bundle_is_reproducible_and_loadable(bundle, tmp_path):
    second = generate_bundle(tmp_path / "second")
    files = {path.relative_to(bundle) for path in bundle.rglob("*") if path.is_file()}
    assert files == {Path("manifest.json"), Path(f"trials/{TRIAL_ID}.npz")}
    for file in files:
        assert (bundle / file).read_bytes() == (second / file).read_bytes()
    metadata, trial = load(bundle)
    assert metadata.synthetic and metadata.created_from_commit == "synthetic"
    assert (trial.warmup_end, trial.score_start, trial.score_end) == (200, 200, 400)
    assert trial.eeg_model.shape == (32, 407) and trial.ocular_model.shape == (2, 407)
    assert not trial.eeg_model.flags.writeable and not trial.predictions[MODEL_ID].valid.flags.writeable
    with pytest.raises(FileExistsError):
        generate_bundle(bundle)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda raw: raw.pop("fs"), "fs"),
        (lambda raw: raw.update(bundle_version="9"), "bundle_version"),
        (lambda raw: raw["trials"][0].update(file="../outside.npz"), "unsafe relative path"),
        (lambda raw: raw["models"][0].update(file="C:/outside.onnx"), "unsafe relative path"),
        (lambda raw: raw["models"][0].update(file="models/NUL.onnx"), "unsafe relative path"),
        (lambda raw: raw["models"][0]["outputs"].update(pred_xyz=[1, 19, 3]), "pred_xyz"),
        (lambda raw: raw["models"][0].update(state_map={"missing": "missing"}), "state_map"),
        (lambda raw: raw["models"][0].update(trained_fold="other"), "LOSO mismatch"),
    ],
)
def test_invalid_manifest_or_pair_is_rejected(bundle, edit, message):
    edit_manifest(bundle, edit)
    with pytest.raises(BundleError, match=message):
        load(bundle)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda raw: raw.pop("ocular_model"), "ocular_model"),
        (lambda raw: raw.update(eeg_model=raw["eeg_model"][:, :-1]), "eeg_model"),
        (lambda raw: raw.update(eeg_display=raw["eeg_display"].astype(np.float64)), "eeg_display"),
        (lambda raw: raw.update(events=np.array([{"onset": 250}], dtype=object)), "allow_pickle=False"),
        (lambda raw: raw["events"]["sample"].__setitem__(0, 407), "events"),
        (lambda raw: raw.update(score_end=np.array(399, dtype=np.int64)), "score_end"),
        (lambda raw: raw.update(warmup_end=np.array(180, dtype=np.int64)), "warmup_end"),
        (lambda raw: raw[f"valid_{MODEL_ID}"].__setitem__(-1, True), "incomplete tail"),
        (lambda raw: raw[f"pred_{MODEL_ID}"].__setitem__(0, np.nan), "valid rows"),
        (lambda raw: raw.update({f"phase_{MODEL_ID}": np.zeros(20, np.float32)}), "output_bindings"),
    ],
)
def test_invalid_npz_is_rejected(bundle, edit, message):
    edit_arrays(bundle, edit)
    with pytest.raises(BundleError, match=message):
        load(bundle)


def test_replay_optional_outputs_preserve_absent_and_unavailable(bundle):
    def declare(raw):
        model = raw["models"][0]
        for role, shape in {"phase": [1], "log_var": [1, 20, 3], "phase_class_probs": [1, 5]}.items():
            model["outputs"][role] = shape
            model["output_bindings"][role] = role
            model["output_dtypes"][role] = "float32"

    phase = np.linspace(0, 1, 20, dtype=np.float32)
    phase[0] = np.nan
    sigma = np.full((407, 3), 0.01, dtype=np.float32)
    sigma[400:] = np.nan
    probs = np.tile(np.array([1, 0, 0, 0, 0], np.float32), (20, 1))
    probs[0] = np.nan
    edit_manifest(bundle, declare)
    with pytest.raises(BundleError, match="missing array .*sigma"):
        load(bundle)
    edit_arrays(bundle, lambda raw: raw.update({
        f"phase_{MODEL_ID}": phase, f"sigma_{MODEL_ID}": sigma, f"phase_class_probs_{MODEL_ID}": probs,
    }))
    replay = load(bundle)
    controller, adapter = configure(replay)
    controller.step()
    first = controller.outputs_since()[0]
    assert np.isnan(first.phase) and np.isnan(first.phase_class_probs).all()
    assert first.mixture_weights is None and first.amplitude is None
    assert adapter.scene_frame().phase is None and adapter.step_outputs()[0].phase is None
    controller.step()
    second = adapter.step_outputs(1)[0]
    assert second.phase == phase[1]
    np.testing.assert_array_equal(second.phase_class_probs, probs[1])
    np.testing.assert_array_equal(second.sigma_xyz, sigma[20:40])
    np.testing.assert_array_equal(adapter.scene_frame().sigma, sigma[39])

    edit_arrays(bundle, lambda raw: raw[f"phase_class_probs_{MODEL_ID}"].__setitem__((1, 0), 0.5))
    with pytest.raises(BundleError, match="sum to one"):
        load(bundle)


def test_replay_decoder_fidelity_and_reset(replay):
    _, trial = replay
    session = ReplayDecoderSession(trial, MODEL_ID)
    stored = trial.predictions[MODEL_ID]
    for start in range(0, 400, 20):
        stop = start + 20
        result = session.step(trial.eeg_model[:, start:stop], trial.ocular_model[:, start:stop])
        np.testing.assert_array_equal(result.t_index, np.arange(start, stop))
        np.testing.assert_array_equal(result.pred_xyz, stored.pred_xyz[start:stop])
        np.testing.assert_array_equal(result.valid, stored.valid[start:stop])
        assert result.sigma_xyz is None and result.phase is None
    with pytest.raises(EOFError):
        session.step(trial.eeg_model[:, :20], trial.ocular_model[:, :20])
    session.reset(trial.meta)
    assert session.step(trial.eeg_model[:, :20], trial.ocular_model[:, :20]).t_index[0] == 0


@pytest.mark.parametrize("speed", SUPPORTED_SPEEDS)
def test_large_and_small_ticks_dispatch_each_patch_once(replay, speed):
    requested = []

    def dispatch(request):
        requested.append(request.patch_index)
        controller.accept_output(controller.decode_patch(request))

    controller, _ = configure(replay, dispatch)
    controller.set_speed(speed)
    controller.play()
    for _ in range(10):
        controller.advance(0.01 / speed)
    assert controller.snapshot.current_sample == 10
    assert requested == []
    controller.advance(5 / speed)
    assert requested == list(range(20))
    assert controller.finished and not controller.snapshot.playing
    controller.play()
    controller.advance(5)
    assert requested == list(range(20))


def test_pause_seek_restart_and_real_stale_result(replay):
    requests = []
    controller, adapter = configure(replay, requests.append)
    controller.play()
    controller.advance(1)
    assert controller.snapshot.current_sample == 20 and controller.snapshot.lagging
    assert len(requests) == 1 and adapter.scene_frame().pred_xyz is None
    stale = controller.decode_patch(requests[0])
    controller.restart()
    controller.step()
    current = controller.decode_patch(requests[1])
    assert stale.output.t_index[0] == current.output.t_index[0]
    controller.accept_output(stale)
    assert controller.pending_patch == requests[1] and controller.outputs_since() == ()
    controller.pause()
    controller.accept_output(current)
    assert controller.snapshot.current_sample == 20 and not controller.snapshot.playing
    with pytest.raises(ValueError, match="active replay patch"):
        controller.accept_output(current)
    with pytest.raises(RuntimeError, match="Restart or seek"):
        controller.play()

    controller.seek(237)
    assert not controller.snapshot.playing
    assert adapter.snapshot.current_sample == 237 and adapter.snapshot.inference_end == 220
    assert len(adapter.step_outputs()) == 11 and adapter.scene_frame().sample_index == 219
    controller.step()
    assert requests[-1].patch_index == 11
    controller.accept_output(controller.decode_patch(requests[-1]))
    assert controller.snapshot.current_sample == 240
    before = controller.snapshot
    with pytest.raises(ValueError):
        controller.seek(408)
    with pytest.raises(ValueError):
        controller.set_speed(3.0)
    assert controller.snapshot == before
    controller.restart()
    assert adapter.snapshot.inference_end == 0 and adapter.scene_frame() is None


def test_headless_pipeline_aligns_released_targets_and_preserves_tail(replay):
    _, trial = replay
    controller, adapter = configure(replay)
    assert adapter.scene_frame() is None and adapter.eeg_frame().eeg_display.shape == (32, 0)
    controller.play()
    controller.advance(0.19)
    assert adapter.scene_frame().pred_xyz is None and not adapter.step_outputs()
    controller.advance(0.01)
    assert adapter.scene_frame().sample_index == 19
    assert adapter.scene_frame().pred_xyz is not None  # Valid warm-up rows can be inspected.
    controller.advance(2.17)
    assert adapter.snapshot.current_sample == 237 and adapter.snapshot.inference_end == 220
    scene = adapter.scene_frame()
    eeg = adapter.eeg_frame(("SYN02", "SYN01"), window_samples=20)
    assert (eeg.start_sample, eeg.stop_sample) == (217, 237)
    np.testing.assert_array_equal(eeg.eeg_display, trial.eeg_display[[1, 0], 217:237])
    assert scene.sample_index == 219
    np.testing.assert_array_equal(scene.true_xyz, trial.true_xyz[219])
    np.testing.assert_array_equal(scene.pred_xyz, trial.predictions[MODEL_ID].pred_xyz[219])
    linear = np.concatenate([output.pred_xyz for output in adapter.step_outputs()])
    controller.seek(237)
    np.testing.assert_array_equal(np.concatenate([out.pred_xyz for out in adapter.step_outputs()]), linear)
    controller.seek(400)
    assert adapter.scene_frame().sample_index == 399 and not controller.finished
    controller.step()
    assert controller.finished and adapter.snapshot.current_sample == 407
    assert adapter.snapshot.inference_end == 400 and len(adapter.step_outputs()) == 20
    assert adapter.scene_frame().sample_index == 406 and adapter.scene_frame().pred_xyz is None


def test_invalid_patch_endpoint_drops_scene_prediction(replay):
    metadata, trial = replay
    stored = trial.predictions[MODEL_ID]
    valid, positions = stored.valid.copy(), stored.pred_xyz.copy()
    valid[39], positions[39] = False, np.nan
    trial = replace(trial, predictions={MODEL_ID: replace(stored, valid=valid, pred_xyz=positions)})
    controller, adapter = configure((metadata, trial))
    controller.seek(41)
    scene = adapter.scene_frame()
    assert scene.sample_index == 40 and scene.pred_xyz is None
    assert not adapter.step_outputs()[-1].valid[-1]
