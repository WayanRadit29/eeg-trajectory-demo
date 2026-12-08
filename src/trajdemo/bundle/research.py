"""Convert the corrected WAY-EEG-GAL research package to an M1A replay bundle."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from trajdemo.bundle.loader import BundleLoader
from trajdemo.bundle.schema import (
    BUNDLE_VERSION, EEG_CHANNELS, EVENT_DTYPE, FS, HISTORY_PATCHES, OCULAR_CHANNELS, PATCH_SAMPLES,
)

PACKAGE_SHA256 = "2140070e198a81b12e9d92bc5a4021c63480b85562014381ce09c7fa625952ba"
TRIAL_IDS = ("P11_trial199", "P7_trial239", "P1_trial063", "P9_trial153", "P10_trial076")
SOURCE_HISTORY = 180
FIRST_OUTPUT_TICK = -149  # run_model.py: -1.5 + (s + 1) / fs, s starts at 0.
FIRST_INPUT_TICK = FIRST_OUTPUT_TICK - SOURCE_HISTORY
EVENT_NAMES = {
    "led_on": "LEDOn", "onset": "onset", "first_touch": "tFirstDigitTouch",
    "liftoff": "tLiftOff", "replace": "tReplace", "hand_stop": "tHandStop",
}
HEADS = (("phasewarp", "Phase-Warp"), ("template", "Template"), ("direct", "Direct"))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _array(source, key, shape, dtype=np.float32):
    value = source[key]
    _require(value.dtype == dtype and value.ndim == len(shape)
             and all(expected is None or actual == expected
                     for actual, expected in zip(value.shape, shape)),
             f"{key}: expected {np.dtype(dtype)} {shape}")
    _require(np.isfinite(value).all(), f"{key}: nonfinite values")
    return value


def _ticks(source, key):
    seconds = _array(source, key, (None,)).astype(np.float64)
    samples = seconds * FS
    rounded = np.rint(samples)
    _require(len(samples) > 0 and np.max(np.abs(samples - rounded)) < 1e-3
             and np.all(np.diff(rounded) == 1), f"{key}: expected a contiguous 100 Hz timestamp grid")
    return rounded.astype(np.int64)


def _normalize_rows(array):
    values = array.astype(np.float64)
    spread = values.std(axis=1, keepdims=True)
    _require(np.all(spread > 0), "EEG overlap has a constant channel, cannot verify alignment")
    return (values - values.mean(axis=1, keepdims=True)) / spread


def _meters(array):
    return array / np.float32(100)


def _model_id(head, subject):
    return f"{head}_{subject}"


def align_trial(meta, source):
    """Map source LED timestamps to one patch-aligned bundle timeline."""
    _require(meta["fs_hz"] == FS, "unexpected source sampling frequency")
    scores, display, full = (_ticks(source, key) for key in ("t_led", "window_t_led", "full_t_led"))
    indices = _array(source, "model_out_idx", scores.shape, np.int64)
    _require(np.array_equal(scores, FIRST_OUTPUT_TICK + indices) and indices[0] >= 0,
             "model_out_idx does not match scored timestamps")
    eeg = _array(source, "model_eeg", (EEG_CHANNELS, None))
    eog = _array(source, "model_eog", (OCULAR_CHANNELS, eeg.shape[1]))
    eeg_uv = _array(source, "eeg_uv", (EEG_CHANNELS, len(display)))
    absolute = _array(source, "wrist_abs_cm", (len(display), 3))
    _require(eeg.shape[1] % PATCH_SAMPLES == 0, "model EEG ends inside a source patch")
    model_last = FIRST_INPUT_TICK + eeg.shape[1] - 1
    common_first = max(FIRST_INPUT_TICK, int(display[0]))
    start = common_first + (FIRST_INPUT_TICK - common_first) % PATCH_SAMPLES
    end = min(model_last, int(display[-1]))
    model_offset = start - FIRST_INPUT_TICK
    total = end - start + 1
    complete = total // PATCH_SAMPLES * PATCH_SAMPLES
    _require(start <= scores[0] <= scores[-1] < start + complete,
             "common timeline cannot preserve the complete scoring region and its source patches")
    model_slice = slice(model_offset, model_offset + total)
    display_offset = start - int(display[0])
    display_slice = slice(display_offset, display_offset + total)
    _require(np.allclose(_normalize_rows(eeg[:, model_slice]), _normalize_rows(eeg_uv[:, display_slice]),
                         rtol=0, atol=1e-4), "EEG display/model samples disagree at mapped timestamps")

    source_events = meta["events_s_since_led"]
    event_ticks = {name: math.ceil(source_events[key] * FS - 1e-6) for name, key in EVENT_NAMES.items()}
    # hand_stop denotes the last scored tick at or before the source stop time.
    event_ticks["hand_stop"] = math.floor(source_events["tHandStop"] * FS + 1e-6)
    _require(event_ticks["led_on"] == 0 and all(start <= tick <= end for tick in event_ticks.values()),
             "LED or another required event is outside the common timeline")
    _require(scores[0] == event_ticks["onset"] - FS // 2 and scores[-1] == event_ticks["hand_stop"],
             "scoring timestamps disagree with source onset/hand_stop bounds")
    score_start, score_end = int(scores[0]) - start, int(scores[-1]) - start + 1
    score_slice = slice(score_start, score_end)
    warmup = max(0, SOURCE_HISTORY - model_offset)
    _require(warmup <= score_start, "scoring starts before the remaining source prehistory ends")

    relative = _array(source, "y_true", (len(scores), 3))
    absolute_common = absolute[display_slice]
    offsets = absolute_common[score_slice] - relative
    origin = np.median(offsets, axis=0)
    _require(np.max(np.abs(offsets - origin)) < 1e-4,
             "wrist_abs_cm minus y_true is not a constant scored offset")
    onset_tick = round(source_events["onset"] * FS)
    _require(np.max(np.abs(absolute_common[onset_tick - start] - origin)) < 0.02,
             "the scored offset does not match wrist position near onset (0.02 cm tolerance)")
    truth = absolute_common - origin
    truth[score_slice] = relative

    events = [(name, tick - start) for name, tick in event_ticks.items()]
    events.sort(key=lambda event: event[1])
    arrays = {
        "eeg_model": eeg[:, model_slice], "ocular_model": eog[:, model_slice],
        "eeg_display": eeg_uv[:, display_slice], "true_xyz": _meters(truth),
        "events": np.array(events, dtype=EVENT_DTYPE),
        "score_start": np.array(score_start, dtype=np.int64),
        "score_end": np.array(score_end, dtype=np.int64),
        "warmup_end": np.array(warmup, dtype=np.int64),
    }
    phasewarp = _array(source, "y_phasewarp", (len(scores), 3))
    full_xyz = _array(source, "full_y_phasewarp", (len(full), 3))
    _require(full[0] <= scores[0] and full[-1] >= scores[-1]
             and (full[0] - FIRST_INPUT_TICK + 1) % PATCH_SAMPLES == 0,
             "full Phase-Warp timestamps do not cover scoring or match the source start convention")
    overlap_error = float(np.max(np.abs(full_xyz[scores - full[0]] - phasewarp)))
    _require(overlap_error < 5e-5, "scored and full Phase-Warp predictions disagree")
    keep = (full >= start) & (full < start + complete)
    for head, _ in HEADS:
        model = _model_id(head, meta["subject"])
        prediction = np.full((total, 3), np.nan, dtype=np.float32)
        if head == "phasewarp":
            prediction[full[keep] - start] = _meters(full_xyz[keep])
            prediction[score_slice] = _meters(phasewarp)
        else:
            prediction[score_slice] = _meters(_array(source, f"y_{head}", (len(scores), 3)))
        arrays[f"pred_{model}"] = prediction
        arrays[f"valid_{model}"] = np.isfinite(prediction).all(axis=1)

    model = _model_id("phasewarp", meta["subject"])
    sigma = np.full((total, 3), np.nan, dtype=np.float32)
    sigma[score_slice] = _meters(_array(source, "sigma_phasewarp", (len(scores), 3)))
    phi = np.full(total, np.nan, dtype=np.float32)
    phi[score_slice] = _array(source, "phi_phasewarp", scores.shape)
    arrays[f"sigma_{model}"] = sigma
    arrays[f"sample_phase_{model}"] = phi
    arrays[f"phase_{model}"] = phi[PATCH_SAMPLES - 1:complete:PATCH_SAMPLES].copy()
    alignment = {
        "bundle_led_ticks_inclusive": [start, end],
        "source_input_offset": model_offset, "source_history_samples": SOURCE_HISTORY,
        "score_indices_half_open": [score_start, score_end], "scored_rows": len(scores),
        "origin_cm": origin.tolist(), "full_vs_scored_max_abs_cm": overlap_error,
        "full_predictions_outside_complete_common_patches": int((~keep).sum()),
    }
    return arrays, alignment


def _model_entry(head, label, meta):
    roles = ["pred_xyz", "sigma_xyz", "phase"] if head == "phasewarp" else ["pred_xyz"]
    return {
        "id": _model_id(head, meta["subject"]), "label": f"{label} ({meta['subject']} LOSO)",
        "format": "replay", "file": None, "trained_fold": meta["subject"], "causality": "patch",
        "inputs": {}, "outputs": {}, "input_dtypes": {}, "output_dtypes": {},
        "input_bindings": {}, "output_bindings": {role: role for role in roles}, "state_map": {},
        "state_init_mode": "zeros", "state_init": None,
        "source_checkpoint": meta["checkpoint"] if head == "phasewarp" else None,
    }


def convert_package(package: Path, destination: Path, trial_ids=TRIAL_IDS):
    """Read package-2 without extraction or code execution, and write a new bundle."""
    trial_ids = tuple(trial_ids)
    _require(trial_ids and len(set(trial_ids)) == len(trial_ids) and set(trial_ids) <= set(TRIAL_IDS),
             "select distinct trial IDs from package-2")
    destination = Path(destination)
    trials = []
    channels = None
    with Path(package).open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        _require(digest == PACKAGE_SHA256, "source must be the corrected package-2 ZIP (SHA-256 mismatch)")
        source.seek(0)
        with ZipFile(source) as archive:
            index = {entry["name"]: entry for entry in json.loads(archive.read("demo-package/trials/index.json"))}
            for trial_id in trial_ids:
                member = f"demo-package/trials/{trial_id}"
                try:
                    meta = json.loads(archive.read(f"{member}.json"))
                    _require(meta == index[trial_id] and meta["name"] == trial_id, "metadata/index mismatch")
                    subject = meta["subject"]
                    fold = meta["fold"]
                    _require(fold["test"] == [subject] and subject not in fold["train"]
                             and subject not in fold["val"], "invalid LOSO split")
                    _require(meta["checkpoint"] == f"models/loso_{subject}.pt", "incorrect fold checkpoint")
                    archive.getinfo(f"demo-package/{meta['checkpoint']}")
                    if channels is None:
                        channels = meta["eeg_channels"]
                    _require(meta["eeg_channels"] == channels, "channel order differs across trials")
                    with np.load(io.BytesIO(archive.read(f"{member}.npz")), allow_pickle=False) as data:
                        arrays, alignment = align_trial(meta, data)
                except (KeyError, TypeError, ValueError, IndexError, OSError) as exc:
                    raise ValueError(f"{trial_id}: {exc}") from exc
                trials.append((meta, arrays, alignment))

    manifest = {
        "bundle_version": BUNDLE_VERSION, "created_from_commit": None, "synthetic": False,
        "source_archive_sha256": digest, "source_history_samples": SOURCE_HISTORY,
        "fs": FS, "patch_samples": PATCH_SAMPLES, "history_patches": HISTORY_PATCHES,
        "channels": channels, "ocular_channels": ["VEOG", "HEOG"],
        "units": {"eeg_display": "uV", "eeg_model": "z-score", "ocular_model": "z-score", "position": "m"},
        "axes": {"x": "lab horizontal, lateral", "y": "lab horizontal, decreases on reach", "z": "lab up"},
        "events": list(EVENT_NAMES),
        "phase_classes": [],
        "trials": [
            {"id": meta["name"], "file": f"trials/{meta['name']}.npz", "subject": meta["subject"],
             "weight_g": meta["weight_g"], "tag": meta["why_selected"],
             "fold_test_subject": meta["fold"]["test"][0], "source_input_offset": alignment["source_input_offset"]}
            for meta, _, alignment in trials
        ],
        "models": [_model_entry(head, label, meta) for meta, _, _ in trials for head, label in HEADS],
    }
    provenance = {
        "source_package": "eeg-trajectory-demo-package-2.zip", "sha256": digest,
        "source_run": "exp3__proposed_hybrid_finetune_lejepa_guided/20261204-013130_seed1",
        "trials": [{"source_metadata": meta, "alignment": alignment} for meta, _, alignment in trials],
    }
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "trials").mkdir()
    for meta, arrays, _ in trials:
        np.savez_compressed(destination / "trials" / f"{meta['name']}.npz", **arrays)
    for filename, payload in (("provenance.json", provenance), ("manifest.json", manifest)):
        (destination / filename).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    loader = BundleLoader()
    loader.load_manifest(destination)
    for trial_id in trial_ids:
        loader.load_trial(trial_id)
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("destination", type=Path, help="new bundle directory")
    parser.add_argument("--trial", choices=TRIAL_IDS, action="append", help="repeat to select trials; default all")
    args = parser.parse_args()
    try:
        provenance = convert_package(args.package, args.destination, args.trial or TRIAL_IDS)
    except (OSError, BadZipFile, ValueError) as exc:
        parser.exit(1, f"Research conversion failed: {exc}\n")
    for entry in provenance["trials"]:
        alignment = entry["alignment"]
        print(f"{entry['source_metadata']['name']}: LED ticks {alignment['bundle_led_ticks_inclusive']}, "
              f"{alignment['scored_rows']} scored rows, "
              f"{alignment['full_predictions_outside_complete_common_patches']} full-only rows omitted")


if __name__ == "__main__":
    main()
