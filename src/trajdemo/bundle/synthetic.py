"""Generate a deterministic, replay-only synthetic M1A bundle."""

import argparse
import json
from pathlib import Path

import numpy as np

from trajdemo.bundle.loader import INPUT_SHAPES
from trajdemo.bundle.schema import (
    BUNDLE_VERSION, EEG_CHANNELS, EVENT_DTYPE, FS, HISTORY_PATCHES, PATCH_SAMPLES,
)

TRIAL_ID = "synthetic_trial"
MODEL_ID = "synthetic_model"
EVENTS = (
    ("led_on", 200), ("onset", 250), ("first_touch", 281),
    ("liftoff", 300), ("replace", 365), ("hand_stop", 399),
)


def generate_bundle(destination: Path) -> Path:
    """Create a new bundle directory. Refuse to overwrite an existing destination."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "trials").mkdir()
    samples = np.arange(407)
    time = samples / FS
    frequencies = np.linspace(3, 15, EEG_CHANNELS)[:, None]
    display = 20 * np.sin(2 * np.pi * frequencies * time)
    display -= display.mean(axis=0)
    ocular = np.stack((display[:2].mean(axis=0), display[2] - display[3]))
    normalized = (display - display.mean(axis=1, keepdims=True)) / display.std(axis=1, keepdims=True)
    ocular = (ocular - ocular.mean(axis=1, keepdims=True)) / ocular.std(axis=1, keepdims=True)
    progress = np.clip((samples - 250) / 149, 0, 1)
    lift = np.sin(np.pi * progress)
    truth = np.stack((0.16 * lift, 0.06 * lift**2, 0.09 * lift**3), axis=1)
    prediction = truth + 0.003 * np.sin(time[:, None] * np.array([1, 2, 3]))
    valid = samples < len(samples) // PATCH_SAMPLES * PATCH_SAMPLES
    prediction[~valid] = np.nan

    trial_file = f"trials/{TRIAL_ID}.npz"
    np.savez_compressed(
        destination / trial_file,
        eeg_model=normalized.astype(np.float32),
        ocular_model=ocular.astype(np.float32),
        eeg_display=display.astype(np.float32),
        true_xyz=truth.astype(np.float32),
        events=np.array(list(EVENTS), dtype=EVENT_DTYPE),
        score_start=np.array(200, dtype=np.int64),
        score_end=np.array(400, dtype=np.int64),
        warmup_end=np.array(HISTORY_PATCHES * PATCH_SAMPLES, dtype=np.int64),
        **{f"pred_{MODEL_ID}": prediction.astype(np.float32), f"valid_{MODEL_ID}": valid},
    )
    manifest = {
        "bundle_version": BUNDLE_VERSION,
        "created_from_commit": "synthetic",
        "synthetic": True,
        "fs": FS,
        "patch_samples": PATCH_SAMPLES,
        "history_patches": HISTORY_PATCHES,
        "channels": [f"SYN{index:02d}" for index in range(1, EEG_CHANNELS + 1)],
        "ocular_channels": ["VEOG", "HEOG"],
        "units": {"eeg_display": "uV", "eeg_model": "z-score", "ocular_model": "z-score", "position": "m"},
        "axes": {"x": "synthetic right", "y": "synthetic forward", "z": "synthetic up"},
        "events": [name for name, _ in EVENTS],
        "phase_classes": ["pre_onset", "reach", "load", "lift_hold", "release_return"],
        "trials": [{
            "id": TRIAL_ID, "file": trial_file, "subject": "SYN",
            "weight_g": 330, "tag": "synthetic", "fold_test_subject": "SYN",
        }],
        "models": [{
            "id": MODEL_ID, "label": "Synthetic replay only", "format": "onnx",
            "file": f"models/{MODEL_ID}.onnx", "trained_fold": "SYN", "causality": "patch",
            "inputs": INPUT_SHAPES,
            "outputs": {"pred_xyz": (1, PATCH_SAMPLES, 3)},
            "input_dtypes": dict.fromkeys(INPUT_SHAPES, "float32"),
            "output_dtypes": {"pred_xyz": "float32"},
            "input_bindings": {role: role for role in INPUT_SHAPES},
            "output_bindings": {"pred_xyz": "pred_xyz"},
            "state_map": {}, "state_init_mode": "zeros", "state_init": None,
        }],
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new directory for the bundle")
    args = parser.parse_args()
    try:
        destination = generate_bundle(args.destination)
    except OSError as exc:
        parser.exit(1, f"Unable to create synthetic bundle: {exc}\n")
    print(f"Synthetic replay bundle written to {destination}")


if __name__ == "__main__":
    main()
