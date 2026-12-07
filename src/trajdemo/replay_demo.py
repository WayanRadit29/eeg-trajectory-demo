"""Run a bundle through the actual replay engine and print its UI payload summary."""

import argparse
from pathlib import Path

from trajdemo.bundle.loader import BundleLoader
from trajdemo.playback.controller import PlaybackController
from trajdemo.ui.replay_payloads import ReplayPayloadAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--trial", help="trial ID (defaults to the first trial)")
    parser.add_argument("--model", help="model ID (defaults to the first available model)")
    args = parser.parse_args()
    loader = BundleLoader()
    metadata = loader.load_manifest(args.bundle)
    trial = loader.load_trial(args.trial or metadata.trials[0].id)
    model = next((model for model in metadata.models if model.id in trial.predictions
                  and (args.model is None or model.id == args.model)), None)
    if model is None:
        parser.exit(1, f"Replay is unavailable for trial {trial.meta.id!r}\n")

    controller = PlaybackController()
    controller.load_trial(trial, model, "replay")
    adapter = ReplayPayloadAdapter(metadata, controller)
    controller.step()
    first = adapter.scene_frame()
    print(f"Synthetic: {metadata.synthetic}; trial: {trial.meta.id}; model: {model.id}")
    print(f"First patch: cursor={adapter.snapshot.current_sample}, scene sample={first.sample_index}")

    controller.play()
    controller.advance(len(trial.true_xyz) / metadata.fs)
    eeg = adapter.eeg_frame()
    scene = adapter.scene_frame()
    steps = adapter.step_outputs()
    print(f"Finished: {controller.finished}; cursor={adapter.snapshot.current_sample}; "
          f"completed={adapter.snapshot.inference_end}; steps={len(steps)}")
    print(f"EEG shape={eeg.eeg_display.shape}; scene sample={scene.sample_index}; "
          f"prediction available={scene.pred_xyz is not None}")


if __name__ == "__main__":
    main()
