# Sample bundle

Generate a synthetic replay bundle and run the headless example from the repo root.
Choose a new destination for each generation. The root `demo_bundle/` path is ignored by Git.

```powershell
uv run python -m trajdemo.bundle.synthetic demo_bundle
uv run python -m trajdemo.replay_demo demo_bundle
```

The generated trial has 407 samples, including 200 warm-up samples and seven
samples after its 20 complete patches. Predictions are synthetic and the ONNX
path in the manifest reserves a name for future export.

For UI integration, load the manifest and trial with `BundleLoader`, choose one
of the model IDs present in `trial.predictions`, and call
`PlaybackController.load_trial(trial, model, "replay")`. Call
`controller.advance(elapsed_seconds)` from the main-window timer on the same
thread as playback controls. Use `ReplayPayloadAdapter(metadata, controller)` to
read the snapshot, EEG frame, scene frame, and eligible step outputs.

Keep a patch index for incremental state-panel updates. After reading
`adapter.step_outputs(patch_index)`, add the number of returned outputs to the
index. Reset the panel and the index to zero when `snapshot.generation` changes.
A missing scene frame resets the scene. `controller.finished` allows the UI to
detect end of trial once per generation. A held target keeps its own sample
index, and the scene prediction becomes unavailable in the incomplete tail.
