# Research replay from package-2

Run from the repository root. Use a new destination under the Git-ignored
`demo_bundles/` directory.

```powershell
$researchZip = "$env:USERPROFILE\Downloads\eeg-trajectory-demo-package-2.zip"
uv run python -m trajdemo.bundle.research $researchZip demo_bundles/research --trial P11_trial199
uv run python -m trajdemo.replay_demo demo_bundles/research --trial P11_trial199
uv run python -m trajdemo.bundle.research $researchZip demo_bundles/research_all
uv run python -m trajdemo.replay_demo demo_bundles/research_all --trial P7_trial239 --model direct_P7
```

Omit `--trial` in the converter for all five trials. Headless replay defaults to
Phase-Warp for the selected trial. The converter checks the supplied archive SHA-256
and reads JSON/NPZ members in memory with pickle disabled. `provenance.json` records
the research run, full original trial metadata and LOSO split, archive digest, and
per-trial alignment. The ZIP defines no research commit SHA, so
`created_from_commit` is null and `source_archive_sha256` identifies the release.
Only Phase-Warp has a `source_checkpoint` reference. Template and Direct carry
the trial's evaluation-fold association for replay and have no supplied checkpoints.

## Timeline, coordinates, and availability

- Integer ticks are centiseconds since LED-on. `run_model.py` defines output
  tick `-149 + model_out_idx` and the first model input tick as −329 after
  counting the 180 preceding history samples. The common intersection starts at
  −189 on an original patch boundary, with bundle index `j = tick + 189`.
  EEG correspondence is checked across each retained channel after row
  normalization. A patch with last sample tick `k` can appear only after that
  complete patch is consumed, including during seek and replay.
- Research uses 180 preceding samples plus 20 active samples. The converter
  crops 140 original input rows and retains 40 samples before the first active
  patch. The replay-only extension records `source_history_samples=180`,
  `source_input_offset=140`, and `warmup_end=40`. M1A's ten-patch context
  remains 200 samples. This bundle lacks the cropped prefix required to run the
  research model from its original start.
- Scoring is taken from the exported contiguous `t_led` and checked against
  `model_out_idx`, ceil(onset minus 0.5 s), and floor(hand stop).
  Event markers use the first tick at or after the event. The hand-stop marker
  uses the last scored tick. Exact source event times remain in provenance.
- The converter checks that `wrist_abs_cm - y_true` is one constant vector on
  the scored interval and that it matches absolute wrist position near onset
  within 0.02 cm. That vector recenters the display window. The scored rows use
  the original `y_true` directly. XYZ axes retain their original order with
  positive Z up. Positions and stored standard deviations both divide by 100.
- Scored Phase-Warp values take precedence over the numerically close full
  stream values. Other full Phase-Warp rows are kept where synchronized model
  EEG, display EEG, wrist data, and a complete patch exist. The converter
  reports omitted full-only rows. Template and Direct cover scoring only.
- Phase-Warp sigma is absent outside scoring even where XYZ is valid.
  `sample_phase_<model>` retains continuous $φ$ on its original scored samples.
  Existing `StepOutput.phase` uses the exact patch-end value where available.
  The bundle declares no categorical phase classes. Model format `replay`
  carries the stored output roles with no executable file or tensor signature.
  The conservative playback release convention is `patch`.

Jonathan can use the same controller and adapter. Populate the model selector
with manifest entries whose IDs occur in the selected `trial.predictions`.
Keep replay mode selected and choose Phase-Warp first. Use a Z-up view and label
the inputs as recorded research data. EEG normalization in the source used
whole-subject recording statistics. Stored comparison predictions are evidence
for the recorded trials and do not imply live parity or superior accuracy.
