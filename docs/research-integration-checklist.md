# Research and visualization integration checklist

Milestone 1A is a proposal awaiting human review. This checklist records no
approval by Syauqi, Jonathan, or the research team. Its source is
`demo-app-technical-concept.md`, especially sections 5, 6, 7, 9, 11, and 12.

Use these classifications when reviewing individual decisions.

1. **Established by specification** defines the current target.
2. **Provisional demo-side decision** fills an implementation detail and is reversible.
3. **Requires research-team confirmation** needs evidence from preprocessing or export.

## Specification targets

| Check | Decision established by specification | Source |
| --- | --- | --- |
| [ ] | Model inputs use 32 EEG and 2 ocular channels at 100 Hz. | Sections 2, 6, 9 |
| [ ] | Each step consumes 20 samples; maximum history is 10 patches. | Sections 2, 6, 9 |
| [ ] | Research supplies causal filtering, CAR, and per-subject z-scored EEG. | Sections 2, 9 |
| [ ] | Ocular proxies use mean(Fp1,Fp2) and F7-F8 from CAR data. | Section 2 |
| [ ] | Display EEG uses microvolts before z-score, and trajectories use meters under the initial brief's assumptions. | Section 9 and Milestone 1A brief |
| [ ] | Positions are re-centered at kinematic onset. | Sections 2, 7, 9 |
| [ ] | State is explicit ONNX input/output and stays private to the decoder. | Section 6 |
| [ ] | Replay and live use matching models, trials, preprocessing, and state. | Sections 6, 11 |
| [ ] | Inference patches are sequential, with backpressure and reset-and-replay seeking. | Sections 5, 6 |
| [ ] | Exported bundles carry research commit provenance and LOSO identities. | Sections 9, 12 |

An unchecked box in this table means implementation/export compliance still needs
verification. It does not change the classification of the specification target.

## Provisional decisions for joint review

| Check | Demo-side proposal | Review owner |
| --- | --- | --- |
| [ ] | Zero-based trial sample indices include history; cursor q is an exclusive consumed-sample boundary in `[0,T]`. | Wayan + Jonathan |
| [ ] | Scoring is `[score_start,score_end)`, with nominal onset minus 50 and hand-stop plus 1. | Wayan + Syauqi |
| [ ] | Required `warmup_end` defaults conceptually to 200 samples, preceding scoring. Short prehistory needs re-export or a revised contract. | Wayan + Syauqi |
| [ ] | Safe events use fixed Unicode name plus int64 sample records, omitting missing events. | Wayan + Syauqi |
| [ ] | `valid_<model>` masks prediction rows; unavailable rows use NaN. Patch auxiliaries use K rows, with missing heads omitted. | Wayan + Syauqi + Jonathan |
| [ ] | Incomplete tail samples remain in EEG/ground truth and are excluded from decoding and scoring, without padding. | Wayan + Syauqi |
| [ ] | ONNX bindings, dtype maps, `state_init_mode`, and `causality` extend the original manifest. | Wayan + Syauqi |
| [ ] | Generation envelopes invalidate old worker results on every reset/seek. | Wayan + Jonathan |
| [ ] | Scenes hold paired true/predicted targets at the latest released patch end between completions; target timestamps expose delay. | Wayan + Jonathan |
| [ ] | Both Scene.update and Scene.set_target delegate to one update path. | Jonathan + Wayan |
| [ ] | The shared scene transform applies once at the scene boundary, with phase-class labels configured from bundle metadata. | Jonathan + Wayan |
| [ ] | `ocular_model` display is labeled with normalized proxy units until a pre-normalization display contract is agreed. | Jonathan + Syauqi |
| [ ] | Phase-class probabilities and mixture weights are normalized by the exporter. Amplitude units provisionally use meters. | Syauqi + Wayan |
| [ ] | Synthetic examples use explicit synthetic provenance and SYN channel labels. | Wayan + Jonathan |

## Research evidence still required

| Check | Required confirmation or evidence | Owner |
| --- | --- | --- |
| [ ] | Provide all 32 exact EEG names in model/display row order, including naming/case conventions. | Syauqi |
| [ ] | Provide filter type, coefficients, causal resampling order, CAR definition, bad-channel handling, z-score statistics source, and LOSO leakage controls. | Syauqi |
| [ ] | Confirm ocular extraction timing relative to CAR/filtering, ocular normalization, and whether display ocular arrays are needed. | Syauqi + Jonathan |
| [ ] | Confirm the exported fs is exactly 100 Hz and every signal/position/event has the same origin and alignment. | Syauqi |
| [ ] | Clarify whether history length includes the current patch, initial context availability, and state behavior before scoring. | Syauqi |
| [ ] | Supply actual tensor names, static shapes, dtypes, auxiliary capability list, batch layout, ONNX opset, and target CPU runtime compatibility. | Syauqi |
| [ ] | Confirm every state output/input pair, initial values, counter dtypes, initialization keys, and per-trial reset behavior. | Syauqi |
| [ ] | Confirm whether predicted rows align with input sample timestamps or have a model delay. Compensate in export or revise the contract explicitly. | Syauqi |
| [ ] | Demonstrate sample-level or patch-level causality. Review preprocessing and ground-truth onset anchoring when interpreting end-to-end claims. | Syauqi + Wayan |
| [ ] | Confirm warm-up, onset-minus-0.5s scoring, hand-stop inclusion, rounding, trial trimming, and tail policy. | Syauqi |
| [ ] | Confirm position/amplitude units, positive directions, handedness, up axis, and onset re-centering procedure. | Syauqi + Jonathan |
| [ ] | Confirm sigma represents per-axis standard deviation in meters after `exp(0.5*log_var)`, and confirm phase/probability/template ordering. | Syauqi |
| [ ] | Confirm all six event names, availability, event ordering, and sample indices after resampling. | Syauqi |
| [ ] | Confirm `trained_fold` means the held-out subject, equals trial subject metadata, and verify actual exclusion from training. | Syauqi |
| [ ] | Provide selected model/trial pairs, matching replay arrays and explicit-state ONNX artifacts, then run parity and causality acceptance tests. | Syauqi + Wayan |
| [ ] | Export the full research commit SHA automatically, with reproducible preprocessing/model provenance. | Syauqi |

## Handover and next milestone

Jonathan can use `TrialData`, `EEGFrame`, `PlaybackSnapshot`, `SceneFrame`, and
`StepOutput` to plan UI boundaries. Review signal payloads, cursor semantics,
target age, optional fields, and the shared coordinate transform before connecting
widgets. Research state tensors remain entirely inside the decoder.

Milestone 1B should create a tiny synthetic bundle generator against the reviewed
contract, including safe NPZ events and missing-output cases. Agree the scope of
a stateful dummy ONNX export separately before implementing it. Later steps add
the loader and full validation, then playback and replay. Version changes must be
recorded in both contract documents and tests before real exports adopt them.
