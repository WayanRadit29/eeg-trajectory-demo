# Provisional module interfaces

Milestone 1A, proposed interfaces for the architecture in
`demo-app-technical-concept.md`, sections 5, 6, 7, 10, and 11. The public methods,
payloads, and timing details below are **Provisional** wherever the technical
concept leaves behavior open. Jonathan and Wayan should review them together.
The dataclasses and protocols contain no loader, decoder, timer, Qt worker, or
rendering implementation. Constructors trust callers and do not validate arrays.

## Data flow and ownership

The future `BundleLoader` returns a `BundleMetadata`, then a selected `TrialData`.
Its proposed calls are `load_manifest(bundle_root: Path) -> BundleMetadata` and
`load_trial(trial_id: str) -> TrialData` on an instance that owns that root and
metadata. These calls are documented for later implementation. UI lists trials
and models using metadata, then reads the selected `TrialData.meta` and array
views. Arrays belong to the loader and consumers treat them as read-only.
Frozen dataclasses do not enforce deep immutability on NumPy arrays or mappings.
The future loader should mark arrays read-only before sharing them.

The controller owns cursor, speed, selected trial/model/mode, generation number,
and completed prediction prefix. A single inference worker owns a configured
`DecoderSession`, including private model state. The main-window integration
adapter receives controller snapshots and eligible step results, builds display
frames, and forwards them to panels and the active scene. Worker data crossing
threads must have stable ownership, using copies or read-only arrays.

```mermaid
flowchart TD
  B["BundleLoader"] --> T["BundleMetadata and TrialData"]
  T --> P["PlaybackController"]
  T --> U["Main-window integration adapter"]
  P -->|"patch_ready"| W["InferenceWorker and DecoderSession"]
  W -->|"StepResult"| P
  P -->|"snapshots and eligible outputs"| U
  U --> V["EEGPanel, StatePanel and Scene"]
  U --> R["TransportBar"]
  R -->|"user requests"| P
```

### Contract files

| File | Public objects and purpose |
| --- | --- |
| `bundle/schema.py` | `BundleMetadata`, `TrialMetadata`, `ModelMetadata`, `TrialData`, `PrecomputedOutput`, `EventMarker`, array type aliases and format constants. |
| `inference/session.py` | `DecoderSession` protocol and `StepOutput`, shared by future replay and ONNX implementations. |
| `playback/interface.py` | `PlaybackController` protocol, `PatchRequest`, `StepResult`, `PlaybackSnapshot`, and `PlaybackMode`. |
| `scene/base.py` | `SceneFrame` and `Scene` protocol shared by RobotArmScene and DroneSwarmScene. |
| `ui/contracts.py` | `EEGFrame`, `EEGPanel`, `TransportBar`, and `StatePanel` protocols. |

The last three modules extend the suggested milestone file list so visualization
and playback payloads have an importable home in their existing packages. The
specification's responsibility boundaries are preserved. `Scene` is expressed as
a structural protocol to avoid requiring a shared GUI-dependent base class.

## DecoderSession

`reset(trial_meta: TrialMetadata) -> None` resets the configured session to absolute
sample zero, with fresh initial state and step counter. This types the original
`reset(trial_meta: dict)` example while preserving the same operation. Session
construction will bind the selected model, trial arrays for replay, and manifest
metadata. Resetting with a different trial requires a newly configured session.

`step(eeg_patch: FloatArray, ocular_patch: FloatArray) -> StepOutput` consumes
exactly `(32,20)` and `(2,20)` float32 arrays in manifest order. Its implicit next
patch index starts at zero after reset. On success it advances by one patch. Both
implementations honor this interface. Replay selects the matching precomputed
rows; ONNX adds the batch axis, applies bindings, and updates all explicit state.

| StepOutput field | Shape or type | Meaning |
| --- | --- | --- |
| `t_index` | `(20,)` int64 | Absolute indices `20*k` through `20*k+19`. |
| `pred_xyz` | `(20,3)` float32 | Dataset `(x,y,z)` in meters. |
| `valid` | `(20,)` bool | Provisional numerical-validity mask, independent of release time. |
| `latency_ms` | finite nonnegative float | Wall-clock duration of this step, excluding queue wait. Replay measures lookup duration. |
| `sigma_xyz` | `(20,3)` float32 or None | Standard deviation in meters, computed from log variance inside the ONNX session. |
| `phase` | float or None | Patch-end phase in `[0,1]`. |
| `phase_class_probs` | `(5,)` float32 or None | Patch-end probabilities in manifest order. |
| `mixture_weights` | `(3,)` float32 or None | Patch-end weights in 165/330/660 g order. |
| `amplitude` | `(3,)` float32 or None | Patch-end `(x,y,z)` amplitudes, provisionally meters. |

Making both phase and sigma optional resolves the conflict between the original
mandatory-field example and the stated support for models without those heads.
Unsupported outputs are `None`, and unavailable supported outputs use NaNs as
specified in [data-contract.md](data-contract.md). A failed decoder call pauses
playback and requires reset, since partial state updates cannot safely be retried.

```python
import numpy as np
from trajdemo.inference.session import StepOutput

# Completed patch k=10, covering [200,220), without auxiliary heads.
output = StepOutput(
    t_index=np.arange(200, 220, dtype=np.int64),
    pred_xyz=np.zeros((20, 3), dtype=np.float32),
    valid=np.ones(20, dtype=np.bool_),
    latency_ms=1.5,
)
assert output.phase is None
assert output.sigma_xyz is None
```

## Playback API and signals

The controller protocol has the following proposed public methods. Implementations
validate calls later. Invalid speed or index values raise `ValueError` without
changing state. Operations requiring a trial raise `RuntimeError` before loading.
UI disables conflicting transport actions during seek or an in-flight manual step.

| Public API | Semantics |
| --- | --- |
| `load_trial(trial, model, mode)` | Select a pair, invalidate old results, reset session and cursor to zero, paused. Pair warnings are surfaced before verified use. |
| `play()` | Idempotently resume. At trial end the user uses restart or seek first. |
| `pause()` | Idempotently freeze cursor. An in-flight result may complete and enter the eligible cache. |
| `restart()` | Reset state and cursor to zero in a new generation, paused. |
| `step()` | Pause, then advance to `min((current_sample//20+1)*20,T)` when the required full patch completes. At T it is a no-op. A tail-only step advances to T without a decoder call. |
| `seek(sample_index)` | Accept an integer cursor in `[0,T]`, invalidate old results, reconstruct the complete prefix, and finish paused. |
| `set_speed(speed)` | Select exactly `0.25`, `0.5`, `1.0`, `2.0`, or `4.0`. Speed scales the playback clock, leaving input content and patch order unchanged. |
| `snapshot` | Latest authoritative `PlaybackSnapshot`, including generation, selected ids/mode, cursor, T, completed prefix, speed, and playing/seeking/lagging flags. |
| `accept_output(StepResult)` | Accept only the next sequential patch for the active generation, after checking indices and shapes. Discard stale generations. Duplicate or out-of-order active results pause the pipeline with an error. |

Proposed future Qt signal names and payloads are fixed here for UI integration.
They are documentation contracts, without Qt signal declarations in this milestone.

| Signal | Payload | Emission semantics |
| --- | --- | --- |
| `patch_ready` | `PatchRequest(generation, patch_index)` | Once for each required complete patch when the cursor reaches its exclusive end. The patch index preserves the spec's `patch_ready(k)` concept; the envelope adds reset safety. |
| `position_changed` | `PlaybackSnapshot` | On cursor changes, including a completed seek. At most once per render tick during continuous playback. |
| `state_changed` | `PlaybackSnapshot` | After trial/model/mode, speed, playing, seeking, lagging, or inference-prefix changes. |
| `output_ready` | `StepResult` | Once an accepted step is display-eligible. During seek, old visualization is suspended and only the reconstructed prefix is exposed after completion. |
| `trial_finished` | generation integer | Once at cursor T after all complete patches have finished. A new generation permits a new finish emission. |
| `error_occurred` | generation integer and message string | Current-generation load/step/contract failure, with playback paused. |

`InferenceWorker.step_done(StepResult)` connects to `accept_output`. The worker's
future `step_failed(generation, message)` connects to an integration error handler
that pauses and invalidates the failed session. Paused completion does not advance
the cursor. A scene toggle leaves the controller and decoder state intact.

**Sequential and concurrent behavior.** Initially allow one in-flight patch per
session. A large elapsed render interval must walk through crossed boundaries in
order. At a pending boundary, hold the cursor, set `lagging`, and resume only after
completion. No timer tick can skip an inference patch. Switching trial/model/mode,
restart, and every seek create a monotonically increasing generation. The worker
finishes or cancels an old job before resetting its session for the new generation.
Old callbacks never update the new state. A frontend request during seek may
replace that seek with a new generation. All core state mutation stays on the
controller's owning thread.

After a seek, reset panel history and publish the reconstructed eligible steps in
order under the new generation, then its final snapshot. These historical steps
must not advance the cursor or replay scene animation. The integration adapter
sets the scene from the final eligible target. It filters any NaN scalar or vector
auxiliaries to `None` for SceneFrame and hides unavailable StatePanel values.

### TransportBar user requests

| Future UI signal | Payload | Receiver |
| --- | --- | --- |
| `play_requested`, `pause_requested`, `restart_requested`, `step_requested` | none | Corresponding controller method. |
| `seek_requested` | integer sample cursor in `[0,T]` | `seek`. |
| `speed_requested` | float multiplier | `set_speed`. |
| `trial_requested`, `model_requested` | manifest id string | Main-window adapter, which configures a session and calls `load_trial`. |
| `mode_requested` | `"live"` or `"replay"` | Main-window adapter, resetting the selected session. |
| `scene_requested` | `"robot_arm"` or `"drone_swarm"` | Scene adapter only. |

Bundle selection, channel selection, and scene options remain UI-owned requests.
`TransportBar.set_bundle(metadata)` populates choices. `update(snapshot)` reflects
the controller and must avoid emitting new requests merely from programmatic updates.

## Visualization inputs

| Component | Receives | State ownership |
| --- | --- | --- |
| `EEGPanel.update(EEGFrame)` | Selected `eeg_display (C,N)` in uV, names in row order, `ocular_model (2,N)`, ocular names/units, slice indices, fs, cursor, reached markers, optional active patch interval. | Adapter selects data views; panel owns layout, visible channel choices, and plot styling. It requests selection changes. |
| `TransportBar` | `BundleMetadata` then `PlaybackSnapshot`. | Controller owns transport state; UI owns interaction widgets. |
| `Scene.update(SceneFrame)` | One dataset-coordinate target, `(3,)` true position, optional `(3,)` prediction and sigma, optional phase/probabilities, reached events, and the target's sample index. | Adapter owns time eligibility; scene owns geometry, trails, camera, and animation. |
| `RobotArmScene` | The same `SceneFrame` or `set_target` arguments. | Scene owns IK and object animation. |
| `DroneSwarmScene` | The same `SceneFrame` or `set_target` arguments. | Scene owns formation and dynamics. |
| `StatePanel` | `set_bundle(BundleMetadata)` supplies source, sample rate, and decoder labels. `update(trial, snapshot, frame)` uses the same eligible `SceneFrame` as the 3D view. | The dashboard replaces all displayed values on every refresh. Held trajectory samples are labeled separately from the playback cursor. |

**Provisional EEG slices.** `EEGFrame` uses `[start_sample,stop_sample)` with
`N=stop_sample-start_sample` and `stop_sample <= current_sample <= T`. The cursor
is an exclusive consumption boundary. At cursor zero the window is empty. Channel
names match selected rows, without an inferred electrode order. Normalized ocular
signals are explicitly labeled ocular proxies in `ocular_units`, rather than uV.
The spec's desired pre-normalization ocular display requires either a future
`ocular_display` extension or a separately agreed derivation from display EEG.
`active_patch=(start,end)` can highlight the known current patch interval, but
does not expose unreached EEG values or future event markers.

**Provisional scene adapters.** Both `update(frame)` and
`set_target(true_xyz, pred_xyz, sigma, phase, events, *, sample_index,
phase_class_probs=None)` describe the same update. Jonathan implements one shared
delegation path so they behave identically. `build(plotter)` receives the
caller-owned PyVista plotter, typed as `object` here to keep core imports light.
`reset()` clears scene-local state. `set_options(**opts)` preserves the technical
concept's keyword options. Shared configuration supplies phase-class labels and
coordinate mapping from bundle metadata before scene construction.

**Spec coordinate ownership, with provisional API boundary.** Stored positions
and SceneFrame vectors are in dataset meters. The shared scene adapter/config owns
one dataset-to-scene matrix and scale used by both scenes. Jonathan implements
that shared transform at the scene boundary, without modifying loader/session
arrays. Ground truth, prediction, and uncertainty all use that mapping. Axis
permutations and sign flips permute sigma and apply the absolute scale. General
rotations require transforming the diagonal covariance, since a three-element
sigma vector cannot represent a full rotated covariance. Confirm scene convention
and transform before using real data. No research axes are assumed by this API.

**StatePanel metrics.** The main-window adapter may compute running Pearson values
from paired `true_xyz` and eligible valid predictions within the scoring interval,
then call the future `set_metrics(pearson_xyz, mean_latency_ms, max_latency_ms)`.
This optional method is documented for later work, outside the minimal typed
protocol. Undefined correlations (too few points or zero variance) are unavailable.
The display label remains `running, this trial only`. Compare mode will use one
session and one result stream per model, synchronized to the slowest eligible
prefix. Its multi-model UI envelope is deferred until that optional feature.

## Synchronization, availability, and causality

**Provisional common clock.** Cursor `q=current_sample` is the number of samples
consumed, an integer in `[0,T]`. Data indices remain `[0,T)`. At q=20, input indices
0 through 19 have been consumed. T is an end sentinel and must never index an
array. Rendering can use a fractional local cursor for smooth motion, with the
same eligibility rules as its floored integer boundary.

**Spec ordered processing, provisional release rule.** Patch `k` is issued only
after input through `20*k+19` has been consumed. Its release boundary is
`20*(k+1)`. A prediction at data index j is eligible only when its validity mask is
true, its complete patch has finished, and `20*(j//20+1) <= q`. `inference_end`
records the exclusive end of completed sequential processing and never exceeds q
outside a suspended seek. Numerical validity does not bypass these conditions.
Replayed data follows identical eligibility rules even though the full NPZ is in
memory. Patch-end auxiliaries become visible only at their release boundary.

**Provisional visual alignment.** Between patch completions, scene targets hold
the latest eligible patch-end sample `inference_end-1`, pairing true and predicted
coordinates at that same index. EEG can advance within the next patch, so the UI
can report target age from cursor minus the target sample. At q=0, reset the scene
without indexing data. Before a valid result, display ground truth at q-1 with
`pred_xyz=None` when q>0. An invalid endpoint or incomplete tail uses current
ground truth with no prediction. Never silently pair an old prediction with
current ground truth. A delayed target can be held only with its original index.
Scenes may interpolate animation between already released targets. This affects
rendering only, without producing new model samples or metrics.

**Spec goal and research confirmation.** The technical concept requests
sample-level causality, but a 20-sample patch can expose later samples within that
patch to its earlier outputs. This API guarantees conservative patch release
timing. It does not establish sample-level model causality. Initially synthetic
contracts declare `causality="patch"`. Research must verify a real model's declared
guarantee. A sample-causality test perturbs inputs after j and checks predictions
through j. A patch-causality test perturbs only later patches and checks completed
earlier patches. These are distinct future acceptance tests. Re-centering using
ground-truth onset is offline metadata and also requires clear interpretation in
any broader end-to-end causality claim.

**Spec reset-and-replay seek, provisional rounding.** Seeking to cursor q pauses
display and starts a new generation. Live mode resets and processes patches
`0 .. q//20-1` sequentially without rendering. It does not process the patch
containing q before its end. At q=237, process 11 patches, ending at sample 219,
set `inference_end=220`, place the EEG cursor at 237, and resume paused. Replay
may index directly but exposes the same prefix. On the next crossing at 240,
process patch 11. Seek-to-T handles only `T//20` complete patches. Warm-up is
always processed from zero and excluded from scoring. A future implementation
must test seek equivalence and stale callback handling.

### Example handoff to Jonathan

```python
from trajdemo.scene.base import SceneFrame
from trajdemo.ui.contracts import EEGFrame

# After output k=10 has completed, with controller cursor q=220.
# metadata, trial and output come from the core; this example is adapter code.
def make_frames(metadata, trial, output):
    q = 220
    eeg = EEGFrame(
        start_sample=0, stop_sample=q, current_sample=q, fs=metadata.fs,
        channels=metadata.channels, ocular_channels=metadata.ocular_channels,
        ocular_units=metadata.units["ocular_model"],
        eeg_display=trial.eeg_display[:, :q],
        ocular_model=trial.ocular_model[:, :q],
        events=tuple(event for event in trial.events if event.sample < q),
    )
    scene = SceneFrame(
        sample_index=219, true_xyz=trial.true_xyz[219],
        pred_xyz=output.pred_xyz[-1] if output.valid[-1] else None,
        events=eeg.events,
    )
    return eeg, scene
```

In production the adapter also supplies available sigma, phase, and class
probabilities. Panels receive data objects. They never import ONNX Runtime,
instantiate decoders, or inspect research model state tensors.
