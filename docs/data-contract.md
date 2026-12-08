# Provisional bundle data contract

Milestone 1A, proposed bundle version `1.0`. The primary reference is
`demo-app-technical-concept.md`, sections 6, 7, 9, 10, 11, and 12, supplied with
the project brief. This contract awaits research-team and visualization review.

Rules marked **Spec** come from the technical concept. Rules marked **Provisional**
resolve details for development. **Confirm** identifies an open research decision.
The Python declarations describe these rules but perform no runtime validation.

The [research replay extension](research-replay.md) covers the corrected research
archive. It retains M1A cursor and patch timing, with additional provenance,
cropped source history, and replay-only model metadata.

## Files and ownership

```text
demo_bundle/
├── manifest.json
├── trials/
│   └── <trial_id>.npz
└── models/
    ├── <model_id>.onnx
    └── <model_id>.state_init.npz
```

**Spec.** Research exports the bundle. `manifest.json` describes trial selection,
units, channels, model signatures, and provenance. Each trial NPZ contains aligned
preprocessed EEG, positions, events, and available replay predictions. ONNX files
contain model computation with explicit state. State initialization NPZ files
contain initial state tensors and are optional when zeros are explicitly declared.
The future demo loader reads these files. Model internals remain private to research.

**Provisional mode availability.** Replay can operate from precomputed arrays
without opening a model file. A replay-only development export may omit the
physical ONNX/state files while retaining their intended paths and signatures in
metadata. A future loader reports capabilities per trial/model pair and checks
ONNX/state file presence when live mode is requested. Missing replay arrays
disable replay for that pair. No mode silently substitutes another mode.

**Provisional.** Paths are relative to the bundle root, use `/`, and resolve within
that root. Absolute paths, `..`, and symlink escapes are rejected by the future
loader. Trial and model ids use `[A-Za-z0-9_-]+` and must be unique within their
respective lists. All NPZ arrays are numeric, boolean, or fixed-width Unicode,
compatible with `numpy.load(path, allow_pickle=False)`.

## Manifest

All fields below are required unless the requirement column says otherwise.
JSON lists become tuples and nested objects become mappings in the Python objects.

| Field | Type and requirement | Meaning and status |
| --- | --- | --- |
| `bundle_version` | string, `"1.0"` | Spec version example. Provisional supported contract id. Unknown versions require an explicit migration. |
| `created_from_commit` | string | Spec research provenance. Provisional real exports use the full research Git SHA. Synthetic fixtures use `"synthetic"`. |
| `synthetic` | optional boolean, default false | Provisional explicit synthetic provenance marker. True pairs with `created_from_commit="synthetic"`. |
| `fs` | integer, 100 | Spec samples per second for every time-aligned array. |
| `patch_samples` | integer, 20 | Spec 0.2 seconds of input per step. |
| `history_patches` | integer, 10 | Spec maximum model history. Confirm whether the current patch counts toward this limit. |
| `channels` | 32 unique strings | Spec row order for both EEG arrays. Confirm exact names and order. |
| `ocular_channels` | 2 strings, `["VEOG","HEOG"]` | Spec ocular row order. |
| `units` | object of strings | Spec `eeg_display="uV"`, `eeg_model="z-score"`, `position="m"`. Provisional required `ocular_model="z-score"`, subject to preprocessing confirmation. |
| `axes` | object with `x`, `y`, `z` strings | Spec physical direction of each stored coordinate. Confirm handedness, positive directions, and which axis is up. |
| `events` | list of unique strings | Spec canonical names `led_on`, `onset`, `first_touch`, `liftoff`, `replace`, `hand_stop`. Confirm exact annotations. |
| `phase_classes` | 5 unique strings | Spec order `pre_onset`, `reach`, `load`, `lift_hold`, `release_return`. Confirm trained auxiliary-head ordering. |
| `trials` | list of trial entries | Spec available trials. Provisional at least one trial in an executable bundle. |
| `models` | list of model entries | Spec available models. Provisional at least one model in an executable bundle. |

**Confirm.** The example channel list in the technical concept contains `...`.
It establishes neither a complete channel order nor an authoritative axis mapping.
Real exports must supply complete, confirmed values. The example below uses
explicitly synthetic channel names and axes, suitable only for future fixtures.

### Trial entries

| Field | Type and requirement | Meaning |
| --- | --- | --- |
| `id` | required string | Spec trial identifier. |
| `file` | required string | Spec path such as `trials/P7_lift012.npz`. |
| `subject` | required string | Spec subject identity. |
| `weight_g` | required integer | Spec object weight, one of 165, 330, or 660. |
| `tag` | optional string or null | Spec descriptive selection note. |
| `fold_test_subject` | required string | Spec held-out LOSO subject for this trial. Provisional must equal `subject`. |

### Model entries

| Field | Type and requirement | Meaning |
| --- | --- | --- |
| `id`, `label` | required strings | Spec machine id and UI name. |
| `format`, `file` | required strings | Spec `format="onnx"` and model path. The optional TorchScript fallback awaits a separate contract. |
| `inputs`, `outputs` | required objects mapping actual tensor names to integer shape lists | Spec explicit tensor signatures. Provisional positive, fixed dimensions for version 1.0, including batch size 1. |
| `input_dtypes`, `output_dtypes` | required objects mapping the same names to dtype strings | Provisional NumPy dtype names, for example `float32`, `int64`, or `bool`. Every declared tensor has a dtype. |
| `input_bindings` | required object | Provisional semantic role to actual name mapping for `eeg_patch` and `ocular_patch`. |
| `output_bindings` | required object | Provisional semantic role to actual name mapping, requiring `pred_xyz`; optional roles listed below. |
| `state_map` | required object, may be empty | Spec actual output state name to next input state name. |
| `state_init` | required path string or null | Spec state NPZ when used. Provisional explicit null when using zeros or a stateless model. |
| `state_init_mode` | required `"npz"` or `"zeros"` | Provisional makes initialization explicit. Missing state files never imply zero initialization. |
| `trained_fold` | required string | Spec LOSO held-out subject identity, despite the historical name. Confirm exporter meaning. |
| `causality` | required `"patch"` or `"sample"` | Provisional declared guarantee. `sample` requires research verification. Unknown real-model causality blocks a causality claim. |

This extension preserves the original `inputs` and `outputs` shape maps. Bindings
permit arbitrary ONNX names without putting model-specific names into UI code.
All non-state input tensors must be bound. All non-state output tensors must be
bound to a recognized role. Exporters wrap other model-specific inputs internally.

### Illustrative manifest

**Provisional synthetic example.** The 32 `SYN` labels and right-handed synthetic
axes demonstrate a complete document. The state tensor here is a scalar counter
example, not a commitment about the research architecture. No files are generated
by this document.

```json
{
  "bundle_version": "1.0",
  "created_from_commit": "synthetic",
  "synthetic": true,
  "fs": 100,
  "patch_samples": 20,
  "history_patches": 10,
  "channels": [
    "SYN01", "SYN02", "SYN03", "SYN04", "SYN05", "SYN06", "SYN07", "SYN08",
    "SYN09", "SYN10", "SYN11", "SYN12", "SYN13", "SYN14", "SYN15", "SYN16",
    "SYN17", "SYN18", "SYN19", "SYN20", "SYN21", "SYN22", "SYN23", "SYN24",
    "SYN25", "SYN26", "SYN27", "SYN28", "SYN29", "SYN30", "SYN31", "SYN32"
  ],
  "ocular_channels": ["VEOG", "HEOG"],
  "units": {"eeg_display": "uV", "eeg_model": "z-score", "ocular_model": "z-score", "position": "m"},
  "axes": {"x": "synthetic right", "y": "synthetic forward", "z": "synthetic up"},
  "events": ["led_on", "onset", "first_touch", "liftoff", "replace", "hand_stop"],
  "phase_classes": ["pre_onset", "reach", "load", "lift_hold", "release_return"],
  "trials": [
    {"id": "synthetic_trial", "file": "trials/synthetic_trial.npz", "subject": "SYN",
     "weight_g": 330, "tag": "synthetic", "fold_test_subject": "SYN"}
  ],
  "models": [
    {"id": "synthetic_model", "label": "Synthetic signature", "format": "onnx",
     "file": "models/synthetic_model.onnx", "trained_fold": "SYN", "causality": "patch",
     "inputs": {"eeg": [1,32,20], "eyes": [1,2,20], "state_in_count": [1]},
     "outputs": {"position": [1,20,3], "state_out_count": [1]},
     "input_dtypes": {"eeg": "float32", "eyes": "float32", "state_in_count": "int64"},
     "output_dtypes": {"position": "float32", "state_out_count": "int64"},
     "input_bindings": {"eeg_patch": "eeg", "ocular_patch": "eyes"},
     "output_bindings": {"pred_xyz": "position"},
     "state_map": {"state_out_count": "state_in_count"},
     "state_init_mode": "zeros", "state_init": null}
  ]
}
```

## Trial NPZ arrays

Nominal event meanings follow the specification's trial flow. Their exact
annotation thresholds and ordering still require research confirmation.

| Event | Meaning |
| --- | --- |
| `led_on` | Visual cue turns on. |
| `onset` | Kinematic movement begins; trajectory coordinates are re-centered here. |
| `first_touch` | Hand first contacts the object. |
| `liftoff` | Object leaves its support. |
| `replace` | Object returns to its support. |
| `hand_stop` | Hand movement ends. |

**Provisional indexing.** `T` includes history before LED and scoring. Every column
or row with time axis `T` uses zero-based trial sample `j`, timestamp `j / fs`
seconds from trial start. Event times use the same origin. `K = T // 20` counts
complete patches. Patch `k` contains `[20*k, 20*(k+1))`; it becomes available only
after all 20 input samples have been consumed and its inference has finished.

| NPZ key | dtype | Shape | Requirement and meaning |
| --- | --- | --- | --- |
| `eeg_model` | float32 | `(32, T)` | Spec required, research-filtered, CAR, per-subject z-score. |
| `ocular_model` | float32 | `(2, T)` | Spec required, VEOG/HEOG. Confirm normalization and statistics. |
| `eeg_display` | float32 | `(32, T)` | Spec required, CAR EEG in microvolts before z-score. |
| `true_xyz` | float32 | `(T, 3)` | Spec required, `(x,y,z)` meters, re-centered at kinematic onset. |
| `events` | structured `[("name","<U64"),("sample","<i8")]` | `(E,)` | Provisional required, may have zero rows. See serialization below. |
| `score_start` | int64 | `()` | Spec boundary, provisional inclusive. |
| `score_end` | int64 | `()` | Spec boundary, provisional exclusive. |
| `warmup_end` | int64 | `()` | Provisional required exclusive end of the unscored initial history. Initially 200 samples. |
| `pred_<model_id>` | float32 | `(T, 3)` | Spec precomputed positions. Required for a replay-capable model/trial pair, otherwise absent. |
| `valid_<model_id>` | bool | `(T,)` | Provisional required with `pred_<model_id>`. Valid numerical prediction rows. |
| `sigma_<model_id>` | float32 | `(T, 3)` | Spec optional uncertainty, provisional standard deviation in meters. |
| `phase_<model_id>` | float32 | `(K,)` | Provisional optional patch-end phase, in `[0,1]`, nondecreasing for a phase-producing model. |
| `phase_class_probs_<model_id>` | float32 | `(K, 5)` | Provisional optional patch-end probabilities, in manifest class order. |
| `mixture_weights_<model_id>` | float32 | `(K, 3)` | Provisional optional patch-end weights in 165/330/660 g order. |
| `amplitude_<model_id>` | float32 | `(K, 3)` | Provisional optional patch-end amplitudes in `(x,y,z)` order, meters. Confirm research amplitude definition. |

Array shapes above also appear in `PrecomputedOutput` and `TrialData` docstrings.
The future loader removes the NPZ suffix conventions and creates
`trial.predictions[model_id]`. An absent model id makes replay unavailable for that
pair while leaving live inference possible. A whole optional key is absent when
the capability is absent, mapping to Python `None`. Avoid object arrays and arrays
containing Python `None`.

For a replay-capable pair, optional keys match the model's `output_bindings`.
For example, declared `log_var` requires `sigma_<model_id>`. A declared capability
whose values are unavailable uses NaNs, preserving the distinction from an
unsupported capability. Sessions preserve that distinction in their optional fields.

**Provisional validity.** Input EEG, ocular data, display EEG, and ground truth must
be finite. Bad input trials require research-side handling before export. A true
prediction mask requires three finite coordinates. False mask rows use three NaNs
in `pred` and, when present, `sigma`. Valid sigma is finite and nonnegative.
Declared patch auxiliaries are either fully finite for a patch or all NaN when
unavailable. Probability and mixture rows are nonnegative and sum to one within
`1e-5`. A partially finite auxiliary row is invalid. Consumers hide unavailable
fields, break plotted lines across gaps, and exclude invalid rows from metrics.
Zero coordinates are valid predictions and never act as missing-value sentinels.
Validity describes numerical availability, independently of display release time.
When sigma is declared, a true validity row also requires finite nonnegative sigma.
Patch auxiliary availability is independent of the sample prediction mask.

**Provisional history and scoring.** Process all complete patches starting at zero,
including warm-up. For initial development, `warmup_end = 10*20 = 200` and
`0 <= warmup_end <= score_start < score_end <= 20*K <= T`. Warm-up coordinates
can be inspected when valid, but are excluded from scoring. Nominal scoring is
`score_start = onset - 50`, `score_end = hand_stop + 1`, so hand-stop is included.
Research must confirm rounding, trial trimming, initial context, and inclusivity.
Exports must supply enough prehistory to satisfy these boundaries. Insufficient
history or scoring that extends into an incomplete patch requires re-export or
an agreed revision, rather than silent clipping. No additional 200-sample buffer
is prepended by the demo. `history_patches` also describes internal model context;
the exact rolling-window semantics need research confirmation.

**Provisional final patch.** Keep all `T` samples. Only `K` complete patches enter
the decoder. For `T % 20 != 0`, remainder prediction rows are NaN and invalid,
without padding or a shortened decoder call. EEG and ground truth can advance
through the tail, with prediction unavailable. Future metrics use only the scoring
interval and valid rows. A live parity comparison uses valid, aligned complete
patch rows and reports how many were excluded.

### Safe event serialization

**Provisional.** Each canonical event occurs at most once per trial. Missing
annotations are omitted, and there are no negative sentinel samples. Rows are
sorted by sample and then manifest event order for simultaneous events. Names
must belong to `manifest.events`, be at most 64 Unicode codepoints, and sample
indices lie in `[0,T)`. An annotation required to establish scoring must be present.
The future loader converts rows to `EventMarker(name=..., sample=...)` objects.

```python
import numpy as np
from trajdemo.bundle.schema import EVENT_DTYPE

events = np.array([("led_on", 200), ("onset", 250), ("hand_stop", 399)], dtype=EVENT_DTYPE)
# In a future exporter, pass this array directly to np.savez, without a dict wrapper.
# In a future loader, use a context manager and keep allow_pickle disabled.
```

For this example, `T=400`, `K=20`, `score_start=200`, `score_end=400`,
`warmup_end=200`. Inputs have 400 time samples. `pred` has 400 rows, while `phase`
has 20 patch-end entries. `phase[12]` belongs to patch `[240,260)` and becomes
display-eligible at cursor 260. Its scalar timestamp is sample 259.

## Explicit-state model export

**Spec.** The primary ONNX roles are `eeg_patch (1,32,20)` and
`ocular_patch (1,2,20)` as float32 inputs, and `pred_xyz (1,20,3)` as float32
output. `DecoderSession.step` receives arrays without the leading batch axis.
The session owns adding/removing that axis. Tensor names come from bindings.

| Optional semantic output role | ONNX float32 shape | Normalized session value |
| --- | --- | --- |
| `log_var` | `(1,20,3)` | `sigma_xyz (20,3)` using `exp(0.5 * log_var)` |
| `phase` | `(1,)` | Python float at patch end |
| `phase_class_probs` | `(1,5)` | `(5,)` probabilities in manifest class order |
| `mixture_weights` | `(1,3)` | `(3,)` weights in 165/330/660 g order |
| `amplitude` | `(1,3)` | `(3,)` amplitudes in meters |

**Provisional.** Optional ONNX roles are declared by their presence in
`output_bindings`; undeclared roles become `None`. Actual output names must appear
in `outputs` and `output_dtypes`. Probabilities must already be probabilities, with
any softmax in the export wrapper. State tensors are all unbound input/output
tensors, paired one-to-one by `state_map`. Each pair has identical shape and dtype.
No state is inferred from a name prefix or research architecture.

**Spec with provisional serialization.** For `state_init_mode="npz"`, load numeric
state tensors from `state_init`, keyed by actual input state names, with exactly
the declared shapes and dtypes. For `"zeros"`, create zeros from those signatures
and require `state_init=null`. A stateless model uses an empty `state_map`, zeros
mode, and null initialization file. Each session receives fresh state on reset.
After a successful step, copy every mapped output state into its next input state.
UI receives normalized outputs only. NaN or invalid normalized predictions never
allow skipping the associated state transition. An execution failure pauses the
pipeline and requires reset before retry, preventing partially updated state reuse.

**Spec.** Replay predictions originate from the same model artifact, initialization,
preprocessing, sample sequence, and reset boundary as live inference over recorded
EEG. Store converted sigma in the trial NPZ. Patch auxiliaries have the same
granularity as the normalized step result. The later live/replay acceptance test
uses maximum absolute position difference `<1e-4` meters. Parity, uncertainty
calibration, and causality have not been tested in Milestone 1A.

### Fold compatibility

**Spec.** A model used for a trial must hold out that subject.
**Provisional interpretation to confirm with research.** Require
`model.trained_fold == trial.fold_test_subject == trial.subject`. The
`trained_fold` field identifies the excluded subject. A mismatch or missing
identity makes the pairing unverified and triggers the future strong UI warning.
It must not enter a verified-demo or parity result. Synthetic examples use `SYN`
consistently but provide no scientific LOSO evidence. Matching metadata alone does
not independently prove training-set exclusion. Research must attest its meaning.

See [interface-contract.md](interface-contract.md) for release timing and
[research-integration-checklist.md](research-integration-checklist.md) for approvals.
