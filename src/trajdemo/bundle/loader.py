"""Load M1A manifests and replay trials without opening model artifacts."""

import json
import re
from pathlib import Path, PureWindowsPath
from types import MappingProxyType
from zipfile import BadZipFile

import numpy as np
from numpy.lib.npyio import NpzFile

from trajdemo.bundle.schema import (
    BUNDLE_VERSION, EEG_CHANNELS, EVENT_DTYPE, FS, HISTORY_PATCHES,
    OCULAR_CHANNELS, PATCH_SAMPLES, BundleMetadata, EventMarker,
    ModelMetadata, PrecomputedOutput, TrialData, TrialMetadata,
)

INPUT_SHAPES = {
    "eeg_patch": (1, EEG_CHANNELS, PATCH_SAMPLES),
    "ocular_patch": (1, OCULAR_CHANNELS, PATCH_SAMPLES),
}
OUTPUT_SHAPES = {
    "pred_xyz": (1, PATCH_SAMPLES, 3),
    "log_var": (1, PATCH_SAMPLES, 3),
    "phase": (1,),
    "phase_class_probs": (1, 5),
    "mixture_weights": (1, 3),
    "amplitude": (1, 3),
}
REPLAY_FIELDS = {
    "log_var": ("sigma", "sigma_xyz"),
    "phase": ("phase", "phase"),
    "phase_class_probs": ("phase_class_probs", "phase_class_probs"),
    "mixture_weights": ("mixture_weights", "mixture_weights"),
    "amplitude": ("amplitude", "amplitude"),
}


class BundleError(ValueError):
    """A manifest or trial failed the bundle contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise BundleError(message)


def _object(value: object) -> dict:
    _require(isinstance(value, dict), "expected a JSON object")
    return value


def _json_object(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    _require(len(result) == len(pairs), "duplicate JSON field")
    return result


def _label(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _labels(value: object, field: str, count: int | None = None) -> tuple[str, ...]:
    _require(isinstance(value, list) and all(map(_label, value)), f"{field}: expected a list of names")
    _require(count is None or len(value) == count, f"{field}: expected {count} names")
    _require(len(set(value)) == len(value), f"{field}: names must be unique")
    return tuple(value)


def _text_map(value: object, field: str) -> dict[str, str]:
    mapping = _object(value)
    _require(all(_label(key) and _label(item) for key, item in mapping.items()),
             f"{field}: expected string keys and values")
    return mapping


def _path(root: Path, value: str, suffix: str) -> Path:
    _require(_label(value) and not PureWindowsPath(value).anchor
             and not any(char in '\\:<>"|?*' or ord(char) < 32 for char in value)
             and all(part not in {"", ".", ".."} and part == part.rstrip(" .")
                     and not PureWindowsPath(part).is_reserved()
                     for part in value.split("/")),
             f"unsafe relative path: {value!r}")
    resolved = (root / value).resolve()
    _require(resolved.is_relative_to(root) and resolved.suffix == suffix,
             f"unsafe or invalid {suffix} path: {value!r}")
    return resolved


def _tensor_shapes(value: object, field: str) -> dict:
    shapes = _object(value)
    for name, shape in shapes.items():
        _require(_label(name) and isinstance(shape, list)
                 and all(type(size) is int and size > 0 for size in shape),
                 f"{field}.{name}: expected a static tensor shape")
    return {name: tuple(shape) for name, shape in shapes.items()}


def _signature(shapes, dtypes, bindings, expected, required, field):
    _require(shapes.keys() == dtypes.keys(), f"{field}: dtype names must match tensor names")
    for name, dtype_name in dtypes.items():
        try:
            dtype = np.dtype(dtype_name)
        except (TypeError, ValueError) as exc:
            raise BundleError(f"{field}.{name}: invalid dtype {dtype_name!r}") from exc
        _require(dtype.name == dtype_name and dtype.kind in "biuf",
                 f"{field}.{name}: expected a numeric or boolean NumPy dtype name")
    _require(required <= bindings.keys() <= expected.keys(),
             f"{field}: invalid or missing tensor roles")
    _require(len(set(bindings.values())) == len(bindings), f"{field}: duplicate tensor bindings")
    for role, name in bindings.items():
        _require(shapes.get(name) == expected[role] and dtypes[name] == "float32",
                 f"{field}.{role}: expected float32 {expected[role]}")


def _model(root: Path, entry: object) -> ModelMetadata:
    raw = dict(_object(entry))
    for key in ("inputs", "outputs"):
        raw[key] = MappingProxyType(_tensor_shapes(raw[key], key))
    for key in ("input_dtypes", "output_dtypes", "input_bindings", "output_bindings", "state_map"):
        raw[key] = MappingProxyType(_text_map(raw[key], key))
    model = ModelMetadata(**raw)
    _require(_label(model.label) and _label(model.trained_fold), "model label and trained_fold are required")
    _require(model.causality in ("patch", "sample"), "invalid causality declaration")
    if model.format == "replay":
        _require(model.file is None and model.state_init is None and model.state_init_mode == "zeros"
                 and not any((model.inputs, model.outputs, model.input_dtypes, model.output_dtypes,
                              model.input_bindings, model.state_map)),
                 "replay-only models cannot declare executable tensors or files")
        roles = model.output_bindings
        _require("pred_xyz" in roles and roles.keys() <= {"pred_xyz", "sigma_xyz", "phase"}
                 and all(role == name for role, name in roles.items()),
                 "invalid replay-only output roles")
        if model.source_checkpoint is not None:
            _require(model.source_checkpoint == f"models/loso_{model.trained_fold}.pt",
                     "source_checkpoint does not match the held-out fold")
        return model
    _require(model.format == "onnx" and model.source_checkpoint is None,
             "invalid executable model format or source_checkpoint")
    _path(root, model.file, ".onnx")
    _signature(model.inputs, model.input_dtypes, model.input_bindings, INPUT_SHAPES,
               INPUT_SHAPES.keys(), "inputs")
    _signature(model.outputs, model.output_dtypes, model.output_bindings, OUTPUT_SHAPES,
               {"pred_xyz"}, "outputs")
    state_inputs = model.inputs.keys() - set(model.input_bindings.values())
    state_outputs = model.outputs.keys() - set(model.output_bindings.values())
    _require(model.state_map.keys() == state_outputs
             and set(model.state_map.values()) == state_inputs
             and len(model.state_map) == len(state_inputs),
             "state_map must pair every unbound output and input one-to-one")
    for output, input_name in model.state_map.items():
        _require(model.outputs[output] == model.inputs[input_name]
                 and model.output_dtypes[output] == model.input_dtypes[input_name],
                 f"state_map: incompatible tensors {output!r} and {input_name!r}")
    if model.state_init_mode == "npz":
        _require(bool(state_inputs), "state_init_mode=npz requires state tensors")
        _path(root, model.state_init, ".npz")
    else:
        _require(model.state_init_mode == "zeros" and model.state_init is None,
                 "zero initialization requires state_init_mode=zeros and state_init=null")
    return model


def _trial(root: Path, entry: object) -> TrialMetadata:
    trial = TrialMetadata(**_object(entry))
    _path(root, trial.file, ".npz")
    _require(_label(trial.subject) and trial.fold_test_subject == trial.subject,
             f"trial {trial.id!r}: fold_test_subject must equal subject")
    _require(type(trial.weight_g) is int and trial.weight_g in (165, 330, 660),
             f"trial {trial.id!r}: invalid weight_g")
    _require(trial.tag is None or isinstance(trial.tag, str), f"trial {trial.id!r}: invalid tag")
    return trial


def _entries(root, entries, field, parse):
    _require(isinstance(entries, list) and bool(entries), f"{field}: expected non-empty list")
    parsed = []
    ids = set()
    for index, raw in enumerate(entries):
        try:
            entry_id = _object(raw).get("id")
            _require(isinstance(entry_id, str) and re.fullmatch(r"[A-Za-z0-9_-]+", entry_id)
                     and entry_id not in ids, f"invalid or duplicate id {entry_id!r}")
            parsed.append(parse(root, raw))
            ids.add(entry_id)
        except (KeyError, TypeError, ValueError) as exc:
            raise BundleError(f"{field}[{index}]: {exc}") from exc
    return tuple(parsed)


def _manifest(root: Path, raw: object) -> BundleMetadata:
    raw = dict(_object(raw))
    for key, expected in (("bundle_version", BUNDLE_VERSION), ("fs", FS),
                          ("patch_samples", PATCH_SAMPLES), ("history_patches", HISTORY_PATCHES)):
        _require(type(raw[key]) is type(expected) and raw[key] == expected,
                 f"{key}: expected {expected!r}, got {raw[key]!r}")
    synthetic, commit = raw.get("synthetic", False), raw["created_from_commit"]
    digest = raw.get("source_archive_sha256")
    if digest is not None:
        _require(not synthetic and isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest),
                 "source_archive_sha256 must identify a research ZIP")
    _require(type(synthetic) is bool and
             (commit == "synthetic" if synthetic else
              (commit is None and digest is not None) or
              (isinstance(commit, str) and re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", commit))),
             "created_from_commit must identify a Git SHA, synthetic fixture, or hashed research archive")
    history = raw.get("source_history_samples")
    if history is not None:
        _require(digest is not None and type(history) is int
                 and history == (HISTORY_PATCHES - 1) * PATCH_SAMPLES,
                 "source_history_samples must describe nine preceding patches plus one active patch")
    phase_classes = 0 if history is not None and raw["phase_classes"] == [] else 5
    for key, count in (("channels", EEG_CHANNELS), ("ocular_channels", OCULAR_CHANNELS),
                       ("events", None), ("phase_classes", phase_classes)):
        raw[key] = _labels(raw[key], key, count)
    _require(raw["ocular_channels"] == ("VEOG", "HEOG"), "ocular_channels must be VEOG, HEOG")
    _require("..." not in raw["channels"], "channels must provide actual names")
    _require({"onset", "hand_stop"} <= set(raw["events"]) and all(len(name) <= 64 for name in raw["events"]),
             "events must declare onset and hand_stop, with names at most 64 characters")
    for field in ("units", "axes"):
        raw[field] = MappingProxyType(_text_map(raw[field], field))
    units = {"eeg_display": "uV", "eeg_model": "z-score", "ocular_model": "z-score", "position": "m"}
    _require(all(raw["units"].get(key) == value for key, value in units.items()), "units do not match M1A")
    _require({"x", "y", "z"} <= raw["axes"].keys(), "axes must define x, y, z")
    raw["trials"] = _entries(root, raw["trials"], "trials", _trial)
    raw["models"] = _entries(root, raw["models"], "models", _model)
    for trial in raw["trials"]:
        offset = trial.source_input_offset
        _require((offset is None if history is None else
                  type(offset) is int and offset >= 0 and offset % PATCH_SAMPLES == 0),
                 f"{trial.id}: invalid source_input_offset")
    _require(history is None or all(model.format == "replay" for model in raw["models"]),
             "cropped source history is supported only for replay")
    return BundleMetadata(**raw)


def _array(archive: NpzFile, key: str, dtype, shape: tuple) -> np.ndarray:
    _require(key in archive.files, f"missing array {key!r}")
    try:
        array = archive[key]
    except ValueError as exc:
        raise BundleError(f"{key}: {exc}") from exc
    _require(isinstance(array, np.ndarray) and array.dtype == dtype and array.ndim == len(shape)
             and all(size is None or actual == size for size, actual in zip(shape, array.shape)),
             f"{key}: expected {np.dtype(dtype)} with shape {shape}")
    array.setflags(write=False)
    return array


def _events(archive, manifest, total):
    order = {name: index for index, name in enumerate(manifest.events)}
    events = tuple(EventMarker(name=str(name), sample=int(sample))
                   for name, sample in _array(archive, "events", EVENT_DTYPE, (None,)))
    _require(all(event.name in order and 0 <= event.sample < total for event in events),
             "events: undeclared name or sample outside the trial")
    names = {event.name: event.sample for event in events}
    _require(len(names) == len(events), "events: repeated name")
    _require(list(events) == sorted(events, key=lambda event: (event.sample, order[event.name])),
             "events: expected sample order, then manifest order")
    return events, names


def _prediction_rows(array, valid, key):
    _require(np.isfinite(array[valid]).all() and np.isnan(array[~valid]).all(),
             f"{key}: valid rows must be finite and invalid rows must be all NaN")


def _auxiliary(archive, key, field, patches):
    shape = {"phase": (patches,), "phase_class_probs": (patches, 5),
             "mixture_weights": (patches, 3), "amplitude": (patches, 3)}[field]
    array = _array(archive, key, np.float32, shape)
    rows = array.reshape(patches, -1)
    finite = np.isfinite(rows).all(axis=1)
    _require((finite | np.isnan(rows).all(axis=1)).all(),
             f"{key}: rows must be all finite or all NaN")
    values = array[finite]
    if field == "phase":
        _require(((0 <= values) & (values <= 1)).all() and (np.diff(values) >= 0).all(),
                 f"{key}: phase must be nondecreasing in [0,1]")
    if field in ("phase_class_probs", "mixture_weights"):
        _require((values >= 0).all() and np.allclose(values.sum(axis=1), 1, atol=1e-5, rtol=0),
                 f"{key}: probability rows must be nonnegative and sum to one")
    return array


def _replay(archive, model, trial, total, patches, consumed):
    pred_key, valid_key = f"pred_{model.id}", f"valid_{model.id}"
    if pred_key not in archive.files:
        return None
    _require(model.trained_fold == trial.fold_test_subject,
             f"{model.id}: LOSO mismatch for trial {trial.id!r}")
    pred = _array(archive, pred_key, np.float32, (total, 3))
    valid = _array(archive, valid_key, np.bool_, (total,))
    _require(not valid[patches * PATCH_SAMPLES:].any(), f"{valid_key}: incomplete tail must be invalid")
    _prediction_rows(pred, valid, pred_key)
    consumed.update((pred_key, valid_key))
    auxiliary = {}
    replay_fields = REPLAY_FIELDS
    if model.format == "replay":
        replay_fields = {"sigma_xyz": REPLAY_FIELDS["log_var"], "phase": REPLAY_FIELDS["phase"]}
    for role, (prefix, field) in replay_fields.items():
        if role not in model.output_bindings:
            continue
        key = f"{prefix}_{model.id}"
        if field == "sigma_xyz":
            array = _array(archive, key, np.float32, (total, 3))
            sigma_valid = valid
            if model.format == "replay":
                sigma_valid = valid & ~np.isnan(array).all(axis=1)
            _prediction_rows(array, sigma_valid, key)
            _require((array[sigma_valid] >= 0).all(), f"{key}: sigma must be nonnegative")
        else:
            array = _auxiliary(archive, key, field, patches)
        _require(key not in consumed, f"{key}: ambiguous replay key")
        consumed.add(key)
        auxiliary[field] = array
    if model.format == "replay" and "phase" in model.output_bindings:
        key = f"sample_phase_{model.id}"
        phase = _array(archive, key, np.float32, (total,))
        observed = phase[~np.isnan(phase)]
        _require(np.isnan(phase[~valid]).all() and ((0 <= observed) & (observed <= 1)).all()
                 and (np.diff(observed) >= 0).all(), f"{key}: invalid continuous phase")
        _require(np.array_equal(phase[PATCH_SAMPLES - 1:patches * PATCH_SAMPLES:PATCH_SAMPLES],
                                auxiliary["phase"], equal_nan=True), f"{key}: patch-end phase mismatch")
        consumed.add(key)
        auxiliary["sample_phase"] = phase
    return PrecomputedOutput(pred_xyz=pred, valid=valid, **auxiliary)


def _trial_data(archive: NpzFile, manifest: BundleMetadata, trial: TrialMetadata) -> TrialData:
    true_xyz = _array(archive, "true_xyz", np.float32, (None, 3))
    total = len(true_xyz)
    patches = total // manifest.patch_samples
    arrays = {"true_xyz": true_xyz}
    for key, rows in (("eeg_model", EEG_CHANNELS), ("eeg_display", EEG_CHANNELS),
                      ("ocular_model", OCULAR_CHANNELS)):
        arrays[key] = _array(archive, key, np.float32, (rows, total))
    for key, array in arrays.items():
        _require(np.isfinite(array).all(), f"{key}: trial data must be finite")
    events, indices = _events(archive, manifest, total)
    bounds = {key: int(_array(archive, key, np.int64, ()).item())
              for key in ("warmup_end", "score_start", "score_end")}
    warmup, start, end = (bounds[key] for key in ("warmup_end", "score_start", "score_end"))
    expected_warmup = manifest.history_patches * manifest.patch_samples
    if manifest.source_history_samples is not None:
        expected_warmup = max(0, manifest.source_history_samples - trial.source_input_offset)
    _require(warmup == expected_warmup
             and 0 <= warmup <= start < end <= patches * manifest.patch_samples,
             "warmup_end / score_start / score_end: invalid history or scoring interval")
    _require("onset" in indices and "hand_stop" in indices
             and start == indices["onset"] - manifest.fs // 2 and end == indices["hand_stop"] + 1,
             "score_start / score_end must match onset minus 0.5 s and hand_stop plus one")
    _require(indices["onset"] <= indices["hand_stop"], "events: onset follows hand_stop")
    consumed = {*arrays, *bounds, "events"}
    predictions = {}
    for model in manifest.models:
        prediction = _replay(archive, model, trial, total, patches, consumed)
        if prediction is not None:
            predictions[model.id] = prediction
    unexpected = sorted(set(archive.files) - consumed)
    _require(not unexpected, f"unexpected trial keys (check predictions and output_bindings): {unexpected}")
    return TrialData(meta=trial, events=events, predictions=MappingProxyType(predictions), **arrays, **bounds)


class BundleLoader:
    """Own one successfully loaded manifest and load its selected trials on demand."""

    def __init__(self) -> None:
        self._root: Path | None = None
        self._metadata: BundleMetadata | None = None

    def load_manifest(self, bundle_root: Path) -> BundleMetadata:
        """Validate metadata and paths, including paths reserved for future live mode."""
        try:
            root = Path(bundle_root).resolve()
            path = _path(root, "manifest.json", ".json")
            raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_json_object)
            metadata = _manifest(root, raw)
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            raise BundleError(f"manifest.json: {exc}") from exc
        self._root, self._metadata = root, metadata
        return metadata

    def load_trial(self, trial_id: str) -> TrialData:
        """Load a read-only trial with safe NPZ deserialization and validation."""
        if self._metadata is None or self._root is None:
            raise BundleError("load a manifest before selecting a trial")
        trial = next((entry for entry in self._metadata.trials if entry.id == trial_id), None)
        if trial is None:
            raise BundleError(f"unknown trial id {trial_id!r}")
        try:
            path = _path(self._root, trial.file, ".npz")
            archive = np.load(path, allow_pickle=False)
            _require(isinstance(archive, NpzFile), "expected an NPZ archive")
            with archive:
                _require(len(set(archive.files)) == len(archive.files), "duplicate NPZ keys")
                return _trial_data(archive, self._metadata, trial)
        except (OSError, RuntimeError, EOFError, BadZipFile, ValueError) as exc:
            raise BundleError(f"trial {trial_id!r}: {exc}") from exc
