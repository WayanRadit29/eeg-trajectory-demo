"""Provisional bundle 1.0 value objects. Shapes and invariants are in docs/data-contract.md.

These declarations provide typing, without parsing files or validating their contents.
Array ownership belongs to the future loader. Consumers must treat arrays as read-only.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

type FloatArray = NDArray[np.float32]
type IndexArray = NDArray[np.int64]
type ValidArray = NDArray[np.bool_]
type TensorShape = tuple[int, ...]

BUNDLE_VERSION = "1.0"
FS = 100
EEG_CHANNELS = 32
OCULAR_CHANNELS = 2
PATCH_SAMPLES = 20
HISTORY_PATCHES = 10
EVENT_DTYPE = np.dtype([("name", "<U64"), ("sample", "<i8")])


@dataclass(frozen=True, kw_only=True)
class TrialMetadata:
    """One manifest trial entry. fold_test_subject identifies its held-out subject."""

    id: str
    file: str
    subject: str
    weight_g: int
    fold_test_subject: str
    tag: str | None = None
    source_input_offset: int | None = None


@dataclass(frozen=True, kw_only=True)
class ModelMetadata:
    """Opaque ONNX signature. Bindings map semantic roles to actual tensor names.

    trained_fold denotes the held-out subject, despite the historical field name.
    State NPZ keys use input tensor names. state_map maps output names to input names.
    """

    id: str
    label: str
    format: Literal["onnx", "replay"]
    file: str | None
    inputs: Mapping[str, TensorShape]
    outputs: Mapping[str, TensorShape]
    input_dtypes: Mapping[str, str]
    output_dtypes: Mapping[str, str]
    input_bindings: Mapping[str, str]
    output_bindings: Mapping[str, str]
    state_map: Mapping[str, str]
    state_init_mode: Literal["zeros", "npz"]
    state_init: str | None
    trained_fold: str
    causality: Literal["patch", "sample"]
    source_checkpoint: str | None = None


@dataclass(frozen=True, kw_only=True)
class BundleMetadata:
    """Manifest metadata in array-axis order. Research must confirm channels and axes."""

    bundle_version: str
    created_from_commit: str | None
    fs: int
    patch_samples: int
    history_patches: int
    channels: tuple[str, ...]
    ocular_channels: tuple[str, ...]
    units: Mapping[str, str]
    axes: Mapping[str, str]
    events: tuple[str, ...]
    phase_classes: tuple[str, ...]
    trials: tuple[TrialMetadata, ...]
    models: tuple[ModelMetadata, ...]
    synthetic: bool = False
    source_archive_sha256: str | None = None
    source_history_samples: int | None = None


@dataclass(frozen=True, kw_only=True)
class EventMarker:
    """A declared event at a zero-based absolute sample within this trial."""

    name: str
    sample: int


@dataclass(frozen=True, kw_only=True)
class PrecomputedOutput:
    """Replay arrays for one model. Sample arrays use T, patch arrays use K=T//20.

    pred_xyz (T,3), valid (T,), sigma_xyz (T,3), phase (K,),
    phase_class_probs (K,5), mixture_weights (K,3), amplitude (K,3).
    Missing model capabilities are None. Invalid rows are NaN with valid=False.
    """

    pred_xyz: FloatArray
    valid: ValidArray
    sigma_xyz: FloatArray | None = None
    phase: FloatArray | None = None
    phase_class_probs: FloatArray | None = None
    mixture_weights: FloatArray | None = None
    amplitude: FloatArray | None = None
    sample_phase: FloatArray | None = None


@dataclass(frozen=True, kw_only=True)
class TrialData:
    """Loaded arrays aligned at trial sample zero, including pre-scoring history.

    eeg_model (32,T), ocular_model (2,T), eeg_display (32,T), true_xyz (T,3).
    Scoring uses [score_start, score_end). warmup_end is exclusive.
    predictions is keyed by model id and may be empty for live-only bundles.
    """

    meta: TrialMetadata
    eeg_model: FloatArray
    ocular_model: FloatArray
    eeg_display: FloatArray
    true_xyz: FloatArray
    events: tuple[EventMarker, ...]
    score_start: int
    score_end: int
    warmup_end: int
    predictions: Mapping[str, PrecomputedOutput] = field(default_factory=dict)
