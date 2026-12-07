"""Expose a precomputed trial through the existing decoder protocol."""

from time import perf_counter

import numpy as np

from trajdemo.bundle.schema import EEG_CHANNELS, OCULAR_CHANNELS, PATCH_SAMPLES, FloatArray, TrialData, TrialMetadata
from trajdemo.inference.session import StepOutput


class ReplayDecoderSession:
    """Replay one configured trial and model from absolute sample zero."""

    def __init__(self, trial: TrialData, model_id: str) -> None:
        if model_id not in trial.predictions:
            raise ValueError(f"Replay unavailable for {model_id!r} on trial {trial.meta.id!r}")
        self._trial_meta = trial.meta
        self._stored = trial.predictions[model_id]
        self._next_sample = 0

    def reset(self, trial_meta: TrialMetadata) -> None:
        if trial_meta != self._trial_meta:
            raise ValueError("Replay session is configured for a different trial")
        self._next_sample = 0

    def step(self, eeg_patch: FloatArray, ocular_patch: FloatArray) -> StepOutput:
        started = perf_counter()
        for name, array, rows in (("eeg_patch", eeg_patch, EEG_CHANNELS),
                                  ("ocular_patch", ocular_patch, OCULAR_CHANNELS)):
            if array.shape != (rows, PATCH_SAMPLES) or array.dtype != np.float32:
                raise ValueError(f"{name} must be float32 with shape ({rows}, {PATCH_SAMPLES})")
        start = self._next_sample
        end = start + PATCH_SAMPLES
        if end > len(self._stored.pred_xyz):
            raise EOFError("No complete replay patch remains")
        indices = np.arange(start, end, dtype=np.int64)
        indices.setflags(write=False)
        patch = start // PATCH_SAMPLES
        stored = self._stored
        sigma = None if stored.sigma_xyz is None else stored.sigma_xyz[start:end]
        phase = None if stored.phase is None else float(stored.phase[patch])
        optional = {}
        for field in ("phase_class_probs", "mixture_weights", "amplitude"):
            values = getattr(stored, field)
            optional[field] = None if values is None else values[patch]
        output = StepOutput(
            t_index=indices, pred_xyz=stored.pred_xyz[start:end], valid=stored.valid[start:end],
            latency_ms=(perf_counter() - started) * 1000, sigma_xyz=sigma, phase=phase, **optional,
        )
        self._next_sample = end
        return output
