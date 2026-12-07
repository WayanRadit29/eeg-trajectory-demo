"""Deterministic, GUI-independent playback of a recorded replay trial."""

import math
from collections.abc import Callable

import numpy as np

from trajdemo.bundle.schema import FS, PATCH_SAMPLES, ModelMetadata, TrialData
from trajdemo.inference.replay_session import ReplayDecoderSession
from trajdemo.inference.session import StepOutput
from trajdemo.playback.interface import PatchRequest, PlaybackMode, PlaybackSnapshot, StepResult

SUPPORTED_SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0)


class PlaybackController:
    """Drive playback with advance(seconds) on the controller's owning thread.

    Replay completes immediately by default. An optional dispatch callback receives
    each normal patch exactly once and may defer decode_patch/accept_output to a
    later turn on that thread. Seek reconstructs the replay prefix synchronously.
    """

    def __init__(self, dispatch: Callable[[PatchRequest], None] | None = None) -> None:
        self._dispatch = dispatch
        self._trial: TrialData | None = None
        self._model_id = ""
        self._session: ReplayDecoderSession | None = None
        self._generation = 0
        self._speed = 1.0
        self._reset_position()

    def _reset_position(self) -> None:
        self._cursor = 0
        self._fraction = 0.0
        self._playing = False
        self._seeking = False
        self._failed = False
        self._pending: PatchRequest | None = None
        self._decoded: StepResult | None = None
        self._outputs: list[StepOutput] = []

    @property
    def trial(self) -> TrialData:
        if self._trial is None:
            raise RuntimeError("Load a trial first")
        return self._trial

    @property
    def snapshot(self) -> PlaybackSnapshot:
        return PlaybackSnapshot(
            generation=self._generation, trial_id=self.trial.meta.id, model_id=self._model_id,
            mode="replay", current_sample=self._cursor, total_samples=len(self.trial.true_xyz),
            inference_end=len(self._outputs) * PATCH_SAMPLES, speed=self._speed,
            playing=self._playing, seeking=self._seeking,
            lagging=self._pending is not None and not self._seeking,
        )

    @property
    def pending_patch(self) -> PatchRequest | None:
        return self._pending

    @property
    def finished(self) -> bool:
        return self._cursor == len(self.trial.true_xyz) and self._pending is None and not self._failed

    def outputs_since(self, patch_index: int = 0) -> tuple[StepOutput, ...]:
        """Read the current generation's eligible patch history in dispatch order."""
        if patch_index < 0:
            raise ValueError("patch_index must be nonnegative")
        return tuple(self._outputs[patch_index:])

    def load_trial(self, trial: TrialData, model: ModelMetadata, mode: PlaybackMode) -> None:
        if mode != "replay":
            raise ValueError("Only replay mode is available")
        if not model.trained_fold == trial.meta.fold_test_subject == trial.meta.subject:
            raise ValueError(f"LOSO mismatch for model {model.id!r} and trial {trial.meta.id!r}")
        session = ReplayDecoderSession(trial, model.id)
        self._trial, self._model_id, self._session = trial, model.id, session
        self.restart()

    def restart(self) -> None:
        trial = self.trial
        assert self._session is not None
        self._session.reset(trial.meta)
        self._generation += 1
        self._reset_position()

    def _require_usable(self) -> None:
        _ = self.trial
        if self._failed:
            raise RuntimeError("Playback failed. Restart or seek to reset the session.")

    def play(self) -> None:
        self._require_usable()
        self._playing = not self.finished

    def pause(self) -> None:
        _ = self.trial
        self._playing = False

    def set_speed(self, speed: float) -> None:
        if isinstance(speed, bool) or speed not in SUPPORTED_SPEEDS:
            raise ValueError(f"speed must be one of {SUPPORTED_SPEEDS}")
        self._speed = float(speed)

    def _next_boundary(self) -> int:
        return min((len(self._outputs) + 1) * PATCH_SAMPLES, len(self.trial.true_xyz))

    def _fail(self) -> None:
        self._playing = False
        self._failed = True
        self._pending = None
        self._decoded = None

    def _advance_to(self, target: int) -> None:
        while self._cursor < target and self._pending is None:
            boundary = self._next_boundary()
            self._cursor = min(target, boundary)
            if self._cursor == boundary == (len(self._outputs) + 1) * PATCH_SAMPLES:
                request = PatchRequest(generation=self._generation, patch_index=len(self._outputs))
                self._pending = request
                try:
                    if self._dispatch is None or self._seeking:
                        result = self.decode_patch(request)
                        assert result is not None
                        self.accept_output(result)
                    else:
                        self._dispatch(request)
                except Exception:
                    self._fail()
                    raise
        if self.finished:
            self._playing = False

    def advance(self, elapsed_seconds: float) -> None:
        """Advance by caller-supplied elapsed time. Time spent blocked is dropped."""
        self._require_usable()
        if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
            raise ValueError("elapsed_seconds must be finite and nonnegative")
        if not self._playing or self._pending is not None:
            return
        remaining = len(self.trial.true_xyz) - self._cursor
        advance = min(self._fraction + elapsed_seconds * FS * self._speed, remaining)
        whole_samples = math.floor(advance + 1e-9)
        self._advance_to(self._cursor + whole_samples)
        self._fraction = 0.0 if self._pending or self.finished else max(0.0, advance - whole_samples)

    def step(self) -> None:
        self._require_usable()
        self.pause()
        self._fraction = 0.0
        if self._pending is None and not self.finished:
            self._advance_to(self._next_boundary())

    def seek(self, sample_index: int) -> None:
        if type(sample_index) is not int or not 0 <= sample_index <= len(self.trial.true_xyz):
            raise ValueError("sample_index must be an integer in [0,T]")
        self.restart()
        self._seeking = True
        try:
            self._advance_to(sample_index)
        finally:
            self._seeking = False

    def decode_patch(self, request: PatchRequest) -> StepResult | None:
        """Run the configured replay lookup for an active request, idempotently."""
        if request.generation != self._generation:
            return None
        if request != self._pending:
            self._fail()
            raise ValueError("Patch request is not the active pending patch")
        if self._decoded is None:
            start = request.patch_index * PATCH_SAMPLES
            end = start + PATCH_SAMPLES
            assert self._session is not None
            try:
                output = self._session.step(self.trial.eeg_model[:, start:end], self.trial.ocular_model[:, start:end])
            except Exception:
                self._fail()
                raise
            self._decoded = StepResult(generation=request.generation, output=output)
        return self._decoded

    def accept_output(self, result: StepResult) -> None:
        """Publish one completed patch. Ignore callbacks from older generations."""
        if result.generation != self._generation:
            return
        output = result.output
        start = len(self._outputs) * PATCH_SAMPLES
        arrays = (
            (output.t_index, (PATCH_SAMPLES,), np.int64),
            (output.pred_xyz, (PATCH_SAMPLES, 3), np.float32),
            (output.valid, (PATCH_SAMPLES,), np.bool_),
        )
        optional = ((output.sigma_xyz, (PATCH_SAMPLES, 3)), (output.phase_class_probs, (5,)),
                    (output.mixture_weights, (3,)), (output.amplitude, (3,)))
        if (self._pending is None or self._decoded is None
                or any(not isinstance(array, np.ndarray) or array.shape != shape or array.dtype != dtype
                       for array, shape, dtype in arrays)
                or any(array is not None and (not isinstance(array, np.ndarray)
                                              or array.shape != shape or array.dtype != np.float32)
                       for array, shape in optional)
                or not np.array_equal(output.t_index, np.arange(start, start + PATCH_SAMPLES))):
            self._fail()
            raise ValueError("Unexpected or malformed output for the active replay patch")
        self._outputs.append(output)
        self._pending = None
        self._decoded = None
        if self.finished:
            self._playing = False
