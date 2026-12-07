"""Build synchronized, Qt-independent payloads from the active replay generation."""

from dataclasses import replace

import numpy as np

from trajdemo.bundle.schema import BundleMetadata
from trajdemo.inference.session import StepOutput
from trajdemo.playback.controller import PlaybackController
from trajdemo.playback.interface import PlaybackSnapshot
from trajdemo.scene.base import SceneFrame
from trajdemo.ui.contracts import EEGFrame


class ReplayPayloadAdapter:
    """Read the controller's cursor and eligible results on its owning thread."""

    def __init__(self, metadata: BundleMetadata, controller: PlaybackController) -> None:
        self._metadata = metadata
        self._controller = controller

    @property
    def snapshot(self) -> PlaybackSnapshot:
        return self._controller.snapshot

    def eeg_frame(self, channels: tuple[str, ...] | None = None, *, window_samples: int | None = None) -> EEGFrame:
        metadata, trial = self._metadata, self._controller.trial
        if window_samples is None:
            window_samples = 5 * metadata.fs
        if type(window_samples) is not int or window_samples <= 0:
            raise ValueError("window_samples must be a positive integer")
        selected = metadata.channels if channels is None else channels
        end = self.snapshot.current_sample
        start = max(0, end - window_samples)
        if channels is None:
            display = trial.eeg_display[:, start:end]
        else:
            rows = [metadata.channels.index(name) for name in selected]
            display = trial.eeg_display[rows, start:end]
            display.setflags(write=False)
        pending = self._controller.pending_patch
        active_patch = None
        if pending is not None:
            first = pending.patch_index * metadata.patch_samples
            active_patch = (first, first + metadata.patch_samples)
        return EEGFrame(
            start_sample=start, stop_sample=end, current_sample=end, fs=metadata.fs,
            channels=selected, ocular_channels=metadata.ocular_channels,
            ocular_units=metadata.units["ocular_model"], eeg_display=display,
            ocular_model=trial.ocular_model[:, start:end], active_patch=active_patch,
            events=tuple(event for event in trial.events if start <= event.sample < end),
        )

    def scene_frame(self) -> SceneFrame | None:
        snapshot, trial = self.snapshot, self._controller.trial
        if snapshot.current_sample == 0 or snapshot.seeking:
            return None
        sample = snapshot.current_sample - 1
        prediction = sigma = phase = probabilities = None
        complete_end = snapshot.total_samples // self._metadata.patch_samples * self._metadata.patch_samples
        if snapshot.inference_end and snapshot.current_sample <= complete_end:
            patch = snapshot.inference_end // self._metadata.patch_samples - 1
            output = self._controller.outputs_since(patch)[0]
            if output.valid[-1]:
                sample = int(output.t_index[-1])
                prediction = output.pred_xyz[-1]
                sigma = None if output.sigma_xyz is None else _available(output.sigma_xyz[-1])
                phase = _available(output.phase)
                probabilities = _available(output.phase_class_probs)
        return SceneFrame(
            sample_index=sample, true_xyz=trial.true_xyz[sample], pred_xyz=prediction,
            sigma=sigma, phase=phase, phase_class_probs=probabilities,
            events=tuple(event for event in trial.events if event.sample <= sample),
        )

    def step_outputs(self, patch_index: int = 0) -> tuple[StepOutput, ...]:
        """Read eligible StatePanel updates from patch_index in this generation."""
        if self.snapshot.seeking:
            return ()
        return tuple(_panel_output(output) for output in self._controller.outputs_since(patch_index))


def _available(value):
    return value if value is not None and np.isfinite(value).all() else None


def _panel_output(output: StepOutput) -> StepOutput:
    return replace(
        output,
        phase=_available(output.phase),
        phase_class_probs=_available(output.phase_class_probs),
        mixture_weights=_available(output.mixture_weights),
        amplitude=_available(output.amplitude),
        sigma_xyz=(output.sigma_xyz if output.sigma_xyz is not None
                   and np.isfinite(output.sigma_xyz).any() else None),
    )
