"""Compact dashboard for the sample currently shown in the replay scene."""

import numpy as np
from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import QGridLayout, QLabel, QSizePolicy, QWidget

from trajdemo.bundle.schema import BundleMetadata, FloatArray, TrialMetadata
from trajdemo.playback.interface import PlaybackSnapshot
from trajdemo.scene.base import SceneFrame

UNAVAILABLE = "N/A"


class StatePanel(QObject):
    """Render current values without retaining any trajectory or patch history."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.widget = QWidget()
        self.widget.setObjectName("state_panel")
        self.widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._metadata: BundleMetadata | None = None
        self._model_labels: dict[str, str] = {}

        layout = QGridLayout(self.widget)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setVerticalSpacing(3)
        layout.setColumnStretch(1, 1)
        layout.setColumnStretch(3, 1)
        self._title = QLabel("Research Replay")
        self._title.setObjectName("state_summary")
        font = self._title.font()
        font.setBold(True)
        self._title.setFont(font)
        layout.addWidget(self._title, 0, 0, 1, 2)

        self._values: dict[str, QLabel] = {}
        for column, fields in (
            (0, (("trial", "Subject / trial"), ("model", "Decoder"), ("sampling", "Sampling"),
                 ("playback", "Sample / elapsed"), ("patch", "Patch"), ("availability", "Prediction"))),
            (2, (("target", "Trajectory sample"), ("truth", "Ground truth XYZ (cm)"),
                 ("prediction", "Predicted XYZ (cm)"), ("error", "Position error (cm)"),
                 ("phase", "Movement phase (φ)"), ("sigma", "Std. dev. XYZ (cm)"))),
        ):
            for row, (key, label) in enumerate(fields, start=1):
                value = QLabel(UNAVAILABLE)
                value.setTextFormat(Qt.TextFormat.PlainText)
                value.setObjectName(f"state_{key}")
                layout.addWidget(QLabel(label), row, column)
                layout.addWidget(value, row, column + 1)
                self._values[key] = value
        self._set_values(availability="Unavailable")

    def set_bundle(self, metadata: BundleMetadata) -> None:
        """Set source labels and clear all previously displayed sample values."""
        self._metadata = metadata
        self._model_labels = {model.id: model.label for model in metadata.models}
        self._title.setText("Synthetic Replay" if metadata.synthetic else "Research Replay")
        self._set_values(
            sampling=f"{metadata.fs} Hz  ·  {metadata.patch_samples / metadata.fs * 1000:g} ms/patch",
            availability="Unavailable",
        )

    def _set_values(self, **values: str) -> None:
        for key, label in self._values.items():
            value = values.get(key, UNAVAILABLE)
            if label.text() != value:
                label.setText(value)

    def update(self, trial: TrialMetadata, snapshot: PlaybackSnapshot, frame: SceneFrame | None) -> None:
        """Show trajectory and auxiliary outputs from the exact scene sample."""
        metadata = self._metadata
        if metadata is None:
            return
        cursor = snapshot.current_sample
        consumed = cursor - 1
        playback = f"{consumed if cursor else UNAVAILABLE}  ·  {cursor / metadata.fs:.3f} s"
        patch = UNAVAILABLE
        if cursor:
            patch_index, offset = divmod(consumed, metadata.patch_samples)
            first = patch_index * metadata.patch_samples
            end = min(first + metadata.patch_samples, snapshot.total_samples)
            if end - first < metadata.patch_samples:
                status = "partial"
            elif end <= snapshot.inference_end:
                status = "complete"
            elif cursor == end:
                status = "awaiting replay output"
            else:
                status = f"{offset + 1}/{metadata.patch_samples} consumed"
            patch = f"{patch_index + 1}  ·  samples {first}–{end - 1}  ·  {status}"

        prediction = None if frame is None else frame.pred_xyz
        available = prediction is not None
        target = UNAVAILABLE if frame is None else str(frame.sample_index)
        if available and frame.sample_index < consumed:
            target += " (held)"
        error = UNAVAILABLE
        if available:
            delta = prediction.astype(np.float64) - frame.true_xyz.astype(np.float64)
            error = f"{100 * np.linalg.norm(delta):.2f}"
        self._set_values(
            trial=f"{trial.subject} / {trial.id}",
            model=self._model_labels.get(snapshot.model_id, snapshot.model_id),
            sampling=f"{metadata.fs} Hz  ·  {metadata.patch_samples / metadata.fs * 1000:g} ms/patch",
            playback=playback, patch=patch, target=target,
            availability="Available" if available else "Unavailable",
            truth=UNAVAILABLE if frame is None else _xyz_cm(frame.true_xyz),
            prediction=_xyz_cm(prediction), error=error,
            phase=f"{frame.phase:.3f}" if available and frame.phase is not None else UNAVAILABLE,
            sigma=_xyz_cm(frame.sigma) if available else UNAVAILABLE,
        )


def _xyz_cm(values: FloatArray | None) -> str:
    if values is None:
        return UNAVAILABLE
    return "  /  ".join(f"{float(value) * 100:.2f}" for value in values)
