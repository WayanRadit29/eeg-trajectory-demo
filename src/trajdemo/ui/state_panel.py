"""Minimal state panel placeholder. Wayan owns the full implementation.

StatePanel is a QObject wrapper exposing its QWidget as `.widget`, keeping the
protocol's `update(output)` distinct from the QWidget slot of the same name.
"""

from PySide6.QtCore import QObject
from PySide6.QtWidgets import QLabel, QPlainTextEdit, QVBoxLayout, QWidget

from trajdemo.bundle.schema import BundleMetadata, TrialMetadata
from trajdemo.inference.session import StepOutput


class StatePanel(QObject):
    """Show completed, display-eligible patch summaries until Wayan replaces it."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.widget = QWidget()
        self.widget.setObjectName("state_panel")
        self._labels: tuple[str, ...] = ()
        self._summary = QLabel("state panel (placeholder)")
        self._summary.setObjectName("state_summary")
        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        layout = QVBoxLayout(self.widget)
        layout.addWidget(self._summary)
        layout.addWidget(self._log)

    def set_bundle(self, metadata: BundleMetadata) -> None:
        """Set phase-class labels and units from the manifest."""
        self._labels = tuple(metadata.phase_classes)

    def reset(self, trial_meta: TrialMetadata) -> None:
        """Clear plots and metrics on trial or generation changes."""
        self._log.clear()
        self._summary.setText(f"trial {trial_meta.id}")

    def update(self, output: StepOutput) -> None:
        """Append one eligible patch summary, hiding unsupported fields."""
        end = int(output.t_index[-1]) if len(output.t_index) else -1
        phase = "-" if output.phase is None else f"{output.phase:.3f}"
        fields = f"phase={phase} latency={output.latency_ms:.2f}ms"
        if output.mixture_weights is not None:
            fields += " mixture=available"
        if output.amplitude is not None:
            fields += " amplitude=available"
        self._log.appendPlainText(f"patch end {end}: {fields}")
