"""Transport widgets that emit the requests listed in docs/interface-contract.md.

TransportBar is a QObject wrapper exposing its QWidget as `.widget`. It does not
subclass QWidget, so the protocol's `update(snapshot)` does not clash with the
slot of the same name on QWidget.
"""

from PySide6.QtCore import QObject, Qt, Signal, SignalInstance
from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QLabel,
    QPushButton,
    QSlider,
    QWidget,
)

from trajdemo.bundle.schema import BundleMetadata
from trajdemo.playback.controller import SUPPORTED_SPEEDS
from trajdemo.playback.interface import PlaybackSnapshot

SCENES = ("robot_arm", "drone_swarm")


class TransportBar(QObject):
    """Playback controls. Programmatic `update()` never emits user requests."""

    play_requested = Signal()
    pause_requested = Signal()
    restart_requested = Signal()
    step_requested = Signal()
    seek_requested = Signal(int)
    speed_requested = Signal(float)
    trial_requested = Signal(str)
    model_requested = Signal(str)
    mode_requested = Signal(str)
    scene_requested = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._updating = False
        self.widget = QWidget()
        self.widget.setObjectName("transport_bar")

        self.play_button = QPushButton("Play")
        self.pause_button = QPushButton("Pause")
        self.restart_button = QPushButton("Restart")
        self.step_button = QPushButton("Step")

        self.seek_slider = QSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 0)
        self.seek_slider.setObjectName("seek_slider")

        self.speed_combo = QComboBox()
        for speed in SUPPORTED_SPEEDS:
            self.speed_combo.addItem(f"{speed:g}x", speed)
        self.speed_combo.setObjectName("speed_combo")

        self.trial_combo = QComboBox()
        self.trial_combo.setObjectName("trial_combo")
        self.model_combo = QComboBox()
        self.model_combo.setObjectName("model_combo")
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("replay", "replay")
        self.mode_combo.setObjectName("mode_combo")
        self.scene_combo = QComboBox()
        for scene in SCENES:
            self.scene_combo.addItem(scene, scene)
        self.scene_combo.setObjectName("scene_combo")

        self.status_label = QLabel("no trial loaded")
        self.status_label.setObjectName("status_label")

        layout = QGridLayout(self.widget)
        for column, button in enumerate(
            (self.play_button, self.pause_button, self.restart_button, self.step_button)
        ):
            layout.addWidget(button, 0, column)
        layout.addWidget(self.speed_combo, 0, 4)
        layout.addWidget(QLabel("speed"), 0, 5)
        layout.addWidget(self.seek_slider, 1, 0, 1, 6)
        layout.addWidget(QLabel("trial"), 2, 0)
        layout.addWidget(self.trial_combo, 2, 1)
        layout.addWidget(QLabel("model"), 2, 2)
        layout.addWidget(self.model_combo, 2, 3)
        layout.addWidget(QLabel("mode"), 2, 4)
        layout.addWidget(self.mode_combo, 2, 5)
        layout.addWidget(QLabel("scene"), 3, 0)
        layout.addWidget(self.scene_combo, 3, 1)
        layout.addWidget(self.status_label, 3, 2, 1, 4)

        self.play_button.clicked.connect(self.play_requested)
        self.pause_button.clicked.connect(self.pause_requested)
        self.restart_button.clicked.connect(self.restart_requested)
        self.step_button.clicked.connect(self.step_requested)
        self.seek_slider.valueChanged.connect(self._on_seek)
        self.speed_combo.currentIndexChanged.connect(self._on_speed)
        self.trial_combo.currentIndexChanged.connect(
            lambda _: self._emit_text(self.trial_combo, self.trial_requested)
        )
        self.model_combo.currentIndexChanged.connect(
            lambda _: self._emit_text(self.model_combo, self.model_requested)
        )
        self.mode_combo.currentIndexChanged.connect(
            lambda _: self._emit_text(self.mode_combo, self.mode_requested)
        )
        self.scene_combo.currentIndexChanged.connect(
            lambda _: self._emit_text(self.scene_combo, self.scene_requested)
        )

    def set_bundle(self, metadata: BundleMetadata) -> None:
        """Populate trial and model choices from the manifest."""
        self._updating = True
        try:
            self.trial_combo.clear()
            for trial in metadata.trials:
                label = trial.id + (" (synthetic)" if metadata.synthetic else "")
                self.trial_combo.addItem(label, trial.id)
            self.model_combo.clear()
            for model in metadata.models:
                self.model_combo.addItem(model.label, model.id)
        finally:
            self._updating = False

    def update(self, snapshot: PlaybackSnapshot) -> None:
        """Reflect controller state without emitting user requests."""
        self._updating = True
        try:
            self.seek_slider.setRange(0, snapshot.total_samples)
            self.seek_slider.setValue(snapshot.current_sample)
            index = self.speed_combo.findData(snapshot.speed)
            if index >= 0:
                self.speed_combo.setCurrentIndex(index)
            if self.trial_combo.findData(snapshot.trial_id) >= 0:
                self.trial_combo.setCurrentIndex(self.trial_combo.findData(snapshot.trial_id))
            if self.model_combo.findData(snapshot.model_id) >= 0:
                self.model_combo.setCurrentIndex(self.model_combo.findData(snapshot.model_id))
            if self.mode_combo.findData(snapshot.mode) >= 0:
                self.mode_combo.setCurrentIndex(self.mode_combo.findData(snapshot.mode))
            self.play_button.setEnabled(not snapshot.playing and not snapshot.seeking)
            self.pause_button.setEnabled(snapshot.playing)
            self.seek_slider.setEnabled(not snapshot.seeking)
            self.status_label.setText(
                f"{snapshot.current_sample}/{snapshot.total_samples}"
                f"  inference_end={snapshot.inference_end}"
                f"  {'playing' if snapshot.playing else 'paused'}"
                f"{'  seeking' if snapshot.seeking else ''}"
                f"{'  lagging' if snapshot.lagging else ''}"
            )
        finally:
            self._updating = False

    def _on_seek(self, value: int) -> None:
        if not self._updating:
            self.seek_requested.emit(int(value))

    def _on_speed(self, _index: int) -> None:
        if not self._updating:
            speed = self.speed_combo.currentData()
            if speed is not None:
                self.speed_requested.emit(float(speed))

    def _emit_text(self, combo: QComboBox, signal: SignalInstance) -> None:
        if not self._updating and combo.currentData() is not None:
            signal.emit(str(combo.currentData()))
