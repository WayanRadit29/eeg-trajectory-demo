"""Main window integrating the replay core with panels and the 3D scene.

Launcher: `uv run python -m trajdemo.ui.main_window [bundle_dir]`.
"""

import argparse
import sys
from pathlib import Path

from PySide6.QtCore import QElapsedTimer, Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from trajdemo.bundle.loader import BundleError, BundleLoader
from trajdemo.bundle.schema import BundleMetadata, ModelMetadata, TrialData
from trajdemo.playback.controller import PlaybackController
from trajdemo.scene.drone_swarm import DroneSwarmScene
from trajdemo.scene.palette import PRED_HEX, TRUE_HEX
from trajdemo.scene.robot_arm import RobotArmScene
from trajdemo.ui.eeg_panel import EEGPanel
from trajdemo.ui.replay_payloads import ReplayPayloadAdapter
from trajdemo.ui.state_panel import StatePanel
from trajdemo.ui.transport_bar import TransportBar

TICK_MS = 16
DEFAULT_BUNDLE = Path("demo_bundle")


class MainWindow(QMainWindow):
    """Own the core objects on the GUI thread and drive them from a timer."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("EEG Trajectory Demo")

        self._loader = BundleLoader()
        self._controller = PlaybackController()
        self._metadata: BundleMetadata | None = None
        self._trial: TrialData | None = None
        self._adapter: ReplayPayloadAdapter | None = None
        self._generation = -1
        self._patch_index = 0
        self._elapsed = QElapsedTimer()

        self.transport = TransportBar()
        self.eeg_panel = EEGPanel()
        self.state_panel = StatePanel()
        self._scenes = {
            "robot_arm": RobotArmScene(),
            "drone_swarm": DroneSwarmScene(),
        }
        self.scene = self._scenes["robot_arm"]
        self.scene.widget.setObjectName("scene_view")
        self.scene.widget.setMinimumSize(420, 320)

        self.legend = QLabel(
            f"<span style='color:{TRUE_HEX}'>\u25cf</span> ground truth"
            f"&nbsp;&nbsp;&nbsp;"
            f"<span style='color:{PRED_HEX}'>\u25cf</span> prediction"
        )
        self.legend.setObjectName("legend")
        self.legend.setTextFormat(Qt.TextFormat.RichText)

        self._splitter = QSplitter(Qt.Orientation.Horizontal)
        self._splitter.addWidget(self.eeg_panel.widget)
        self._splitter.addWidget(self.scene.widget)
        self._splitter.setStretchFactor(0, 3)
        self._splitter.setStretchFactor(1, 2)
        self._splitter.setSizes([640, 540])

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addWidget(self.transport.widget)
        layout.addWidget(self.legend)
        layout.addWidget(self._splitter, stretch=1)
        layout.addWidget(self.state_panel.widget)
        self.setCentralWidget(central)
        self.statusBar().addWidget(QLabel("ready"))

        self._timer = QTimer(self)
        self._timer.setInterval(TICK_MS)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

        self._connect_transport()

    def _connect_transport(self) -> None:
        bar = self.transport
        bar.play_requested.connect(self._on_play)
        bar.pause_requested.connect(self._on_pause)
        bar.restart_requested.connect(self._on_restart)
        bar.step_requested.connect(self._on_step)
        bar.seek_requested.connect(self._on_seek)
        bar.speed_requested.connect(self._on_speed)
        bar.trial_requested.connect(self._on_trial)
        bar.model_requested.connect(self._on_model)
        bar.mode_requested.connect(self._on_mode)
        bar.scene_requested.connect(self._on_scene)

    # -- bundle loading -----------------------------------------------------

    def load_bundle(self, bundle_root: Path | str) -> None:
        """Load a manifest and its first replayable trial/model pair."""
        try:
            metadata = self._loader.load_manifest(Path(bundle_root))
        except BundleError as exc:
            QMessageBox.warning(self, "Bundle error", str(exc))
            return
        self._metadata = metadata
        self.transport.set_bundle(metadata)
        self.state_panel.set_bundle(metadata)
        trial = self._loader.load_trial(metadata.trials[0].id)
        model = next((m for m in metadata.models if m.id in trial.predictions), None)
        if model is None:
            QMessageBox.warning(self, "Bundle error", f"No replay model for trial {trial.meta.id!r}")
            return
        self._load_pair(trial, model)

    def _load_pair(self, trial: TrialData, model: ModelMetadata) -> None:
        assert self._metadata is not None
        self._controller.load_trial(trial, model, "replay")
        self._trial = trial
        self._adapter = ReplayPayloadAdapter(self._metadata, self._controller)
        self._generation = -1
        self._patch_index = 0
        self.scene.reset()
        self._elapsed.restart()
        self._refresh()

    # -- transport handlers -------------------------------------------------

    def _on_play(self) -> None:
        if self._trial is None:
            return
        self._controller.play()
        self._elapsed.restart()
        self._refresh()

    def _on_pause(self) -> None:
        if self._trial is None:
            return
        self._controller.pause()
        self._refresh()

    def _on_restart(self) -> None:
        if self._trial is None:
            return
        self._controller.restart()
        self._elapsed.restart()
        self._refresh()

    def _on_step(self) -> None:
        if self._trial is None:
            return
        self._controller.step()
        self._refresh()

    def _on_seek(self, sample_index: int) -> None:
        if self._trial is None:
            return
        self._controller.seek(sample_index)
        self._elapsed.restart()
        self._refresh()

    def _on_speed(self, speed: float) -> None:
        if self._trial is None:
            return
        self._controller.set_speed(speed)

    def _on_trial(self, trial_id: str) -> None:
        if self._metadata is None:
            return
        try:
            trial = self._loader.load_trial(trial_id)
        except BundleError as exc:
            QMessageBox.warning(self, "Bundle error", str(exc))
            return
        model = next((m for m in self._metadata.models if m.id in trial.predictions), None)
        if model is None:
            QMessageBox.warning(self, "Bundle error", f"No replay model for trial {trial_id!r}")
            return
        self._load_pair(trial, model)

    def _on_model(self, model_id: str) -> None:
        if self._metadata is None or self._trial is None:
            return
        if model_id not in self._trial.predictions:
            return
        model = next(m for m in self._metadata.models if m.id == model_id)
        self._load_pair(self._trial, model)

    def _on_mode(self, mode: str) -> None:
        # Only replay mode exists in the core; keep the request visible.
        if mode != "replay":
            self.statusBar().showMessage(f"mode {mode!r} is not available", 3000)

    def _on_scene(self, scene: str) -> None:
        target = self._scenes.get(scene)
        if target is None:
            self.statusBar().showMessage(f"unknown scene {scene!r}", 3000)
            return
        if target is not self.scene:
            self._set_scene(scene)

    def _set_scene(self, name: str) -> None:
        scene = self._scenes[name]
        index = self._splitter.indexOf(self.scene.widget)
        self._splitter.replaceWidget(index, scene.widget)
        scene.widget.setObjectName("scene_view")
        scene.widget.setMinimumSize(420, 320)
        self._splitter.setSizes([640, 540])
        self.scene = scene
        self._refresh()

    # -- render loop --------------------------------------------------------

    def _on_tick(self) -> None:
        if self._trial is None or self._adapter is None:
            return
        elapsed = self._elapsed.restart() / 1000.0
        if self._adapter.snapshot.playing:
            self._controller.advance(elapsed)
        self._refresh()

    def _refresh(self) -> None:
        assert self._adapter is not None and self._trial is not None
        adapter = self._adapter
        snapshot = adapter.snapshot
        self.transport.update(snapshot)

        if snapshot.generation != self._generation:
            self._generation = snapshot.generation
            self._patch_index = 0
            self.state_panel.reset(self._trial.meta)

        outputs = adapter.step_outputs(self._patch_index)
        for output in outputs:
            self.state_panel.update(output)
        self._patch_index += len(outputs)

        self.eeg_panel.update(adapter.eeg_frame())

        frame = adapter.scene_frame()
        if frame is None:
            self.scene.reset()
        else:
            self.scene.update(frame)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="?", type=Path, default=DEFAULT_BUNDLE)
    args = parser.parse_args(argv)

    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow()
    if args.bundle.exists():
        window.load_bundle(args.bundle)
    else:
        window.statusBar().showMessage(f"bundle not found: {args.bundle}", 0)
    window.resize(1180, 740)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
