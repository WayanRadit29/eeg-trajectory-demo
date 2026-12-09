"""Headless UI smoke tests: layout, transport signals, and core integration."""

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget

from trajdemo.bundle.synthetic import MODEL_ID, TRIAL_ID, generate_bundle
from trajdemo.playback.interface import PlaybackSnapshot
from trajdemo.scene.drone_swarm import DroneSwarmScene
from trajdemo.ui.contracts import EEGFrame
from trajdemo.ui.eeg_panel import EEGPanel
from trajdemo.ui.main_window import MainWindow
from trajdemo.ui.transport_bar import TransportBar


def snapshot(**overrides) -> PlaybackSnapshot:
    values = {
        "generation": 1, "trial_id": TRIAL_ID, "model_id": MODEL_ID, "mode": "replay",
        "current_sample": 220, "total_samples": 400, "inference_end": 220,
        "speed": 1.0, "playing": False, "seeking": False, "lagging": False,
    }
    values.update(overrides)
    return PlaybackSnapshot(**values)


@pytest.fixture
def window(qtbot, tmp_path):
    bundle = generate_bundle(tmp_path / "bundle")
    win = MainWindow()
    qtbot.addWidget(win)
    win.load_bundle(bundle)
    return win


def test_main_window_shows_four_areas(window):
    for name in ("transport_bar", "eeg_panel", "scene_view", "state_panel", "legend"):
        assert window.findChild(QWidget, name) is not None, name


def test_programmatic_update_sets_slider_without_requesting(qtbot):
    bar = TransportBar()
    qtbot.addWidget(bar.widget)
    emitted: list[object] = []
    bar.seek_requested.connect(emitted.append)
    bar.speed_requested.connect(emitted.append)

    bar.update(snapshot(current_sample=220, speed=2.0))

    assert emitted == []
    assert bar.seek_slider.value() == 220
    assert bar.speed_combo.currentData() == 2.0
    assert "220/400" in bar.status_label.text()


def test_play_button_emits_request(qtbot):
    bar = TransportBar()
    qtbot.addWidget(bar.widget)
    with qtbot.waitSignal(bar.play_requested, timeout=1000):
        qtbot.mouseClick(bar.play_button, Qt.MouseButton.LeftButton)


def test_user_seek_emits_sample_index(qtbot):
    bar = TransportBar()
    qtbot.addWidget(bar.widget)
    bar.update(snapshot())  # sets the slider range from the trial length
    with qtbot.waitSignal(bar.seek_requested, timeout=1000) as blocker:
        bar.seek_slider.setValue(137)
    assert blocker.args == [137]


def test_window_integrates_core_and_advances(window):
    assert window._adapter is not None and window._adapter.snapshot.trial_id == TRIAL_ID

    window._on_step()
    assert window._adapter.snapshot.current_sample == 20
    assert window.scene.sample_index == 19
    assert window.transport.seek_slider.value() == 20

    eeg = window._adapter.eeg_frame(window_samples=20)
    assert eeg.eeg_display.shape == (32, 20)

    window._on_play()
    assert window._adapter.snapshot.playing
    window._controller.advance(1.0)
    window._refresh()
    assert window._adapter.snapshot.current_sample == 120


def test_scene_switch_keeps_playback_sync(window):
    window._on_scene("drone_swarm")
    assert isinstance(window.scene, DroneSwarmScene)
    window._on_step()
    assert window.scene.sample_index == 19
    window._on_seek(60)
    assert window.scene.sample_index == 59
    window._on_scene("robot_arm")
    assert window.scene.sample_index == 59
    assert window.scene.widget.objectName() == "scene_view"


def test_eeg_panel_keeps_channel_spacing_when_amplitude_grows(qtbot):
    panel = EEGPanel()
    qtbot.addWidget(panel.widget)
    frame = EEGFrame(
        start_sample=0, stop_sample=20, current_sample=20, fs=100,
        channels=tuple(f"ch{i}" for i in range(32)), ocular_channels=(), ocular_units="",
        eeg_display=np.zeros((32, 20)), ocular_model=np.zeros((2, 20)), events=(),
    )
    panel.update(frame)
    before = tuple(panel._plot.getPlotItem().viewRange()[1])
    panel.update(replace(frame, eeg_display=np.full((32, 20), 800.0)))
    assert tuple(panel._plot.getPlotItem().viewRange()[1]) == before
    assert panel._scroll.maximum() == 20

    panel._scroll.setValue(20)
    panel.update(replace(frame, eeg_display=np.zeros((32, 20))))
    levels = panel._plot.getAxis("left")._tickLevels
    labels = [str(pair[1]) for level in levels for pair in level]
    assert "ch31" in labels
