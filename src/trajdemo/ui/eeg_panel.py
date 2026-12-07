"""EEG panel: stacked channel traces with cursor, events, and active patch.

EEGPanel is a QObject wrapper exposing its QWidget as `.widget`, keeping the
protocol's `update(frame)` distinct from the QWidget slot of the same name.
"""

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import QVBoxLayout, QWidget

from trajdemo.ui.contracts import EEGFrame

# Dataset display units are microvolts; this spacing keeps stacked traces apart.
CHANNEL_SPACING_UV = 80.0


class EEGPanel(QObject):
    """Render one prepared display slice per `update(EEGFrame)` call."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.widget = QWidget()
        self.widget.setObjectName("eeg_panel")
        self._plot = pg.PlotWidget()
        self._plot.setBackground("w")
        self._plot.showGrid(x=True, y=True, alpha=0.2)
        self._plot.setLabel("bottom", "time", units="s")
        self._plot.setLabel("left", "channels (uV, stacked)")

        layout = QVBoxLayout(self.widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._plot)

        self._cursor = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("k", width=1))
        self._region = pg.LinearRegionItem(brush=pg.mkBrush(0, 120, 255, 40), movable=False)
        self._region.setZValue(-10)

    def update(self, frame: EEGFrame) -> None:
        """Render the supplied slice and cursor."""
        plot = self._plot
        plot.clear()
        plot.addItem(self._cursor, ignoreBounds=True)
        plot.addItem(self._region, ignoreBounds=True)

        data = frame.eeg_display
        samples = data.shape[1]
        if samples == 0:
            self._cursor.setPos(0.0)
            self._region.setRegion((0.0, 0.0))
            plot.getAxis("left").setTicks([])
            return

        start = frame.start_sample
        time = (start + np.arange(samples)) / frame.fs
        rows = data.shape[0]
        ticks = []
        for index in range(rows):
            offset = (rows - 1 - index) * CHANNEL_SPACING_UV
            plot.plot(time, data[index] + offset, pen=pg.mkPen(width=1))
            ticks.append((offset, frame.channels[index]))
        plot.getAxis("left").setTicks([ticks])

        for event in frame.events:
            marker = pg.InfiniteLine(
                pos=event.sample / frame.fs, angle=90,
                pen=pg.mkPen((200, 0, 0), width=1, style=Qt.PenStyle.DashLine),
                label=event.name, labelOpts={"position": 0.95, "color": (200, 0, 0)},
            )
            plot.addItem(marker, ignoreBounds=True)

        if frame.active_patch is not None:
            first, stop = frame.active_patch
            self._region.setRegion((first / frame.fs, stop / frame.fs))
        else:
            self._region.setRegion((0.0, 0.0))

        self._cursor.setPos(frame.current_sample / frame.fs)
        plot.setXRange(start / frame.fs, max(1.0 / frame.fs, frame.current_sample / frame.fs))

    def clear(self) -> None:
        """Drop all traces and markers."""
        self._plot.clear()
