"""EEG panel: stacked channel traces with cursor, events, and active patch.

EEGPanel is a QObject wrapper exposing its QWidget as `.widget`, keeping the
protocol's `update(frame)` distinct from the QWidget slot of the same name.
"""

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QHBoxLayout, QScrollBar, QVBoxLayout, QWidget

from trajdemo.ui.contracts import EEGFrame

# Dataset display units are microvolts; this spacing keeps stacked traces apart.
CHANNEL_SPACING_UV = 80.0
VISIBLE_CHANNELS = 12


class EEGPanel(QObject):
    """Render one prepared display slice per `update(EEGFrame)` call."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.widget = QWidget()
        self.widget.setObjectName("eeg_panel")
        self._plot = pg.PlotWidget()
        self._plot.setBackground((18, 20, 26))
        self._plot.showGrid(x=True, y=True, alpha=0.3)
        self._plot.setLabel("bottom", "time", units="s")
        self._plot.setLabel("left", "channels (uV, stacked)")
        self._plot.setMouseEnabled(x=False, y=False)
        axis_pen = pg.mkPen((130, 145, 165))
        for name in ("bottom", "left"):
            axis = self._plot.getAxis(name)
            axis.setPen(axis_pen)
            axis.setTextPen(pg.mkPen((200, 210, 225)))
        self._plot.getAxis("left").setTickFont(QFont("Sans", 10))

        self._scroll = QScrollBar(Qt.Orientation.Vertical)
        self._scroll.setObjectName("eeg_channel_scroll")
        self._scroll.setSingleStep(1)
        self._scroll.setPageStep(VISIBLE_CHANNELS)

        layout = QVBoxLayout(self.widget)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(self._plot)
        row.addWidget(self._scroll)
        layout.addLayout(row)

        self._cursor = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen((230, 235, 245), width=1))
        self._region = pg.LinearRegionItem(brush=pg.mkBrush(80, 160, 255, 55), movable=False)
        self._region.setZValue(-10)

    def update(self, frame: EEGFrame) -> None:
        """Render the supplied slice and cursor."""
        plot = self._plot
        plot.clear()
        plot.addItem(self._cursor, ignoreBounds=True)
        plot.addItem(self._region, ignoreBounds=True)

        data = frame.eeg_display
        samples = data.shape[1]
        rows = data.shape[0]
        self._scroll.setMaximum(max(0, rows - VISIBLE_CHANNELS))
        if samples == 0:
            self._cursor.setPos(0.0)
            self._region.setRegion((0.0, 0.0))
            plot.getAxis("left").setTicks([])
            return

        start = frame.start_sample
        time = (start + np.arange(samples)) / frame.fs
        first = min(self._scroll.value(), max(0, rows - VISIBLE_CHANNELS))
        last = min(rows, first + VISIBLE_CHANNELS)
        ticks = []
        for index in range(first, last):
            offset = (rows - 1 - index) * CHANNEL_SPACING_UV
            plot.plot(time, data[index] + offset, pen=pg.mkPen((150, 205, 255), width=1))
            ticks.append((offset, frame.channels[index]))
        plot.getAxis("left").setTicks([ticks])

        for position, event in enumerate(frame.events):
            # Stagger labels so markers close in time do not overprint each other.
            label_position = 0.95 - 0.13 * (position % 5)
            marker = pg.InfiniteLine(
                pos=event.sample / frame.fs, angle=90,
                pen=pg.mkPen((255, 90, 90), width=1, style=Qt.PenStyle.DashLine),
                label=event.name,
                labelOpts={"position": label_position, "color": (255, 120, 120)},
            )
            plot.addItem(marker, ignoreBounds=True)

        if frame.active_patch is not None:
            first, stop = frame.active_patch
            self._region.setRegion((first / frame.fs, stop / frame.fs))
        else:
            self._region.setRegion((0.0, 0.0))

        self._cursor.setPos(frame.current_sample / frame.fs)
        # Fixed span keeps channel spacing constant even when amplitudes grow.
        top = (rows - 1 - first) * CHANNEL_SPACING_UV
        bottom = (rows - 1 - first - VISIBLE_CHANNELS + 1) * CHANNEL_SPACING_UV
        pad = CHANNEL_SPACING_UV * 0.5
        plot.setYRange(bottom - pad, top + pad, padding=0)
        plot.setXRange(start / frame.fs, max(1.0 / frame.fs, frame.current_sample / frame.fs))

    def clear(self) -> None:
        """Drop all traces and markers."""
        self._plot.clear()
