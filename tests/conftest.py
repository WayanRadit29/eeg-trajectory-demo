"""Test configuration shared by the suite."""

import os

# The GUI smoke tests run headless. Force the offscreen platform before Qt loads
# so the suite is deterministic on CI and on hosts with a broken display.
os.environ["QT_QPA_PLATFORM"] = "offscreen"
