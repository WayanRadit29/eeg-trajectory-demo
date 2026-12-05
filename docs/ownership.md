# Repository ownership

`main` is the shared baseline. Ownership means primary responsibility for
implementation, tests, and review in a component. Both developers can edit any
component and coordinate with its primary owner when changes cross boundaries.

## Current repository

| Path | What exists at Milestone 1A | Primary owner |
| --- | --- | --- |
| `README.md`, `.gitignore`, `.python-version` | Project guide, ignore rules, and Python 3.12 selection. | Shared |
| `pyproject.toml`, `uv.lock` | Dependency declarations, lockfile, and test configuration. | Shared |
| `docs/` | Data and interface contracts, research checklist, ownership, and onboarding. | Shared for contracts and collaboration. Wayan leads the research checklist. |
| `src/trajdemo/__init__.py`, `src/trajdemo/app.py` | Package marker and placeholder entry point. | Shared |
| `src/trajdemo/bundle/` | Package marker and `schema.py` data types. | Wayan |
| `src/trajdemo/playback/` | Package marker and `interface.py` protocol and payloads. | Wayan |
| `src/trajdemo/inference/` | Package marker and `session.py` decoder protocol and output type. | Wayan |
| `src/trajdemo/scene/` | Package marker and shared `base.py` scene protocol and frame. | Jonathan for scene implementation. Shared for `base.py`. |
| `src/trajdemo/ui/` | Package marker and shared `contracts.py` panel protocols and EEG frame. | Jonathan for layout and controls. Shared for `contracts.py`. |
| `sample_bundle/README.md` | Notes for future synthetic fixtures. | Wayan |
| `tests/test_scaffold.py`, `tests/test_contracts.py` | Smoke checks and shared contract examples. | Shared |

Public interfaces are shared even when their files live under a component with
one primary owner. This includes `bundle/schema.py`, `playback/interface.py`,
and `inference/session.py`.

## Planned additions

These paths describe the target structure from the technical concept and the
Milestone 1A contracts. Paths for future scripts and tests are suggestions.

| Planned path | Responsibility | Primary owner |
| --- | --- | --- |
| `src/trajdemo/bundle/loader.py` | Load and validate manifest and trial files. | Wayan |
| `src/trajdemo/playback/controller.py` | Own playback position, transport behavior, and patch dispatch. | Wayan |
| `src/trajdemo/inference/{replay_session,onnx_session,worker}.py` | Replay, live inference over recorded EEG, model state, and worker integration. | Wayan |
| `scripts/generate_sample_bundle.py`, synthetic fixtures in `sample_bundle/` | Generate small development bundles and coordinate format and exports with the research team. | Wayan |
| `src/trajdemo/ui/state_panel.py` | Display phase, uncertainty, and other eligible model outputs. Jonathan reserves space for it in the main window. | Wayan |
| `src/trajdemo/ui/{main_window,eeg_panel,transport_bar}.py` | Main layout, EEG visualization, and transport widgets. | Jonathan |
| `src/trajdemo/scene/{robot_arm,ik,drone_swarm}.py` | Robot arm, inverse kinematics, and drone swarm in later milestones. | Jonathan |
| `src/trajdemo/config.py` | Shared settings, including the dataset-to-scene transform. | Shared |
| `tests/test_bundle_loader.py`, `tests/test_playback_controller.py`, `tests/test_decoder_sessions.py` | Core unit tests. | Wayan |
| `tests/test_ui_smoke.py` and scene tests | Main-window smoke check, widget behavior, and later scene tests. | Jonathan |
| `tests/test_integration.py` | Cross-component checks for timing, data handoff, and visualization. | Shared |
| `packaging/trajdemo.spec` | Desktop build definition in a later milestone. | Shared |

## Git workflow

1. Start from the latest `main`. For future features, use a short-lived branch
   such as `feat/ui-shell` or `feat/bundle-loader` when it helps keep review focused.
2. Work mainly in your assigned components. Before implementing a change to a
   shared data format, method, signal, or payload, agree on it together. Update
   the applicable contract docs and tests with the change.
3. Coordinate updates to the entry point, shared configuration, and dependencies.
   Review `pyproject.toml` and `uv.lock` together when dependencies change.
4. Review the diff and run `uv run pytest` plus tests for the affected component
   before merging. A short review by the other developer is enough for changes
   that touch both sides.
5. Check `git status --short` before staging. Keep `.venv/`, generated caches,
   real datasets, and exported research bundles out of commits. Keep only small
   synthetic fixtures under `sample_bundle/`.
