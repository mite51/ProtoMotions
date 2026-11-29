"""True-resume multi-stage curriculum scripts for Hierarchical Mini-Brain models.

Modules:
- `launch_v5_12h_curriculum`: Entry point to prepare datasets, verify ONNX parity, and launch the 12-hour supervised curriculum.
- `run_overnight_curriculum`: Stage supervisor managing true-resume transitions, physical pre-validations, and deterministic evaluation gates.
- `continue_minibrain`: Stage directory builder for lossless true-resume (`RESUME` mode in `train_agent.py`) and zero-padded observation extension (`collision_primitives` + `stamina_obs`).
- `prepare_overnight_captures`: Converts Unity `MotionBricksMovement` captures and builds `combined.pt`, `panel.pt`, and `regular_panel.pt`.
- `prepare_paired_attacks`: Builds opposite-facing paired strike clips (`attacks.pt`) for 2-character combat balance training.
- `overnight_watchdog`: Independent hard-deadline process monitor and `systemd-inhibit` wrapper.
"""
