# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test trained agents and visualize their behavior.

This script loads trained checkpoints and runs agents in the simulation environment
for inference, visualization, and analysis. It supports interactive controls,
video recording, and motion playback.

Motion Playback
---------------

For kinematic motion playback (no physics simulation)::

    PYTHON_PATH protomotions/inference_agent.py \\
        --config-name play_motion \\
        +robot=smpl \\
        +simulator=isaacgym \\
        +motion_file=data/motions/walk.motion

Inference Config System
------------------------

Inference loads frozen configs from resolved_configs_inference.pt and applies inference-specific overrides.

Override Priority:

1. CLI overrides (--overrides) - Highest (runtime control)
2. Experiment inference overrides (apply_inference_overrides) - High (experiment-specific inference settings)
3. Frozen configs from resolved_configs.pt - Lowest (exact training configs)

Note: configure_robot_and_simulator() is NOT called during inference (already baked into frozen configs).

Keyboard Controls
-----------------

During inference, these controls are available:

- **J**: Apply random forces to test robustness
- **R**: Reset all environments
- **O**: Toggle camera view
- **L**: Start/stop video recording
- **Q**: Quit
- **W/A/S/D**: Move target when running with ``--command-source target=keyboard``

Fighting-mimic interference (robustness testing)
------------------------------------------------

For fighting-mimic checkpoints, two flags re-enable training-time interference so
you can watch the policy cope with it live (both are no-ops on models without the
projectile pool / stamina bodies):

- ``--throw`` (optionally ``--auto-throw-prob P``): stochastically throw projectiles
  at the character each step. Auto-creates a projectile pool if the checkpoint has
  none (e.g. the Tier-1 base).
- ``--randomize-stamina`` (optionally ``--stamina-range LO HI``): randomize each
  body's joint-stiffness scale per episode (BUILT_IN_PD gains written on reset).

Example::

    PYTHON_PATH protomotions/inference_agent.py --simulator isaaclab --num-envs 16 \\
        --checkpoint results/smpl_fight_multichar/last.ckpt \\
        --throw --auto-throw-prob 0.05 --randomize-stamina --stamina-range 0.75 1.0

Example
-------
>>> # Test with custom settings
>>> # PYTHON_PATH protomotions/inference_agent.py \\
>>> #     +robot=smpl \\
>>> #     +simulator=isaacgym \\
>>> #     +checkpoint=results/tracker/last.ckpt \\
>>> #     motion_file=data/motions/test.pt \\
>>> #     num_envs=16
"""


def create_parser():
    """Create and configure the argument parser for inference."""
    parser = argparse.ArgumentParser(
        description="Test trained reinforcement learning agent",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required arguments
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to checkpoint file to test"
    )
    parser.add_argument(
        "--compare-checkpoint",
        type=str,
        default=None,
        help=(
            "Optional second checkpoint to run side-by-side in the same simulator window. "
            "Even envs (0, 2, 4, ...) run --checkpoint; odd envs (1, 3, 5, ...) run "
            "--compare-checkpoint on the exact same synchronized motion clips."
        ),
    )
    parser.add_argument(
        "--pair-spacing",
        type=float,
        default=1.5,
        help="Y-axis spacing (meters) between each (Policy A, Policy B) character pair when --compare-checkpoint is used.",
    )
    parser.add_argument(
        "--max-compare-steps",
        type=int,
        default=None,
        help="Optional maximum number of steps to run in --compare-checkpoint mode before exiting.",
    )
    # Optional arguments
    parser.add_argument(
        "--full-eval",
        action="store_true",
        default=False,
        help="Run full evaluation instead of simple inference",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=False,
        help="Run simulation in headless mode",
    )
    parser.add_argument(
        "--simulator",
        type=str,
        required=True,
        help="Simulator to use (e.g., 'isaacgym', 'isaaclab', 'newton', 'genesis')",
    )
    parser.add_argument(
        "--num-envs", type=int, default=1, help="Number of parallel environments to run"
    )
    parser.add_argument(
        "--motion-file",
        type=str,
        required=False,
        default=None,
        help="Path to motion file for inference. If not provided, will use the motion file from the checkpoint.",
    )
    parser.add_argument(
        "--scenes-file", type=str, default=None, help="Path to scenes file (optional)"
    )
    parser.add_argument(
        "--overrides",
        nargs="*",
        default=[],
        help="Config overrides in format key=value (e.g., env.max_episode_length=5000 simulator.headless=True)",
    )
    parser.add_argument(
        "--command-source",
        nargs="*",
        default=[],
        help=(
            "Override task command sources for inference, e.g. "
            "target=keyboard. A bare value applies to the single target "
            "control component."
        ),
    )

    # --- Fighting-mimic robustness toggles (interference at inference time) -------
    parser.add_argument(
        "--throw",
        action="store_true",
        default=False,
        help=(
            "Enable stochastic auto-throwing of projectiles at the character "
            "(the Tier-2 'thrown colliders' interference). Uses --auto-throw-prob, "
            "or 0.05 if that is not given. The 'J' key also throws manually."
        ),
    )
    parser.add_argument(
        "--auto-throw-prob",
        type=float,
        default=None,
        help=(
            "Per-env, per-step probability of auto-throwing a projectile. Implies "
            "--throw. Training used ~0.01; try 0.02-0.1 to see interference more "
            "often during inference."
        ),
    )
    parser.add_argument(
        "--randomize-stamina",
        action="store_true",
        default=False,
        help=(
            "Randomize per-body stamina (the joint-stiffness scale) each episode, "
            "so joints are weaker/stiffer/uneven. Uses --stamina-range, or the "
            "checkpoint's configured range if that is not given."
        ),
    )
    parser.add_argument(
        "--stamina-range",
        type=float,
        nargs=2,
        default=None,
        metavar=("LO", "HI"),
        help=(
            "Range to sample per-body stamina from (implies --randomize-stamina). "
            "1.0 == nominal strength; start with 0.75 1.0."
        ),
    )

    return parser


# Parse arguments first (argparse is safe, doesn't import torch)
import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

# A direct file launch puts protomotions/ rather than the repository root on
# sys.path. Prefer the checkout containing this script over an editable install
# of another checkout, before importing any ProtoMotions or simulator modules.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

parser = create_parser()
args, unknown_args = parser.parse_known_args()

# Import simulator before torch - isaacgym/isaaclab must be imported before torch
# This also returns AppLauncher if using isaaclab, None otherwise
from protomotions.utils.simulator_imports import import_simulator_before_torch  # noqa: E402

AppLauncher = import_simulator_before_torch(args.simulator)

# Now safe to import everything else including torch
import logging  # noqa: E402
import torch  # noqa: E402
from protomotions.utils.hydra_replacement import get_class  # noqa: E402
from protomotions.utils.fabric_config import FabricConfig  # noqa: E402
from lightning.fabric import Fabric  # noqa: E402

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s: %(message)s")

log = logging.getLogger(__name__)


# def tmp_enable_domain_randomization(robot_cfg, simulator_cfg, env_cfg):
#     """Example for quick inference-only config experiments.
#
#     Keep this commented out unless you are doing a local smoke test and need a
#     richer temporary override than the CLI can express. For reusable behavior,
#     put the override in an experiment file's apply_inference_overrides hook.
#     """
#     from protomotions.simulator.base_simulator.config import (
#         # FrictionDomainRandomizationConfig,
#         CenterOfMassDomainRandomizationConfig,
#         DomainRandomizationConfig,
#     )
#
#     # env_cfg.terrain.sim_config.static_friction = 0.01
#     # env_cfg.terrain.sim_config.dynamic_friction = 0.01
#
#     simulator_cfg.domain_randomization = DomainRandomizationConfig(
#         # Uncomment to enable action noise and friction randomization:
#         # action_noise=ActionNoiseDomainRandomizationConfig(
#         #     action_noise_range=(-0.01, 0.01),
#         #     dof_names=[".*"],
#         #     dof_indices=None,
#         # ),
#         # friction=FrictionDomainRandomizationConfig(
#         #     num_buckets=64,
#         #     static_friction_range=(0.0, 1.0),
#         #     dynamic_friction_range=(0.0, 1.0),
#         #     restitution_range=(0.0, 0.0),
#         #     body_names=[".*"],
#         #     body_indices=None,
#         # ),
#     )
#     log.info("Enabled domain randomization for testing")
#

def apply_command_source_overrides(env_config, command_source_specs):
    """Apply inference-only task command source overrides."""
    if len(command_source_specs) == 0:
        return

    from protomotions.envs.control.target_control import (
        KeyboardTargetCommandSourceConfig,
        RandomTargetCommandSourceConfig,
        TargetControlConfig,
    )

    control_components = env_config.control_components
    for spec in command_source_specs:
        if "=" in spec:
            component_name, source_name = spec.split("=", 1)
        else:
            target_components = [
                name
                for name, component in control_components.items()
                if isinstance(component, TargetControlConfig)
            ]
            if len(target_components) != 1:
                raise ValueError(
                    "Bare --command-source values require exactly one "
                    "TargetControlConfig component"
                )
            component_name = target_components[0]
            source_name = spec

        if component_name not in control_components:
            raise ValueError(
                f"Cannot override command source for unknown control component "
                f"'{component_name}'"
            )

        component_config = control_components[component_name]
        if not isinstance(component_config, TargetControlConfig):
            raise ValueError(
                f"Command source override '{component_name}={source_name}' only "
                "supports TargetControlConfig components"
            )

        source_name = source_name.lower()
        if source_name in ("keyboard", "manual", "user", "user-control"):
            component_config.command_source = KeyboardTargetCommandSourceConfig()
        elif source_name in ("random", "training"):
            component_config.command_source = RandomTargetCommandSourceConfig()
        else:
            raise ValueError(
                f"Unsupported command source '{source_name}' for component "
                f"'{component_name}'"
            )


def main():
    # Re-use the parser and args from module level
    global parser, args
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)

    # Load frozen configs from resolved_configs.pt (exact reproducibility)
    resolved_configs_path = checkpoint.parent / "resolved_configs_inference.pt"
    assert (
        resolved_configs_path.exists()
    ), f"Could not find resolved configs at {resolved_configs_path}"

    log.info(f"Loading resolved configs from {resolved_configs_path}")
    resolved_configs = torch.load(
        resolved_configs_path, map_location="cpu", weights_only=False
    )

    robot_config = resolved_configs["robot"]
    simulator_config = resolved_configs["simulator"]
    terrain_config = resolved_configs.get("terrain")
    scene_lib_config = resolved_configs["scene_lib"]
    motion_lib_config = resolved_configs["motion_lib"]
    env_config = resolved_configs["env"]
    agent_config = resolved_configs["agent"]

    # Check if we need to switch simulators
    # Extract simulator name from current config's _target_
    current_simulator = simulator_config._target_.split(
        "."
    )[
        -3
    ]  # e.g., "isaacgym" from "protomotions.simulator.isaacgym.simulator.IsaacGymSimulator"

    if args.simulator != current_simulator:
        log.info(
            f"Switching simulator from '{current_simulator}' (training) to '{args.simulator}' (inference)"
        )
        from protomotions.simulator.factory import update_simulator_config_for_test

        simulator_config = update_simulator_config_for_test(
            current_simulator_config=simulator_config,
            new_simulator=args.simulator,
            robot_config=robot_config,
        )
    # # Temporary: Enable domain randomization for local inference testing.
    # # Prefer --overrides or apply_inference_overrides for reusable changes.
    # tmp_enable_domain_randomization(robot_config, simulator_config, env_config)

    # from protomotions.robot_configs.base import ControlType
    # robot_config.control.control_type = ControlType.PROPORTIONAL

    # Apply CLI runtime overrides
    if args.compare_checkpoint is not None:
        compare_ckpt_path = Path(args.compare_checkpoint)
        resolved_b_path = compare_ckpt_path.parent / "resolved_configs_inference.pt"
        if not resolved_b_path.exists():
            resolved_b_path = compare_ckpt_path.parent / "resolved_configs.pt"
        if resolved_b_path.exists():
            rc_b_pre = torch.load(resolved_b_path, map_location="cpu", weights_only=False)
            env_cfg_b_pre = rc_b_pre.get("env", None)
            if (
                env_cfg_b_pre is not None
                and getattr(env_cfg_b_pre, "observation_components", None) is not None
            ):
                if env_config.observation_components is None:
                    env_config.observation_components = {}
                for obs_k, obs_v in env_cfg_b_pre.observation_components.items():
                    if obs_k not in env_config.observation_components:
                        log.info(
                            f"Merging observation component '{obs_k}' from compare-checkpoint into env_config"
                        )
                        env_config.observation_components[obs_k] = obs_v
                    else:
                        # Also register under a '__compare_b_' alias so if Policy A and Policy B
                        # have different static_params (e.g. v5 include_inward_loads=True vs v4 False),
                        # Policy B receives its exact expected observation tensor.
                        env_config.observation_components[f"__compare_b_{obs_k}"] = obs_v

    if args.num_envs is not None:
        if args.compare_checkpoint is not None and args.num_envs < 2:
            args.num_envs = 2
        if args.compare_checkpoint is not None and args.num_envs % 2 != 0:
            args.num_envs += 1
        log.info(f"CLI override: num_envs = {args.num_envs}")
        simulator_config.num_envs = args.num_envs
    elif args.compare_checkpoint is not None:
        if simulator_config.num_envs < 2:
            simulator_config.num_envs = 2
        elif simulator_config.num_envs % 2 != 0:
            simulator_config.num_envs += 1

    if args.motion_file is not None:
        log.info(f"CLI override: motion_file = {args.motion_file}")
        motion_lib_config.motion_file = args.motion_file  # Always present
        motion_lib_config.motion_file_shard_indices = None

    if args.scenes_file is not None:
        # Normalise "None"/"null" strings to actual None (disable scenes)
        scenes_file = (
            None if args.scenes_file.lower() in ("none", "null") else args.scenes_file
        )
        log.info(f"CLI override: scenes_file = {scenes_file}")
        scene_lib_config.scene_file = scenes_file
        if scenes_file is None:
            scene_lib_config.asset_root = None
        # Recompute asset_root from the new scene file path (experiment's
        # asset_root may point to a different machine, e.g. lustre vs local)
        elif scene_lib_config.asset_root is not None:
            import os

            scene_lib_config.asset_root = os.path.dirname(
                os.path.dirname(os.path.abspath(scenes_file))
            )

    if args.headless is not None:
        log.info(f"CLI override: headless = {args.headless}")
        simulator_config.headless = args.headless

    # Fighting-mimic interference toggles. Applied before the generic --overrides
    # block (so an explicit --overrides key still wins) and before the simulator /
    # env are built, which is required: the projectile pool is allocated at build
    # time, and stamina bodies must exist before the env resets.
    if args.throw or args.auto_throw_prob is not None:
        from protomotions.simulator.base_simulator.config import ProjectileConfig

        prob = args.auto_throw_prob if args.auto_throw_prob is not None else 0.05
        if simulator_config.projectile is None or simulator_config.projectile.num_projectiles == 0:
            # Checkpoint has no projectile pool baked in (e.g. Tier-1 base): create
            # one with the gentler fight defaults so cubes exist to throw.
            simulator_config.projectile = ProjectileConfig(
                speed_range=(12.0, 22.0), density=300.0, num_projectiles=3,
                shapes=("box", "sphere", "capsule")
            )
        simulator_config.projectile.auto_throw_enabled = True
        simulator_config.projectile.auto_throw_prob = prob
        log.info(f"CLI override: auto-throw projectiles enabled (prob={prob})")

    if args.randomize_stamina or args.stamina_range is not None:
        env_config.randomize_body_stamina = True
        if args.stamina_range is not None:
            env_config.body_stamina_range = tuple(args.stamina_range)
        log.info(
            "CLI override: body-stamina randomization enabled, range="
            f"{tuple(env_config.body_stamina_range)}"
        )

    # Parse and apply general CLI overrides
    from protomotions.utils.config_utils import (
        parse_cli_overrides,
        apply_config_overrides,
    )

    cli_overrides = parse_cli_overrides(args.overrides) if args.overrides else None

    if cli_overrides:
        apply_config_overrides(
            cli_overrides,
            env_config,
            simulator_config,
            robot_config,
            agent_config,
            terrain_config,
            motion_lib_config,
            scene_lib_config,
        )

    if args.command_source:
        log.info(f"CLI override: command_source = {args.command_source}")
        apply_command_source_overrides(env_config, args.command_source)

    motion_lib_config.validate()

    # Create fabric config for inference (simplified)
    # MuJoCo is CPU-only, so force CPU accelerator
    accelerator = "cpu" if args.simulator == "mujoco" else "gpu"
    fabric_config = FabricConfig(
        accelerator=accelerator,
        devices=1,
        num_nodes=1,
        loggers=[],  # No loggers needed for inference
        callbacks=[],  # No callbacks needed for inference
    )
    fabric: Fabric = Fabric(**fabric_config.as_kwargs())
    fabric.launch()

    # Setup IsaacLab simulation_app if using IsaacLab simulator
    simulator_extra_params = {}
    if args.simulator == "isaaclab":
        # Old checkpoints may still have w_last=False from IsaacLab 2.x.
        if hasattr(simulator_config, "w_last") and not simulator_config.w_last:
            log.info(
                "Overriding w_last=False -> True for IsaacLab 3 (xyzw quaternions)"
            )
            simulator_config.w_last = True
        app_launcher_flags = {"headless": args.headless, "device": str(fabric.device)}
        if not args.headless:
            app_launcher_flags["visualizer"] = ["kit"]
        app_launcher = AppLauncher(app_launcher_flags)
        simulator_extra_params["simulation_app"] = app_launcher.app

    # Convert friction for simulator compatibility
    from protomotions.simulator.base_simulator.utils import (
        convert_friction_for_simulator,
    )

    terrain_config, simulator_config = convert_friction_for_simulator(
        terrain_config, simulator_config
    )

    # Create components
    from protomotions.utils.component_builder import build_all_components

    save_dir_for_weights = (
        getattr(env_config, "save_dir", None)
        if hasattr(env_config, "save_dir")
        else None
    )
    components = build_all_components(
        terrain_config=terrain_config,
        scene_lib_config=scene_lib_config,
        motion_lib_config=motion_lib_config,
        simulator_config=simulator_config,
        robot_config=robot_config,
        device=fabric.device,
        save_dir=save_dir_for_weights,
        **simulator_extra_params,  # simulation_app for IsaacLab
    )

    terrain = components["terrain"]
    scene_lib = components["scene_lib"]
    motion_lib = components["motion_lib"]
    simulator = components["simulator"]

    # Create env (auto-initializes simulator)
    from protomotions.envs.base_env.env import BaseEnv

    EnvClass = get_class(env_config._target_)
    env: BaseEnv = EnvClass(
        config=env_config,
        robot_config=robot_config,
        device=fabric.device,
        terrain=terrain,
        scene_lib=scene_lib,
        motion_lib=motion_lib,
        simulator=simulator,
    )

    # Determine root_dir for agent based on checkpoint path
    agent_kwargs = {}
    checkpoint_path = Path(args.checkpoint)
    agent_kwargs["root_dir"] = checkpoint_path.parent

    # Create agent
    from protomotions.agents.base_agent.agent import BaseAgent

    # agent_config.evaluator.eval_metric_keys = [
    #     "gt_err",
    #     "gr_err_degrees",
    #     "pow_rew",
    #     "gt_left_foot_contact",
    #     "gt_right_foot_contact",
    #     "pred_left_foot_contact",
    #     "pred_right_foot_contact"
    # ]
    AgentClass = get_class(agent_config._target_)
    agent: BaseAgent = AgentClass(
        config=agent_config, env=env, fabric=fabric, **agent_kwargs
    )

    agent.setup()
    agent.load(args.checkpoint, load_env=False, load_training_state=False)
    headless = getattr(env.simulator, "headless", True)
    ui = getattr(env.simulator, "user_interface", None)
    if not headless and ui is not None:
        help_text = ui.help_text()
        if help_text:
            log.info("Viewer keybinds:\n%s", help_text)

    try:
        if args.full_eval:
            agent.evaluator.eval_count = 0
            evaluation_log, evaluated_score, num_eval_items = (
                agent.evaluator.evaluate()
            )

            # Print evaluation metrics
            print("\n" + "=" * 60)
            print("EVALUATION RESULTS")
            print("=" * 60)
            for key, value in sorted(evaluation_log.items()):
                print(f"  {key}: {value:.6f}")
            print(f"  Items Evaluated: {num_eval_items}")
            print("=" * 60)
            if evaluated_score is not None:
                print(f"  Overall Score: {evaluated_score:.6f}")
            print("=" * 60 + "\n")
        elif args.compare_checkpoint is not None:
            run_side_by_side_comparison(
                env=env,
                agent_a=agent,
                checkpoint_a=Path(args.checkpoint),
                checkpoint_b=Path(args.compare_checkpoint),
                pair_spacing=float(args.pair_spacing),
                max_steps=args.max_compare_steps,
            )
        else:
            agent.evaluator.simple_test_policy(collect_metrics=True)
    finally:
        # Ensure simulator viewer is properly closed (prevents hangs)
        if hasattr(env.simulator, "shutdown"):
            env.simulator.shutdown()


def run_side_by_side_comparison(
    env,
    agent_a,
    checkpoint_a: Path,
    checkpoint_b: Path,
    pair_spacing: float = 1.5,
    max_steps: int = None,
) -> None:
    """Run two checkpoints side-by-side in synchronized (even=A, odd=B) environment pairs."""
    import inspect
    from tensordict import TensorDict

    resolved_b_path = checkpoint_b.parent / "resolved_configs_inference.pt"
    if not resolved_b_path.exists():
        resolved_b_path = checkpoint_b.parent / "resolved_configs.pt"
    rc_b = torch.load(resolved_b_path, map_location="cpu", weights_only=False)
    agent_cfg_b = rc_b["agent"]
    env_cfg_b = rc_b["env"]

    ModelClassB = get_class(agent_cfg_b.model._target_)
    model_b = ModelClassB(config=agent_cfg_b.model).to(env.device)

    def _build_obs_td_for_b(obs_dict: dict) -> TensorDict:
        b_dict = dict(obs_dict)
        for k in list(obs_dict.keys()):
            alias_k = f"__compare_b_{k}"
            if alias_k in obs_dict:
                b_dict[k] = obs_dict[alias_k]
        return agent_a.obs_dict_to_tensordict(b_dict)

    # Materialize lazy modules in model_b using a dummy observation from env
    obs_init, _ = env.reset()
    obs_init = agent_a.add_agent_info_to_obs(obs_init)
    obs_td_init_b = _build_obs_td_for_b(obs_init)
    with torch.no_grad():
        model_b(obs_td_init_b)

    ckpt_b_data = torch.load(checkpoint_b, map_location=env.device, weights_only=False)
    model_b.load_state_dict(ckpt_b_data["model"], strict=True)
    model_b.eval()
    agent_a.eval()

    num_envs = env.num_envs
    even_ids = torch.arange(0, num_envs, 2, device=env.device, dtype=torch.long)
    odd_ids = torch.arange(1, num_envs, 2, device=env.device, dtype=torch.long)

    # Move action_config_b tensors to env.device and wrap env._process_action so
    # even_ids use Policy A's action_config (e.g., tanh) and odd_ids use Policy B's
    # action_config (e.g., clamp), while keeping raw actions intact in state_history.
    orig_process_action = env._process_action
    action_cfg_b = getattr(env_cfg_b, "action_config", None)
    if action_cfg_b is not None:
        action_cfg_b = {
            k: (v.to(env.device) if isinstance(v, torch.Tensor) else v)
            for k, v in action_cfg_b.items()
        }

        def _process_action_pair(action: torch.Tensor, context) -> dict:
            out_a = orig_process_action(action, context)
            fn_b = action_cfg_b["fn"]
            params_b = {k: v for k, v in action_cfg_b.items() if k != "fn"}
            if (
                "stamina" in inspect.signature(fn_b).parameters
                and getattr(env, "_stamina", None) is not None
            ):
                params_b["stamina"] = env._stamina
            out_b = fn_b(action=action, **params_b)
            merged = {}
            for k in out_a.keys():
                t = out_a[k].clone()
                if k in out_b:
                    t[odd_ids] = out_b[k][odd_ids]
                merged[k] = t
            return merged

        env._process_action = _process_action_pair

    def _sync_pairs(reset_env_ids: torch.Tensor) -> None:
        """Synchronize motion_ids, motion_times, and side-by-side positions for reset pairs."""
        if reset_env_ids is None:
            pair_ids = torch.arange(num_envs // 2, device=env.device, dtype=torch.long)
        elif reset_env_ids.numel() == 0:
            return
        else:
            pair_ids = torch.unique(reset_env_ids // 2, sorted=True)

        ev = pair_ids * 2
        od = pair_ids * 2 + 1
        all_ids = torch.stack([ev, od], dim=1).reshape(-1)

        if env.motion_manager is not None:
            env.motion_manager.sample_motions(ev)
            env.motion_manager.motion_ids[od] = env.motion_manager.motion_ids[ev]
            env.motion_manager.motion_times[od] = env.motion_manager.motion_times[ev]

            m_ids = env.motion_manager.motion_ids[all_ids]
            m_times = env.motion_manager.motion_times[all_ids]
            new_states, new_obj_states = env.compute_ref_reset_state(
                all_ids, m_ids, m_times, sample_flat=True
            )
            ref_state = env.motion_lib.get_motion_state(m_ids, m_times)
            from protomotions.simulator.base_simulator.simulator_state import ResetState

            # Keep pairs anchored well inside the +X/+Y terrain interior (x=40.0, y=40.0 + pair_idx * stride)
            # so neither robot walks off the (0, 0, 0) terrain corner and the camera always frames both.
            if env.scene_lib.num_scenes() == 0:
                ref_root_ev = env.motion_lib.get_motion_state(
                    env.motion_manager.motion_ids[ev],
                    env.motion_manager.motion_times[ev],
                ).rigid_body_pos[:, 0, :]
                stride_y = max(pair_spacing * 2.5, 4.0)
                env.respawn_root_offset[ev, 0] = 40.0 - ref_root_ev[:, 0]
                env.respawn_root_offset[ev, 1] = (
                    40.0 + pair_ids.to(dtype=torch.float32) * stride_y - ref_root_ev[:, 1]
                )

            # Place odd env (Policy B) right next to even env (Policy A) offset by +pair_spacing in Y
            env.respawn_root_offset[od, 0] = env.respawn_root_offset[ev, 0]
            env.respawn_root_offset[od, 1] = env.respawn_root_offset[ev, 1] + pair_spacing
            env.respawn_root_offset[od, 2] = env.respawn_root_offset[ev, 2]

            new_states = ResetState.from_robot_state(ref_state).clone()
            new_states.root_pos += env.respawn_root_offset[all_ids]
            env.simulator.reset_envs(new_states, new_obj_states, all_ids)

            # Reframe camera on Pair 0 whenever Pair 0 resets in GUI mode
            if not getattr(env.simulator, "headless", True) and (pair_ids == 0).any():
                import numpy as np

                root_0 = new_states.root_pos[0].detach().cpu().numpy()
                eye = root_0 + np.array([0.0, -5.0, 1.2])
                target = root_0 + np.array([0.0, 0.5 * pair_spacing, 0.2])
                if hasattr(env.simulator, "_cam_prev_char_pos"):
                    env.simulator._cam_prev_char_pos = root_0.copy()
                if hasattr(env.simulator, "_sim") and hasattr(
                    env.simulator._sim, "set_camera_view"
                ):
                    env.simulator._sim.set_camera_view(eye.tolist(), target.tolist())
                if hasattr(env.simulator, "_perspective_view"):
                    try:
                        env.simulator._perspective_view.set_camera_view(eye, target)
                    except Exception:
                        pass

            if env.state_history is not None:
                mask_false = torch.zeros(
                    all_ids.numel(), dtype=torch.bool, device=env.device
                )
                env._reset_state_history(all_ids, mask_false, all_ids, m_ids, m_times)
            env.control_manager.reset(all_ids)
            env.progress_buf[all_ids] = 0
            env.reset_buf[all_ids] = False
            env.terminate_buf[all_ids] = False
            env._current_raw_action[all_ids] = 0.0
            env._current_processed_action[all_ids] = 0.0
            env._current_context = None

    name_a = f"{checkpoint_a.parent.name}/{checkpoint_a.name}"
    name_b = f"{checkpoint_b.parent.name}/{checkpoint_b.name}"
    print("\n" + "=" * 78)
    print("SIDE-BY-SIDE LIVE COMPARISON")
    print(f"  Even Envs [0, 2, ...] (Left) : Policy A = {name_a}")
    print(f"  Odd  Envs [1, 3, ...] (Right, +{pair_spacing}m Y): Policy B = {name_b}")
    print("  Both characters in each pair track the EXACT same motion clip in sync.")
    print("  Press 'R' in viewer to resample motions, 'J' to push, Ctrl+C to stop.")
    print("=" * 78 + "\n")

    _sync_pairs(None)
    obs = env.get_obs()
    step = 0
    falls_a = 0
    falls_b = 0

    try:
        while True:
            agent_a.pre_collect_step(step)
            obs = agent_a.add_agent_info_to_obs(obs)
            obs_td = agent_a.obs_dict_to_tensordict(obs)

            with torch.no_grad():
                td_a = agent_a.model._actor(obs_td.clone())
                act_a = td_a["mean_action"]

                obs_td_b = _build_obs_td_for_b(obs)
                td_b = model_b._actor(obs_td_b)
                act_b = td_b["mean_action"]

            combined_action = act_a.clone()
            combined_action[odd_ids] = act_b[odd_ids]

            obs, _, dones, terminated, _ = env.step(combined_action)

            if terminated.any():
                falls_a += int(terminated[even_ids].sum().item())
                falls_b += int(terminated[odd_ids].sum().item())

            if (env.progress_buf == 0).all():
                # User pressed 'R' in viewer to reset all environments
                _sync_pairs(None)
                obs = env.get_obs()
            elif dones.any():
                done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
                _sync_pairs(done_ids)
                obs = env.get_obs()

            step += 1
            if step % 150 == 0:
                print(
                    f"[Step {step:5d}] Cumulative Falls/Terminations -> "
                    f"Policy A ({checkpoint_a.parent.name}): {falls_a} | "
                    f"Policy B ({checkpoint_b.parent.name}): {falls_b}",
                    flush=True,
                )
            if max_steps is not None and step >= max_steps:
                print(
                    f"Reached max_compare_steps={max_steps}. Total falls -> "
                    f"Policy A ({checkpoint_a.parent.name}): {falls_a} | "
                    f"Policy B ({checkpoint_b.parent.name}): {falls_b}",
                    flush=True,
                )
                break
    except KeyboardInterrupt:
        print(
            f"\nStopped after {step} steps. Total falls -> "
            f"Policy A ({checkpoint_a.parent.name}): {falls_a} | "
            f"Policy B ({checkpoint_b.parent.name}): {falls_b}"
        )


if __name__ == "__main__":
    main()
