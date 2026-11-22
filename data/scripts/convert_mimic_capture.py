"""Convert reviewed Unity .training.json examples into motions and a reset manifest.

python data/scripts/convert_mimic_capture.py output_directory example.training.json [...]
Outputs dataset.yaml (motion list) and captured_resets.json (explicit state mapping).

Unity: enable Mimic Target Recorder; Capture history or F8 saves the last X seconds
under Captures/Mimic. Tools > Mimic > Review capture opens the timeline. Select an
inclusive start/end with at least one frame of pre-roll; export .training.json.
The review shows actual state (cyan), target (orange), body error and root speed.

Training experiment configuration:
  motion_lib_config.motion_file = "<output>/dataset.yaml"
  env_config.captured_reset_manifest = "<output>/captured_resets.json"
  env_config.ref_respawn_offset = 0
  env_config.recovery_reset.recovery_prob = 0
  env_config.motion_manager.realign_motion_with_humanoid_on_each_step = False
  robot_config.reset_noise = None
Use the captured policy timestep, SMPL skeleton and matching action/gain settings.
Captured motions always reset at their curated start; ordinary motions keep their
normal sampling behavior. No motion clipping or independent recentering is allowed.

V1 supports single-character flat-ground examples, with authored velocities,
previous raw actions, pre-roll pose history and stamina. It does not reconstruct
opponents, props, external forces, recurrent policy memory or physics solver caches.
Contact labels are estimated from position/velocity, not restored contact impulses.
The target is the recorded current-time trajectory; original future-target inputs
are retained for diagnostics but are not replayed as a separate target schedule.
Start with deterministic evaluation; compare held-out recovery and baseline clips
before treating captures as evidence of a model improvement.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
import yaml
from protomotions.utils.mimic_capture import load_example


def convert(output, examples):
    output = Path(output)
    # Validate every input before creating a partial dataset.
    loaded = [(Path(path), *load_example(path)) for path in examples]
    names = [path.name.removesuffix(".training.json").removesuffix(".json") for path, *_ in loaded]
    if len(set(names)) != len(names):
        raise ValueError("Example filenames must be unique")
    planned = [output / name for name in ("dataset.yaml", "captured_resets.json")]
    planned += [output / (name + ext) for name in names for ext in (".motion", ".training.json")]
    if any(path.exists() for path in planned):
        raise FileExistsError("Output exists; choose a fresh output directory")
    output.mkdir(parents=True, exist_ok=True)
    manifest, motions = [], []
    for name, (_, data, target, _) in zip(names, loaded):
        motion, example = name + ".motion", name + ".training.json"
        torch.save(target.to_dict(), output / motion)
        (output / example).write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
        manifest.append(dict(motion=motion, example=example))
        motions.append(dict(file=motion, weight=1.0))
    (output / "captured_resets.json").write_text(json.dumps(dict(version=1, examples=manifest), indent=2), encoding="utf-8")
    (output / "dataset.yaml").write_text(yaml.safe_dump(dict(motions=motions)), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("examples", type=Path, nargs="+")
    args = parser.parse_args()
    convert(args.output, args.examples)
