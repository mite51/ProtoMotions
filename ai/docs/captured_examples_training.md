# Using Unity mimic captures for training on another machine

This guide covers Unity capture export, transfer, conversion, and ProtoMotions
training. OVMiniBrain is a native inference viewer; run the conversion and
training commands below from the **ProtoMotions repository**, in its configured
training environment. Installing OVMiniBrain alone does not install a training
simulator or provide captured-state replay in its inference runner.

## Where each part runs

- **Unity / Protomotion3:** records and reviews `.capture.json` files, then exports
  selected `.training.json` examples. This workflow does not add a recorder to
  the native OVMiniBrain viewer.
- **ProtoMotions on the training machine:** converts the examples, restores paired
  initial states, and trains/evaluates the policy. Transfer the current capture
  implementation along with the examples.
- **OVMiniBrain:** runs the exported hierarchical ONNX controller and cached
  `.pmc` animation files after training. A `.pmc` cache alone does not contain
  the capture manifest or physical reset history needed for capture training.

## 1. Capture and select examples in Unity

1. Enable the `MimicTargetRecorder` component on the character with
   `SimpleHumanoidObservations`. In Play mode, allow enough history to accumulate.
2. Press **F8** or **Capture history**. By default, the recorder writes
   `Captures/Mimic/<name>_<capture-id>.capture.json` under the Unity project root.
   Wait for the recorder to report that saving finished before copying the file.
3. Open **Tools > Mimic > Review capture**, then open the `.capture.json` file.
   Cyan shows the actual character; orange shows the requested target. Inspect
   the body error and root speed around the behavior you want to improve.
4. Choose inclusive start/end frames within one continuous segment. Include the
   lead-in to a failure rather than only the final fallen pose. There must be at
   least two target frames and some history before the start. For a policy with
   `num_state_history_steps=N`, retain at least **N preceding frames**, giving
   `N+1` initial-history samples including the selected start. The current base
   MLP uses N=2. The exporter retains up to 120 preceding frames automatically,
   but cannot recover history from before the recording buffer or a reset.
5. Give each example a unique filename and select **Export training example...**
   to save `<name>.training.json`. Keep the raw `.capture.json` too, so the window
   can be reviewed or selected again later.

Supported v1 examples have one SMPL character on flat ground at Z=0. Do not use
windows that cross resets, teleports, or timing discontinuities. Avoid windows
whose continuation requires an opponent, prop, or additional external force:
those interactions are not reconstructed. A post-impact window can preserve the
resulting pose and velocity, but does not replay the impact or ongoing contact.

## 2. What to send to the training machine

Send the reviewed `.training.json` files, plus the raw captures for diagnosis.
For fine-tuning, also send the matching **training checkpoint** and its companion
configuration files; an ONNX model alone is not a training checkpoint. Preserve
the checkpoint directory, including `resolved_configs.pt`,
`resolved_configs_inference.pt`, and its experiment source/reference files.

Include a small text note alongside each capture batch:

- Unity and ProtoMotions source revisions, including any uncommitted capture
  changes. The other machine must actually contain the new converter, reset
  support, and their dependencies; a commit hash without those changes is
  insufficient.
- Source model/checkpoint identity and deployment configuration/fingerprint.
  Preserve the actual deployment settings as well: the fingerprint is useful for
  identification, but the importer does not reconstruct or enforce all settings
  from it.
- Capture sample rate / policy timestep, skeleton and body/DOF ordering, action
  convention and scaling, PD gains, and relevant physics settings.
- What went wrong, what improvement is expected, selected frame range, and which
  examples are reserved for evaluation rather than training.

Use unique names such as `jab_recovery_001.training.json`. Files from different
folders with identical basenames cannot be converted together. Keep a batch
unchanged once training starts so a run can be reproduced.

## 3. Convert on the training machine

Activate the working ProtoMotions environment and change to that repository's
root. These commands use paths relative to that root, so the checkout location
can differ between machines. Copy the examples into `incoming/mimic_batch_001/`.

```sh
python data/scripts/convert_mimic_capture.py data/mimic/batch_001 incoming/mimic_batch_001/jab_recovery_001.training.json incoming/mimic_batch_001/jab_recovery_002.training.json
```

Explicit filenames work in PowerShell and Linux shells. Do not rely on wildcard
expansion behaving the same on both. Choose a new output directory for every
batch: the converter refuses to overwrite existing output files.

The output is a portable folder:

```text
data/mimic/batch_001/
  dataset.yaml
  captured_resets.json
  jab_recovery_001.motion
  jab_recovery_001.training.json
  jab_recovery_002.motion
  jab_recovery_002.training.json
```

`dataset.yaml` lists target trajectories. `captured_resets.json` explicitly pairs
them with captured physical initial states and history. **Both are required** for
captured-state training: loading only the motions loses the captured reset
behavior. If converting before transfer, send this entire folder, preserving
relative paths. The generated YAML and manifest use relative filenames; avoid
introducing Windows drive paths into a batch intended for Linux.

## 4. Configure and launch training

Use the experiment compatible with the source policy. For OVMiniBrain's
hierarchical controller, the starting point is
`examples/experiments/mimic/smpl_hierarchical_mlp.py`, with the original run's
architecture, action settings, and other customizations preserved. The basic
`mimic/mlp.py` and `mimic/fight.py` experiments are different architectures; do not
substitute them when fine-tuning the hierarchical checkpoint. Non-unit captured
stamina requires stamina observations. Stamina is restored at the start; this is
not a replay of later stamina changes.

The hierarchical experiment can discover `checkpoints/smpl_minibrain_v4.pt` or
`checkpoints/smpl_minibrain.pt` during construction. Preserve any required local
controller file and its provenance, or explicitly configure initialization for
the source run. Confirm the training log loads the intended full checkpoint;
an ONNX file or an unrelated standalone mini-brain is not a replacement.

The relevant experiment settings are:

```python
motion_lib_config.motion_file = "data/mimic/batch_001/dataset.yaml"
motion_lib_config.max_seconds = None  # No motion clipping.
env_config.captured_reset_manifest = "data/mimic/batch_001/captured_resets.json"
env_config.ref_respawn_offset = 0
env_config.recovery_reset.recovery_prob = 0
env_config.motion_manager.realign_motion_with_humanoid_on_each_step = False
robot_config.reset_noise = None
```

Also use a single character, flat terrain, no scene objects, and no added
projectile/force curriculum. Match the capture's **policy** timestep, not just its
rendering rate. For the usual simulation settings, policy dt is
`decimation / fps`; 120 Hz physics with decimation 4 is a 30 Hz policy. All
captured examples in a run must match the training policy dt. Preserve skeleton,
action processing, gains, and physics configuration rather than resampling
captures to silence a mismatch. Do not independently recenter the targets.

Example one-line smoke run, assuming a compatible 30 Hz hierarchical checkpoint and
an already installed IsaacLab training environment:

```sh
python protomotions/train_agent.py --robot-name smpl --simulator isaaclab --experiment-path examples/experiments/mimic/smpl_hierarchical_mlp.py --experiment-name capture_batch_001_smoke --motion-file data/mimic/batch_001/dataset.yaml --checkpoint checkpoints/baseline/last.ckpt --num-envs 16 --batch-size 256 --training-max-iterations 1 --overrides env.captured_reset_manifest=data/mimic/batch_001/captured_resets.json env.ref_respawn_offset=0 env.recovery_reset.recovery_prob=0 env.motion_manager.realign_motion_with_humanoid_on_each_step=False robot.reset_noise=None motion_lib.max_seconds=None
```

Replace the checkpoint, experiment, and timestep configuration with the source
policy's actual setup. This is a startup/optimization check, not evidence that the
capture improves the model. After it succeeds, start the real run under another
new experiment name with appropriate environment/batch counts and training
duration; remove the one-iteration limit. Do not use `--create-config-only` as a
substitute for loading the capture and constructing the environment.

**Use a new experiment name when adding captures or changing paths.** An existing
`results/<name>/last.ckpt` triggers true resume: saved configs are reused and CLI
overrides are ignored. A new name plus `--checkpoint` warm-starts from the source
weights using the new configuration. When resuming on another machine, preserve
the original working-directory-relative paths (or the original absolute mount
paths); otherwise start a new named run with corrected paths and the checkpoint.
Warm-starting is distinct from continuing the exact optimizer/run state.

## 5. Mix captures with regular animation training

Both can train the same policy in one run. Create a combined YAML listing
individual `.motion` files. For example, put `combined.yaml` in `data/mimic/`:

```yaml
motions:
  - file: ../regular/walk.motion
    weight: 1.0
  - file: ../regular/jab.motion
    weight: 1.0
  - file: batch_001/jab_recovery_001.motion
    weight: 0.25
  - file: batch_001/jab_recovery_002.motion
    weight: 0.25
```

Replace the regular-motion paths with real files, use the combined YAML as
`--motion-file`, and keep the manifest pointing to
`data/mimic/batch_001/captured_resets.json`. Paths in YAML resolve relative to the
YAML; paths in the manifest resolve relative to the manifest. Each manifest
motion must occur **exactly once** in the loaded motion library. Nested YAML
entries are not expanded by the loader; list the individual motions. Start with
YAML rather than a packed `.pt` library copied from another machine, whose stored
motion paths may no longer match the manifest.

Captured motions always reset to their selected start, using the recorded actual
state, velocities, previous action, history, and stamina. Regular motions retain
ordinary motion sampling. Capture restrictions still apply to the whole run,
including regular clips. Weights are per clip, not per category: the example
values give captures a combined initial weight of 0.5 out of 2.5 (20%). Adaptive
sampling can subsequently change the effective mix. Retain broad regular-motion
coverage and evaluate it to detect regressions.

## 6. Verify before committing a long run

- On the training machine, optionally run the capture regression tests with
  `python -m pytest protomotions/tests/test_mimic_capture.py` in a development
  environment that has the test dependencies. These use synthetic examples;
  they do not validate the contents of a transferred batch.
- Load the real batch and inspect a few deterministic rollouts from captured
  starts before scaling up. Compare the original checkpoint with the trained
  checkpoint on the same held-out windows and regular clips. Use the
  ProtoMotions environment with the manifest for paired-state evaluation;
  ordinary OVMiniBrain motion playback does not establish that the captured
  initial state was restored. Check inference overrides too, so evaluation keeps
  the zero offset and other capture requirements.
- Keep training logs, resolved configs, source revisions, batch files, and
  checkpoint together. Preserve environment/package versions for the training
  simulator. Cross-simulator dynamics can differ even with matching initial
  states; capture replay does not restore solver caches, contact impulses, or
  recurrent policy memory. Contact labels are estimated from pose/velocity.

The training target is the recorded **current-time target trajectory**, not the
actual failed motion. Original future-target inputs are retained in the JSON for
diagnostics; they are not replayed as a separate target schedule. This trains
tracking from the captured starting condition, rather than cloning the recorded
actions or reproducing every runtime input exactly.

## 7. Bring the trained model back to OVMiniBrain

Keep the training checkpoint and saved configs as the authoritative training
artifact. From the ProtoMotions environment, export to a **new directory**, using
the actual trained checkpoint and a destination appropriate to that machine:

```sh
python deployment/export_minibrain_onnx.py --checkpoint results/capture_batch_001/last.ckpt --output exports/capture_batch_001
```

Transfer the export directory to OVMiniBrain, keeping `unified_pipeline.onnx` and
`unified_pipeline.yaml` together. Retain `export_validation.json`,
`source_checkpoint.json`, and the standalone mini-brain export when produced so
the model's provenance and parity results travel with it. Do not pair a new graph
with an old sidecar. Inspect the current sidecar and validation report rather than
assuming the model version from an older README description.

For example, place the exported files under `models/capture_batch_001/`, then run
an existing compatible cache with the new model:

```powershell
.\run_motion.cmd idle --model-dir models/capture_batch_001
.\run_motion.cmd idle --model-dir models/capture_batch_001 --headless --max-steps 60
```

On Linux, use `bash run_motion.sh idle --model-dir models/capture_batch_001`.
Validate new clips with the new sidecar and regenerate `.pmc` caches if their
skeleton/timing/target requirements changed. Native playback is a deployment
check; use ProtoMotions and the manifest to evaluate captured-state resets.
The packaging helper bundles the default `models/smpl` model; selecting another
model with `--model-dir` does not automatically make it the packaged default.

## Troubleshooting

| Message or symptom | What to check |
| --- | --- |
| Converter or `captured_reset_manifest` field missing | Transfer the ProtoMotions capture changes and dependencies; confirm the active Python environment imports the intended checkout. |
| Unsupported version/coordinates or missing arrays | Export a reviewed `.training.json`, not a raw capture or pose-only bake. Keep COMMON Z-up / XYZW data and authored velocities. |
| History crosses a segment / timing discontinuity | Select a continuous window after the last reset or teleport. |
| Insufficient pre-roll | Choose a later start with enough preceding frames for the policy history. |
| Capture and training policy timestep must match | Compare capture sample rate with training policy dt; correct the actual setup. |
| Captured motion must occur exactly once | Check relative paths, duplicate YAML entries, missing batch files, and old packed-library paths. Every manifest entry must be in the loaded library. |
| Motion length or library motion differs from target | Disable clipping and separate recentering; regenerate the batch from the unchanged example. |
| Captured stamina requires stamina observations | Use the compatible source experiment/checkpoint with stamina inputs. |
| Training appears to ignore new data/settings | Use a fresh experiment name; an existing run resumes its saved configuration. |
| Existing output files | Convert to a fresh batch directory instead of overwriting a dataset used by a run. |

Implementation references in ProtoMotions: `data/scripts/convert_mimic_capture.py`,
`protomotions/utils/mimic_capture.py`, and
`protomotions/tests/test_mimic_capture.py`.
