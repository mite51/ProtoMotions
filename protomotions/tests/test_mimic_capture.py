import copy
import json
from types import SimpleNamespace

import pytest
import torch

from data.scripts.convert_mimic_capture import convert
from protomotions.components.motion_lib import MotionLib, MotionLibConfig
from protomotions.envs.obs.state_history_buffer import StateHistoryBuffer
from protomotions.simulator.base_simulator.simulator_state import RobotState, ResetState, StateConversion
from protomotions.utils.baked_animation import FIELDS, motion_to_baked
from protomotions.utils.mimic_capture import CapturedResetBank, load_example


def example():
    state = RobotState(state_conversion=StateConversion.COMMON, fps=30.)
    for key, (attr, shape) in FIELDS.items():
        setattr(state, attr, torch.zeros(4, *shape))
    state.rigid_body_rot[..., 3] = 1
    state.rigid_body_pos[..., 2] = 1
    state.rigid_body_pos[:, 0, 0] = torch.arange(4) / 30
    state.rigid_body_vel[..., 0] = 1
    state.dof_vel[:] = .2
    target = motion_to_baked(state, 'capture', center_xy=False)
    samples = []
    for i in range(3):
        actual = copy.deepcopy(target['frames'][i])
        actual['positions'][0][0] += .35
        actual['velocities'][0][1] = -.6
        samples.append(dict(time=i/30, segment=0, actual=actual, inputs=dict(
            historical_actions=[i*.1]*69, body_stamina=[.8]*23, ground_heights=[0.])))
    return dict(version=1, coordinates='COMMON_Z_UP_XYZW', scenario='single_character_flat_ground',
                target=target, initial_history=samples)


def write_example(tmp_path, data=None):
    path = tmp_path / 'sample.training.json'
    path.write_text(json.dumps(example() if data is None else data))
    return path


def bank_fixture(tmp_path):
    source = write_example(tmp_path)
    output = tmp_path / 'dataset'
    convert(output, [source])
    lib = MotionLib(MotionLibConfig(motion_file=str(output/'dataset.yaml')), device='cpu')
    bank = CapturedResetBank(output/'captured_resets.json', lib, 1/30, 'cpu')
    return source, output, lib, bank


def test_roundtrip_and_paired_initial_state(tmp_path):
    _, output, lib, bank = bank_fixture(tmp_path)
    ids = torch.tensor([0, 99])
    initial = lib.get_motion_state(torch.tensor([0, 0]), torch.zeros(2))
    states = ResetState.from_robot_state(initial).clone()
    unchanged = states.root_pos[1].clone()
    bank.apply_states(states, ids)
    assert states.root_pos[0, 0] == pytest.approx(.35 + 2/30)
    assert states.root_vel[0, 1] == pytest.approx(-.6)
    assert states.dof_vel[0, 0] == pytest.approx(.2)
    assert torch.equal(states.root_pos[1], unchanged)
    assert bank.mask(ids).tolist() == [True, False]
    with pytest.raises(FileExistsError):
        convert(output, [tmp_path/'sample.training.json'])


def test_restores_history_actions_stamina_and_spawn_offset(tmp_path):
    _, _, _, bank = bank_fixture(tmp_path)
    history = StateHistoryBuffer(3, 1, 24, 69, 69, 2, 0, 'cpu', store_noisy=True)
    env = SimpleNamespace(state_history=history, _current_raw_action=torch.zeros(3,69),
        _current_processed_action=torch.zeros(3,69), respawn_root_offset=torch.tensor([[0.,0.,0.],[10.,20.,0.],[0.,0.,0.]]),
        contact_body_ids=torch.tensor([3,7]), _extended_observations_enabled=True)
    restored = []
    env.set_body_stamina = lambda stamina, ids: restored.append((stamina, ids))
    bank.restore_context(env, torch.tensor([1,2]), torch.tensor([0,99]))
    assert history.rigid_body_pos[1,0,0,0] == pytest.approx(10+.35+2/30)
    assert history.rigid_body_pos[1,1,0,0] == pytest.approx(10+.35+1/30)
    assert history.actions[1,1,0] == pytest.approx(.2)
    assert history.actions[1,0,0] == pytest.approx(.2)
    assert history.actions[2].count_nonzero() == 0
    assert torch.equal(history.noisy_rigid_body_pos[1], history.rigid_body_pos[1])
    assert restored[0][0][0,0] == pytest.approx(.8)
    assert restored[0][1].tolist() == [1]


@pytest.mark.parametrize('damage', ['segment', 'time', 'nan', 'missing_velocity', 'coordinates', 'stamina', 'preroll'])
def test_bad_examples_rejected(tmp_path, damage):
    data = example()
    if damage == 'segment': data['initial_history'][0]['segment'] = 1
    if damage == 'time': data['initial_history'][1]['time'] = .5
    if damage == 'nan': data['initial_history'][-1]['actual']['positions'][0][0] = float('nan')
    if damage == 'missing_velocity': data['initial_history'][-1]['actual']['velocities'] = None
    if damage == 'coordinates': data['coordinates'] = 'UNITY_Y_UP'
    if damage == 'stamina': data['initial_history'][-1]['inputs']['body_stamina'][0] = 2.
    if damage == 'preroll': data['initial_history'] = data['initial_history'][-1:]
    with pytest.raises((ValueError, KeyError)):
        load_example(write_example(tmp_path, data))


def test_rejects_timestep_mismatch_and_modified_target(tmp_path):
    _, output, lib, _ = bank_fixture(tmp_path)
    with pytest.raises(ValueError, match='timestep'):
        CapturedResetBank(output/'captured_resets.json', lib, 1/60, 'cpu')
    lib.gts[0,0,0] += 1
    with pytest.raises(ValueError, match='differs'):
        CapturedResetBank(output/'captured_resets.json', lib, 1/30, 'cpu')


def test_environment_forces_only_captured_motion_to_paired_start(tmp_path):
    from protomotions.envs.base_env.env import BaseEnv
    _, _, _, bank = bank_fixture(tmp_path)
    manager = SimpleNamespace(motion_ids=torch.tensor([0,99,0]), motion_times=torch.tensor([.4,.5,.6]), sample_motions=lambda ids: None)
    env = SimpleNamespace(motion_lib=SimpleNamespace(num_motions=lambda: 2), motion_manager=manager, captured_reset_bank=bank)
    ids, motions, times = BaseEnv._get_ref_reset_envs(env, torch.tensor([0,1,2]), torch.tensor([False,False,True]))
    assert ids.tolist() == [0,1]
    assert times.tolist() == [0.,.5]
    assert manager.motion_times[2] == pytest.approx(.6)
