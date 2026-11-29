"""Tests for Mini-Brain true-resume stage continuation and fighting-mimic input extension."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace as NS

import pytest
import torch

from scripts.curriculum.continue_minibrain import assert_preserved, extend_inputs


def test_migration_preserves_outputs_and_next_adam_update():
    torch.manual_seed(7)
    state = {"model": {}, "epoch": 7000, "step_count": 12345}
    nets = {}
    for prefix, opt_name in (
        ("_actor.mu", "actor_optimizer"),
        ("_critic", "critic_optimizer"),
    ):
        net = torch.nn.Sequential(
            torch.nn.Linear(6, 4),
            torch.nn.ReLU(),
            torch.nn.Linear(4, 2),
        )
        opt = torch.optim.Adam(net.parameters(), lr=2e-5)
        net(torch.randn(3, 6)).square().sum().backward()
        opt.step()
        state["model"].update(
            {
                f"{prefix}.mlp.{k}": v.detach().clone()
                for k, v in net.state_dict().items()
            }
        )
        for k, v in (
            ("mean", torch.zeros(6)),
            ("var", torch.ones(6)),
            ("count", torch.tensor(42.0)),
        ):
            state["model"][f"{prefix}.norm.running_obs_norm.{k}"] = v
        state[opt_name] = copy.deepcopy(opt.state_dict())
        nets[prefix] = (net, opt)

    actor = NS(
        freeze_minibrain=True,
        learnable_std=False,
        mu_model=NS(in_keys=["old"]),
        in_keys=["old"],
    )
    configs = {
        "agent": NS(
            model=NS(
                actor=actor,
                critic=NS(in_keys=["old"]),
                in_keys=["old"],
            )
        )
    }
    migrated = copy.deepcopy(state)
    changes = extend_inputs(configs, migrated)
    assert_preserved(state, migrated, changes)

    for prefix, opt_name in (
        ("_actor.mu", "actor_optimizer"),
        ("_critic", "critic_optimizer"),
    ):
        old_net, old_opt = nets[prefix]
        new_net = torch.nn.Sequential(
            torch.nn.Linear(131, 4),
            torch.nn.ReLU(),
            torch.nn.Linear(4, 2),
        )
        new_net.load_state_dict(
            {
                k.removeprefix(f"{prefix}.mlp."): v
                for k, v in migrated["model"].items()
                if k.startswith(f"{prefix}.mlp.")
            }
        )
        new_opt = torch.optim.Adam(new_net.parameters(), lr=2e-5)
        new_opt.load_state_dict(migrated[opt_name])
        x = torch.randn(3, 6)
        torch.testing.assert_close(
            old_net(x),
            new_net(torch.cat([x, torch.randn(3, 125)], dim=1)),
        )
        old_opt.zero_grad()
        new_opt.zero_grad()
        old_net(x).square().sum().backward()
        new_net(torch.cat([x, torch.zeros(3, 125)], dim=1)).square().sum().backward()
        old_opt.step()
        new_opt.step()
        torch.testing.assert_close(
            old_net[0].weight,
            new_net[0].weight[:, :6],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            old_net[2].weight,
            new_net[2].weight,
            rtol=0,
            atol=0,
        )


def test_deadline_requests_stop_without_touching_checkpoint():
    from protomotions.agents.callbacks.training_deadline import (
        TrainingDeadline,
    )
    import signal

    old = signal.getsignal(signal.SIGTERM)
    try:
        callback = TrainingDeadline(0)
        agent = NS(_should_stop=False)
        callback.after_train(agent)
        assert agent._should_stop
    finally:
        signal.signal(signal.SIGTERM, old)


def test_failed_save_preserves_previous_checkpoint(tmp_path, monkeypatch):
    from protomotions.agents.utils.checkpoint_io import atomic_torch_save

    path = tmp_path / "last.ckpt"
    atomic_torch_save({"epoch": 7}, path)

    def fail(_state, target):
        target.write_bytes(b"incomplete")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError):
        atomic_torch_save({"epoch": 8}, path)
    assert torch.load(path, weights_only=False)["epoch"] == 7
    assert not path.with_name("last.ckpt.tmp").exists()


def test_push_probability_preserves_unperturbed_episodes():
    from protomotions.simulator.base_simulator.simulator import Simulator

    sim = NS(
        _push_enabled=True,
        _simulation_time=torch.ones(4),
        _push_next_time=torch.zeros(4),
        _push_episode_enabled=torch.tensor([True, False, True, False]),
        device="cpu",
        _push_max_lin_vel=torch.tensor([0.25, 0.25, 0.0]),
        _push_max_ang_vel=torch.zeros(3),
        _push_count_total=0,
    )
    calls = []
    sim._apply_root_velocity_impulse = lambda lin, ang, ids: calls.append(
        (lin, ang, ids)
    )
    sim._schedule_push = lambda ids: None
    Simulator._apply_push_if_due(sim)
    assert calls[0][2].tolist() == [0, 2]
    assert sim._push_count_total == 2
    assert calls[0][0][:, 2].eq(0).all()


def test_paired_references_face_each_other_and_preserve_internal_pose():
    from protomotions.utils.rotations import quat_rotate
    from scripts.curriculum.prepare_paired_attacks import orient_clip

    original = {
        "gts": torch.randn(3, 24, 3),
        "grs": torch.zeros(3, 24, 4),
        "gvs": torch.randn(3, 24, 3),
        "gavs": torch.randn(3, 24, 3),
        "lrs": torch.zeros(3, 24, 4),
    }
    original["grs"][..., 3] = 1.0
    original["lrs"][..., 3] = 1.0
    left = orient_clip(copy.deepcopy(original), 0.0, -0.45)
    right = orient_clip(copy.deepcopy(original), math.pi, 0.45)
    for clip, expected in (
        (left, torch.tensor([[1.0, 0.0, 0.0]])),
        (right, torch.tensor([[-1.0, 0.0, 0.0]])),
    ):
        forward = quat_rotate(
            clip["grs"][0, 0][None],
            torch.tensor([[1.0, 0.0, 0.0]]),
            True,
        )
        torch.testing.assert_close(forward, expected)
        torch.testing.assert_close(
            torch.cdist(clip["gts"], clip["gts"]),
            torch.cdist(original["gts"], original["gts"]),
            atol=2e-3,
            rtol=1e-4,
        )
        torch.testing.assert_close(
            clip["lrs"][:, 1:], original["lrs"][:, 1:]
        )
    torch.testing.assert_close(
        right["gts"][0, 0, 0] - left["gts"][0, 0, 0],
        torch.tensor(0.9),
    )
