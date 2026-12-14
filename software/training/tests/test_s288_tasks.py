"""Shared profile checks for training and playback."""

import math
from types import SimpleNamespace

import torch
from mjlab.tasks.registry import load_env_cfg

from mjlab_microduck.actuator.s288_bam_m6 import S288BamM6ActuatorCfg
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.biased_backlash import JOINTS_BY_OFFSET_DEG
from mjlab_microduck.tasks.policy_contract import METADATA


def test_shared_profile():
    for name in (
        "Velocity",
        "StandUp",
        "VelStand",
        "SitStand",
        "GroundPick",
        "Roulade",
    ):
        for play in (False, True):
            cfg = load_env_cfg(f"Mjlab-{name}-Flat-S288-MicroDuck", play=play)
            (motor,) = cfg.scene.entities["robot"].articulation.actuators
            assert isinstance(motor, S288BamM6ActuatorCfg)
            assert (motor.kp_sdk, motor.kd_sdk) == (15 / 1280000, 45 / 128000000)
            assert (motor.vin, motor.gear_ratio) == (7.5, 288.35)
            assert (motor.delay_min_lag, motor.delay_max_lag) == (3, 6)
            assert motor.output_torque_limit_nm_12v == 0.572
            assert not motor.torque_limit_scales_with_voltage
            assert motor.torque_speed_curve == ((0, 1), (5.852, 1), (10.9, 0))
            for offset, names in JOINTS_BY_OFFSET_DEG.items():
                side = "negative" if offset < 0 else "positive"
                event = cfg.events[f"biased_backlash_{side}"]
                assert event.mode == "startup"
                assert event.params["ranges"] == (math.radians(offset),) * 2
                assert event.params["asset_cfg"].joint_names == tuple(
                    f"passive_{name}_backlash" for name in names
                )
            metric = cfg.metrics["servo_overspeed_cost"]
            assert metric.per_substep and metric.params == {"threshold": 7.0}
            assert (
                cfg.rewards["servo_overspeed"].func is mdp.servo_overspeed_substep_cost
            )
            stages = cfg.curriculum["servo_overspeed_weight"].params["weight_stages"]
            assert [(s["step"], s["weight"]) for s in stages] == [
                (0, -0.05),
                (12000, -0.1),
                (24000, -0.2),
            ]
    assert METADATA["s288_kd_wire"] == "45"
    assert METADATA["s288_friction_model"] == "m6"


def test_substep_cost_excludes_passive_joints_and_resets():
    velocity = torch.tensor([[8.0, 100.0, -9.0], [7.0, 100.0, -7.0]])
    robot = SimpleNamespace(
        data=SimpleNamespace(joint_vel=velocity), find_joints=lambda expr: ([0, 2], [])
    )
    env = SimpleNamespace(scene={"robot": robot}, cfg=SimpleNamespace(decimation=2))
    mdp.accumulate_servo_overspeed_substep(env, 7.0)
    velocity.zero_()
    mdp.accumulate_servo_overspeed_substep(env, 7.0)
    torch.testing.assert_close(
        mdp.servo_overspeed_substep_cost(env), torch.tensor([2.5, 0.0])
    )
    assert not env._servo_overspeed_accum.any()


def test_backlash_physical_directions():
    """Check signed rotations against UniRex in the zero-pose world frame."""
    import mujoco
    import numpy as np

    cfg = load_env_cfg("Mjlab-Velocity-Flat-S288-MicroDuck")
    model = cfg.scene.entities["robot"].spec_fn().compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # Signed dominant axes from the UniRex MJCF after applying flank offsets.
    expected = {
        "neck_pitch": (0, -1, 0),
        "head_pitch": (0, -1, 0),
        "left_hip_yaw": (0, 0, 1),
        "right_hip_yaw": (0, 0, -1),
        "left_hip_roll": (1, 0, 0),
        "right_hip_roll": (-1, 0, 0),
        "left_hip_pitch": (0, -1, 0),
        "right_hip_pitch": (0, -1, 0),
        "left_knee": (0, 1, 0),
        "right_knee": (0, 1, 0),
        "left_ankle": (0, -1, 0),
        "right_ankle": (0, -1, 0),
    }
    for offset, names in JOINTS_BY_OFFSET_DEG.items():
        for name in names:
            joint = model.joint(f"passive_{name}_backlash")
            axis = data.xaxis[joint.id]
            assert axis @ data.xaxis[model.joint(name).id] > 0.999
            assert (np.sign(offset) * axis) @ expected.pop(name) > 0.99
    assert not expected


def test_roulade_preserves_trunk_and_servo_speed_costs():
    for play in (False, True):
        cfg = load_env_cfg("Mjlab-Roulade-Flat-S288-MicroDuck", play=play)
        trunk = cfg.rewards["roulade_overspeed"]
        assert trunk.func is mdp.roulade_overspeed_penalty
        assert trunk.params["omega_max"] == 7.0
        assert trunk.weight < 0 and cfg.rewards["servo_overspeed"].weight < 0
        assert cfg.events["set_roulade_state"].func is mdp.reset_roulade_state
        assert {"head_ground_contact", "robot_ground_contact"} <= {
            sensor.name for sensor in cfg.scene.sensors
        }
