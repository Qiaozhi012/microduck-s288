"""Strict metadata for the M6 velocity normalized 61D rotor policy."""

import hashlib
import json
from pathlib import Path
from ..robot.microduck_constants import MICRODUCK_WALK_ROBOT_CFG

ACTOR_TERMS = (
    "base_ang_vel",
    "projected_gravity",
    "joint_pos",
    "joint_vel",
    "actions",
    "command",
    "head_command",
    "body_command",
)

_cfg = MICRODUCK_WALK_ROBOT_CFG.articulation.actuators[0]
_fit = Path(_cfg.params_path).read_bytes()
METADATA = {
    "s288_observation_contract": "microduck_s288_velocity_61d_v1",
    "s288_dynamics_variant": "s288_u1_rotor_m6",
    "s288_position_source": "rotor",
    "s288_qdot_extra_delay_steps": "0",
    "s288_kp_sdk": str(_cfg.kp_sdk),
    "s288_kd_sdk": str(_cfg.kd_sdk),
    "s288_kp_wire": str(round(_cfg.kp_sdk * 1280000)),
    "s288_kd_wire": str(round(_cfg.kd_sdk * 128000000)),
    "s288_friction_model": "m6",
    "s288_fit_actuator": "s288",
    "s288_output_torque_limit_nm": str(_cfg.output_torque_limit_nm_12v),
    "s288_torque_limit_voltage_scaling": "disabled",
    "s288_voltage_randomization": "disabled",
    "s288_electrical_model": "disabled",
    "s288_action_filter_mode": "none",
    "s288_fit_sha256": hashlib.sha256(_fit).hexdigest(),
    "s288_fit_parameters": json.dumps(json.loads(_fit), sort_keys=True),
}
