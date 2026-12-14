"""S288 robot profiles for walking and full-body ground contact."""

from dataclasses import replace
from pathlib import Path

import mujoco

from mjlab.actuator.actuator import TransmissionType
from mjlab.entity import EntityCfg, EntityArticulationInfoCfg

from mjlab.utils.spec_config import CollisionCfg

from mjlab_microduck.actuator.s288_bam_m6 import S288BamM6ActuatorCfg

_MODEL = Path(__file__).parent / "microduck/robot_walk_s288_duck.xml"

_PARAMS = Path(__file__).parents[1] / "actuator/params/s288_m6.json"


def get_s288_spec():
    return mujoco.MjSpec.from_file(str(_MODEL))


BASE_HOME_FRAME = EntityCfg.InitialStateCfg(
    joint_pos={
        r".*hip_yaw.*": 0.0,
        r".*left_hip_roll.*": -0.0907571211,
        r".*right_hip_roll.*": 0.0907571211,
        r".*left_hip_pitch.*": -0.3896435001,
        r".*right_hip_pitch.*": 0.3896435001,
        r".*left_knee.*": 0.0418953063,
        r".*right_knee.*": -0.0418953063,
        r".*left_ankle.*": 0.4343992564,
        r".*right_ankle.*": -0.4343992564,
        r".*neck_pitch.*": 0.1715470293,
        r".*head_pitch.*": 0.2636946273,
        r".*head_yaw.*": 0.0,
        r".*head_roll.*": 0.0,
    },
    joint_vel={".*": 0.0},
)

S288_HOME_FRAME = EntityCfg.InitialStateCfg(
    joint_pos={
        **BASE_HOME_FRAME.joint_pos,
        r".*left_hip_pitch.*": -0.3023770375,
        r".*right_hip_pitch.*": 0.3023770375,
        r".*left_ankle.*": 0.3122262088,
        r".*right_ankle.*": -0.3122262088,
    },
    joint_vel={".*": 0.0},
)

FULL_COLLISION = CollisionCfg(
    geom_names_expr=[".*_collision"],
    condim={r"^(left|right)_foot_collision$": 3, ".*_collision": 1},
    priority={r"^(left|right)_foot_collision$": 1},
    friction={r"^(left|right)_foot_collision$": (1.0,)},
)

MICRODUCK_WALK_ROBOT_CFG = EntityCfg(
    spec_fn=get_s288_spec,
    init_state=S288_HOME_FRAME,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(
            S288BamM6ActuatorCfg(
                transmission_type=TransmissionType.JOINT,
                params_path=str(_PARAMS),
                gear_ratio=288.35,
                kp_sdk=15 / 1280000,
                kd_sdk=45 / 128000000,
                output_torque_limit_nm_12v=0.572,
                vin=7.5,
                torque_limit_scales_with_voltage=False,
                torque_speed_curve=((0.0, 1.0), (5.852, 1.0), (10.9, 0.0)),
                delay_per_env_phase=True,
                target_names_expr=(r"^(?!passive_).*",),
                delay_min_lag=3,
                delay_max_lag=6,
            ),
        ),
        soft_joint_pos_limit_factor=0.9,
    ),
)

GROUND_CONTACT_MESHES = {
    "np_f970",
    "hip_l",
    "leg",
    "top_head_shell",
    "bottom_head_shell",
}


def get_s288_standup_spec():
    """Enable recovery support surfaces on the SAME measured S288 assembly.

    Explicit link inertias are unchanged. Retain the existing self-only leg
    collision meshes and enable the corresponding visual mesh against terrain.
    No absent jaw, mouth motor or XL330 robot geometry is reintroduced.
    """
    spec = get_s288_spec()
    counts = {}
    for geom in spec.geoms:
        if geom.meshname in GROUND_CONTACT_MESHES and geom.contype == 0:
            mesh = geom.meshname
            counts[mesh] = counts.get(mesh, 0) + 1
            geom.name = f"s288_{mesh}_{counts[mesh]}_collision"
            geom.contype = 1
            geom.conaffinity = 1
            # Keep the original visual group (2). These meshes also provide
            # collision support; moving them to hidden group 3 removes the
            # only visible head shells/battery from the native viewer.
    return spec


MICRODUCK_STANDUP_ROBOT_CFG = replace(
    MICRODUCK_WALK_ROBOT_CFG,
    spec_fn=get_s288_standup_spec,
)
