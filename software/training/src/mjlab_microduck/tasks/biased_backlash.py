"""UniRex flank offsets expressed in MicroDuck joint coordinates."""

import math

from mjlab.envs.mdp.dr.joint import joint_limits
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

# Preserve the physical direction of the UniRex VelStand offsets. At zero
# pose, neck_pitch points along -Y here and +Y on UniRex. The other eleven
# biased hinges have matching axis signs. This is a model-to-model mapping,
# not a separate measurement of the loaded MicroDuck transmission.
JOINTS_BY_OFFSET_DEG = {
    -2: (
        "head_pitch",
        "left_hip_yaw",
        "left_hip_pitch",
        "left_knee",
        "left_ankle",
        "right_hip_roll",
    ),
    2: (
        "neck_pitch",
        "left_hip_roll",
        "right_hip_yaw",
        "right_hip_pitch",
        "right_knee",
        "right_ankle",
    ),
}


def set_biased_backlash(cfg, enabled=True):
    """Shift only the two passive joint stops, preserving the compiled width."""
    for degrees, joints in JOINTS_BY_OFFSET_DEG.items():
        side = "negative" if degrees < 0 else "positive"
        event_name = f"biased_backlash_{side}"
        if not enabled:
            cfg.events.pop(event_name, None)
            continue
        shift = math.radians(degrees)
        cfg.events[event_name] = EventTermCfg(
            func=joint_limits,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg(
                    name="robot",
                    joint_names=tuple(f"passive_{joint}_backlash" for joint in joints),
                ),
                "ranges": (shift, shift),
                "operation": "add",
            },
        )
    return {
        joint: degrees
        for degrees, joints in JOINTS_BY_OFFSET_DEG.items()
        for joint in joints
    } if enabled else {}


def add_biased_backlash(cfg):
    return set_biased_backlash(cfg)
