"""Fixed flank offsets shared by the calibrated UniRex model."""

import math

from mjlab.envs.mdp.dr.joint import joint_limits
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

# Use the flank occupied most often in nominal VelStand, at 1–3 s of the
# zero-command rollout, with both soles down and the output hinge nearly still.
# The 2026-12-02 encoder differences have no independent common mechanical zero,
# so their absolute signs are not used to set these physical limit directions.
JOINTS_BY_OFFSET_DEG = {
    -2: (
        "neck_pitch",
        "head_pitch",
        "left_hip_yaw",
        "left_hip_pitch",
        "left_knee",
        "left_ankle",
        "right_hip_roll",
    ),
    2: (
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
