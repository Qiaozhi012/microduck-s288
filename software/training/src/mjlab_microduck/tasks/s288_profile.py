"""Physics, substep speed cost and curriculum shared by all S288 tasks."""

from mjlab.managers import RewardTermCfg, CurriculumTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from . import mdp
from .biased_backlash import set_biased_backlash
from .microduck_velocity_env_cfg import NUM_STEPS_PER_ENV

SERVO_OVERSPEED_THRESHOLD_RAD_S = 7.0
SERVO_OVERSPEED_WEIGHT_STAGES = ((0, -0.05), (500, -0.1), (1000, -0.2))


def apply_s288_profile(cfg):
    set_biased_backlash(cfg)
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 100)
    cfg.metrics["servo_overspeed_cost"] = MetricsTermCfg(
        func=mdp.accumulate_servo_overspeed_substep,
        per_substep=True,
        params={"threshold": SERVO_OVERSPEED_THRESHOLD_RAD_S},
    )
    cfg.rewards["servo_overspeed"] = RewardTermCfg(
        func=mdp.servo_overspeed_substep_cost,
        weight=SERVO_OVERSPEED_WEIGHT_STAGES[0][1],
        params={},
    )
    cfg.curriculum["servo_overspeed_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight,
        params={
            "reward_name": "servo_overspeed",
            "weight_stages": [
                {"step": iteration * NUM_STEPS_PER_ENV, "weight": weight}
                for iteration, weight in SERVO_OVERSPEED_WEIGHT_STAGES
            ],
        },
    )
    return cfg
