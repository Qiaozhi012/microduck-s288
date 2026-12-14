# S288 velocity dependency subset; see THIRD_PARTY_NOTICES.md.
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

class MicroduckOnPolicyRunner(VelocityOnPolicyRunner):
    def __init__(self, env, train_cfg: dict, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        # resolve_symmetry_config injects _env into train_cfg["algorithm"]["symmetry_cfg"]
        # in-place, sharing the same dict object with self.alg.symmetry.  Replace the
        # train_cfg reference with a copy that omits _env so dump_yaml can serialize the
        # config (MjSpec is not picklable), without touching the PPO's internal reference.
        alg = train_cfg.get("algorithm", {})
        sym = alg.get("symmetry_cfg") if isinstance(alg, dict) else None
        if isinstance(sym, dict) and "_env" in sym:
            alg["symmetry_cfg"] = {k: v for k, v in sym.items() if k != "_env"}

from mjlab.tasks.registry import register_mjlab_task
from .microduck_s288_velocity_env_cfg import (
    TASK_ID, make_microduck_s288_velocity_env_cfg, MicroduckS288VelocityRlCfg,
)

from copy import deepcopy
from dataclasses import replace
from .microduck_standup_env_cfg import make_microduck_standup_env_cfg, MicroduckStandUpRlCfg
from .microduck_velstand_env_cfg import make_microduck_velstand_env_cfg, MicroduckVelStandRlCfg
from .microduck_sitstand_env_cfg import make_microduck_sitstand_env_cfg, MicroduckSitStandRlCfg
from .microduck_ground_pick_env_cfg import make_microduck_ground_pick_env_cfg, MicroduckGroundPickRlCfg
from .microduck_roulade_env_cfg import make_microduck_roulade_env_cfg, MicroduckRouladeRlCfg


def _register(name, factory, agent):
    def build(play):
        return deepcopy(factory(play=play))

    register_mjlab_task(
        task_id=f"Mjlab-{name}-Flat-S288-MicroDuck",
        env_cfg=build(False), play_env_cfg=build(True),
        rl_cfg=replace(agent, experiment_name=f"microduck_s288_{name.lower()}",
                       logger="tensorboard"),
        runner_cls=MicroduckOnPolicyRunner,
    )


_register("Velocity", make_microduck_s288_velocity_env_cfg, MicroduckS288VelocityRlCfg)
_register("StandUp", make_microduck_standup_env_cfg, MicroduckStandUpRlCfg)
_register("VelStand", make_microduck_velstand_env_cfg, MicroduckVelStandRlCfg)
_register("SitStand", make_microduck_sitstand_env_cfg, MicroduckSitStandRlCfg)
_register("GroundPick", make_microduck_ground_pick_env_cfg, MicroduckGroundPickRlCfg)
_register("Roulade", make_microduck_roulade_env_cfg, MicroduckRouladeRlCfg)
