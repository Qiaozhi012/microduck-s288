"""Unitree rotor PD with the 2026-10-29 S288 M6 identification friction law.

Matches the fitting checkout's bam/model.py, including the opposite-sign gate
on the quadratic term (the older packaged bam.mjlab lacks that gate).
The current training profile uses the 7.5 V U1 speed-dependent envelope
without voltage scaling or voltage DR.
Rig q_offset belongs to calibration, not all 14 robot joints; command_delay is
recorded in metadata, while the existing full-bus delay DR remains in use.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import torch


from .s288_bam_m1 import S288BamM1Actuator, S288BamM1ActuatorCfg


class S288BamM6Actuator(S288BamM1Actuator):
    fit_model = "m6"

    def __init__(self, cfg, entity, target_ids, target_names):
        super().__init__(cfg, entity, target_ids, target_names)
        self.params = json.loads(Path(cfg.params_path).read_text())
        required = ("friction_stribeck", "load_friction_motor", "load_friction_external",
                    "load_friction_motor_stribeck", "load_friction_external_stribeck",
                    "load_friction_motor_quad", "load_friction_external_quad",
                    "dtheta_stribeck", "alpha")
        for name in required:
            value = float(self.params[name])
            if not 0 <= value < float("inf"):
                raise ValueError(f"invalid M6 parameter {name}")
        if min(self.params['dtheta_stribeck'], self.params['alpha']) <= 0:
            raise ValueError("M6 Stribeck speed and exponent must be positive")

    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        self._data = data

    def friction_budget(self, motor, external, velocity):
        p = self.params
        stribeck = torch.exp(-(velocity.abs() / p['dtheta_stribeck']) ** p['alpha'])
        friction = (p['friction_base'] + stribeck * p['friction_stribeck']
                    + (external * p['load_friction_external']
                       - motor * p['load_friction_motor']).abs()
                    + stribeck * (external * p['load_friction_external_stribeck']
                                  - motor * p['load_friction_motor_stribeck']).abs())
        opposite = torch.sign(external) != torch.sign(motor)
        quadratic = (torch.where(motor.abs() > external.abs(),
                                 p['load_friction_external_quad'] * external.square(), 0.)
                     + torch.where(external.abs() > motor.abs(),
                                   p['load_friction_motor_quad'] * motor.square(), 0.))
        return (friction + stribeck * opposite * quadratic) * self.friction_scale

    def _update_frictions(self, cmd, motor_torque):
        # Match BAM's lagged external-load estimate and remove our own dry
        # friction constraint before using constraint forces as gearbox load.
        bias = self._as_tensor(self._data.qfrc_bias)
        constraints = self._as_tensor(self._data.qfrc_constraint)
        own_friction = self._dof_friction_force(bias.shape[-1])
        external = (-bias + constraints - own_friction)[:, self._dof_ids]
        previous_motor = self._as_tensor(self._data.qfrc_actuator)[:, self._dof_ids]
        self._write_frictions(self.friction_budget(previous_motor, external, cmd.vel),
                              self.friction_viscous)


@dataclass(kw_only=True)
class S288BamM6ActuatorCfg(S288BamM1ActuatorCfg):
    def build(self, entity, target_ids, target_names):
        return S288BamM6Actuator(self, entity, target_ids, target_names)
