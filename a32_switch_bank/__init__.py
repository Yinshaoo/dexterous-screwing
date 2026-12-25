"""Demo 2: Single-Hand Heterogeneous 5-Switch Mechanical Bank on A3.2_v1.2 + SDK 2.0.0."""

from a32_switch_bank.scene_switch_bank import (
    DEFAULT_PHYSICS,
    KNUCKLE_CARRIER_EXCLUDES,
    SWITCH_SPECS,
    SwitchBankPhysicsEnv,
    build_switch_bank_scene,
)

__all__ = [
    "DEFAULT_PHYSICS",
    "KNUCKLE_CARRIER_EXCLUDES",
    "SWITCH_SPECS",
    "SwitchBankPhysicsEnv",
    "build_switch_bank_scene",
]
