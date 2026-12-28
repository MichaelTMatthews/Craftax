from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "local_smoke.yaml"


@dataclass
class TrainConfig:
    algo: str = "ppo_rnn"
    env_name: str = "Craftax-Symbolic-v1"
    seed: int = 0

    num_envs: int = 16
    num_steps: int = 64
    total_timesteps: int = 100_000
    optimistic_reset_ratio: int = 16

    lr: float = 2e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.8
    update_epochs: int = 4
    num_minibatches: int = 4
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 1.0

    layer_size: int = 256
    ssm_state_size: int = 128

    goal_interval: int = 32
    goal_bonus: float = 0.5
    manager_vf_coef: float = 0.5
    manager_ent_coef: float = 0.02

    archive_size: int = 256
    archive_reset_prob: float = 0.30
    archive_min_health: float = 5.0
    archive_level_weight: float = 25.0

    eval_episodes: int = 8
    eval_max_steps: int = 1000
    eval_every_updates: int = 25
    save_dir: str = "runs/local_smoke"
    save_policy: bool = True

    @property
    def num_updates(self) -> int:
        return max(1, self.total_timesteps // (self.num_envs * self.num_steps))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def str2bool(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "y"}:
        return True
    if lowered in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean, got: {value}")


def load_config_from_cli(algo: str, argv: list[str] | None = None) -> TrainConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))

    defaults = TrainConfig()
    for field_name, default_val in asdict(defaults).items():
        if field_name == "algo":
            continue
        flag = "--" + field_name.replace("_", "-")
        arg_type = str2bool if isinstance(default_val, bool) else type(default_val)
        parser.add_argument(flag, type=arg_type, default=None)

    args = parser.parse_args(argv)
    yaml_data = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}

    merged = asdict(defaults)
    for key, val in yaml_data.items():
        if key not in merged:
            raise ValueError(f"Unknown config key: {key}")
        merged[key] = val

    for key in merged:
        if key == "algo":
            continue
        cli_val = getattr(args, key, None)
        if cli_val is not None:
            merged[key] = cli_val

    merged["algo"] = algo
    cfg = TrainConfig(**merged)

    if cfg.num_envs % cfg.num_minibatches != 0:
        raise ValueError(
            f"num_envs ({cfg.num_envs}) must be divisible by num_minibatches ({cfg.num_minibatches})"
        )
    return cfg
