from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import flax.serialization as serialization
import jax
import jax.numpy as jnp

from rl.config import TrainConfig


@dataclass(frozen=True)
class EnvMetadata:
    env_name: str
    num_achievements: int
    achievement_names: tuple[str, ...]
    achievement_reward_map: jax.Array
    max_reward: float
    final_boss_achievement_idx: int | None


def get_env_metadata(env_name: str) -> EnvMetadata:
    if "Classic" in env_name:
        from craftax.craftax_classic.constants import Achievement

        names = tuple(a.name.lower() for a in Achievement)
        reward_map = jnp.ones((len(Achievement),), dtype=jnp.float32)
        boss_idx = None
    else:
        from craftax.craftax.constants import ACHIEVEMENT_REWARD_MAP, Achievement

        ordered = sorted(Achievement, key=lambda a: a.value)
        names = tuple(a.name.lower() for a in ordered)
        reward_map = jnp.asarray(ACHIEVEMENT_REWARD_MAP, dtype=jnp.float32)
        boss_idx = int(Achievement.DEFEAT_NECROMANCER.value)

    return EnvMetadata(
        env_name=env_name,
        num_achievements=len(names),
        achievement_names=names,
        achievement_reward_map=reward_map,
        max_reward=float(jnp.sum(reward_map)),
        final_boss_achievement_idx=boss_idx,
    )


def config_from_dict(data: dict[str, Any]) -> TrainConfig:
    valid_keys = {f.name for f in fields(TrainConfig)}
    return TrainConfig(**{k: v for k, v in data.items() if k in valid_keys})


def sample_categorical(rng: jax.Array, logits: jax.Array) -> tuple[jax.Array, jax.Array]:
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    action = jax.random.categorical(rng, logits, axis=-1)
    action_log_prob = jnp.take_along_axis(
        log_probs, action[..., None], axis=-1
    ).squeeze(-1)
    return action, action_log_prob


def log_prob_and_entropy(
    logits: jax.Array, actions: jax.Array
) -> tuple[jax.Array, jax.Array]:
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    probs = jnp.exp(log_probs)
    action_log_prob = jnp.take_along_axis(
        log_probs, actions[..., None], axis=-1
    ).squeeze(-1)
    entropy = -jnp.sum(probs * log_probs, axis=-1)
    return action_log_prob, entropy


def mask_completed_achievements(
    logits: jax.Array, achievements: jax.Array
) -> jax.Array:
    uncompleted = achievements < 0.5
    any_left = jnp.any(uncompleted, axis=-1, keepdims=True)
    valid_mask = jnp.where(any_left, uncompleted, jnp.ones_like(uncompleted))
    return jnp.where(valid_mask, logits, jnp.float32(-1e9))


def compute_gae(
    rewards: jax.Array,
    values: jax.Array,
    dones: jax.Array,
    last_val: jax.Array,
    gamma: float,
    gae_lambda: float,
) -> tuple[jax.Array, jax.Array]:
    def _scan_step(carry, transition):
        gae, next_value = carry
        reward, value, done = transition
        not_done = 1.0 - done.astype(jnp.float32)
        delta = reward + gamma * next_value * not_done - value
        gae = delta + gamma * gae_lambda * not_done * gae
        return (gae, value), gae

    _, advantages = jax.lax.scan(
        _scan_step,
        (jnp.zeros_like(last_val), last_val),
        (rewards, values, dones),
        reverse=True,
        unroll=16,
    )
    return advantages, advantages + values


def ppo_loss_from_logits(
    logits: jax.Array,
    values: jax.Array,
    actions: jax.Array,
    old_log_probs: jax.Array,
    old_values: jax.Array,
    advantages: jax.Array,
    targets: jax.Array,
    clip_eps: float,
    vf_coef: float,
    ent_coef: float,
    mask: jax.Array | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    log_probs, entropy = log_prob_and_entropy(logits, actions)
    weight = jnp.ones_like(advantages, dtype=jnp.float32) if mask is None else mask.astype(jnp.float32)
    denom = jnp.maximum(jnp.sum(weight), 1.0)

    adv_mean = jnp.sum(advantages * weight) / denom
    adv_var = jnp.sum(jnp.square(advantages - adv_mean) * weight) / denom
    norm_adv = (advantages - adv_mean) / jnp.sqrt(adv_var + 1e-8)

    log_ratio = jnp.clip(log_probs - old_log_probs, -20.0, 20.0)
    ratio = jnp.exp(log_ratio)
    actor_loss = (
        -jnp.sum(
            jnp.minimum(
                ratio * norm_adv,
                jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * norm_adv,
            )
            * weight
        )
        / denom
    )

    value_clipped = old_values + jnp.clip(values - old_values, -clip_eps, clip_eps)
    critic_loss = (
        0.5
        * jnp.sum(
            jnp.maximum(jnp.square(values - targets), jnp.square(value_clipped - targets))
            * weight
        )
        / denom
    )

    mean_entropy = jnp.sum(entropy * weight) / denom
    total_loss = actor_loss + vf_coef * critic_loss - ent_coef * mean_entropy

    return total_loss, {
        "total_loss": total_loss,
        "actor_loss": actor_loss,
        "critic_loss": critic_loss,
        "entropy": mean_entropy,
    }


def save_checkpoint(
    run_dir: Path,
    params: Any,
    cfg: TrainConfig,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    host_params = jax.device_get(params)
    (run_dir / "params.msgpack").write_bytes(serialization.msgpack_serialize(host_params))

    config_data = cfg.to_dict()
    if extra_meta:
        config_data.update(extra_meta)
    (run_dir / "config.json").write_text(
        json.dumps(config_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return run_dir


def load_checkpoint(run_dir: str | Path, params_template: Any) -> tuple[Any, dict[str, Any]]:
    path = Path(run_dir)
    config_data = json.loads((path / "config.json").read_text(encoding="utf-8"))
    params = serialization.from_bytes(params_template, (path / "params.msgpack").read_bytes())
    return params, config_data


class JsonlLogger:
    def __init__(self, filepath: Path):
        self.filepath = filepath
        self.filepath.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: dict[str, Any]) -> None:
        clean = {k: float(v.item()) if hasattr(v, "item") else v for k, v in record.items()}
        with self.filepath.open("a", encoding="utf-8") as f:
            f.write(json.dumps(clean, ensure_ascii=False) + "\n")
