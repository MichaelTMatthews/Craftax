from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class LogEnvState:
    env_state: Any
    episode_returns: jax.Array
    episode_lengths: jax.Array
    max_level: jax.Array
    started_from_archive: jax.Array


class OptimisticResetVecEnvWrapper:
    def __init__(self, env, num_envs: int, reset_ratio: int = 16):
        self.env = env
        self.num_envs = int(num_envs)
        self.reset_ratio = max(1, min(int(reset_ratio), self.num_envs))
        self.num_resets = max(1, self.num_envs // self.reset_ratio)

    @property
    def default_params(self):
        return self.env.default_params

    def action_space(self, params=None):
        return self.env.action_space(params)

    def observation_space(self, params=None):
        return self.env.observation_space(params)

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, rng: jax.Array, params=None):
        if params is None:
            params = self.default_params
        rngs = jax.random.split(rng, self.num_envs)
        obs, env_state = jax.vmap(self.env.reset, in_axes=(0, None))(rngs, params)
        log_state = LogEnvState(
            env_state=env_state,
            episode_returns=jnp.zeros((self.num_envs,), dtype=jnp.float32),
            episode_lengths=jnp.zeros((self.num_envs,), dtype=jnp.int32),
            max_level=jnp.zeros((self.num_envs,), dtype=jnp.int32),
            started_from_archive=jnp.zeros((self.num_envs,), dtype=jnp.bool_),
        )
        return obs, log_state

    @partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        rng: jax.Array,
        state: LogEnvState,
        actions: jax.Array,
        params=None,
    ):
        if params is None:
            params = self.default_params

        rng_step, rng_reset = jax.random.split(rng)
        step_rngs = jax.random.split(rng_step, self.num_envs)

        obs_st, env_state_st, reward, done, info = jax.vmap(
            self.env.step, in_axes=(0, 0, 0, None)
        )(step_rngs, state.env_state, actions, params)

        ep_returns = state.episode_returns + reward
        ep_lengths = state.episode_lengths + 1
        cur_level = getattr(
            env_state_st, "player_level", jnp.zeros((self.num_envs,), dtype=jnp.int32)
        )
        ep_max_level = jnp.maximum(state.max_level, cur_level.astype(jnp.int32))

        info = dict(info)
        info["returned_episode_returns"] = ep_returns
        info["returned_episode_lengths"] = ep_lengths
        info["returned_episode_max_level"] = ep_max_level
        info["returned_episode"] = done
        info["started_from_archive"] = state.started_from_archive
        info["achievements_vec"] = env_state_st.achievements.astype(jnp.float32)

        reset_rngs = jax.random.split(rng_reset, self.num_resets)
        obs_re, env_state_re = jax.vmap(self.env.reset, in_axes=(0, None))(
            reset_rngs, params
        )

        reset_idx = jnp.mod(jnp.cumsum(done.astype(jnp.int32)) - 1, self.num_resets)
        selected_obs_re = obs_re[reset_idx]
        selected_state_re = jax.tree.map(lambda x: x[reset_idx], env_state_re)

        next_obs = jnp.where(done[:, None], selected_obs_re, obs_st)
        next_env_state = jax.tree.map(
            lambda re, st: jnp.where(
                done.reshape((self.num_envs,) + (1,) * (st.ndim - 1)), re, st
            ),
            selected_state_re,
            env_state_st,
        )

        next_log_state = LogEnvState(
            env_state=next_env_state,
            episode_returns=jnp.where(done, 0.0, ep_returns),
            episode_lengths=jnp.where(done, 0, ep_lengths),
            max_level=jnp.where(done, 0, ep_max_level),
            started_from_archive=jnp.where(done, False, state.started_from_archive),
        )
        return next_obs, next_log_state, reward, done, info


@struct.dataclass
class GoExploreArchive:
    states: Any
    scores: jax.Array
    levels: jax.Array
    valid: jax.Array


def init_goexplore_archive(
    rng: jax.Array, env, env_params, archive_size: int
) -> GoExploreArchive:
    _, template_state = env.reset(rng, env_params)
    states = jax.tree.map(
        lambda x: jnp.repeat(jnp.expand_dims(x, axis=0), archive_size, axis=0),
        template_state,
    )
    return GoExploreArchive(
        states=states,
        scores=jnp.full((archive_size,), -1e9, dtype=jnp.float32),
        levels=jnp.zeros((archive_size,), dtype=jnp.int32),
        valid=jnp.zeros((archive_size,), dtype=jnp.bool_),
    )


def score_env_states(
    env_state: Any,
    done: jax.Array,
    achievement_reward_map: jax.Array,
    level_weight: float,
    min_health: float,
) -> tuple[jax.Array, jax.Array]:
    levels = getattr(
        env_state, "player_level", jnp.zeros_like(done, dtype=jnp.int32)
    ).astype(jnp.float32)
    health = getattr(
        env_state, "player_health", jnp.full_like(done, min_health, dtype=jnp.float32)
    ).astype(jnp.float32)
    ach_score = jnp.sum(
        env_state.achievements.astype(jnp.float32) * achievement_reward_map[None, :],
        axis=-1,
    )
    raw_score = levels * level_weight + ach_score
    is_good = (~done) & (health >= min_health) & (raw_score > 0.0)
    return jnp.where(is_good, raw_score, jnp.float32(-1e9)), levels.astype(jnp.int32)


def update_goexplore_archive(
    archive: GoExploreArchive,
    env_state: Any,
    done: jax.Array,
    rng: jax.Array,
    achievement_reward_map: jax.Array,
    level_weight: float,
    min_health: float,
) -> GoExploreArchive:
    cand_scores, cand_levels = score_env_states(
        env_state, done, achievement_reward_map, level_weight, min_health
    )
    noisy_scores = cand_scores + jax.random.uniform(
        rng, cand_scores.shape, minval=0.0, maxval=1e-3
    )
    best_env_idx = jnp.argmax(noisy_scores)
    best_score = cand_scores[best_env_idx]
    best_level = cand_levels[best_env_idx]
    best_state = jax.tree.map(lambda x: x[best_env_idx], env_state)

    effective_scores = jnp.where(archive.valid, archive.scores, jnp.float32(-1e9))
    worst_slot = jnp.argmin(effective_scores)
    should_insert = (best_score > 0.0) & (
        (~archive.valid[worst_slot]) | (best_score > effective_scores[worst_slot])
    )

    new_states = jax.tree.map(
        lambda arr, item: arr.at[worst_slot].set(
            jnp.where(should_insert, item, arr[worst_slot])
        ),
        archive.states,
        best_state,
    )
    return GoExploreArchive(
        states=new_states,
        scores=archive.scores.at[worst_slot].set(
            jnp.where(should_insert, best_score, archive.scores[worst_slot])
        ),
        levels=archive.levels.at[worst_slot].set(
            jnp.where(should_insert, best_level, archive.levels[worst_slot])
        ),
        valid=archive.valid.at[worst_slot].set(archive.valid[worst_slot] | should_insert),
    )


def apply_goexplore_resets(
    rng: jax.Array,
    env,
    obs: jax.Array,
    log_state: LogEnvState,
    done: jax.Array,
    archive: GoExploreArchive,
    reset_prob: float,
) -> tuple[jax.Array, LogEnvState]:
    num_envs = done.shape[0]
    rng_prob, rng_slot, rng_state = jax.random.split(rng, 3)

    use_archive = (
        done
        & jnp.any(archive.valid)
        & (jax.random.uniform(rng_prob, (num_envs,)) < reset_prob)
    )

    logits = jnp.where(
        archive.valid,
        archive.scores / jnp.maximum(jnp.max(archive.scores), 1.0),
        jnp.float32(-1e9),
    )
    slot_indices = jax.random.categorical(rng_slot, logits, shape=(num_envs,))
    sampled_states = jax.tree.map(lambda x: x[slot_indices], archive.states)

    if hasattr(sampled_states, "state_rng"):
        sampled_states = sampled_states.replace(
            state_rng=jax.random.split(rng_state, num_envs)
        )

    sampled_obs = jax.vmap(env.get_obs)(sampled_states)

    next_obs = jnp.where(use_archive[:, None], sampled_obs, obs)
    next_env_state = jax.tree.map(
        lambda ar, cur: jnp.where(
            use_archive.reshape((num_envs,) + (1,) * (cur.ndim - 1)), ar, cur
        ),
        sampled_states,
        log_state.env_state,
    )
    cur_level = getattr(
        next_env_state, "player_level", jnp.zeros((num_envs,), dtype=jnp.int32)
    ).astype(jnp.int32)

    return next_obs, log_state.replace(
        env_state=next_env_state,
        max_level=jnp.where(use_archive, cur_level, log_state.max_level),
        started_from_archive=jnp.where(use_archive, True, log_state.started_from_archive),
    )
