from __future__ import annotations

import functools
import math
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax.linen.initializers import constant, orthogonal

from rl.config import TrainConfig


class ScannedGRU(nn.Module):
    hidden_size: int

    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry: jax.Array, x: tuple[jax.Array, jax.Array]):
        obs_emb, reset = x
        carry = jnp.where(reset[:, None], jnp.zeros_like(carry), carry)
        return nn.GRUCell(features=self.hidden_size)(carry, obs_emb)


class ActorCriticGRU(nn.Module):
    action_dim: int
    layer_size: int

    @nn.compact
    def __call__(
        self,
        hstate: jax.Array,
        obs: jax.Array,
        dones: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        x = nn.Dense(
            self.layer_size, kernel_init=orthogonal(math.sqrt(2.0)), bias_init=constant(0.0)
        )(obs)
        x = nn.tanh(nn.LayerNorm()(x))

        new_hstate, h = ScannedGRU(self.layer_size)(hstate, (x, dones))

        actor = nn.tanh(
            nn.Dense(
                self.layer_size,
                kernel_init=orthogonal(math.sqrt(2.0)),
                bias_init=constant(0.0),
            )(h)
        )
        logits = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor)

        critic = nn.tanh(
            nn.Dense(
                self.layer_size,
                kernel_init=orthogonal(math.sqrt(2.0)),
                bias_init=constant(0.0),
            )(h)
        )
        value = nn.Dense(
            1, kernel_init=orthogonal(1.0), bias_init=constant(0.0)
        )(critic).squeeze(-1)

        return new_hstate, logits, value


def _s5_associative_op(left, right):
    a1_r, a1_i, b1_r, b1_i = left
    a2_r, a2_i, b2_r, b2_i = right
    return (
        a2_r * a1_r - a2_i * a1_i,
        a2_r * a1_i + a2_i * a1_r,
        a2_r * b1_r - a2_i * b1_i + b2_r,
        a2_r * b1_i + a2_i * b1_r + b2_i,
    )


class S5Layer(nn.Module):
    d_model: int
    state_size: int

    @nn.compact
    def __call__(
        self,
        hstate: jax.Array,
        x: jax.Array,
        dones: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        p = self.state_size
        log_lambda_re = self.param(
            "log_lambda_re",
            lambda key, shape: jnp.full(shape, math.log(0.5), dtype=jnp.float32),
            (p,),
        )
        lambda_im = self.param(
            "lambda_im",
            lambda key, shape: jnp.exp(
                jnp.linspace(math.log(0.05), math.log(10.0), shape[0])
            ).astype(jnp.float32),
            (p,),
        )
        log_step = self.param(
            "log_step",
            lambda key, shape: jax.random.uniform(
                key, shape, minval=math.log(0.005), maxval=math.log(0.1)
            ).astype(jnp.float32),
            (p,),
        )

        delta = jnp.exp(jnp.clip(log_step, -7.0, 0.0))
        lambda_re = jnp.exp(jnp.clip(log_lambda_re, -5.0, 2.0))
        mag = jnp.exp(-delta * lambda_re)
        angle = -delta * lambda_im
        a_re = mag * jnp.cos(angle)
        a_im = mag * jnp.sin(angle)

        bu = nn.Dense(2 * p, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(x)
        bu_re = bu[..., :p] * delta[None, None, :]
        bu_im = bu[..., p:] * delta[None, None, :]

        keep = (1.0 - dones.astype(jnp.float32))[..., None]
        scan_a_re = keep * a_re[None, None, :]
        scan_a_im = keep * a_im[None, None, :]

        h0_re, h0_im = hstate[..., 0], hstate[..., 1]
        scan_b_re = bu_re.at[0].add(scan_a_re[0] * h0_re - scan_a_im[0] * h0_im)
        scan_b_im = bu_im.at[0].add(scan_a_re[0] * h0_im + scan_a_im[0] * h0_re)

        _, _, h_re_seq, h_im_seq = jax.lax.associative_scan(
            _s5_associative_op,
            (scan_a_re, scan_a_im, scan_b_re, scan_b_im),
            axis=0,
        )

        new_hstate = jnp.stack([h_re_seq[-1], h_im_seq[-1]], axis=-1)
        h_concat = jnp.concatenate([h_re_seq, h_im_seq], axis=-1)
        y = nn.Dense(
            self.d_model, kernel_init=orthogonal(1.0), bias_init=constant(0.0)
        )(h_concat)
        skip = self.param("skip_d", constant(1.0), (self.d_model,))
        out = nn.LayerNorm()(x + nn.gelu(y + x * skip[None, None, :]))
        return new_hstate, out


class ActorCriticS5(nn.Module):
    action_dim: int
    layer_size: int
    ssm_state_size: int

    @nn.compact
    def __call__(
        self,
        hstate: jax.Array,
        obs: jax.Array,
        dones: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        x = nn.Dense(
            self.layer_size, kernel_init=orthogonal(math.sqrt(2.0)), bias_init=constant(0.0)
        )(obs)
        x = nn.gelu(nn.LayerNorm()(x))

        new_hstate, h = S5Layer(self.layer_size, self.ssm_state_size)(hstate, x, dones)

        actor = nn.tanh(
            nn.Dense(
                self.layer_size,
                kernel_init=orthogonal(math.sqrt(2.0)),
                bias_init=constant(0.0),
            )(h)
        )
        logits = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor)

        critic = nn.tanh(
            nn.Dense(
                self.layer_size,
                kernel_init=orthogonal(math.sqrt(2.0)),
                bias_init=constant(0.0),
            )(h)
        )
        value = nn.Dense(
            1, kernel_init=orthogonal(1.0), bias_init=constant(0.0)
        )(critic).squeeze(-1)

        return new_hstate, logits, value


class ActorCriticHierarchical(nn.Module):
    action_dim: int
    num_achievements: int
    layer_size: int

    def setup(self):
        self.manager_fc1 = nn.Dense(
            self.layer_size, kernel_init=orthogonal(math.sqrt(2.0)), bias_init=constant(0.0)
        )
        self.manager_ln = nn.LayerNorm()
        self.manager_fc2 = nn.Dense(
            self.layer_size, kernel_init=orthogonal(math.sqrt(2.0)), bias_init=constant(0.0)
        )
        self.manager_actor = nn.Dense(
            self.num_achievements, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )
        self.manager_critic = nn.Dense(
            1, kernel_init=orthogonal(1.0), bias_init=constant(0.0)
        )
        self.worker = ActorCriticGRU(
            action_dim=self.action_dim, layer_size=self.layer_size
        )

    def manager_forward(
        self, obs: jax.Array, achievements: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        m_in = jnp.concatenate([obs, achievements], axis=-1)
        m = nn.tanh(self.manager_ln(self.manager_fc1(m_in)))
        m = nn.tanh(self.manager_fc2(m))
        return self.manager_actor(m), self.manager_critic(m).squeeze(-1)

    def worker_forward(
        self,
        hstate: jax.Array,
        obs: jax.Array,
        dones: jax.Array,
        goal_ids: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        goal_one_hot = jax.nn.one_hot(goal_ids, self.num_achievements, dtype=jnp.float32)
        return self.worker(hstate, jnp.concatenate([obs, goal_one_hot], axis=-1), dones)

    def __call__(
        self,
        hstate: jax.Array,
        obs: jax.Array,
        dones: jax.Array,
        achievements: jax.Array,
        goal_ids: jax.Array,
    ):
        goal_logits, manager_value = self.manager_forward(obs, achievements)
        new_hstate, action_logits, worker_value = self.worker_forward(
            hstate, obs, dones, goal_ids
        )
        return new_hstate, action_logits, worker_value, goal_logits, manager_value


def build_network(
    cfg: TrainConfig, action_dim: int, num_achievements: int
) -> nn.Module:
    if cfg.algo in ("ppo_rnn", "ppo_rnn_goexplore"):
        return ActorCriticGRU(action_dim=action_dim, layer_size=cfg.layer_size)
    if cfg.algo == "ppo_ssm":
        return ActorCriticS5(
            action_dim=action_dim,
            layer_size=cfg.layer_size,
            ssm_state_size=cfg.ssm_state_size,
        )
    if cfg.algo == "ppo_hierarchical":
        return ActorCriticHierarchical(
            action_dim=action_dim,
            num_achievements=num_achievements,
            layer_size=cfg.layer_size,
        )
    raise ValueError(f"Unknown algorithm: {cfg.algo}")


def init_hidden_state(cfg: TrainConfig, batch_size: int) -> jax.Array:
    if cfg.algo == "ppo_ssm":
        return jnp.zeros((batch_size, cfg.ssm_state_size, 2), dtype=jnp.float32)
    return jnp.zeros((batch_size, cfg.layer_size), dtype=jnp.float32)


def init_network_params(
    rng: jax.Array,
    network: nn.Module,
    cfg: TrainConfig,
    obs_dim: int,
    num_achievements: int,
) -> Any:
    dummy_h = init_hidden_state(cfg, batch_size=1)
    dummy_obs = jnp.zeros((1, 1, obs_dim), dtype=jnp.float32)
    dummy_done = jnp.zeros((1, 1), dtype=jnp.bool_)

    if cfg.algo == "ppo_hierarchical":
        dummy_ach = jnp.zeros((1, 1, num_achievements), dtype=jnp.float32)
        dummy_goal = jnp.zeros((1, 1), dtype=jnp.int32)
        return network.init(rng, dummy_h, dummy_obs, dummy_done, dummy_ach, dummy_goal)
    return network.init(rng, dummy_h, dummy_obs, dummy_done)
