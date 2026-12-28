from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import optax
from flax import struct
from flax.training.train_state import TrainState

from craftax.craftax_env import make_craftax_env_from_name
from rl.config import TrainConfig
from rl.networks import build_network, init_hidden_state, init_network_params
from rl.plot_results import plot_single_run_training
from rl.utils import (
    EnvMetadata,
    JsonlLogger,
    compute_gae,
    get_env_metadata,
    mask_completed_achievements,
    ppo_loss_from_logits,
    sample_categorical,
    save_checkpoint,
)
from rl.wrappers import (
    GoExploreArchive,
    OptimisticResetVecEnvWrapper,
    apply_goexplore_resets,
    init_goexplore_archive,
    update_goexplore_archive,
)


@struct.dataclass
class StandardTransition:
    obs: jax.Array
    prev_done: jax.Array
    step_done: jax.Array
    action: jax.Array
    log_prob: jax.Array
    value: jax.Array
    reward: jax.Array


@struct.dataclass
class HierarchicalTransition:
    obs: jax.Array
    achievements: jax.Array
    prev_done: jax.Array
    step_done: jax.Array
    goal_id: jax.Array
    goal_changed: jax.Array
    goal_log_prob: jax.Array
    manager_value: jax.Array
    action: jax.Array
    action_log_prob: jax.Array
    worker_value: jax.Array
    ext_reward: jax.Array
    worker_reward: jax.Array


def _make_train_state(
    rng: jax.Array,
    cfg: TrainConfig,
    network,
    obs_dim: int,
    num_achievements: int,
) -> TrainState:
    params = init_network_params(rng, network, cfg, obs_dim, num_achievements)
    total_grad_steps = max(1, cfg.num_updates * cfg.update_epochs * cfg.num_minibatches)
    lr_schedule = (
        optax.linear_schedule(cfg.lr, 0.0, total_grad_steps) if cfg.anneal_lr else cfg.lr
    )
    tx = optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm),
        optax.adam(learning_rate=lr_schedule, eps=1e-5),
    )
    return TrainState.create(apply_fn=network.apply, params=params, tx=tx)


def _build_honest_eval_fn(cfg: TrainConfig, network, env, env_params, meta: EnvMetadata):
    num_eval = cfg.eval_episodes
    max_steps = cfg.eval_max_steps
    is_hier = cfg.algo == "ppo_hierarchical"

    @jax.jit
    def evaluate(params: Any, rng: jax.Array) -> dict[str, jax.Array]:
        rng_reset, rng_loop = jax.random.split(rng)
        obs, env_state = jax.vmap(env.reset, in_axes=(0, None))(
            jax.random.split(rng_reset, num_eval), env_params
        )

        init_carry = (
            rng_loop,
            obs,
            env_state,
            init_hidden_state(cfg, num_eval),
            jnp.zeros((num_eval,), dtype=jnp.bool_),
            jnp.zeros((num_eval,), dtype=jnp.bool_),
            jnp.zeros((num_eval,), dtype=jnp.float32),
            jnp.zeros((num_eval,), dtype=jnp.int32),
            jnp.zeros((num_eval,), dtype=jnp.int32),
            jnp.zeros((num_eval, meta.num_achievements), dtype=jnp.float32),
            jnp.zeros((num_eval,), dtype=jnp.int32),
            jnp.zeros((num_eval,), dtype=jnp.int32),
        )

        def _eval_step(carry, _):
            (
                rng_c,
                obs_c,
                state_c,
                h_c,
                prev_done_c,
                ever_done_c,
                ret_c,
                len_c,
                lvl_c,
                ach_c,
                goal_c,
                timer_c,
            ) = carry
            rng_c, rng_m, rng_a, rng_s = jax.random.split(rng_c, 4)

            if is_hier:
                cur_ach = state_c.achievements.astype(jnp.float32)
                cur_goal_done = (
                    jnp.take_along_axis(cur_ach, goal_c[:, None], axis=-1).squeeze(-1) > 0.5
                )
                need_new = prev_done_c | (timer_c <= 0) | cur_goal_done
                raw_g_logits, _ = network.apply(
                    params,
                    obs_c[None, ...],
                    cur_ach[None, ...],
                    method=network.manager_forward,
                )
                masked_g = mask_completed_achievements(raw_g_logits.squeeze(0), cur_ach)
                sampled_goal, _ = sample_categorical(rng_m, masked_g)
                goal_c = jnp.where(need_new, sampled_goal, goal_c)
                timer_c = jnp.where(need_new, cfg.goal_interval, timer_c) - 1
                next_h, logits, _ = network.apply(
                    params,
                    h_c,
                    obs_c[None, ...],
                    prev_done_c[None, ...],
                    goal_c[None, ...],
                    method=network.worker_forward,
                )
            else:
                next_h, logits, _ = network.apply(
                    params, h_c, obs_c[None, ...], prev_done_c[None, ...]
                )

            action, _ = sample_categorical(rng_a, logits.squeeze(0))
            next_obs, next_state, reward, done, _ = jax.vmap(
                env.step, in_axes=(0, 0, 0, None)
            )(jax.random.split(rng_s, num_eval), state_c, action, env_params)

            alive = ~ever_done_c
            ret_c = ret_c + jnp.where(alive, reward, 0.0)
            len_c = len_c + alive.astype(jnp.int32)
            cur_lvl = getattr(
                next_state, "player_level", jnp.zeros((num_eval,), dtype=jnp.int32)
            ).astype(jnp.int32)
            lvl_c = jnp.where(alive, jnp.maximum(lvl_c, cur_lvl), lvl_c)
            ach_c = jnp.where(
                alive[:, None],
                jnp.maximum(ach_c, next_state.achievements.astype(jnp.float32)),
                ach_c,
            )
            ever_done_c = ever_done_c | done
            return (
                rng_c,
                next_obs,
                next_state,
                next_h,
                done,
                ever_done_c,
                ret_c,
                len_c,
                lvl_c,
                ach_c,
                goal_c,
                timer_c,
            ), None

        final_carry, _ = jax.lax.scan(_eval_step, init_carry, None, length=max_steps)
        ret_f, len_f, lvl_f, ach_f = final_carry[6], final_carry[7], final_carry[8], final_carry[9]

        mean_return = jnp.mean(ret_f)
        boss_rate = (
            jnp.mean(ach_f[:, meta.final_boss_achievement_idx]) * 100.0
            if meta.final_boss_achievement_idx is not None
            else jnp.float32(0.0)
        )
        return {
            "eval_return": mean_return,
            "eval_score_pct": (mean_return / meta.max_reward) * 100.0,
            "eval_length": jnp.mean(len_f.astype(jnp.float32)),
            "eval_max_level_mean": jnp.mean(lvl_f.astype(jnp.float32)),
            "eval_max_level_best": jnp.max(lvl_f).astype(jnp.float32),
            "eval_achievements_count": jnp.mean(jnp.sum(ach_f, axis=-1)),
            "eval_boss_pct": boss_rate,
        }

    return evaluate


def _build_standard_chunk_fn(
    cfg: TrainConfig,
    network,
    vec_env: OptimisticResetVecEnvWrapper,
    base_env,
    env_params,
    meta: EnvMetadata,
    chunk_size: int,
):
    use_goexplore = cfg.algo == "ppo_rnn_goexplore"
    batch_per_mb = cfg.num_envs // cfg.num_minibatches

    @jax.jit
    def train_chunk(runner_state):
        def _update_step(carry, _):
            train_state, log_state, obs, prev_done, hstate, archive, rng = carry
            init_hstate = hstate

            def _env_step(step_carry, _):
                ls, ob, p_done, hs, arch, r = step_carry
                r, r_act, r_env, r_arch, r_res = jax.random.split(r, 5)

                next_hs, logits, value = network.apply(
                    train_state.params, hs, ob[None, ...], p_done[None, ...]
                )
                action, log_prob = sample_categorical(r_act, logits.squeeze(0))
                next_ob, next_ls, reward, step_done, _ = vec_env.step(
                    r_env, ls, action, env_params
                )

                if use_goexplore:
                    arch = update_goexplore_archive(
                        arch,
                        next_ls.env_state,
                        step_done,
                        r_arch,
                        meta.achievement_reward_map,
                        cfg.archive_level_weight,
                        cfg.archive_min_health,
                    )
                    next_ob, next_ls = apply_goexplore_resets(
                        r_res,
                        base_env,
                        next_ob,
                        next_ls,
                        step_done,
                        arch,
                        cfg.archive_reset_prob,
                    )

                transition = StandardTransition(
                    obs=ob,
                    prev_done=p_done,
                    step_done=step_done,
                    action=action,
                    log_prob=log_prob,
                    value=value.squeeze(0),
                    reward=reward,
                )
                return (next_ls, next_ob, step_done, next_hs, arch, r), transition

            (log_state, obs, prev_done, hstate, archive, rng), traj = jax.lax.scan(
                _env_step,
                (log_state, obs, prev_done, hstate, archive, rng),
                None,
                length=cfg.num_steps,
            )

            _, _, last_val = network.apply(
                train_state.params, hstate, obs[None, ...], prev_done[None, ...]
            )
            advantages, targets = compute_gae(
                traj.reward,
                traj.value,
                traj.step_done,
                last_val.squeeze(0),
                cfg.gamma,
                cfg.gae_lambda,
            )

            def _update_epoch(epoch_carry, _):
                ts, r = epoch_carry
                r, r_perm = jax.random.split(r)
                perm = jax.random.permutation(r_perm, cfg.num_envs)

                def _split(x, env_axis):
                    x_perm = jnp.take(x, perm, axis=env_axis)
                    shape = (
                        x_perm.shape[:env_axis]
                        + (cfg.num_minibatches, batch_per_mb)
                        + x_perm.shape[env_axis + 1 :]
                    )
                    return jnp.moveaxis(x_perm.reshape(shape), env_axis, 0)

                def _update_minibatch(ts_inner, minibatch):
                    h_mb, t_mb, adv_mb, tgt_mb = minibatch

                    def _loss_fn(params):
                        _, logits, values = network.apply(
                            params, h_mb, t_mb.obs, t_mb.prev_done
                        )
                        return ppo_loss_from_logits(
                            logits=logits,
                            values=values,
                            actions=t_mb.action,
                            old_log_probs=t_mb.log_prob,
                            old_values=t_mb.value,
                            advantages=adv_mb,
                            targets=tgt_mb,
                            clip_eps=cfg.clip_eps,
                            vf_coef=cfg.vf_coef,
                            ent_coef=cfg.ent_coef,
                        )

                    (_, stats), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
                        ts_inner.params
                    )
                    return ts_inner.apply_gradients(grads=grads), stats

                ts, epoch_stats = jax.lax.scan(
                    _update_minibatch,
                    ts,
                    (
                        _split(init_hstate, 0),
                        jax.tree.map(lambda x: _split(x, 1), traj),
                        _split(advantages, 1),
                        _split(targets, 1),
                    ),
                )
                return (ts, r), epoch_stats

            (train_state, rng), train_stats = jax.lax.scan(
                _update_epoch, (train_state, rng), None, length=cfg.update_epochs
            )
            return (
                train_state,
                log_state,
                obs,
                prev_done,
                hstate,
                archive,
                rng,
            ), jax.tree.map(jnp.mean, train_stats)

        final_carry, chunk_stats = jax.lax.scan(
            _update_step, runner_state, None, length=chunk_size
        )
        return final_carry, jax.tree.map(jnp.mean, chunk_stats)

    return train_chunk


def _build_hierarchical_chunk_fn(
    cfg: TrainConfig,
    network,
    vec_env: OptimisticResetVecEnvWrapper,
    chunk_size: int,
    env_params,
):
    batch_per_mb = cfg.num_envs // cfg.num_minibatches

    @jax.jit
    def train_chunk(runner_state):
        def _update_step(carry, _):
            (
                train_state,
                log_state,
                obs,
                cur_ach,
                prev_done,
                hstate,
                goal_ids,
                goal_timer,
                rng,
            ) = carry
            init_hstate = hstate

            def _env_step(step_carry, _):
                ls, ob, ach, p_done, hs, g_ids, g_timer, r = step_carry
                r, r_m, r_w, r_env = jax.random.split(r, 4)

                cur_goal_done = (
                    jnp.take_along_axis(ach, g_ids[:, None], axis=-1).squeeze(-1) > 0.5
                )
                goal_changed = p_done | (g_timer <= 0) | cur_goal_done

                raw_g_logits, m_val = network.apply(
                    train_state.params,
                    ob[None, ...],
                    ach[None, ...],
                    method=network.manager_forward,
                )
                masked_g_logits = mask_completed_achievements(
                    raw_g_logits.squeeze(0), ach
                )
                sampled_goal, sampled_g_lp = sample_categorical(r_m, masked_g_logits)
                active_goal = jnp.where(goal_changed, sampled_goal, g_ids)
                next_timer = jnp.where(goal_changed, cfg.goal_interval, g_timer) - 1

                next_hs, a_logits, w_val = network.apply(
                    train_state.params,
                    hs,
                    ob[None, ...],
                    p_done[None, ...],
                    active_goal[None, ...],
                    method=network.worker_forward,
                )
                action, action_lp = sample_categorical(r_w, a_logits.squeeze(0))
                next_ob, next_ls, ext_reward, step_done, info = vec_env.step(
                    r_env, ls, action, env_params
                )

                after_ach = info["achievements_vec"]
                was_done = jnp.take_along_axis(ach, active_goal[:, None], axis=-1).squeeze(-1)
                now_done = jnp.take_along_axis(after_ach, active_goal[:, None], axis=-1).squeeze(-1)
                worker_reward = ext_reward + cfg.goal_bonus * (
                    (was_done < 0.5) & (now_done > 0.5)
                ).astype(jnp.float32)
                next_ach = jnp.where(step_done[:, None], jnp.zeros_like(after_ach), after_ach)

                transition = HierarchicalTransition(
                    obs=ob,
                    achievements=ach,
                    prev_done=p_done,
                    step_done=step_done,
                    goal_id=active_goal,
                    goal_changed=goal_changed,
                    goal_log_prob=sampled_g_lp,
                    manager_value=m_val.squeeze(0),
                    action=action,
                    action_log_prob=action_lp,
                    worker_value=w_val.squeeze(0),
                    ext_reward=ext_reward,
                    worker_reward=worker_reward,
                )
                return (
                    next_ls,
                    next_ob,
                    next_ach,
                    step_done,
                    next_hs,
                    active_goal,
                    next_timer,
                    r,
                ), transition

            (
                log_state,
                obs,
                cur_ach,
                prev_done,
                hstate,
                goal_ids,
                goal_timer,
                rng,
            ), traj = jax.lax.scan(
                _env_step,
                (log_state, obs, cur_ach, prev_done, hstate, goal_ids, goal_timer, rng),
                None,
                length=cfg.num_steps,
            )

            _, _, last_w_val, _, last_m_val = network.apply(
                train_state.params,
                hstate,
                obs[None, ...],
                prev_done[None, ...],
                cur_ach[None, ...],
                goal_ids[None, ...],
            )
            w_adv, w_targets = compute_gae(
                traj.worker_reward,
                traj.worker_value,
                traj.step_done,
                last_w_val.squeeze(0),
                cfg.gamma,
                cfg.gae_lambda,
            )
            m_adv, m_targets = compute_gae(
                traj.ext_reward,
                traj.manager_value,
                traj.step_done,
                last_m_val.squeeze(0),
                cfg.gamma,
                cfg.gae_lambda,
            )

            def _update_epoch(epoch_carry, _):
                ts, r = epoch_carry
                r, r_perm = jax.random.split(r)
                perm = jax.random.permutation(r_perm, cfg.num_envs)

                def _split(x, env_axis):
                    x_perm = jnp.take(x, perm, axis=env_axis)
                    shape = (
                        x_perm.shape[:env_axis]
                        + (cfg.num_minibatches, batch_per_mb)
                        + x_perm.shape[env_axis + 1 :]
                    )
                    return jnp.moveaxis(x_perm.reshape(shape), env_axis, 0)

                def _update_minibatch(ts_inner, minibatch):
                    h_mb, t_mb, wa, wt, ma, mt = minibatch

                    def _loss_fn(params):
                        _, a_logits, w_val, raw_g_logits, m_val = network.apply(
                            params,
                            h_mb,
                            t_mb.obs,
                            t_mb.prev_done,
                            t_mb.achievements,
                            t_mb.goal_id,
                        )
                        w_loss, w_stats = ppo_loss_from_logits(
                            logits=a_logits,
                            values=w_val,
                            actions=t_mb.action,
                            old_log_probs=t_mb.action_log_prob,
                            old_values=t_mb.worker_value,
                            advantages=wa,
                            targets=wt,
                            clip_eps=cfg.clip_eps,
                            vf_coef=cfg.vf_coef,
                            ent_coef=cfg.ent_coef,
                        )
                        m_loss, m_stats = ppo_loss_from_logits(
                            logits=mask_completed_achievements(raw_g_logits, t_mb.achievements),
                            values=m_val,
                            actions=t_mb.goal_id,
                            old_log_probs=t_mb.goal_log_prob,
                            old_values=t_mb.manager_value,
                            advantages=ma,
                            targets=mt,
                            clip_eps=cfg.clip_eps,
                            vf_coef=cfg.manager_vf_coef,
                            ent_coef=cfg.manager_ent_coef,
                            mask=t_mb.goal_changed,
                        )
                        total = w_loss + m_loss
                        return total, {
                            "total_loss": total,
                            "actor_loss": w_stats["actor_loss"],
                            "critic_loss": w_stats["critic_loss"],
                            "entropy": w_stats["entropy"],
                            "manager_loss": m_loss,
                            "manager_entropy": m_stats["entropy"],
                        }

                    (_, stats), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
                        ts_inner.params
                    )
                    return ts_inner.apply_gradients(grads=grads), stats

                ts, epoch_stats = jax.lax.scan(
                    _update_minibatch,
                    ts,
                    (
                        _split(init_hstate, 0),
                        jax.tree.map(lambda x: _split(x, 1), traj),
                        _split(w_adv, 1),
                        _split(w_targets, 1),
                        _split(m_adv, 1),
                        _split(m_targets, 1),
                    ),
                )
                return (ts, r), epoch_stats

            (train_state, rng), train_stats = jax.lax.scan(
                _update_epoch, (train_state, rng), None, length=cfg.update_epochs
            )
            return (
                train_state,
                log_state,
                obs,
                cur_ach,
                prev_done,
                hstate,
                goal_ids,
                goal_timer,
                rng,
            ), jax.tree.map(jnp.mean, train_stats)

        final_carry, chunk_stats = jax.lax.scan(
            _update_step, runner_state, None, length=chunk_size
        )
        return final_carry, jax.tree.map(jnp.mean, chunk_stats)

    return train_chunk


def run_training(cfg: TrainConfig) -> Path:
    meta = get_env_metadata(cfg.env_name)
    base_env = make_craftax_env_from_name(cfg.env_name, auto_reset=False)
    env_params = base_env.default_params
    vec_env = OptimisticResetVecEnvWrapper(
        base_env, num_envs=cfg.num_envs, reset_ratio=cfg.optimistic_reset_ratio
    )

    obs_dim = int(base_env.observation_space(env_params).shape[0])
    action_dim = int(base_env.action_space(env_params).n)
    network = build_network(cfg, action_dim=action_dim, num_achievements=meta.num_achievements)

    run_dir = Path(cfg.save_dir) / f"{cfg.algo}_seed{cfg.seed}"
    logger = JsonlLogger(run_dir / "metrics.jsonl")

    rng = jax.random.PRNGKey(cfg.seed)
    rng, rng_net, rng_env, rng_arch, rng_eval_base = jax.random.split(rng, 5)

    train_state = _make_train_state(rng_net, cfg, network, obs_dim, meta.num_achievements)
    obs, log_state = vec_env.reset(rng_env, env_params)
    hstate = init_hidden_state(cfg, cfg.num_envs)
    prev_done = jnp.zeros((cfg.num_envs,), dtype=jnp.bool_)

    chunk_size = max(1, min(cfg.eval_every_updates, cfg.num_updates))
    num_chunks = max(1, cfg.num_updates // chunk_size)
    steps_per_chunk = chunk_size * cfg.num_envs * cfg.num_steps

    eval_fn = _build_honest_eval_fn(cfg, network, base_env, env_params, meta)

    if cfg.algo == "ppo_hierarchical":
        runner_state = (
            train_state,
            log_state,
            obs,
            jnp.zeros((cfg.num_envs, meta.num_achievements), dtype=jnp.float32),
            prev_done,
            hstate,
            jnp.zeros((cfg.num_envs,), dtype=jnp.int32),
            jnp.zeros((cfg.num_envs,), dtype=jnp.int32),
            rng,
        )
        train_chunk_fn = _build_hierarchical_chunk_fn(
            cfg, network, vec_env, chunk_size, env_params
        )
    else:
        archive: GoExploreArchive | None = (
            init_goexplore_archive(rng_arch, base_env, env_params, cfg.archive_size)
            if cfg.algo == "ppo_rnn_goexplore"
            else None
        )
        runner_state = (train_state, log_state, obs, prev_done, hstate, archive, rng)
        train_chunk_fn = _build_standard_chunk_fn(
            cfg, network, vec_env, base_env, env_params, meta, chunk_size
        )

    best_score_pct = -1.0
    extra_meta = {
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "num_achievements": meta.num_achievements,
        "max_reward": meta.max_reward,
    }

    for chunk_idx in range(1, num_chunks + 1):
        t0 = time.perf_counter()
        runner_state, stats = train_chunk_fn(runner_state)
        jax.block_until_ready(stats["total_loss"])
        sps = steps_per_chunk / max(time.perf_counter() - t0, 1e-6)

        timesteps = chunk_idx * steps_per_chunk
        current_params = runner_state[0].params
        eval_metrics = eval_fn(current_params, jax.random.fold_in(rng_eval_base, chunk_idx))

        eval_host = {k: float(v) for k, v in jax.device_get(eval_metrics).items()}
        stats_host = {k: float(v) for k, v in jax.device_get(stats).items()}

        record: dict[str, Any] = {
            "algo": cfg.algo,
            "seed": cfg.seed,
            "chunk": chunk_idx,
            "update": chunk_idx * chunk_size,
            "timesteps": timesteps,
            "sps": round(sps, 1),
            **stats_host,
            **eval_host,
        }

        if cfg.algo == "ppo_rnn_goexplore":
            arch_state = runner_state[5]
            filled = int(jnp.sum(arch_state.valid))
            record["archive_filled"] = filled
            record["archive_max_level"] = (
                int(jnp.max(jnp.where(arch_state.valid, arch_state.levels, 0)))
                if filled > 0
                else 0
            )

        logger.log(record)
        print(
            f"{cfg.algo} [{chunk_idx}/{num_chunks}] steps={timesteps:,} sps={sps:,.0f} "
            f"loss={stats_host['total_loss']:.4f} eval={eval_host['eval_score_pct']:.2f}% "
            f"lvl={eval_host['eval_max_level_best']:.0f} boss={eval_host['eval_boss_pct']:.1f}%",
            flush=True,
        )

        if cfg.save_policy:
            save_checkpoint(run_dir / "latest", current_params, cfg, extra_meta)
            if eval_host["eval_score_pct"] > best_score_pct:
                best_score_pct = eval_host["eval_score_pct"]
                save_checkpoint(run_dir / "best", current_params, cfg, extra_meta)

    plot_single_run_training(run_dir)
    return run_dir
