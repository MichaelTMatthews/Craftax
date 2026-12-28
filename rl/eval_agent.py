from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from craftax.craftax_env import make_craftax_env_from_name
from rl.networks import build_network, init_hidden_state, init_network_params
from rl.plot_results import plot_eval_comparison
from rl.utils import (
    config_from_dict,
    get_env_metadata,
    load_checkpoint,
    mask_completed_achievements,
    sample_categorical,
)


def evaluate_checkpoint(
    ckpt_dir: Path,
    episodes: int,
    max_steps: int,
    seed: int,
    deterministic: bool,
) -> dict:
    raw_cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    cfg = config_from_dict(raw_cfg)
    meta = get_env_metadata(cfg.env_name)

    env = make_craftax_env_from_name(cfg.env_name, auto_reset=False)
    env_params = env.default_params
    obs_dim = int(env.observation_space(env_params).shape[0])
    action_dim = int(env.action_space(env_params).n)

    network = build_network(cfg, action_dim=action_dim, num_achievements=meta.num_achievements)
    rng = jax.random.PRNGKey(seed)
    rng, rng_init, rng_eval = jax.random.split(rng, 3)
    template = init_network_params(rng_init, network, cfg, obs_dim, meta.num_achievements)
    params, _ = load_checkpoint(ckpt_dir, template)

    is_hier = cfg.algo == "ppo_hierarchical"

    @jax.jit
    def _run_episodes(eval_rng: jax.Array):
        r_reset, r_loop = jax.random.split(eval_rng)
        obs, state = jax.vmap(env.reset, in_axes=(0, None))(
            jax.random.split(r_reset, episodes), env_params
        )

        init_carry = (
            r_loop,
            obs,
            state,
            init_hidden_state(cfg, episodes),
            jnp.zeros((episodes,), dtype=jnp.bool_),
            jnp.zeros((episodes,), dtype=jnp.bool_),
            jnp.zeros((episodes,), dtype=jnp.float32),
            jnp.zeros((episodes,), dtype=jnp.int32),
            jnp.zeros((episodes,), dtype=jnp.int32),
            jnp.zeros((episodes, meta.num_achievements), dtype=jnp.float32),
            jnp.zeros((episodes,), dtype=jnp.int32),
            jnp.zeros((episodes,), dtype=jnp.int32),
        )

        def _step(carry, _):
            (
                r,
                ob,
                st,
                hs,
                prev_done,
                ever_done,
                ret,
                length,
                max_lvl,
                ach,
                goal_id,
                goal_timer,
            ) = carry
            r, r_m, r_a, r_s = jax.random.split(r, 4)

            if is_hier:
                cur_ach = st.achievements.astype(jnp.float32)
                cur_goal_done = (
                    jnp.take_along_axis(cur_ach, goal_id[:, None], axis=-1).squeeze(-1) > 0.5
                )
                need_new = prev_done | (goal_timer <= 0) | cur_goal_done
                raw_g, _ = network.apply(
                    params,
                    ob[None, ...],
                    cur_ach[None, ...],
                    method=network.manager_forward,
                )
                masked_g = mask_completed_achievements(raw_g.squeeze(0), cur_ach)
                new_goal = (
                    jnp.argmax(masked_g, axis=-1).astype(jnp.int32)
                    if deterministic
                    else sample_categorical(r_m, masked_g)[0]
                )
                goal_id = jnp.where(need_new, new_goal, goal_id)
                goal_timer = jnp.where(need_new, cfg.goal_interval, goal_timer) - 1
                next_hs, logits, _ = network.apply(
                    params,
                    hs,
                    ob[None, ...],
                    prev_done[None, ...],
                    goal_id[None, ...],
                    method=network.worker_forward,
                )
            else:
                next_hs, logits, _ = network.apply(
                    params, hs, ob[None, ...], prev_done[None, ...]
                )

            logits_2d = logits.squeeze(0)
            action = (
                jnp.argmax(logits_2d, axis=-1).astype(jnp.int32)
                if deterministic
                else sample_categorical(r_a, logits_2d)[0]
            )
            next_ob, next_st, reward, done, _ = jax.vmap(
                env.step, in_axes=(0, 0, 0, None)
            )(jax.random.split(r_s, episodes), st, action, env_params)

            alive = ~ever_done
            ret = ret + jnp.where(alive, reward, 0.0)
            length = length + alive.astype(jnp.int32)
            lvl = getattr(
                next_st, "player_level", jnp.zeros((episodes,), dtype=jnp.int32)
            ).astype(jnp.int32)
            max_lvl = jnp.where(alive, jnp.maximum(max_lvl, lvl), max_lvl)
            ach = jnp.where(
                alive[:, None],
                jnp.maximum(ach, next_st.achievements.astype(jnp.float32)),
                ach,
            )
            ever_done = ever_done | done
            return (
                r,
                next_ob,
                next_st,
                next_hs,
                done,
                ever_done,
                ret,
                length,
                max_lvl,
                ach,
                goal_id,
                goal_timer,
            ), None

        final_carry, _ = jax.lax.scan(_step, init_carry, None, length=max_steps)
        return final_carry[6], final_carry[7], final_carry[8], final_carry[9]

    returns, lengths, max_levels, achievements = jax.device_get(_run_episodes(rng_eval))
    score_pcts = (returns / meta.max_reward) * 100.0
    ach_rates = {
        name: float(np.mean(achievements[:, i]) * 100.0)
        for i, name in enumerate(meta.achievement_names)
    }
    boss_pct = (
        float(np.mean(achievements[:, meta.final_boss_achievement_idx]) * 100.0)
        if meta.final_boss_achievement_idx is not None
        else 0.0
    )

    label = ckpt_dir.parent.name if ckpt_dir.name in ("best", "latest") else ckpt_dir.name
    result = {
        "label": label,
        "algo": cfg.algo,
        "checkpoint": str(ckpt_dir),
        "episodes": episodes,
        "deterministic": deterministic,
        "return_mean": float(np.mean(returns)),
        "return_std": float(np.std(returns)),
        "score_pct_mean": float(np.mean(score_pcts)),
        "score_pct_std": float(np.std(score_pcts)),
        "length_mean": float(np.mean(lengths)),
        "max_level_mean": float(np.mean(max_levels)),
        "max_level_best": int(np.max(max_levels)),
        "boss_pct": boss_pct,
        "episode_returns": [float(v) for v in returns],
        "episode_score_pcts": [float(v) for v in score_pcts],
        "episode_lengths": [int(v) for v in lengths],
        "episode_max_levels": [int(v) for v in max_levels],
        "achievement_names": list(meta.achievement_names),
        "achievement_rates": ach_rates,
    }

    save_target = (ckpt_dir.parent if ckpt_dir.name in ("best", "latest") else ckpt_dir) / "eval_results.json"
    save_target.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--out", type=str, default="runs/eval_plots.png")
    args = parser.parse_args(argv)

    results = []
    for ckpt in args.checkpoints:
        res = evaluate_checkpoint(
            Path(ckpt),
            episodes=args.episodes,
            max_steps=args.max_steps,
            seed=args.seed,
            deterministic=args.deterministic,
        )
        results.append(res)
        print(
            f"{res['label']}: score={res['score_pct_mean']:.2f}% ± {res['score_pct_std']:.2f}% | "
            f"floor_mean={res['max_level_mean']:.2f} (best={res['max_level_best']}) | "
            f"boss={res['boss_pct']:.1f}%"
        )

    plot_eval_comparison(results, Path(args.out))


if __name__ == "__main__":
    main()
