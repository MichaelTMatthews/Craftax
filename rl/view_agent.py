from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v3 as iio
import jax
import jax.numpy as jnp
import numpy as np

from craftax.craftax.constants import (
    BLOCK_PIXEL_SIZE_HUMAN,
    INVENTORY_OBS_HEIGHT,
    OBS_DIM,
    Achievement,
    Action,
)
from craftax.craftax.renderer import make_craftax_pixel_renderer
from craftax.craftax_env import make_craftax_env_from_name
from rl.config import TrainConfig
from rl.networks import build_network, init_hidden_state, init_network_params
from rl.utils import (
    config_from_dict,
    get_env_metadata,
    load_checkpoint,
    mask_completed_achievements,
    sample_categorical,
)


def _build_policy_step_fn(cfg: TrainConfig, network, params, deterministic: bool):
    is_hier = cfg.algo == "ppo_hierarchical"

    @jax.jit
    def policy_step(rng, obs, prev_done, hstate, achievements, goal_id, goal_timer):
        rng_m, rng_a = jax.random.split(rng)

        if is_hier:
            need_new = prev_done | (goal_timer <= 0) | (achievements[goal_id] > 0.5)
            raw_g_logits, _ = network.apply(
                params,
                obs[None, None, ...],
                achievements[None, None, ...],
                method=network.manager_forward,
            )
            masked_g = mask_completed_achievements(
                raw_g_logits.squeeze((0, 1)), achievements
            )
            new_goal = (
                jnp.argmax(masked_g).astype(jnp.int32)
                if deterministic
                else sample_categorical(rng_m, masked_g)[0]
            )
            goal_id = jnp.where(need_new, new_goal, goal_id)
            goal_timer = jnp.where(need_new, cfg.goal_interval, goal_timer) - 1
            next_h, logits, value = network.apply(
                params,
                hstate,
                obs[None, None, ...],
                prev_done[None, None],
                goal_id[None, None],
                method=network.worker_forward,
            )
        else:
            next_h, logits, value = network.apply(
                params, hstate, obs[None, None, ...], prev_done[None, None]
            )

        logits_1d = logits.squeeze((0, 1))
        action = (
            jnp.argmax(logits_1d).astype(jnp.int32)
            if deterministic
            else sample_categorical(rng_a, logits_1d)[0]
        )
        return action, next_h, value.squeeze((0, 1)), goal_id, goal_timer

    return policy_step


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--env-name", type=str, default="Craftax-Symbolic-v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--record", type=str, default=None)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args(argv)

    if not args.random and not args.checkpoint:
        parser.error("Pass --checkpoint <path> or --random")

    if args.checkpoint:
        raw_cfg = json.loads((Path(args.checkpoint) / "config.json").read_text(encoding="utf-8"))
        cfg = config_from_dict(raw_cfg)
        env_name = cfg.env_name
    else:
        cfg = TrainConfig(algo="random", env_name=args.env_name)
        env_name = args.env_name

    meta = get_env_metadata(env_name)
    env = make_craftax_env_from_name(env_name, auto_reset=False)
    env_params = env.default_params
    obs_dim = int(env.observation_space(env_params).shape[0])
    action_dim = int(env.action_space(env_params).n)

    rng = jax.random.PRNGKey(args.seed)

    if args.checkpoint:
        network = build_network(cfg, action_dim=action_dim, num_achievements=meta.num_achievements)
        rng, rng_init = jax.random.split(rng)
        template_params = init_network_params(
            rng_init, network, cfg, obs_dim, meta.num_achievements
        )
        params, _ = load_checkpoint(args.checkpoint, template_params)
        policy_step = _build_policy_step_fn(cfg, network, params, args.deterministic)
        hstate = init_hidden_state(cfg, batch_size=1)
    else:
        policy_step = None
        hstate = None

    step_fn = jax.jit(env.step)
    reset_fn = jax.jit(env.reset)
    render_pixels = jax.jit(make_craftax_pixel_renderer(BLOCK_PIXEL_SIZE_HUMAN))

    rng, rng_reset = jax.random.split(rng)
    obs, env_state = reset_fn(rng_reset, env_params)
    prev_done = jnp.bool_(True)
    goal_id = jnp.int32(0)
    goal_timer = jnp.int32(0)

    screen = None
    clock = None
    pygame = None
    if not args.headless:
        import pygame as _pygame

        pygame = _pygame
        pygame.init()
        screen_size = (
            OBS_DIM[1] * BLOCK_PIXEL_SIZE_HUMAN,
            (OBS_DIM[0] + INVENTORY_OBS_HEIGHT) * BLOCK_PIXEL_SIZE_HUMAN,
        )
        screen = pygame.display.set_mode(screen_size)
        clock = pygame.time.Clock()

    paused = False
    fps = max(1, args.fps)
    ep_return = 0.0
    step_count = 0
    frames = []

    def _draw(state_to_draw, title_suffix: str = "") -> np.ndarray:
        pixels = np.asarray(render_pixels(state_to_draw), dtype=np.uint8)
        if screen is not None and pygame is not None:
            surface = pygame.surfarray.make_surface(pixels.transpose((1, 0, 2)))
            screen.blit(surface, (0, 0))
            pygame.display.set_caption(f"Craftax [{cfg.algo}] {title_suffix}")
            pygame.display.flip()
        return pixels

    frame0 = _draw(env_state, "step=0")
    if args.record:
        frames.append(frame0)

    running = True
    while running and step_count < args.max_steps:
        step_once = False

        if pygame is not None:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_RIGHT and paused:
                        step_once = True
                    elif event.key == pygame.K_UP:
                        fps = min(60, fps + 2)
                    elif event.key == pygame.K_DOWN:
                        fps = max(1, fps - 2)
                    elif event.key == pygame.K_r:
                        rng, rng_r = jax.random.split(rng)
                        obs, env_state = reset_fn(rng_r, env_params)
                        prev_done = jnp.bool_(True)
                        ep_return = 0.0
                        step_count = 0
                        if cfg.algo != "random":
                            hstate = init_hidden_state(cfg, batch_size=1)
                        goal_id = jnp.int32(0)
                        goal_timer = jnp.int32(0)
                        _draw(env_state, "RESET")

        if not running:
            break

        if not paused or step_once:
            rng, rng_pol, rng_env = jax.random.split(rng, 3)
            old_ach = np.asarray(env_state.achievements)

            if policy_step is None:
                action = jax.random.randint(rng_pol, (), 0, action_dim)
            else:
                cur_ach = env_state.achievements.astype(jnp.float32)
                action, hstate, _, goal_id, goal_timer = policy_step(
                    rng_pol, obs, prev_done, hstate, cur_ach, goal_id, goal_timer
                )

            obs, env_state, reward, done, _ = step_fn(rng_env, env_state, action, env_params)
            prev_done = done
            ep_return += float(reward)
            step_count += 1

            new_ach = np.asarray(env_state.achievements)
            for idx in np.where((old_ach == 0) & (new_ach == 1))[0]:
                print(
                    f"[step {step_count}] +{Achievement(int(idx)).name} "
                    f"({int(new_ach.sum())}/{meta.num_achievements})"
                )

            level = int(getattr(env_state, "player_level", 0))
            goal_str = (
                f" | goal={meta.achievement_names[int(goal_id)]}"
                if cfg.algo == "ppo_hierarchical"
                else ""
            )
            title = (
                f"step={step_count} | lvl={level} | ret={ep_return:.1f} "
                f"({100.0 * ep_return / meta.max_reward:.1f}%) | "
                f"act={Action(int(action)).name}{goal_str}"
            )
            frame = _draw(env_state, title)
            if args.record:
                frames.append(frame)

            if bool(done):
                print(
                    f"Episode done: steps={step_count} score={ep_return:.1f} "
                    f"({100.0 * ep_return / meta.max_reward:.2f}%) floor={level}"
                )
                if args.headless or args.record:
                    break
                rng, rng_r = jax.random.split(rng)
                obs, env_state = reset_fn(rng_r, env_params)
                prev_done = jnp.bool_(True)
                ep_return = 0.0
                if cfg.algo != "random":
                    hstate = init_hidden_state(cfg, batch_size=1)
                goal_id = jnp.int32(0)
                goal_timer = jnp.int32(0)

        if clock is not None:
            clock.tick(fps)

    if args.record and frames:
        out_path = Path(args.record)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(out_path, frames, duration=int(1000 / max(1, fps)), loop=0)

    if pygame is not None:
        pygame.quit()


if __name__ == "__main__":
    main()
