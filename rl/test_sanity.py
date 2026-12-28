from __future__ import annotations

import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp

from rl.config import TrainConfig
from rl.eval_agent import main as eval_main
from rl.networks import S5Layer
from rl.plot_results import main as plot_main
from rl.trainer import run_training
from rl.view_agent import main as view_main


def test_s5_parallel_matches_sequential() -> None:
    rng = jax.random.PRNGKey(0)
    rng_init, rng_x, rng_d, rng_h = jax.random.split(rng, 4)

    t_len, batch, d_model, state_size = 16, 4, 32, 16
    layer = S5Layer(d_model=d_model, state_size=state_size)

    h0 = jax.random.normal(rng_h, (batch, state_size, 2))
    x = jax.random.normal(rng_x, (t_len, batch, d_model))
    dones = jax.random.bernoulli(rng_d, p=0.25, shape=(t_len, batch))

    params = layer.init(rng_init, h0, x, dones)
    h_par, y_par = layer.apply(params, h0, x, dones)

    h_seq = h0
    ys = []
    for t in range(t_len):
        h_seq, y_t = layer.apply(params, h_seq, x[t : t + 1], dones[t : t + 1])
        ys.append(y_t[0])
    y_seq = jnp.stack(ys, axis=0)

    assert float(jnp.max(jnp.abs(y_par - y_seq))) < 1e-4
    assert float(jnp.max(jnp.abs(h_par - h_seq))) < 1e-4


def test_all_four_algorithms_and_plots() -> None:
    with tempfile.TemporaryDirectory(prefix="craftax_rl_test_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        ckpts = []

        for algo in ("ppo_rnn", "ppo_ssm", "ppo_hierarchical", "ppo_rnn_goexplore"):
            cfg = TrainConfig(
                algo=algo,
                env_name="Craftax-Symbolic-v1",
                seed=0,
                num_envs=8,
                num_steps=16,
                total_timesteps=256,
                optimistic_reset_ratio=8,
                update_epochs=2,
                num_minibatches=2,
                layer_size=64,
                ssm_state_size=32,
                goal_interval=8,
                archive_size=16,
                eval_episodes=2,
                eval_max_steps=20,
                eval_every_updates=1,
                save_dir=tmp_dir,
                save_policy=True,
            )
            run_dir = run_training(cfg)
            ckpt_dir = run_dir / "best"
            assert (ckpt_dir / "params.msgpack").exists()
            assert (ckpt_dir / "config.json").exists()
            assert (run_dir / "metrics.jsonl").exists()
            assert (run_dir / "train_curves.png").exists()
            ckpts.append(str(ckpt_dir))

            view_main(["--checkpoint", str(ckpt_dir), "--headless", "--max-steps", "5"])

        eval_png = tmp_path / "eval_comparison.png"
        eval_main(
            [
                "--checkpoints",
                *ckpts,
                "--episodes",
                "4",
                "--max-steps",
                "20",
                "--out",
                str(eval_png),
            ]
        )
        assert eval_png.exists()

        train_png = tmp_path / "train_comparison.png"
        plot_main(["--runs-dir", tmp_dir, "--out", str(train_png), "--eval-out", str(eval_png)])
        assert train_png.exists()


if __name__ == "__main__":
    test_s5_parallel_matches_sequential()
    test_all_four_algorithms_and_plots()
    print("ALL TESTS PASSED")
