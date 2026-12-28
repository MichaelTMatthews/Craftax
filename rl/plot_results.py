from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_jsonl_runs(runs_dir: Path) -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = {}
    for metrics_file in sorted(runs_dir.glob("**/metrics.jsonl")):
        rows = [
            json.loads(line)
            for line in metrics_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if rows:
            runs[metrics_file.parent.name] = rows
    return runs


def plot_single_run_training(run_dir: Path, out_path: Path | None = None) -> Path:
    metrics_file = run_dir / "metrics.jsonl"
    rows = [
        json.loads(line)
        for line in metrics_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    xs = [r["timesteps"] / 1e6 for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f"Training Curves — {run_dir.name}")

    axes[0, 0].plot(xs, [r["eval_score_pct"] for r in rows], marker="o", markersize=3)
    axes[0, 0].set_title("Eval Score (% of max)")
    axes[0, 0].set_xlabel("Timesteps (M)")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(xs, [r["total_loss"] for r in rows], label="total")
    axes[0, 1].plot(xs, [r["actor_loss"] for r in rows], label="actor", alpha=0.8)
    axes[0, 1].plot(xs, [r["critic_loss"] for r in rows], label="critic", alpha=0.8)
    if "manager_loss" in rows[0]:
        axes[0, 1].plot(xs, [r["manager_loss"] for r in rows], label="manager", alpha=0.8)
    axes[0, 1].set_title("PPO Losses")
    axes[0, 1].set_xlabel("Timesteps (M)")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(xs, [r["entropy"] for r in rows], label="policy entropy")
    if "manager_entropy" in rows[0]:
        axes[1, 0].plot(xs, [r["manager_entropy"] for r in rows], label="manager entropy")
    axes[1, 0].set_title("Entropy")
    axes[1, 0].set_xlabel("Timesteps (M)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(xs, [r["eval_max_level_mean"] for r in rows], label="mean max floor")
    axes[1, 1].plot(xs, [r["eval_max_level_best"] for r in rows], label="best floor", linestyle="--")
    if "archive_max_level" in rows[0]:
        axes[1, 1].plot(xs, [r["archive_max_level"] for r in rows], label="archive max floor")
    axes[1, 1].set_title("Dungeon Depth")
    axes[1, 1].set_xlabel("Timesteps (M)")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(True, alpha=0.3)

    fig.tight_layout()
    target = out_path if out_path is not None else run_dir / "train_curves.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def plot_training_comparison(runs: dict[str, list[dict]], out_path: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    panels = [
        (axes[0, 0], "eval_score_pct", "Eval Score (% of max)"),
        (axes[0, 1], "total_loss", "Total PPO Loss"),
        (axes[1, 0], "entropy", "Policy Entropy"),
        (axes[1, 1], "eval_max_level_mean", "Mean Max Floor Reached"),
    ]

    for ax, key, title in panels:
        for label, rows in runs.items():
            xs = [r["timesteps"] / 1e6 for r in rows]
            ys = [r.get(key, 0.0) for r in rows]
            ax.plot(xs, ys, marker="o", markersize=3, linewidth=2, label=label)
        ax.set_title(title)
        ax.set_xlabel("Timesteps (M)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_eval_comparison(eval_results: list[dict], out_path: Path, top_k_achievements: int = 20) -> Path:
    labels = [r["label"] for r in eval_results]
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    score_means = [r["score_pct_mean"] for r in eval_results]
    score_stds = [r["score_pct_std"] for r in eval_results]
    axes[0].bar(x, score_means, yerr=score_stds, capsize=5, alpha=0.85)
    for idx, res in enumerate(eval_results):
        ep_scores = res["episode_score_pcts"]
        jitter = np.linspace(-0.15, 0.15, len(ep_scores))
        axes[0].scatter(np.full(len(ep_scores), idx) + jitter, ep_scores, s=12, color="black", alpha=0.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right")
    axes[0].set_ylabel("Score (% of max)")
    axes[0].set_title("Test Score Distribution")
    axes[0].grid(True, axis="y", alpha=0.3)

    max_lvl = max(
        max((max(r["episode_max_levels"]) for r in eval_results), default=0),
        1,
    )
    floor_bins = np.arange(0, max_lvl + 1)
    width = 0.8 / max(1, len(eval_results))
    for i, res in enumerate(eval_results):
        counts = np.bincount(res["episode_max_levels"], minlength=max_lvl + 1)
        pct = 100.0 * counts / max(1, len(res["episode_max_levels"]))
        axes[1].bar(floor_bins + (i - (len(eval_results) - 1) / 2) * width, pct, width=width, label=res["label"])
    axes[1].set_xticks(floor_bins)
    axes[1].set_xlabel("Max Floor Reached")
    axes[1].set_ylabel("Episodes (%)")
    axes[1].set_title("Floor Reach Distribution")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.3)

    ach_names = eval_results[0]["achievement_names"]
    rates_matrix = np.array([
        [res["achievement_rates"][name] for name in ach_names] for res in eval_results
    ])
    mean_rates = np.mean(rates_matrix, axis=0)
    nonzero_idx = np.where(np.max(rates_matrix, axis=0) > 0.0)[0]
    if len(nonzero_idx) > 0:
        order = nonzero_idx[np.argsort(mean_rates[nonzero_idx])[::-1][:top_k_achievements]]
    else:
        order = np.arange(min(top_k_achievements, len(ach_names)))

    selected_names = [ach_names[i] for i in order][::-1]
    y_pos = np.arange(len(selected_names))
    bar_h = 0.8 / max(1, len(eval_results))
    for i, res in enumerate(eval_results):
        vals = [res["achievement_rates"][name] for name in selected_names]
        axes[2].barh(y_pos + (i - (len(eval_results) - 1) / 2) * bar_h, vals, height=bar_h, label=res["label"])
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(selected_names, fontsize=7)
    axes[2].set_xlabel("Unlock Rate (%)")
    axes[2].set_title("Top Unlocked Achievements")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, axis="x", alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def print_training_table(runs: dict[str, list[dict]]) -> None:
    print("| Run | Steps | Best Eval % | Final Eval % | Max Floor | Boss % | Avg SPS |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for label, rows in runs.items():
        last = rows[-1]
        best_pct = max(r.get("eval_score_pct", 0.0) for r in rows)
        best_lvl = max(r.get("eval_max_level_best", 0.0) for r in rows)
        best_boss = max(r.get("eval_boss_pct", 0.0) for r in rows)
        avg_sps = sum(r.get("sps", 0.0) for r in rows) / len(rows)
        print(
            f"| {label} | {int(last['timesteps']):,} | {best_pct:.2f}% | "
            f"{last.get('eval_score_pct', 0.0):.2f}% | {best_lvl:.0f} | "
            f"{best_boss:.1f}% | {avg_sps:,.0f} |"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=str, default="runs/autodl_1b")
    parser.add_argument("--out", type=str, default="runs/train_comparison.png")
    parser.add_argument("--eval-out", type=str, default="runs/eval_comparison.png")
    args = parser.parse_args(argv)

    runs_path = Path(args.runs_dir)
    runs = load_jsonl_runs(runs_path)
    if runs:
        print_training_table(runs)
        for label in runs:
            plot_single_run_training(runs_path / label)
        plot_training_comparison(runs, Path(args.out))

    eval_files = sorted(runs_path.glob("**/eval_results.json"))
    if eval_files:
        eval_results = [json.loads(f.read_text(encoding="utf-8")) for f in eval_files]
        plot_eval_comparison(eval_results, Path(args.eval_out))


if __name__ == "__main__":
    main()
