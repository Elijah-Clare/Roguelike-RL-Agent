# PROGRAMMER: Elijah Clare
# DUE DATE: Monday, 11/30/26
# Evaluate all PPO checkpoints on held-out test seeds and plot win rate.

import argparse
import csv
import re
from pathlib import Path
import matplotlib.pyplot as plt

from agents.ppo_agent import PPOAgent
from evaluation.evaluate import evaluate, summarize


def extract_step(path: Path) -> int:
    # Grab the final number in the filename (the training step count)
    matches = re.findall(r"(\d+)", path.stem)
    return int(matches[-1]) if matches else 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", required=True, help="Training run to score, for example ppo_5f_shaped")
    parser.add_argument("--sample", action="store_true", help="Sample moves instead of taking the top one")
    args = parser.parse_args()

    # Find and sort one run's checkpoints from lowest to highest step
    ckpts = sorted(Path("checkpoints").glob(f"{args.prefix}_step_*.zip"), key=extract_step)
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints/{args.prefix}_step_*.zip files found.")
    name = args.prefix + ("_sampled" if args.sample else "")

    Path("results").mkdir(exist_ok=True)
    rows = []

    # Score each checkpoint on 500 unseen test runs (100 seeds x 5 runs)
    for ckpt in ckpts:
        step = extract_step(ckpt)
        agent = PPOAgent(str(ckpt), deterministic=not args.sample)
        results = evaluate(agent, num_seeds=100, runs_per_seed=5)
        summary = summarize(results)
        summary["step"] = step
        rows.append(summary)
        print(
            f"step={step:>8} | win_rate={summary['won']:.3f} "
            f"| floor={summary['floor']:.2f} | turns={summary['turns']:.1f}"
        )

    # Save summary metrics to CSV for the report table
    csv_path = Path(f"results/{name}_curve.csv")
    fieldnames = ["step"] + [key for key in rows[0] if key != "step"]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Plot held-out win rate (%) vs. training steps
    steps = [r["step"] for r in rows]
    win_rates = [r["won"] * 100 for r in rows]

    plt.figure(figsize=(7, 4))
    plt.plot(steps, win_rates, marker="o")
    plt.xlabel("Training Steps")
    plt.ylabel("Held-Out Win Rate (%)")
    plt.title(f"{name}: Held-Out Win Rate vs. Training Steps")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"results/{name}_curve.png", dpi=150)
    print(f"Saved results/{name}_curve.csv and results/{name}_curve.png")


if __name__ == "__main__":
    main()