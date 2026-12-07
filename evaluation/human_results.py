# PROGRAMMER: Dashawn Williams
# DUE DATE: Monday, 11/30/26
# Scores the human runs on test maps the same way the agents are scored.
# Usage: python -m evaluation.human_results   (after playing with roguelike.play --test)

import argparse
import glob
import os

import numpy as np

from evaluation.evaluate import print_summary, save_csv
from roguelike.demos import TEST_RUN_DIR
from roguelike.env import RoguelikeEnv
from roguelike.reward import outcome_reward
from roguelike.seeds import TEST_SEED_START


def score_run(path):
    """replay one saved run and return the same stats evaluate.py saves for agents"""
    with np.load(path) as demo:
        seed, run, floors = int(demo["map_seed"]), int(demo["run"]), int(demo["num_floors"])
        actions = demo["actions"]
    if seed < TEST_SEED_START:
        raise ValueError(f"{path} is not a test map run")
    env = RoguelikeEnv(num_floors=floors, reward_fn=outcome_reward)
    env.reset(seed=seed, options={"run": run})
    damage = new_tiles = 0
    total_reward = 0.0
    for action in actions:
        _, reward, terminated, truncated, info = env.step(int(action))
        damage += info["events"]["damage_taken"]
        new_tiles += int(info["events"]["new_tile"])
        total_reward += reward
    if not (terminated or truncated):
        raise ValueError(f"{path} does not replay to the end of the run")
    return {"seed": seed, "run": run, "won": int(info["won"]), "died": int(info["events"]["died"]),
            "timed_out": int(truncated), "floor": info["floor"],
            "cleared": info["floor"] - 1 + int(info["won"]), "turns": info["turns"],
            "damage": damage, "new_tiles": new_tiles, "reward": total_reward}


def main():
    """score every saved test run and print the averages"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="", help="only this player's runs")
    parser.add_argument("--out", default="results/human_runs.csv")
    args = parser.parse_args()
    pattern = f"{args.name}_*.npz" if args.name else "*.npz"
    paths = sorted(glob.glob(os.path.join(TEST_RUN_DIR, pattern)))
    if not paths:
        parser.error(f"no runs in {TEST_RUN_DIR}, record some with python -m roguelike.play --test --name NAME")
    results = [score_run(path) for path in paths]
    save_csv(results, args.out)
    print_summary(f"humans ({args.name or 'everyone'})", results)


if __name__ == "__main__":
    main()
