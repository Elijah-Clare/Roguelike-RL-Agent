# PROGRAMMER: Elijah Clare
# DUE DATE: Monday, 11/30/26
# Train the imitation learning baseline with 8x demo augmentation.

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from agents.imitation_agent import ImitationNet
from roguelike.demos import DEMO_DIR, augment, load_demos


def load_subset(num_runs: int | None, seed: int) -> dict:
    if num_runs is None:
        return load_demos()

    paths = sorted(Path(DEMO_DIR).glob("*.npz"))
    if num_runs > len(paths):
        raise ValueError(f"Requested {num_runs} runs, but only {len(paths)} demos exist.")

    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(paths), size=num_runs, replace=False)

    views, stats, actions = [], [], []
    for i in sorted(chosen):
        with np.load(paths[i]) as demo:
            views.append(demo["view"])
            stats.append(demo["stats"])
            actions.append(demo["actions"])

    return {
        "view": np.concatenate(views),
        "stats": np.concatenate(stats),
        "actions": np.concatenate(actions),
        "runs": num_runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=100, help="Number of demos before 8x augment")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    demos = load_subset(args.runs, args.seed)
    aug = augment(demos)

    dataset = TensorDataset(
        torch.as_tensor(aug["view"], dtype=torch.float32),
        torch.as_tensor(aug["stats"], dtype=torch.float32),
        torch.as_tensor(aug["actions"], dtype=torch.long),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = ImitationNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        net.train()
        total_loss, correct, count = 0.0, 0, 0
        for v, s, a in loader:
            v, s, a = v.to(device), s.to(device), a.to(device)
            opt.zero_grad()
            logits = net(v, s)
            loss = loss_fn(logits, a)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(a)
            correct += (logits.argmax(dim=-1) == a).sum().item()
            count += len(a)
        print(f"epoch {epoch:>2}/{args.epochs} | loss={total_loss/count:.4f} | acc={correct/count:.3f}")

    Path("checkpoints").mkdir(exist_ok=True)
    out_path = args.out or f"checkpoints/imitation_{demos['runs']}.pt"
    torch.save(net.state_dict(), out_path)
    print(f"Saved {out_path} ({demos['runs']} runs -> {count} augmented steps)")


if __name__ == "__main__":
    main()