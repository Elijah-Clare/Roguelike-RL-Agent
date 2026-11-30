"""Supervised behavior-cloning imitation agent."""

from __future__ import annotations
from pathlib import Path
import torch
import torch.nn as nn


class ImitationNet(nn.Module):
    def __init__(self, num_actions: int = 6) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(5, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(32 * 11 * 11 + 4, 128),
            nn.ReLU(),
            nn.Linear(128, num_actions),
        )

    def forward(self, view: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.cnn(view), stats], dim=-1)
        return self.head(x)


class ImitationAgent:
    def __init__(self, model_path: str, deterministic: bool = True, seed: int = 0) -> None:
        self.deterministic = deterministic
        # Sampling uses torch's random numbers, so seed them to make results repeatable
        if not deterministic:
            torch.manual_seed(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = ImitationNet().to(self.device)
        self.net.load_state_dict(torch.load(model_path, map_location=self.device))
        self.net.eval()
        self.name = Path(model_path).stem

    def reset(self) -> None:
        pass

    def act(self, obs: dict) -> int:
        view = torch.as_tensor(obs["view"], dtype=torch.float32, device=self.device).unsqueeze(0)
        stats = torch.as_tensor(obs["stats"], dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits = self.net(view, stats)
        if not self.deterministic:
            return int(torch.distributions.Categorical(logits=logits).sample().item())
        return int(torch.argmax(logits, dim=-1).item())