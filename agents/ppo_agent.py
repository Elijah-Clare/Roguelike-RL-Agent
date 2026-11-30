#Stable-Baselines3 PPO agent wrapper for RoguelikeEnv evaluation.

from __future__ import annotations
from pathlib import Path
import torch
from stable_baselines3 import PPO

class PPOAgent:
    def __init__(self, model_path: str, deterministic: bool = True, seed: int = 0) -> None:
        self.model = PPO.load(model_path)
        self.deterministic = deterministic
        # Sampling uses torch's random numbers, so seed them to make results repeatable
        if not deterministic:
            torch.manual_seed(seed)
        self.name = Path(model_path).stem

    def reset(self) -> None:
        pass

    def act(self, obs: dict) -> int:
        action, _ = self.model.predict(obs, deterministic=self.deterministic)
        return int(action)