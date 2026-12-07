# PROGRAMMER: Dashawn Williams
# DUE DATE: Monday, 11/30/26
# Tests for sampling a model's moves instead of always taking its top choice.

import pytest
import torch

from agents.imitation_agent import ImitationAgent, ImitationNet
from agents.ppo_agent import PPOAgent
from evaluation.evaluate import evaluate
from roguelike.env import RoguelikeEnv
from roguelike.replay import model_policy


@pytest.fixture(scope="module")
def ppo_path(tmp_path_factory):
    """a small untrained PPO model saved to disk"""
    from stable_baselines3 import PPO
    path = tmp_path_factory.mktemp("models") / "ppo_test.zip"
    PPO("MultiInputPolicy", RoguelikeEnv(), n_steps=64, batch_size=64, seed=0, device="cpu").save(path)
    return str(path)


@pytest.fixture(scope="module")
def imitation_path(tmp_path_factory):
    """an untrained imitation model saved to disk"""
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("models") / "imitation_test.pt"
    torch.save(ImitationNet().state_dict(), path)
    return str(path)


def test_ppo_sampling_is_repeatable_and_varied(ppo_path):
    """sampling twice with one seed gives the same runs, and it is not just the top choice"""
    first = evaluate(PPOAgent(ppo_path, deterministic=False, seed=3), num_seeds=2, runs_per_seed=2)
    second = evaluate(PPOAgent(ppo_path, deterministic=False, seed=3), num_seeds=2, runs_per_seed=2)
    assert first == second
    assert first != evaluate(PPOAgent(ppo_path), num_seeds=2, runs_per_seed=2)


def test_top_choice_is_repeatable(ppo_path, imitation_path):
    """the same model on the same runs always gets the same score"""
    for make in (lambda: PPOAgent(ppo_path), lambda: ImitationAgent(imitation_path)):
        assert evaluate(make(), num_seeds=2, runs_per_seed=2) == evaluate(make(), num_seeds=2, runs_per_seed=2)


def test_imitation_sampling_uses_more_than_one_action(imitation_path):
    """one observation gives one top choice but several sampled actions"""
    obs, _ = RoguelikeEnv().reset(seed=3, options={"run": 0})
    top = ImitationAgent(imitation_path)
    sampled = ImitationAgent(imitation_path, deterministic=False)
    assert len({top.act(obs) for _ in range(30)}) == 1
    assert len({sampled.act(obs) for _ in range(30)}) > 1


def test_replay_policy_can_sample(ppo_path):
    """replays can show sampled moves, repeatably"""
    obs, _ = RoguelikeEnv().reset(seed=3, options={"run": 0})
    first, second = model_policy(ppo_path, sample=True), model_policy(ppo_path, sample=True)
    moves = [first(obs)[0] for _ in range(30)]
    assert moves == [second(obs)[0] for _ in range(30)]
    assert len(set(moves)) > 1
