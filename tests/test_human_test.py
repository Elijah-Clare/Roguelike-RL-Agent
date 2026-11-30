# PROGRAMMER: Dashawn Williams
# DUE DATE: Monday, 11/30/26
# Tests for human runs on the agents' test maps and for scoring them.

import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

import glob

import numpy as np
import pygame
import pytest

from agents.scripted_bot import ScriptedBot
from evaluation.evaluate import evaluate
from evaluation.human_results import score_run
from roguelike import play
from roguelike.demos import DEMO_DIR, TEST_RUN_DIR, Recorder
from roguelike.env import RoguelikeEnv
from roguelike.seeds import NUM_TEST_MAPS, RUNS_PER_MAP, TEST_SEED_START


def save_bot_run(folder, seed, run, name="bot"):
    """record the scripted bot on one map the way the play window records a person"""
    env = RoguelikeEnv()
    obs, _ = env.reset(seed=seed, options={"run": run})
    recorder = Recorder(name, seed, run, env.num_floors)
    bot = ScriptedBot(seed=0)
    while not env.game.done:
        action = bot.act(obs)
        recorder.add(obs, action)
        obs, *_ = env.step(action)
    return recorder.save(won=env.game.won, died=env.game.died, folder=folder)


def test_test_runs_are_kept_away_from_training_runs():
    """test map runs go to their own folder so the imitation agent never loads them"""
    assert TEST_RUN_DIR != DEMO_DIR
    assert not TEST_RUN_DIR.startswith(DEMO_DIR + "/")


def test_next_run_is_fixed_until_it_is_finished(tmp_path):
    """the same run comes back until it is saved, then a different map comes next"""
    first = play.next_test_run("bot", tmp_path)
    assert play.next_test_run("bot", tmp_path) == first
    save_bot_run(tmp_path, *first)
    second = play.next_test_run("bot", tmp_path)
    assert second[0] != first[0]


def test_runs_come_from_the_agents_test_runs(tmp_path, monkeypatch):
    """every run offered is one the agents are scored on, each map comes up once before repeating"""
    played = set()
    monkeypatch.setattr(play, "played_test_runs", lambda name, folder: played)
    for _ in range(NUM_TEST_MAPS):
        seed, run = play.next_test_run("bot", tmp_path)
        assert TEST_SEED_START <= seed < TEST_SEED_START + NUM_TEST_MAPS and 0 <= run < RUNS_PER_MAP
        played.add((seed, run))
    assert len({seed for seed, _ in played}) == NUM_TEST_MAPS


def test_none_left_when_every_run_is_played(monkeypatch):
    """there is no next run after all of them are done"""
    everything = {(TEST_SEED_START + i, run) for i in range(NUM_TEST_MAPS) for run in range(RUNS_PER_MAP)}
    monkeypatch.setattr(play, "played_test_runs", lambda name, folder: everything)
    assert play.next_test_run("bot") is None


def test_human_scores_match_agent_scores(tmp_path):
    """a saved run is scored exactly like evaluate.py scores the same agent on it"""
    expected = evaluate(ScriptedBot(seed=0), num_seeds=2, runs_per_seed=2)
    for row in expected:
        path = save_bot_run(tmp_path, row["seed"], row["run"], name=f"bot{row['run']}")
        assert score_run(path) == row


def test_training_map_runs_are_rejected(tmp_path):
    """a run on a training map cannot be counted as a test run"""
    with pytest.raises(ValueError):
        score_run(save_bot_run(tmp_path, seed=3, run=0))


def test_play_window_saves_a_test_run(tmp_path, monkeypatch):
    """play --test runs in the window, blocks skipping a run, and saves it when it ends"""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["play", "--test", "--name", "bot"])
    keys = iter([pygame.K_r] + [pygame.K_SPACE] * 200 + [pygame.K_ESCAPE])
    monkeypatch.setattr(pygame.event, "get", lambda: [pygame.event.Event(pygame.KEYDOWN, key=next(keys))])
    monkeypatch.setattr(pygame.time, "Clock", lambda: type("Clock", (), {"tick": lambda self, fps: None})())
    expected = play.next_test_run("bot")
    play.main()
    paths = glob.glob(os.path.join(TEST_RUN_DIR, "*.npz"))
    assert len(paths) == 1 and not os.path.exists(DEMO_DIR)
    with np.load(paths[0]) as demo:
        assert (int(demo["map_seed"]), int(demo["run"])) == expected
    assert score_run(paths[0])["won"] == 0
