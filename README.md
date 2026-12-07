# Roguelike-RL-Agent
Reinforcement learning agent for a roguelike game. This project is being done for Intro to AI CSCI-4350 Fall 2026.

Group members:
Elijah Clare
Dashawn Williams

## Setup
```
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest
```

## Training agents
Train the PPO agents (sparse outcome-only or shaped with exploration decay and wall penalty):
```
python -m training.train_ppo --reward sparse --steps 1000000 --out checkpoints/ppo_5f_sparse
python -m training.train_ppo --reward shaped --steps 1000000 --out checkpoints/ppo_5f_shaped
```

Checkpoints are saved every 50,000 steps in `checkpoints/`, and training metrics are logged to `logs/` (view with `tensorboard --logdir logs/`).

Train the behavior-cloning imitation baseline on 25, 50, or 100 human demos (with 8x rotation/flip augmentation):
```
python -m training.train_imitation --runs 25
python -m training.train_imitation --runs 50
python -m training.train_imitation --runs 100
```

## Evaluating agents and measuring metrics
Run any agent on the 100 held-out test seeds x 5 runs (500 total runs) to measure win rate, death rate, average floor, turns, new tiles, damage taken, and reward:
```
python -m evaluation.evaluate --agent random
python -m evaluation.evaluate --agent scripted
python -m evaluation.evaluate --agent imitation --model checkpoints/imitation_100.pt
python -m evaluation.evaluate --agent ppo --model checkpoints/ppo_5f_sparse.zip
python -m evaluation.evaluate --agent ppo --model checkpoints/ppo_5f_shaped.zip
```

Each run prints summary averages to the terminal and saves per-run results to `results/`.

To score all saved PPO checkpoints on the 500 held-out runs and generate the learning curve CSV and PNG:
```
python -m evaluation.eval_checkpoints --prefix ppo_5f_shaped
```

## Playing the game
```
python -m roguelike.play
```
Arrow keys or WASD move (and attack), space waits, Q drinks a potion, R starts a new run, Esc quits.
The window uses the 16x16 pixel art in `assets/` (floor, wall, stairs, player, rat, goblin, potion, heart). If a file is missing it draws a plain shape instead. The art only changes how the window looks. The agent never sees it.
To record runs for the imitation baseline:
```
python -m roguelike.play --record --name dashawn
```
Each finished run (win, death, or timeout) is saved to `demos/` as an `.npz` file. Pressing R before a run ends skips saving it. `roguelike.demos.load_demos()` loads every recorded step as `view`, `stats`, and `actions` arrays. `roguelike.demos.augment(demos)` adds every quarter turn and mirror image of each step, with the actions remapped to match, giving 8 times the data.

To play the same test runs the agents are scored on:
```
python -m roguelike.play --test --name dashawn
python -m evaluation.human_results
```
Test runs are saved to `human_test/`, not `demos/`, so they are never used for training. Each run has to be finished, and quitting brings the same run back next time.

Other human play only uses training maps. Seeds are split in `roguelike/seeds.py`: training maps are 0 to 9999, test maps start at 1,000,000.

## Watching a run again
```
python -m roguelike.replay --demo demos/FILE.npz
python -m roguelike.replay --model checkpoints/ppo_step_100000.zip --seed 1000003 --run 0
python -m roguelike.replay --agent random --seed 1000003 --run 0 --gif random.gif --no-window
```
Plays a recorded human run, a saved PPO model, or the random agent on one map in the game window. `--gif FILE` also saves it as a GIF, and `--no-window` skips the window. For PPO models, yellow arrows show how likely each move is (thicker means more likely), and a box in the corner shows the chance of waiting or drinking. Add `--no-thinking` to hide them, or `--sample` to sample moves instead of taking the most likely one. Useful for the mistake analysis: replay an early checkpoint and a late one on the same seed and run.

## Scoring the agents
```
python -m evaluation.evaluate --agent scripted
python -m evaluation.evaluate --agent ppo --model checkpoints/ppo_5f_shaped.zip
python -m evaluation.evaluate --agent ppo --model checkpoints/ppo_5f_shaped.zip --sample
python -m evaluation.eval_checkpoints --prefix ppo_5f_shaped
```
Each agent plays 500 test runs (100 maps, 5 runs each). Models are saved to `results/` under their own name. `floor` is the floor reached and `cleared` is how many floors were finished.

`--sample` picks moves using the model's probabilities. Always taking the top choice can repeat the same move until the turn limit, so about 30% of PPO runs timed out. With `--sample` about 2% to 3% do.

## Watching the agent learn
```
python -m roguelike.compare --seed 1000003 --run 0 --gif learning.gif --max-turns 40     --agents random checkpoints/ppo_step_50000.zip checkpoints/ppo_step_200000.zip checkpoints/ppo_final.zip     --labels "No training" "50k steps" "200k steps" "Final"
```
Makes one GIF with every agent side by side on the same map and the same enemy moves, so the only difference is how much each one has learned. Each panel shows the move arrows and ends with a banner (cleared, died, out of turns, or still going). Four agents make a 2 by 2 grid. `--max-turns` stops long runs early to keep the GIF short for slides.

## Game rules
- 12x12 dungeon of rooms and corridors. Reach the stairs (`>`) to go down a floor.
- A run is 5 floors (`NUM_FLOORS` in `roguelike/env.py`). Clear all 5 to win. HP and potions carry over between floors, so damage adds up.
- Player has 10 HP. Moving into an enemy attacks it for 3 damage.
- Enemies (1 to 3 per floor, they do not respawn):
  - rat `r`: 3 HP, hits for 1, chases when within 4 steps
  - goblin `g`: 6 HP, hits for 2, chases when within 6 steps
  - next to the player they always attack. When chasing, they move randomly 20% of the time. Otherwise they wander.
- Potions `!` (1 or 2 per floor): walk over one to pick it up (carry up to 3). Drinking heals 5 HP, capped at max HP.
- Turn order: the player acts, then each enemy acts.
- Turn limit: 200 turns per floor (the count resets on each new floor).

## Using the environment
```python
from roguelike.env import RoguelikeEnv

env = RoguelikeEnv(seed_pool=range(0, 10000))      # training maps
obs, info = env.reset()                              # random map from the pool
obs, info = env.reset(seed=1_000_000, options={"run": 2})  # test map 1000000, run 2
obs, reward, terminated, truncated, info = env.step(action)
```

`seed` picks the map. `options={"run": r}` picks how the enemies move, so the 5 runs on one test map should pass run 0 to 4. The same seed and run always replay exactly the same way.

**Actions** (`Discrete(6)`): 0 up, 1 down, 2 left, 3 right, 4 wait, 5 drink potion. Moving into an enemy attacks it.

**Observation** (`Dict`, use `MultiInputPolicy` in Stable-Baselines3):
- `view`: shape (5, 11, 11), centered on the player. Channels: 0 wall (outside the map counts as wall), 1 stairs, 2 tiles already visited, 3 enemies (0.5 rat, 1.0 goblin), 4 potions.
- `stats`: health / max health, floor / number of floors, turns used on this floor / turn limit, potions carried / 3.

**Episode end:** `terminated` when the agent clears the last floor or dies. `truncated` when it hits the turn limit.

**Rewards:** the env calls `reward_fn(events)` each step. The default only gives +10 for reaching the stairs. Pass your own function with `RoguelikeEnv(reward_fn=...)`. `events` is also returned in `info["events"]` and has:
- `moved`, `hit_wall`, `new_tile` (first time on that tile)
- `attacked`, `killed_enemy`, `damage_taken` (HP lost this turn)
- `picked_potion`, `drank_potion`, `healed` (HP restored, 0 if already full)
- `reached_stairs`, `won`, `died`, `timed_out`
