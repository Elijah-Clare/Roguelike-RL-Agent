# PROGRAMMER: Dashawn Williams
# DUE DATE: Monday, 11/30/26
# Which map seeds are for training and which are held out for testing.
# Training and the imitation recordings only use TRAIN_SEEDS so test maps stay unseen.
# The only human runs on test maps come from play --test, and those are never trained on.

TRAIN_SEEDS = range(0, 10000)
TEST_SEED_START = 1000000
NUM_TEST_MAPS = 100  # maps used in the final evaluation
RUNS_PER_MAP = 5     # runs on each of those maps, each with different enemy moves
