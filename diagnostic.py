"""Diagnostic: establish P0 baseline and test heuristics."""
import numpy as np
from magic_rs import PyVecEnv, PyMtgEnv

NUM_ENVS = 512
MAX_STEPS = 20_000

# Test 1: Random vs Random baseline
print("=" * 60)
print("Test 1: Random vs Random (benchmark)")
print("=" * 60)
result = PyMtgEnv.benchmark(num_games=10000, seed=42)
total = result['num_games']
print(f"Games: {total}")
print(f"P0 wins: {result['p0_wins']} ({result['p0_wins']/total:.1%})")
print(f"P1 wins: {result['p1_wins']} ({result['p1_wins']/total:.1%})")
print(f"Draws: {result['draws']}")
print(f"Avg turns: {result['avg_turns']:.1f}")
print(f"Avg steps: {result['avg_steps']:.1f}")
print()

# Test 2: Random P0 vs Random P1 (via VecEnv, both random)
print("=" * 60)
print("Test 2: Random vs Random (VecEnv)")
print("=" * 60)
vec = PyVecEnv(num_envs=NUM_ENVS, seed=42)
vec.reset()
actions_np = np.zeros(NUM_ENVS, dtype=np.int32)
obs_np, mask_np, _, _, players_np = vec.step_and_observe(actions_np)
for _ in range(MAX_STEPS):
    valid_counts = mask_np.sum(axis=1).astype(np.int32)
    actions_np = np.array(
        [np.random.randint(0, max(1, c)) for c in valid_counts], dtype=np.int32
    )
    obs_np, mask_np, _, _, players_np = vec.step_and_observe(actions_np)
stats = vec.stats()
t = max(stats['total_games'], 1)
print(f"Games: {stats['total_games']}")
print(f"P0 wins: {stats['p0_wins']} ({stats['p0_wins']/t:.1%})")
print(f"P1 wins: {stats['p1_wins']} ({stats['p1_wins']/t:.1%})")
print(f"Draws: {stats['draws']}")
print()

# Test 3: Action 0 as P0, random as P1
print("=" * 60)
print("Test 3: 'Always Action 0' (P0) vs Random (P1)")
print("=" * 60)
vec = PyVecEnv(num_envs=NUM_ENVS, seed=42)
vec.reset()
actions_np = np.zeros(NUM_ENVS, dtype=np.int32)
obs_np, mask_np, _, _, players_np = vec.step_and_observe(actions_np)
for _ in range(MAX_STEPS):
    valid_counts = mask_np.sum(axis=1).astype(np.int32)
    random_a = np.array(
        [np.random.randint(0, max(1, c)) for c in valid_counts], dtype=np.int32
    )
    is_p0 = (players_np == 0)
    actions_np = np.where(is_p0, 0, random_a)
    obs_np, mask_np, _, _, players_np = vec.step_and_observe(actions_np)
stats = vec.stats()
t = max(stats['total_games'], 1)
print(f"Games: {stats['total_games']}")
print(f"P0 wins: {stats['p0_wins']} ({stats['p0_wins']/t:.1%})")
print(f"P1 wins: {stats['p1_wins']} ({stats['p1_wins']/t:.1%})")
print()

# Test 4: Random (P0) vs 'Always Action 0' (P1)
print("=" * 60)
print("Test 4: Random (P0) vs 'Always Action 0' (P1)")
print("=" * 60)
vec = PyVecEnv(num_envs=NUM_ENVS, seed=42)
vec.reset()
actions_np = np.zeros(NUM_ENVS, dtype=np.int32)
obs_np, mask_np, _, _, players_np = vec.step_and_observe(actions_np)
for _ in range(MAX_STEPS):
    valid_counts = mask_np.sum(axis=1).astype(np.int32)
    random_a = np.array(
        [np.random.randint(0, max(1, c)) for c in valid_counts], dtype=np.int32
    )
    is_p1 = (players_np == 1)
    actions_np = np.where(is_p1, 0, random_a)
    obs_np, mask_np, _, _, players_np = vec.step_and_observe(actions_np)
stats = vec.stats()
t = max(stats['total_games'], 1)
print(f"Games: {stats['total_games']}")
print(f"P0 wins: {stats['p0_wins']} ({stats['p0_wins']/t:.1%})")
print(f"P1 wins: {stats['p1_wins']} ({stats['p1_wins']/t:.1%})")
print()

# Test 5: Always last valid action (=PassPriority) as P0
print("=" * 60)
print("Test 5: 'Always Pass' (P0) vs Random (P1)")
print("=" * 60)
vec = PyVecEnv(num_envs=NUM_ENVS, seed=42)
vec.reset()
actions_np = np.zeros(NUM_ENVS, dtype=np.int32)
obs_np, mask_np, _, _, players_np = vec.step_and_observe(actions_np)
for _ in range(MAX_STEPS):
    valid_counts = mask_np.sum(axis=1).astype(np.int32)
    random_a = np.array(
        [np.random.randint(0, max(1, c)) for c in valid_counts], dtype=np.int32
    )
    # Last valid action = PassPriority (index valid_count - 1)
    pass_a = np.clip(valid_counts - 1, 0, 63).astype(np.int32)
    is_p0 = (players_np == 0)
    actions_np = np.where(is_p0, pass_a, random_a)
    obs_np, mask_np, _, _, players_np = vec.step_and_observe(actions_np)
stats = vec.stats()
t = max(stats['total_games'], 1)
print(f"Games: {stats['total_games']}")
print(f"P0 wins: {stats['p0_wins']} ({stats['p0_wins']/t:.1%})")
print(f"P1 wins: {stats['p1_wins']} ({stats['p1_wins']/t:.1%})")
print()

# Test 6: Action 0 vs Action 0 (self-play, both greedy)
print("=" * 60)
print("Test 6: 'Action 0' vs 'Action 0' (both players)")
print("=" * 60)
vec = PyVecEnv(num_envs=NUM_ENVS, seed=42)
vec.reset()
actions_np = np.zeros(NUM_ENVS, dtype=np.int32)
obs_np, mask_np, _, _, players_np = vec.step_and_observe(actions_np)
for _ in range(MAX_STEPS):
    actions_np = np.zeros(NUM_ENVS, dtype=np.int32)
    obs_np, mask_np, _, _, players_np = vec.step_and_observe(actions_np)
stats = vec.stats()
t = max(stats['total_games'], 1)
print(f"Games: {stats['total_games']}")
print(f"P0 wins: {stats['p0_wins']} ({stats['p0_wins']/t:.1%})")
print(f"P1 wins: {stats['p1_wins']} ({stats['p1_wins']/t:.1%})")
print()
