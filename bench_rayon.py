"""Benchmark rayon parallelism at various batch sizes."""
import time
import random
from magic_rs import PyMtgEnv, PyVecEnv


def bench_fast(num_envs, duration_secs=10):
    vec = PyVecEnv(num_envs=num_envs, seed=42)
    vec.reset()
    num_legal = vec.num_legal_fast()

    total_steps = 0
    start = time.perf_counter()

    while True:
        elapsed = time.perf_counter() - start
        if elapsed >= duration_secs:
            break
        # Random action, skip Concede (last action)
        actions = [random.randint(0, max(0, n - 2)) for n in num_legal]
        num_legal, rewards, dones, players, lp0, lp1 = vec.step_fast(actions)
        total_steps += 1

    elapsed = time.perf_counter() - start
    stats = vec.stats()
    total_games = stats["total_games"]
    env_steps = total_steps * num_envs
    gps = total_games / elapsed

    print(f"  num_envs={num_envs:5d}  |  {total_steps:8d} batch steps  |  "
          f"{env_steps:12d} env steps  |  {gps:8.0f} games/sec  |  "
          f"{env_steps/elapsed:12.0f} steps/sec  |  "
          f"p0={stats['p0_winrate']:.1%}")
    return gps


def bench_single(duration_secs=10):
    env = PyMtgEnv(seed=42)
    env.reset()
    total_steps = 0
    total_games = 0
    start = time.perf_counter()

    while True:
        elapsed = time.perf_counter() - start
        if elapsed >= duration_secs:
            break
        actions = env.legal_actions()
        filtered = [(i, d) for i, d in actions if "Concede" not in d]
        if not filtered:
            env.reset_with_seed(random.randint(0, 2**63))
            continue
        idx = random.choice(filtered)[0]
        obs, reward, done, info = env.step(idx)
        total_steps += 1
        if done:
            total_games += 1
            env.reset_with_seed(random.randint(0, 2**63))

    elapsed = time.perf_counter() - start
    gps = total_games / elapsed
    print(f"  num_envs=    1  |  {total_steps:8d} env steps    |  "
          f"             -  |  {gps:8.0f} games/sec  |  "
          f"{total_steps/elapsed:12.0f} steps/sec  |  baseline")
    return gps


if __name__ == "__main__":
    print("magic.rs rayon scaling benchmark (32 cores)")
    print("=" * 100)

    single = bench_single(duration_secs=10)

    results = {}
    for num_envs in [32, 64, 128, 256, 512, 1024, 2048, 4096]:
        gps = bench_fast(num_envs, duration_secs=10)
        results[num_envs] = gps

    print()
    print("=" * 60)
    print(f"{'num_envs':>10} | {'games/sec':>12} | {'vs single':>10}")
    print("-" * 60)
    print(f"{'1':>10} | {single:>12.0f} | {'1.0x':>10}")
    for ne, gps in results.items():
        print(f"{ne:>10} | {gps:>12.0f} | {gps/single:>9.1f}x")
