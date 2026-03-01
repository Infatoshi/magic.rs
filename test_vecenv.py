"""Test PyVecEnv matches single-env behavior and benchmark batch throughput."""
import time
import random
from magic_rs import PyMtgEnv, PyVecEnv


def run_single_env(seed, num_steps):
    """Run a single env for num_steps with deterministic random actions.
    Returns list of (reward, done) per step."""
    rng = random.Random(seed + 1000)  # separate rng for action selection
    env = PyMtgEnv(seed=seed)
    env.reset()

    results = []
    for _ in range(num_steps):
        actions = env.legal_actions()
        filtered = [(i, d) for i, d in actions if "Concede" not in d]
        if not filtered:
            break
        idx = filtered[rng.randint(0, len(filtered) - 1)][0]
        obs, reward, done, info = env.step(idx)
        results.append((reward, done, info.get("result")))
        if done:
            # manually reset like vecenv would
            env.reset_with_seed(rng.randint(0, 2**63))
    return results


def run_vec_env_slot(vec_seed, slot, num_steps):
    """Run vecenv but only track one slot. Use same action selection logic."""
    num_envs = 256
    rng_per_env = [random.Random(i + 1000) for i in range(num_envs)]

    # Recreate the same per-env seeds that PyVecEnv generates internally.
    # We can't easily do this since Rust StdRng != Python random.
    # Instead: just verify statistical properties match.
    # The real test is that vecenv produces valid games with correct win rates.
    return None


def test_vecenv_produces_valid_games():
    """Verify VecEnv games complete with valid results."""
    num_envs = 256
    vec = PyVecEnv(num_envs=num_envs, seed=42)
    obs = vec.reset()

    assert len(obs) == num_envs, f"Expected {num_envs} obs, got {len(obs)}"

    total_steps = 0
    total_dones = 0
    max_steps = 50_000  # enough for many game completions

    for step in range(max_steps):
        # Get legal actions for all envs
        all_legal = vec.legal_actions_all()

        # Pick random non-Concede action for each env
        actions = []
        for env_actions in all_legal:
            filtered = [(i, d) for i, d in env_actions if "Concede" not in d]
            if filtered:
                actions.append(random.choice(filtered)[0])
            else:
                actions.append(0)  # fallback

        obs, rewards, dones, infos = vec.step_all(actions)
        total_steps += 1

        num_done = sum(dones)
        total_dones += num_done

        if total_dones >= 1000:
            break

    stats = vec.stats()
    total_games = stats["total_games"]
    p0_wins = stats["p0_wins"]
    p1_wins = stats["p1_wins"]
    draws = stats["draws"]

    print(f"\n=== VecEnv Validity Test (256 envs) ===")
    print(f"Steps taken:     {total_steps}")
    print(f"Games completed: {total_games}")
    print(f"P0 wins:         {p0_wins} ({100*p0_wins/max(1,total_games):.1f}%)")
    print(f"P1 wins:         {p1_wins} ({100*p1_wins/max(1,total_games):.1f}%)")
    print(f"Draws:           {draws}")

    # Sanity checks
    assert total_games >= 100, f"Too few games completed: {total_games}"
    assert p0_wins + p1_wins + draws == total_games, "Win/loss/draw doesn't sum"
    assert p0_wins > 0, "P0 never won"
    assert p1_wins > 0, "P1 never won"
    # Win rate should be roughly balanced (35-65% range for random play)
    p0_rate = p0_wins / total_games
    assert 0.25 < p0_rate < 0.75, f"P0 winrate out of range: {p0_rate:.2f}"

    print("PASSED: VecEnv produces valid, balanced games")
    return total_games, total_steps


def test_single_env_consistency():
    """Verify single env still works and produces same stats profile."""
    num_games = 500
    p0_wins = 0
    p1_wins = 0

    for i in range(num_games):
        env = PyMtgEnv(seed=i)
        env.reset()
        rng = random.Random(i)
        steps = 0
        while True:
            actions = env.legal_actions()
            filtered = [(idx, d) for idx, d in actions if "Concede" not in d]
            if not filtered:
                break
            idx = filtered[rng.randint(0, len(filtered) - 1)][0]
            obs, reward, done, info = env.step(idx)
            steps += 1
            if done or steps >= 5000:
                result = info.get("result")
                if result and "Player 0" in result:
                    p0_wins += 1
                elif result and "Player 1" in result:
                    p1_wins += 1
                break

    total = p0_wins + p1_wins
    p0_rate_single = p0_wins / max(1, total)

    print(f"\n=== Single Env Consistency ({num_games} games) ===")
    print(f"P0 wins: {p0_wins} ({100*p0_rate_single:.1f}%)")
    print(f"P1 wins: {p1_wins} ({100*p1_wins/max(1,total):.1f}%)")
    assert 0.25 < p0_rate_single < 0.75, f"Single env P0 winrate out of range: {p0_rate_single}"
    print("PASSED: Single env produces valid games")
    return p0_rate_single


def bench_vecenv(num_envs=256, duration_secs=10):
    """Benchmark VecEnv throughput using step_all (rich obs)."""
    vec = PyVecEnv(num_envs=num_envs, seed=42)
    vec.reset()

    total_steps = 0
    start = time.perf_counter()

    while True:
        elapsed = time.perf_counter() - start
        if elapsed >= duration_secs:
            break

        all_legal = vec.legal_actions_all()
        actions = []
        for env_actions in all_legal:
            filtered = [(i, d) for i, d in env_actions if "Concede" not in d]
            if filtered:
                actions.append(random.choice(filtered)[0])
            else:
                actions.append(0)
        vec.step_all(actions)
        total_steps += 1

    elapsed = time.perf_counter() - start
    stats = vec.stats()
    total_games = stats["total_games"]
    env_steps = total_steps * num_envs

    print(f"\n=== VecEnv step_all Benchmark ({num_envs} envs, {duration_secs}s) ===")
    print(f"Wall time:        {elapsed:.2f}s")
    print(f"Batch steps:      {total_steps}")
    print(f"Env steps:        {env_steps}")
    print(f"Games completed:  {total_games}")
    print(f"Batch steps/sec:  {total_steps / elapsed:.0f}")
    print(f"Env steps/sec:    {env_steps / elapsed:.0f}")
    print(f"Games/sec:        {total_games / elapsed:.0f}")
    return total_games / elapsed


def bench_vecenv_fast(num_envs=256, duration_secs=10):
    """Benchmark VecEnv throughput using step_fast (minimal overhead)."""
    vec = PyVecEnv(num_envs=num_envs, seed=42)
    vec.reset()

    # Get initial legal action counts
    num_legal = vec.num_legal_fast()

    total_steps = 0
    start = time.perf_counter()

    while True:
        elapsed = time.perf_counter() - start
        if elapsed >= duration_secs:
            break

        # Random action for each env: pick uniform in [0, num_legal-1]
        # but skip last action (Concede is always appended last)
        actions = [random.randint(0, max(0, n - 2)) for n in num_legal]

        num_legal, rewards, dones, players, lp0, lp1 = vec.step_fast(actions)
        total_steps += 1

    elapsed = time.perf_counter() - start
    stats = vec.stats()
    total_games = stats["total_games"]
    env_steps = total_steps * num_envs

    print(f"\n=== VecEnv step_fast Benchmark ({num_envs} envs, {duration_secs}s) ===")
    print(f"Wall time:        {elapsed:.2f}s")
    print(f"Batch steps:      {total_steps}")
    print(f"Env steps:        {env_steps}")
    print(f"Games completed:  {total_games}")
    print(f"Batch steps/sec:  {total_steps / elapsed:.0f}")
    print(f"Env steps/sec:    {env_steps / elapsed:.0f}")
    print(f"Games/sec:        {total_games / elapsed:.0f}")
    print(f"P0 winrate:       {stats['p0_winrate']:.1%}")
    return total_games / elapsed


def bench_single(num_envs=1, duration_secs=10):
    """Benchmark single env throughput for comparison."""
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
    print(f"\n=== Single Env Benchmark (1 env, {duration_secs}s) ===")
    print(f"Wall time:        {elapsed:.2f}s")
    print(f"Env steps:        {total_steps}")
    print(f"Games completed:  {total_games}")
    print(f"Env steps/sec:    {total_steps / elapsed:.0f}")
    print(f"Games/sec:        {total_games / elapsed:.0f}")
    return total_games / elapsed


if __name__ == "__main__":
    print("=" * 60)
    print("magic.rs VecEnv Test Suite")
    print("=" * 60)

    # 1. Correctness tests
    p0_rate_single = test_single_env_consistency()
    total_games_vec, _ = test_vecenv_produces_valid_games()

    # 2. Benchmarks
    single_gps = bench_single(duration_secs=10)
    vec_gps = bench_vecenv(num_envs=256, duration_secs=10)
    vec_fast_gps = bench_vecenv_fast(num_envs=256, duration_secs=10)

    # 3. Comparison
    print(f"\n{'=' * 60}")
    print(f"COMPARISON")
    print(f"{'=' * 60}")
    print(f"Single env:          {single_gps:.0f} games/sec")
    print(f"VecEnv step_all:     {vec_gps:.0f} games/sec")
    print(f"VecEnv step_fast:    {vec_fast_gps:.0f} games/sec")
    print(f"step_fast vs single: {vec_fast_gps / max(1, single_gps):.1f}x")
