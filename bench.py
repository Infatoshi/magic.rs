"""Benchmark magic_rs Python bindings."""
import time
import random
from magic_rs import PyMtgEnv

def bench_step_loop(num_games=1000):
    """Benchmark the Python step loop (calling step from Python each time)."""
    p0_wins = 0
    p1_wins = 0
    draws = 0
    total_steps = 0

    start = time.perf_counter()

    for _ in range(num_games):
        env = PyMtgEnv(seed=random.randint(0, 2**63))
        obs = env.reset()

        steps = 0
        while True:
            actions = env.legal_actions()
            # Filter out Concede
            filtered = [(i, desc) for i, desc in actions if "Concede" not in desc]
            if not filtered:
                draws += 1
                break

            idx = random.choice(filtered)[0]
            obs, reward, done, info = env.step(idx)
            steps += 1

            if done or steps >= 5000:
                result = info.get("result")
                if result and "Player 0" in result:
                    p0_wins += 1
                elif result and "Player 1" in result:
                    p1_wins += 1
                else:
                    draws += 1
                total_steps += steps
                break

    elapsed = time.perf_counter() - start
    print(f"\n=== Python Step Loop ({num_games} games) ===")
    print(f"Time:      {elapsed:.2f}s")
    print(f"Speed:     {num_games / elapsed:.0f} games/sec")
    print(f"P0 wins:   {p0_wins} ({100*p0_wins/num_games:.1f}%)")
    print(f"P1 wins:   {p1_wins} ({100*p1_wins/num_games:.1f}%)")
    print(f"Draws:     {draws} ({100*draws/num_games:.1f}%)")
    print(f"Avg steps: {total_steps / max(1, p0_wins+p1_wins+draws):.0f}")
    return num_games / elapsed


def bench_rust_internal(num_games=10000):
    """Benchmark using the Rust-internal benchmark (no Python overhead per step)."""
    start = time.perf_counter()
    stats = PyMtgEnv.benchmark(num_games, seed=42)
    elapsed = time.perf_counter() - start

    print(f"\n=== Rust Internal Benchmark ({num_games} games) ===")
    print(f"Time:      {stats['elapsed_secs']:.2f}s (Rust) / {elapsed:.2f}s (wall)")
    print(f"Speed:     {stats['games_per_sec']:.0f} games/sec")
    print(f"P0 wins:   {stats['p0_wins']} ({100*stats['p0_wins']/num_games:.1f}%)")
    print(f"P1 wins:   {stats['p1_wins']} ({100*stats['p1_wins']/num_games:.1f}%)")
    print(f"Draws:     {stats['draws']} ({100*stats['draws']/num_games:.1f}%)")
    print(f"Avg turns: {stats['avg_turns']:.1f}")
    print(f"Avg steps: {stats['avg_steps']:.0f}")
    return stats['games_per_sec']


if __name__ == "__main__":
    print("magic.rs Python binding performance test")
    print("=" * 50)

    # Rust-internal (no Python overhead per step)
    rust_speed = bench_rust_internal(10000)

    # Python step loop (measures per-step FFI overhead)
    py_speed = bench_step_loop(1000)

    print(f"\n=== Comparison ===")
    print(f"Rust internal:  {rust_speed:.0f} games/sec")
    print(f"Python loop:    {py_speed:.0f} games/sec")
    print(f"Overhead:       {rust_speed / py_speed:.1f}x slower via Python")
