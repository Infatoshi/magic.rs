"""Benchmark: batched NN policy with Rust-side numpy arrays + action masks.

Zero Python loops in the hot path. Rust returns numpy arrays,
torch.from_numpy for zero-copy CPU tensor, one .to(device) DMA to GPU.
"""
import time
import torch
import torch.nn as nn
import numpy as np
from magic_rs import PyVecEnv


class TinyPolicy(nn.Module):
    def __init__(self, obs_dim, max_actions, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, max_actions),
        )

    def forward(self, x):
        return self.net(x)


def bench(num_envs, duration_secs=15, device="cuda"):
    obs_dim = PyVecEnv.obs_dim()
    max_actions = PyVecEnv.max_actions()

    vec = PyVecEnv(num_envs=num_envs, seed=42)
    vec.reset()

    model = TinyPolicy(obs_dim, max_actions, hidden=128).to(device)
    model.eval()

    # Initial step to get numpy arrays -- pass numpy int32 directly
    initial_actions = np.zeros(num_envs, dtype=np.int32)
    obs_np, mask_np, rewards_np, dones_np, players_np = vec.step_and_observe(initial_actions)

    # torch.from_numpy -> .to(device) path
    obs_t = torch.from_numpy(obs_np).to(device, non_blocking=True)
    mask_t = torch.from_numpy(mask_np).to(device, non_blocking=True)

    total_batch_steps = 0
    total_env_steps = 0

    t_rust = 0.0
    t_nn = 0.0
    t_sample = 0.0
    t_tensor = 0.0

    start = time.perf_counter()

    while True:
        elapsed = time.perf_counter() - start
        if elapsed >= duration_secs:
            break

        # ---- NN forward (GPU, batched) ----
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(obs_t)
        t_nn += time.perf_counter() - t0

        # ---- Masked sampling (GPU, fully vectorized) ----
        t0 = time.perf_counter()
        masked_logits = logits.masked_fill(mask_t == 0, float('-inf'))
        probs = torch.softmax(masked_logits, dim=-1)
        nan_rows = probs.isnan().any(dim=-1)
        if nan_rows.any():
            probs[nan_rows] = 1.0 / max_actions
        actions = torch.multinomial(probs, 1).squeeze(-1)
        # GPU int32 -> CPU numpy int32 (no Python list intermediary)
        actions_np = actions.to(torch.int32).cpu().numpy()
        t_sample += time.perf_counter() - t0

        # ---- Rust step + observe + mask (CPU, rayon) -> numpy arrays ----
        t0 = time.perf_counter()
        obs_np, mask_np, rewards_np, dones_np, players_np = vec.step_and_observe(actions_np)
        t_rust += time.perf_counter() - t0

        # ---- numpy -> torch tensor -> GPU (zero-copy CPU, async DMA) ----
        t0 = time.perf_counter()
        obs_t = torch.from_numpy(obs_np).to(device, non_blocking=True)
        mask_t = torch.from_numpy(mask_np).to(device, non_blocking=True)
        t_tensor += time.perf_counter() - t0

        total_batch_steps += 1
        total_env_steps += num_envs

    elapsed = time.perf_counter() - start
    stats = vec.stats()

    print(f"\n{'='*70}")
    print(f"Batched NN Benchmark: {num_envs} envs, {device}")
    print(f"{'='*70}")
    print(f"Wall time:        {elapsed:.2f}s")
    print(f"Batch steps:      {total_batch_steps:,}")
    print(f"Env steps:        {total_env_steps:,}")
    print(f"Games completed:  {stats['total_games']:,}")
    print(f"")
    print(f"Batch steps/sec:  {total_batch_steps / elapsed:,.0f}")
    print(f"Env steps/sec:    {total_env_steps / elapsed:,.0f}")
    print(f"Games/sec:        {stats['total_games'] / elapsed:,.0f}")
    print(f"")
    print(f"Time breakdown:")
    print(f"  Rust step+obs:  {100*t_rust/elapsed:5.1f}%  ({t_rust:.2f}s)")
    print(f"  NN forward:     {100*t_nn/elapsed:5.1f}%  ({t_nn:.2f}s)")
    print(f"  Action sample:  {100*t_sample/elapsed:5.1f}%  ({t_sample:.2f}s)")
    print(f"  Tensor xfer:    {100*t_tensor/elapsed:5.1f}%  ({t_tensor:.2f}s)")
    other = elapsed - t_rust - t_nn - t_sample - t_tensor
    print(f"  Other:          {100*other/elapsed:5.1f}%  ({other:.2f}s)")
    print(f"")
    print(f"P0 winrate:       {stats['p0_winrate']:.1%}")

    return total_env_steps / elapsed


if __name__ == "__main__":
    print("magic.rs batched NN benchmark (numpy zero-copy)")
    print("RTX 3090 + 32-core CPU")
    print()

    results = {}
    for num_envs in [256, 512, 1024, 2048, 4096]:
        eps = bench(num_envs, duration_secs=15)
        results[num_envs] = eps

    print(f"\n{'='*60}")
    print(f"{'num_envs':>10} | {'env_steps/sec':>15} | {'games/sec':>12}")
    print(f"{'-'*60}")
    for ne, eps in results.items():
        gps = eps / 1460
        print(f"{ne:>10} | {eps:>15,.0f} | ~{gps:>10,.0f}")
