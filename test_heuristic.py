"""Test smart heuristics using action_data features to find the ceiling."""
import numpy as np
from magic_rs import PyVecEnv

NUM_ENVS = 512
MAX_STEPS = 30_000


def run_eval(name, policy_fn, num_envs=NUM_ENVS, max_steps=MAX_STEPS, policy_is_p0=True):
    """Run policy vs random. policy_fn(action_data, mask) -> action indices."""
    vec = PyVecEnv(num_envs=num_envs, seed=42)
    vec.reset()
    actions_np = np.zeros(num_envs, dtype=np.int32)
    obs_np, mask_np, ad_np, _, _, players_np = vec.step_and_observe(actions_np)

    for _ in range(max_steps):
        valid_counts = mask_np.sum(axis=1).astype(np.int32)
        random_a = np.array(
            [np.random.randint(0, max(1, c)) for c in valid_counts], dtype=np.int32
        )
        policy_a = policy_fn(ad_np, mask_np, obs_np)

        if policy_is_p0:
            is_policy = (players_np == 0)
        else:
            is_policy = (players_np == 1)
        actions_np = np.where(is_policy, policy_a, random_a)
        obs_np, mask_np, ad_np, _, _, players_np = vec.step_and_observe(actions_np)

    stats = vec.stats()
    t = max(stats['total_games'], 1)
    p0wr = stats['p0_wins'] / t
    p1wr = stats['p1_wins'] / t
    if policy_is_p0:
        print(f"{name:40s} | {stats['total_games']:>6,} games | policy(p0) {p0wr:.1%} vs random(p1) {p1wr:.1%}")
    else:
        print(f"{name:40s} | {stats['total_games']:>6,} games | random(p0) {p0wr:.1%} vs policy(p1) {p1wr:.1%}")
    return stats


# Action types: 0=pad, 1=pass, 2=land, 3=creature, 4=spell, 5=mana, 6=attack, 7=block,
#               8=conf_atk, 9=conf_blk, 10=target, 11=concede

def heuristic_v1(ad, mask, obs):
    """Simple type priority: creature > spell > attack > land > mana > pass."""
    types = ad[:, :, 0]
    power = ad[:, :, 1] * 10  # denormalize
    scores = np.zeros_like(types)
    scores += (types == 3) * (10.0 + power)  # CastCreature + power bonus
    scores += (types == 4) * 8.0             # CastSpell (burn)
    scores += (types == 6) * (7.0 + power)   # DeclareAttacker + power
    scores += (types == 8) * 9.0             # ConfirmAttackers (do it after declaring)
    scores += (types == 9) * 9.0             # ConfirmBlockers
    scores += (types == 2) * 5.0             # PlayLand
    scores += (types == 5) * 4.0             # ActivateAbility
    scores += (types == 7) * 6.0             # DeclareBlocker
    scores += (types == 10) * 7.0            # ChooseTarget
    scores += (types == 1) * 1.0             # PassPriority
    scores += (1 - mask) * (-1e8)
    return scores.argmax(axis=1).astype(np.int32)


def heuristic_v2(ad, mask, obs):
    """Mana-aware: tap lands before casting, but prioritize casting when mana available."""
    types = ad[:, :, 0]
    power = ad[:, :, 1] * 10
    cmc = ad[:, :, 3] * 5

    # Check if any CastCreature/CastSpell is available
    has_cast = ((types == 3) | (types == 4)) & (mask > 0)
    any_cast = has_cast.any(axis=1)  # [N]

    scores = np.zeros_like(types)
    # When casting is available: prioritize it
    # When no casting available: tap lands for mana (useful for future)
    scores += (types == 3) * (20.0 + power)   # CastCreature (highest when available)
    scores += (types == 4) * 18.0              # CastSpell
    scores += (types == 6) * (15.0 + power)    # DeclareAttacker
    scores += (types == 8) * 16.0              # ConfirmAttackers
    scores += (types == 9) * 16.0              # ConfirmBlockers
    scores += (types == 10) * 14.0             # ChooseTarget
    scores += (types == 7) * 13.0              # DeclareBlocker
    scores += (types == 2) * 10.0              # PlayLand
    scores += (types == 5) * 8.0               # ActivateAbility
    scores += (types == 1) * 1.0               # PassPriority
    scores += (1 - mask) * (-1e8)
    return scores.argmax(axis=1).astype(np.int32)


def heuristic_v3(ad, mask, obs):
    """Aggressive burn: prioritize burn spells when opponent is low on life."""
    types = ad[:, :, 0]
    power = ad[:, :, 1] * 10
    opp_life = obs[:, 1] * 20  # denormalize from obs[1] = opp_life/20

    scores = np.zeros_like(types)
    # Base priorities
    scores += (types == 3) * (20.0 + power)
    # Burn gets higher priority when opp is low on life
    burn_bonus = np.clip(20 - opp_life, 0, 20)[:, None]  # [N, 1]
    scores += (types == 4) * (15.0 + burn_bonus)
    scores += (types == 6) * (14.0 + power)
    scores += (types == 8) * 16.0
    scores += (types == 9) * 16.0
    scores += (types == 10) * 17.0  # ChooseTarget (for burn spells)
    scores += (types == 7) * 13.0
    scores += (types == 2) * 10.0
    scores += (types == 5) * 8.0
    scores += (types == 1) * 1.0
    scores += (1 - mask) * (-1e8)
    return scores.argmax(axis=1).astype(np.int32)


def always_action_0(ad, mask, obs):
    return np.zeros(ad.shape[0], dtype=np.int32)


def random_policy(ad, mask, obs):
    valid_counts = mask.sum(axis=1).astype(np.int32)
    return np.array(
        [np.random.randint(0, max(1, c)) for c in valid_counts], dtype=np.int32
    )


print("=" * 90)
print("Heuristic Evaluation (P0 random baseline = 44.8%)")
print("=" * 90)

# Test as P0
run_eval("Random vs Random", random_policy)
run_eval("Always Action 0 (P0)", always_action_0)
run_eval("Heuristic V1: type priority (P0)", heuristic_v1)
run_eval("Heuristic V2: mana-aware (P0)", heuristic_v2)
run_eval("Heuristic V3: aggressive burn (P0)", heuristic_v3)

print()
print("--- Same heuristics as P1 (baseline: P1 random ~55%) ---")
run_eval("Heuristic V1: type priority (P1)", heuristic_v1, policy_is_p0=False)
run_eval("Heuristic V2: mana-aware (P1)", heuristic_v2, policy_is_p0=False)
run_eval("Heuristic V3: aggressive burn (P1)", heuristic_v3, policy_is_p0=False)

print()
print("--- Heuristic vs Heuristic ---")
vec = PyVecEnv(num_envs=NUM_ENVS, seed=42)
vec.reset()
actions_np = np.zeros(NUM_ENVS, dtype=np.int32)
obs_np, mask_np, ad_np, _, _, players_np = vec.step_and_observe(actions_np)
for _ in range(MAX_STEPS):
    p0_a = heuristic_v2(ad_np, mask_np, obs_np)
    p1_a = heuristic_v2(ad_np, mask_np, obs_np)
    is_p0 = (players_np == 0)
    actions_np = np.where(is_p0, p0_a, p1_a)
    obs_np, mask_np, ad_np, _, _, players_np = vec.step_and_observe(actions_np)
stats = vec.stats()
t = max(stats['total_games'], 1)
print(f"{'Heuristic V2 vs Heuristic V2':40s} | {stats['total_games']:>6,} games | p0 {stats['p0_wins']/t:.1%} vs p1 {stats['p1_wins']/t:.1%}")
