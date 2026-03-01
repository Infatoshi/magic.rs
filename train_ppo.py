"""PPO self-play training for magic.rs MTG environment.

Action-conditioned policy with MLP scorer. Each action slot has features
(type, power, toughness, cmc). The model scores actions via
MLP(concat(state, action_embed)), learning state-dependent action preferences.

Key design:
- MLP action scorer: can learn "CastCreature when mana is available" (nonlinear interaction)
- GAE lambda=0.95: multi-step credit assignment, needed so PlayLand gets credit
  for enabling future CastCreature
- PBRS reward shaping: immediate signal for board/life advantage changes
- P0 random baseline is 44.8% (inherent disadvantage). Target: >55%.
"""
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from magic_rs import PyVecEnv

# -- Hyperparameters ----------------------------------------------------------
import os
NUM_THREADS    = int(os.cpu_count() * 0.8) if os.cpu_count() else 1
NUM_ENVS       = 2048
NUM_STEPS      = 128
GAMMA          = 1.0
GAE_LAMBDA     = 0.95
CLIP_EPS       = 0.2
VF_COEF        = 0.5
ENT_COEF       = 0.03
MAX_GRAD_NORM  = 0.5
NUM_EPOCHS     = 3
MINIBATCH_SIZE = 4096
LR             = 3e-4
TOTAL_STEPS    = 100_000_000
LOG_INTERVAL   = 1
SAVE_INTERVAL  = 50
EVAL_INTERVAL  = 10
ANNEAL_LR      = True
REWARD_SHAPING = 5.0

NUM_ACTION_TYPES = 12
ATYPE_DIM = 32
ACARD_DIM = 32
AEMBED_DIM = ATYPE_DIM + ACARD_DIM  # 64


# -- Model --------------------------------------------------------------------
class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, action_feat_dim, hidden=256):
        super().__init__()
        self.act_dim = act_dim

        # State encoder
        self.state_trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )

        # Action encoder
        self.action_type_embed = nn.Embedding(NUM_ACTION_TYPES, ATYPE_DIM)
        self.action_card_proj = nn.Linear(action_feat_dim - 1, ACARD_DIM)

        # MLP action scorer: score(state, action_embed) -> scalar
        scorer_input = hidden + AEMBED_DIM  # 256 + 64 = 320
        self.action_scorer = nn.Sequential(
            nn.Linear(scorer_input, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

        # Value head (state only)
        self.value_head = nn.Linear(hidden, 1)

        # Orthogonal init
        for layer in self.state_trunk:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.zeros_(layer.bias)
        # Small init for scorer output -> near-uniform initial policy
        nn.init.orthogonal_(self.action_scorer[0].weight, gain=np.sqrt(2))
        nn.init.zeros_(self.action_scorer[0].bias)
        nn.init.orthogonal_(self.action_scorer[-1].weight, gain=0.01)
        nn.init.zeros_(self.action_scorer[-1].bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, obs, action_data, mask):
        B = obs.shape[0]
        state = self.state_trunk(obs)  # [B, hidden]

        # Action features
        action_types = action_data[:, :, 0].long().clamp(0, NUM_ACTION_TYPES - 1)
        action_card = action_data[:, :, 1:]

        type_embed = self.action_type_embed(action_types)  # [B, A, 32]
        card_embed = self.action_card_proj(action_card)     # [B, A, 32]
        action_embed = torch.cat([type_embed, card_embed], dim=-1)  # [B, A, 64]

        # Score each action with MLP
        state_exp = state.unsqueeze(1).expand(B, self.act_dim, -1)  # [B, A, hidden]
        combined = torch.cat([state_exp, action_embed], dim=-1)     # [B, A, 320]
        logits = self.action_scorer(combined).squeeze(-1)            # [B, A]

        logits = logits + (mask - 1.0) * 1e8
        value = self.value_head(state).squeeze(-1)
        return logits, value

    @torch.no_grad()
    def get_action_and_value(self, obs, action_data, mask):
        logits, value = self.forward(obs, action_data, mask)
        dist = Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value

    def evaluate_actions(self, obs, action_data, mask, actions):
        logits, value = self.forward(obs, action_data, mask)
        dist = Categorical(logits=logits)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_prob, value, entropy


# -- Sign-flipping GAE --------------------------------------------------------
def compute_gae(rewards, values, dones, next_value, sign_flip,
                next_sign_flip, gamma=GAMMA, gae_lambda=GAE_LAMBDA):
    T, N = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(N, device=rewards.device)
    for t in reversed(range(T)):
        if t == T - 1:
            next_val = next_value
            sign = next_sign_flip
        else:
            next_val = values[t + 1]
            sign = sign_flip[t]
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_val * sign * nonterminal - values[t]
        last_gae = delta + gamma * gae_lambda * nonterminal * sign * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


# -- Potential function for reward shaping ------------------------------------
def potential_from_obs(obs_np):
    life_adv = (obs_np[:, 0] - obs_np[:, 1]) / 2.0
    board_adv = (obs_np[:, 28] - obs_np[:, 31]) / 2.0
    # Flying advantage: my flyers - opp flyers (indices 33, 34)
    flying_adv = (obs_np[:, 33] - obs_np[:, 34]) / 2.0
    return life_adv + 0.5 * board_adv + 0.3 * flying_adv


# -- Eval vs random -----------------------------------------------------------
@torch.no_grad()
def eval_vs_random(model, device, num_envs=512, max_steps=20_000):
    """Policy (p0, argmax) vs random (p1, uniform). More games for reliability."""
    vec = PyVecEnv(num_envs=num_envs, seed=999, num_threads=NUM_THREADS)
    vec.reset()
    actions_np = np.zeros(num_envs, dtype=np.int32)
    obs_np, mask_np, ad_np, _, _, players_np = vec.step_and_observe(actions_np)

    for _ in range(max_steps):
        obs_t = torch.from_numpy(obs_np).to(device)
        mask_t = torch.from_numpy(mask_np).to(device)
        ad_t = torch.from_numpy(ad_np).to(device)
        logits, _ = model(obs_t, ad_t, mask_t)
        policy_actions = logits.argmax(dim=-1).to(torch.int32).cpu().numpy()

        valid_counts = mask_np.sum(axis=1).astype(np.int32)
        random_actions = np.array(
            [np.random.randint(0, max(1, c)) for c in valid_counts], dtype=np.int32
        )

        is_p0 = (players_np == 0)
        actions_np = np.where(is_p0, policy_actions, random_actions)
        obs_np, mask_np, ad_np, _, _, players_np = vec.step_and_observe(actions_np)

    stats = vec.stats()
    return {
        "games": stats["total_games"],
        "policy_wr": stats["p0_winrate"],
        "random_wr": stats["p1_winrate"],
    }


# -- Main ---------------------------------------------------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    obs_dim = PyVecEnv.obs_dim()
    max_actions = PyVecEnv.max_actions()
    action_feat_dim = PyVecEnv.action_feat_dim()
    print(f"obs_dim={obs_dim}, max_actions={max_actions}, action_feat_dim={action_feat_dim}")

    env = PyVecEnv(num_envs=NUM_ENVS, seed=42, num_threads=NUM_THREADS)
    env.reset()

    model = ActorCritic(obs_dim, max_actions, action_feat_dim, hidden=256).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, eps=1e-5)
    print(f"params: {sum(p.numel() for p in model.parameters()):,}")

    # Initial step
    actions_np = np.zeros(NUM_ENVS, dtype=np.int32)
    obs_np, mask_np, ad_np, _, _, players_np = env.step_and_observe(actions_np)

    # Rollout buffers
    buf_obs      = torch.zeros(NUM_STEPS, NUM_ENVS, obs_dim, device=device)
    buf_mask     = torch.zeros(NUM_STEPS, NUM_ENVS, max_actions, device=device)
    buf_ad       = torch.zeros(NUM_STEPS, NUM_ENVS, max_actions, action_feat_dim, device=device)
    buf_actions  = torch.zeros(NUM_STEPS, NUM_ENVS, dtype=torch.long, device=device)
    buf_logprobs = torch.zeros(NUM_STEPS, NUM_ENVS, device=device)
    buf_values   = torch.zeros(NUM_STEPS, NUM_ENVS, device=device)
    buf_rewards  = torch.zeros(NUM_STEPS, NUM_ENVS, device=device)
    buf_dones    = torch.zeros(NUM_STEPS, NUM_ENVS, device=device)
    buf_players  = np.zeros((NUM_STEPS, NUM_ENVS), dtype=np.uint8)

    num_updates = TOTAL_STEPS // (NUM_ENVS * NUM_STEPS)
    batch_size = NUM_ENVS * NUM_STEPS

    print(f"updates: {num_updates}, batch_size: {batch_size:,}, "
          f"minibatches/epoch: {batch_size // MINIBATCH_SIZE}")
    print(f"total env steps: {num_updates * batch_size:,}")
    print()

    global_step = 0
    start_time = time.time()
    prev_phi = potential_from_obs(obs_np)

    for update in range(1, num_updates + 1):
        if ANNEAL_LR:
            frac = 1.0 - (update - 1) / num_updates
            for pg in optimizer.param_groups:
                pg["lr"] = LR * frac

        # -- Collect rollout --------------------------------------------------
        for step in range(NUM_STEPS):
            obs_t = torch.from_numpy(obs_np).to(device, non_blocking=True)
            mask_t = torch.from_numpy(mask_np).to(device, non_blocking=True)
            ad_t = torch.from_numpy(ad_np).to(device, non_blocking=True)

            action, log_prob, value = model.get_action_and_value(obs_t, ad_t, mask_t)

            acting_player = players_np.copy()
            buf_players[step] = acting_player

            actions_gpu = action.to(torch.int32).cpu().numpy()
            obs_np, mask_np, ad_np, rewards_np, dones_np, new_players_np = \
                env.step_and_observe(actions_gpu)

            reward_for_actor = rewards_np[np.arange(NUM_ENVS), acting_player]

            phi_after_raw = potential_from_obs(obs_np)
            same_player = (new_players_np == acting_player).astype(np.float32)
            phi_after_actor = phi_after_raw * (2.0 * same_player - 1.0)
            nonterminal = 1.0 - dones_np.astype(np.float32)
            shaped = REWARD_SHAPING * (GAMMA * phi_after_actor * nonterminal - prev_phi)
            total_reward = reward_for_actor + shaped
            prev_phi = phi_after_raw.copy()

            buf_obs[step] = obs_t
            buf_mask[step] = mask_t
            buf_ad[step] = ad_t
            buf_actions[step] = action
            buf_logprobs[step] = log_prob
            buf_values[step] = value
            buf_rewards[step] = torch.from_numpy(total_reward.astype(np.float32)).to(device, non_blocking=True)
            buf_dones[step] = torch.from_numpy(dones_np.astype(np.float32)).to(device, non_blocking=True)

            players_np = new_players_np

        # -- Sign-flip tensor -------------------------------------------------
        sign_flip = torch.zeros(NUM_STEPS, NUM_ENVS, device=device)
        for t in range(NUM_STEPS - 1):
            same = (buf_players[t] == buf_players[t + 1]).astype(np.float32)
            sign_flip[t] = torch.from_numpy(2.0 * same - 1.0).to(device)
        same_last = (buf_players[NUM_STEPS - 1] == players_np).astype(np.float32)
        next_sign_flip = torch.from_numpy(2.0 * same_last - 1.0).to(device)

        # -- GAE with sign-flipping -------------------------------------------
        with torch.no_grad():
            obs_t = torch.from_numpy(obs_np).to(device, non_blocking=True)
            mask_t = torch.from_numpy(mask_np).to(device, non_blocking=True)
            ad_t = torch.from_numpy(ad_np).to(device, non_blocking=True)
            _, next_value = model.forward(obs_t, ad_t, mask_t)

        advantages, returns = compute_gae(
            buf_rewards, buf_values, buf_dones, next_value,
            sign_flip, next_sign_flip,
        )

        # -- PPO update -------------------------------------------------------
        b_obs = buf_obs.reshape(-1, obs_dim)
        b_mask = buf_mask.reshape(-1, max_actions)
        b_ad = buf_ad.reshape(-1, max_actions, action_feat_dim)
        b_actions = buf_actions.reshape(-1)
        b_logprobs = buf_logprobs.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)

        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        total_pg_loss = 0.0
        total_vf_loss = 0.0
        total_entropy = 0.0
        total_clipfrac = 0.0
        n_mini = 0

        for epoch in range(NUM_EPOCHS):
            indices = torch.randperm(batch_size, device=device)
            for start in range(0, batch_size, MINIBATCH_SIZE):
                end = start + MINIBATCH_SIZE
                mb = indices[start:end]

                new_logprobs, new_values, entropy = model.evaluate_actions(
                    b_obs[mb], b_ad[mb], b_mask[mb], b_actions[mb]
                )

                ratio = torch.exp(new_logprobs - b_logprobs[mb])
                mb_adv = b_advantages[mb]

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                vf_loss = F.mse_loss(new_values, b_returns[mb])
                ent_loss = -entropy.mean()
                loss = pg_loss + VF_COEF * vf_loss + ENT_COEF * ent_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optimizer.step()

                with torch.no_grad():
                    clipfrac = ((ratio - 1.0).abs() > CLIP_EPS).float().mean()
                total_pg_loss += pg_loss.item()
                total_vf_loss += vf_loss.item()
                total_entropy += entropy.mean().item()
                total_clipfrac += clipfrac.item()
                n_mini += 1

        global_step += batch_size

        # -- Diagnostics ------------------------------------------------------
        with torch.no_grad():
            adv_std = advantages.std().item()
            ret_mean = returns.mean().item()
            ret_std = returns.std().item()
            val_mean = buf_values.mean().item()
            rew_mean = buf_rewards.mean().item()

        # -- Logging ----------------------------------------------------------
        if update % LOG_INTERVAL == 0:
            stats = env.stats()
            elapsed = time.time() - start_time
            sps = global_step / elapsed
            cur_lr = optimizer.param_groups[0]["lr"]

            print(
                f"upd {update:4d} | "
                f"steps {global_step:>10,} | "
                f"sps {sps:>8,.0f} | "
                f"games {stats['total_games']:>7,} | "
                f"p0wr {stats['p0_winrate']:.1%} | "
                f"pg {total_pg_loss/n_mini:+.4f} | "
                f"vf {total_vf_loss/n_mini:.4f} | "
                f"ent {total_entropy/n_mini:.3f} | "
                f"clip {total_clipfrac/n_mini:.2%} | "
                f"adv {adv_std:.4f} | "
                f"ret {ret_mean:+.3f}({ret_std:.3f}) | "
                f"val {val_mean:+.3f} | "
                f"rew {rew_mean:+.4f} | "
                f"lr {cur_lr:.1e}"
            )

        # -- Eval -------------------------------------------------------------
        if update % EVAL_INTERVAL == 0:
            eval_result = eval_vs_random(model, device, num_envs=512, max_steps=20_000)
            print(
                f"  EVAL | {eval_result['games']:,} games | "
                f"policy(p0) {eval_result['policy_wr']:.1%} vs "
                f"random(p1) {eval_result['random_wr']:.1%}"
            )

        if update % SAVE_INTERVAL == 0:
            import os
            os.makedirs("checkpoints", exist_ok=True)
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "update": update,
                "global_step": global_step,
            }, f"checkpoints/ppo_{update}.pt")
            print(f"  saved checkpoints/ppo_{update}.pt")

    import os
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/ppo_final.pt")

    elapsed = time.time() - start_time
    stats = env.stats()
    print(f"\nDone. {global_step:,} steps in {elapsed:.1f}s ({global_step/elapsed:,.0f} sps)")
    print(f"Games: {stats['total_games']:,}, P0 winrate: {stats['p0_winrate']:.1%}")

    print("\nFinal evaluation vs random (policy=p0, random=p1):")
    eval_result = eval_vs_random(model, device, num_envs=512, max_steps=30_000)
    print(f"  {eval_result['games']:,} games")
    print(f"  Policy winrate: {eval_result['policy_wr']:.1%}")
    print(f"  Random winrate: {eval_result['random_wr']:.1%}")


if __name__ == "__main__":
    main()
