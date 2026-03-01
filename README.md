# magic.rs

Fast Magic: The Gathering reinforcement learning environment in Rust with Python bindings.

Rust handles game simulation and parallel rollouts via rayon. Python handles policy training via PPO. Cards and decks are defined in TOML -- no Rust knowledge needed to add content.

## Performance

| Metric | Value |
|--------|-------|
| Rust-only simulation | 3,000+ games/sec |
| Batched NN rollouts (2048 envs) | 700+ games/sec, 1M+ steps/sec |
| Rayon scaling (32 cores) | 25x over single-threaded |
| PPO training throughput | 260K+ env steps/sec |

## Quick Start

### Build

```bash
# Build the Rust library + Python extension
cargo build --release
maturin develop --release
```

### Run self-play benchmark (Rust only)

```bash
cargo run --release
```

### Train a PPO agent

```bash
python train_ppo.py
```

### Python API

```python
from magic_rs import PyMtgEnv, PyVecEnv

# Single environment
env = PyMtgEnv(seed=42)
obs = env.reset()
actions = env.legal_actions()          # [(idx, description), ...]
obs, rewards, done, info = env.step(0) # step by action index

# Vectorized (2048 parallel games, auto-reset on done)
vec = PyVecEnv(num_envs=2048, seed=42, num_threads=0)  # 0 = auto-detect cores
vec.reset()

# Fast training loop: returns numpy arrays, releases GIL
obs, mask, action_data, rewards, dones, players = vec.step_and_observe(actions)
# obs:         (N, 36)    float32  -- observation features
# mask:        (N, 64)    float32  -- valid action mask
# action_data: (N, 64, 5) float32  -- per-action features [type, power, toughness, cmc, flying]
# rewards:     (N, 2)     float32  -- [p0_reward, p1_reward]
# dones:       (N,)       uint8
# players:     (N,)       uint8    -- whose turn

# Load custom cards/decks from TOML
env = PyMtgEnv(seed=42, data_dir="data/", deck_name="Mono-Red Aggro")
vec = PyVecEnv(num_envs=2048, data_dir="data/", deck_name="Izzet Aggro")
```

## Card Pool

26 cards across 5 colors:

**Lands**: Mountain, Forest, Plains, Island, Swamp

**Creatures**: Goblin Guide, Monastery Swiftspear, Raging Goblin, Goblin Piker, Ember Hauler, Canyon Wildcat, Furnace Whelp, Llanowar Elves, Grizzly Bears, Leatherback Baloth, Garruk's Companion, Giant Spider, Savannah Lions, Serra Angel, White Knight, Wind Drake, Spiketail Hatchling

**Spells**: Lightning Bolt (3 dmg), Shock (2 dmg), Giant Growth (+3/+3), Counterspell

**Supported keywords**: Flying, Haste, Vigilance, Reach, Trample, Deathtouch, Defender, First Strike

## Card DSL

Add cards and decks by editing TOML files in `data/`. No Rust required.

```toml
# data/cards.toml
[[card]]
name = "Goblin Guide"
type = "Creature"
cost = "R"
colors = ["Red"]
keywords = ["Haste"]
power = 2
toughness = 2

[[card]]
name = "Lightning Bolt"
type = "Instant"
cost = "R"
colors = ["Red"]
effect = "damage_opponent(3)"
```

```toml
# data/decks.toml
[[deck]]
name = "Izzet Aggro"
cards = [
    "12 Mountain",
    "10 Island",
    "4 Goblin Guide",
    "4 Lightning Bolt",
    # ... must total 60
]
```

Mana costs use MTG notation: digits for colorless, `W`/`U`/`B`/`R`/`G` for colors. `"2RR"` = 2 colorless + 2 red.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full schema and how to add new effects.

## PPO Training

The included `train_ppo.py` trains via self-play with an action-conditioned policy network (~80K params):

- **State trunk**: obs(36) -> 256 -> 256
- **Action scorer**: state(256) + action_embedding(64) -> 128 -> 1
- **Value head**: state(256) -> 1
- **Reward shaping**: potential-based (life, board presence, evasion)

Key hyperparameters: 2048 parallel envs, 128-step rollouts, gamma=1.0, GAE lambda=0.95, clip=0.2, entropy=0.03, LR=3e-4 with cosine annealing.

Random P0 baseline is 44.8% (slight second-player advantage). Heuristic policies reach ~55%.

## Project Structure

```
src/
  lib.rs          -- module declarations
  types.rs        -- Color, CardType, Keyword, Phase, Zone, ManaCost
  card.rs         -- CardDef (blueprint) + CardInstance (per-game state)
  cards/mod.rs    -- hardcoded card pool + effect IDs
  dsl.rs          -- TOML parser, validator, loader
  game.rs         -- GameState: rules, stack, combat, phases
  env.rs          -- Gym-style MtgEnv wrapper
  actions.rs      -- Action enum
  mana.rs         -- ManaPool with payment logic
  zones.rs        -- PlayerZones (library, hand, battlefield, graveyard)
  stack.rs        -- spell stack
  combat.rs       -- combat damage resolution
  pybridge.rs     -- PyO3 bindings (PyMtgEnv, PyVecEnv)
  main.rs         -- Rust-only self-play benchmark
data/
  cards.toml      -- card definitions (TOML DSL)
  decks.toml      -- deck definitions
train_ppo.py      -- PPO self-play training
bench*.py         -- performance benchmarks
test_*.py         -- correctness and heuristic tests
```

## Tests

```bash
cargo test        # 28 tests: mana, DSL parsing, round-trip, deterministic game traces
```

## License

MIT
