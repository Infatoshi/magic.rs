# Contributing Cards and Decks

You can add cards and decks by editing TOML files in the `data/` directory.
No Rust knowledge required.

## Adding a Card

Edit `data/cards.toml` and add a `[[card]]` entry:

```toml
[[card]]
name = "Goblin Guide"
type = "Creature"
cost = "R"
colors = ["Red"]
keywords = ["Haste"]
power = 2
toughness = 2
```

### Card Fields

| Field      | Required | Description                              |
|------------|----------|------------------------------------------|
| `name`     | yes      | Card name (must be unique)               |
| `type`     | yes      | `Land`, `Creature`, `Instant`, `Sorcery`, `Enchantment`, `Artifact` |
| `cost`     | no       | Mana cost in MTG notation (see below)    |
| `colors`   | no       | `["White", "Blue", "Black", "Red", "Green"]` |
| `keywords` | no       | List of supported keywords (see below)   |
| `power`    | creatures | Base power                              |
| `toughness`| creatures | Base toughness                          |
| `produces` | no       | For lands/mana dorks: color of mana produced |
| `effect`   | no       | For spells: effect string (see below)    |

### Mana Cost Notation

Digits are colorless mana, letters are colored: `W`=White, `U`=Blue, `B`=Black, `R`=Red, `G`=Green.

| Cost  | Meaning                    |
|-------|----------------------------|
| `R`   | 1 red mana                 |
| `2RR` | 2 colorless + 2 red        |
| `3WW` | 3 colorless + 2 white      |
| `1UBG`| 1 colorless + 1 blue + 1 black + 1 green |
| `0`   | Zero cost                  |
| (omit)| Zero cost (for lands)      |

### Supported Keywords

The engine currently supports these keywords:

- `Flying` -- Can only be blocked by creatures with Flying or Reach
- `Haste` -- Can attack the turn it enters the battlefield
- `Vigilance` -- Doesn't tap when attacking
- `Reach` -- Can block creatures with Flying
- `Trample` -- Excess combat damage goes to the defending player
- `Deathtouch` -- Any damage is lethal
- `Defender` -- Cannot attack
- `FirstStrike` -- Deals combat damage first

**Unsupported keywords** (parsed but rejected at load time):
DoubleStrike, Lifelink, Flash, Menace, Hexproof, Indestructible.
If you need one of these, you must add engine support in Rust.

### Supported Effects

Spells can reference these built-in effects:

| Effect string        | What it does                        |
|----------------------|-------------------------------------|
| `damage_opponent(3)` | Deal 3 damage to opponent           |
| `damage_opponent(2)` | Deal 2 damage to opponent           |
| `pump(3,3)`          | Target creature gets +3/+3         |
| `counter_spell`      | Counter target spell on the stack   |

Other effect strings will be rejected at load time.

## Adding a Deck

Edit `data/decks.toml`:

```toml
[[deck]]
name = "My Deck"
cards = [
    "22 Mountain",
    "4 Goblin Guide",
    "4 Lightning Bolt",
    # ... must total exactly 60 cards
]
```

Each entry is `"N CardName"` where `N` is the count and `CardName` must match
a card in `data/cards.toml` exactly (case-sensitive).

Decks must contain exactly 60 cards.

## Using Custom Data from Python

```python
from magic_rs import PyMtgEnv, PyVecEnv

# Single env with custom data
env = PyMtgEnv(data_dir="data/", deck_name="Mono-Red Aggro")

# Vectorized envs with custom data
vec_env = PyVecEnv(num_envs=32, data_dir="data/", deck_name="Izzet Aggro")
```

## Adding New Effects (Requires Rust)

1. Define a new `EFFECT_*` constant in `src/cards/mod.rs`
2. Handle it in `GameState::resolve_effect()` in `src/game.rs`
3. Add a string mapping in `parse_effect()` in `src/dsl.rs`
4. Run `cargo test` to verify

## Adding New Keywords (Requires Rust)

1. The keyword enum in `src/types.rs` already has many keywords defined
2. Add the keyword to `SUPPORTED_KEYWORDS` in `src/dsl.rs`
3. Implement the gameplay logic in `src/game.rs` (combat, legal actions, etc.)
4. Run `cargo test` to verify

## Validation

Cards are validated at load time:

- Creatures must have `power` and `toughness`
- Keywords must be in the supported list
- Effects must match a known effect string
- Mana costs must use valid symbols (W, U, B, R, G, digits)
- Decks must total exactly 60 cards
- All card names in decks must exist in the card pool

Errors include the card name and point back here for guidance.
