//! TOML-based DSL for defining cards and decks.
//!
//! Allows non-Rust users to add cards and decks by editing TOML files
//! instead of modifying Rust source. See CONTRIBUTING.md for the schema.

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

use crate::card::{CardDef, EffectId};
use crate::cards;
use crate::types::*;

// ---------------------------------------------------------------------------
// Supported mechanics (validation whitelist)
// ---------------------------------------------------------------------------

const SUPPORTED_KEYWORDS: &[Keyword] = &[
    Keyword::Flying,
    Keyword::Haste,
    Keyword::Vigilance,
    Keyword::Reach,
    Keyword::Trample,
    Keyword::Deathtouch,
    Keyword::Defender,
    Keyword::FirstStrike,
];

// ---------------------------------------------------------------------------
// Raw TOML structures (deserialized directly from file)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct CardsFile {
    card: Vec<RawCard>,
}

#[derive(Deserialize)]
struct RawCard {
    name: String,
    #[serde(rename = "type")]
    card_type: String,
    #[serde(default)]
    cost: Option<String>,
    #[serde(default)]
    colors: Vec<String>,
    #[serde(default)]
    keywords: Vec<String>,
    #[serde(default)]
    power: Option<i16>,
    #[serde(default)]
    toughness: Option<i16>,
    #[serde(default)]
    produces: Option<String>,
    #[serde(default)]
    effect: Option<String>,
}

#[derive(Deserialize)]
struct DecksFile {
    deck: Vec<RawDeck>,
}

#[derive(Deserialize)]
struct RawDeck {
    name: String,
    cards: Vec<String>,
}

// ---------------------------------------------------------------------------
// Mana cost parsing
// ---------------------------------------------------------------------------

/// Parse MTG mana notation into ManaCost.
/// Examples: "R" -> 1 red, "2RR" -> 2 colorless + 2 red, "3WW" -> 3 + 2 white
/// "0" -> zero cost, "" -> zero cost (lands)
pub fn parse_mana_cost(s: &str) -> Result<ManaCost, String> {
    let s = s.trim();
    if s.is_empty() || s == "0" {
        return Ok(ManaCost::zero());
    }

    let mut cost = ManaCost::zero();
    let mut chars = s.chars().peekable();

    while let Some(&ch) = chars.peek() {
        match ch {
            '0'..='9' => {
                // Parse multi-digit colorless
                let mut num = String::new();
                while let Some(&d) = chars.peek() {
                    if d.is_ascii_digit() {
                        num.push(d);
                        chars.next();
                    } else {
                        break;
                    }
                }
                cost.colorless += num.parse::<u8>().map_err(|e| {
                    format!("invalid colorless mana '{}': {}", num, e)
                })?;
            }
            'W' => {
                cost.white += 1;
                chars.next();
            }
            'U' => {
                cost.blue += 1;
                chars.next();
            }
            'B' => {
                cost.black += 1;
                chars.next();
            }
            'R' => {
                cost.red += 1;
                chars.next();
            }
            'G' => {
                cost.green += 1;
                chars.next();
            }
            _ => {
                return Err(format!(
                    "invalid mana symbol '{}' in cost '{}'. Valid symbols: W, U, B, R, G, 0-9",
                    ch, s
                ));
            }
        }
    }

    Ok(cost)
}

// ---------------------------------------------------------------------------
// Effect parsing
// ---------------------------------------------------------------------------

/// Parse an effect string into an EffectId.
/// Known effects: damage_opponent(3), damage_opponent(2), pump(3,3), counter_spell
pub fn parse_effect(s: &str) -> Result<EffectId, String> {
    let s = s.trim();
    match s {
        "damage_opponent(3)" => Ok(cards::EFFECT_LIGHTNING_BOLT),
        "damage_opponent(2)" => Ok(cards::EFFECT_SHOCK),
        "pump(3,3)" => Ok(cards::EFFECT_GIANT_GROWTH),
        "counter_spell" => Ok(cards::EFFECT_CANCEL),
        _ => Err(format!(
            "unsupported effect '{}'. Supported: damage_opponent(2), damage_opponent(3), \
             pump(3,3), counter_spell. See CONTRIBUTING.md for how to add new effects.",
            s
        )),
    }
}

// ---------------------------------------------------------------------------
// Color / CardType / Keyword parsing
// ---------------------------------------------------------------------------

fn parse_color(s: &str) -> Result<Color, String> {
    match s {
        "White" => Ok(Color::White),
        "Blue" => Ok(Color::Blue),
        "Black" => Ok(Color::Black),
        "Red" => Ok(Color::Red),
        "Green" => Ok(Color::Green),
        _ => Err(format!(
            "unknown color '{}'. Valid: White, Blue, Black, Red, Green",
            s
        )),
    }
}

fn parse_card_type(s: &str) -> Result<CardType, String> {
    match s {
        "Land" => Ok(CardType::Land),
        "Creature" => Ok(CardType::Creature),
        "Instant" => Ok(CardType::Instant),
        "Sorcery" => Ok(CardType::Sorcery),
        "Enchantment" => Ok(CardType::Enchantment),
        "Artifact" => Ok(CardType::Artifact),
        _ => Err(format!(
            "unknown card type '{}'. Valid: Land, Creature, Instant, Sorcery, Enchantment, Artifact",
            s
        )),
    }
}

fn parse_keyword(s: &str) -> Result<Keyword, String> {
    match s {
        "Flying" => Ok(Keyword::Flying),
        "FirstStrike" | "First Strike" => Ok(Keyword::FirstStrike),
        "DoubleStrike" | "Double Strike" => Ok(Keyword::DoubleStrike),
        "Trample" => Ok(Keyword::Trample),
        "Haste" => Ok(Keyword::Haste),
        "Vigilance" => Ok(Keyword::Vigilance),
        "Reach" => Ok(Keyword::Reach),
        "Deathtouch" => Ok(Keyword::Deathtouch),
        "Lifelink" => Ok(Keyword::Lifelink),
        "Defender" => Ok(Keyword::Defender),
        "Flash" => Ok(Keyword::Flash),
        "Menace" => Ok(Keyword::Menace),
        "Hexproof" => Ok(Keyword::Hexproof),
        "Indestructible" => Ok(Keyword::Indestructible),
        _ => Err(format!("unknown keyword '{}'", s)),
    }
}

// ---------------------------------------------------------------------------
// Card validation
// ---------------------------------------------------------------------------

fn validate_card(card: &CardDef) -> Result<(), String> {
    // Creatures must have power+toughness
    if card.card_type == CardType::Creature {
        if card.power.is_none() || card.toughness.is_none() {
            return Err(format!(
                "card '{}': creatures must have both power and toughness. \
                 See CONTRIBUTING.md",
                card.name
            ));
        }
    }

    // Check keywords against supported list
    for kw in &card.keywords {
        if !SUPPORTED_KEYWORDS.contains(kw) {
            return Err(format!(
                "card '{}': unsupported keyword '{:?}'. Supported keywords: {:?}. \
                 See CONTRIBUTING.md for how to add new keyword support.",
                card.name, kw, SUPPORTED_KEYWORDS
            ));
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// TOML -> CardDef conversion
// ---------------------------------------------------------------------------

fn raw_to_card_def(raw: &RawCard) -> Result<CardDef, String> {
    let card_type = parse_card_type(&raw.card_type)
        .map_err(|e| format!("card '{}': {}", raw.name, e))?;

    let cost = if let Some(ref cost_str) = raw.cost {
        parse_mana_cost(cost_str)
            .map_err(|e| format!("card '{}': {}", raw.name, e))?
    } else {
        ManaCost::zero()
    };

    let colors: Vec<Color> = raw
        .colors
        .iter()
        .map(|c| parse_color(c).map_err(|e| format!("card '{}': {}", raw.name, e)))
        .collect::<Result<_, _>>()?;

    let keywords: Vec<Keyword> = raw
        .keywords
        .iter()
        .map(|k| parse_keyword(k).map_err(|e| format!("card '{}': {}", raw.name, e)))
        .collect::<Result<_, _>>()?;

    let produces = raw
        .produces
        .as_ref()
        .map(|p| parse_color(p).map_err(|e| format!("card '{}': {}", raw.name, e)))
        .transpose()?;

    let effect = raw
        .effect
        .as_ref()
        .map(|e| parse_effect(e).map_err(|err| format!("card '{}': {}", raw.name, err)))
        .transpose()?;

    let def = CardDef {
        name: raw.name.clone(),
        card_type,
        cost,
        colors,
        keywords,
        power: raw.power,
        toughness: raw.toughness,
        produces,
        effect,
    };

    validate_card(&def)?;
    Ok(def)
}

// ---------------------------------------------------------------------------
// Public loading API
// ---------------------------------------------------------------------------

/// Load cards from a TOML string.
pub fn load_cards_from_str(toml_str: &str) -> Result<Vec<CardDef>, String> {
    let file: CardsFile =
        toml::from_str(toml_str).map_err(|e| format!("TOML parse error: {}", e))?;
    file.card.iter().map(raw_to_card_def).collect()
}

/// Load cards from a TOML file.
pub fn load_cards_from_file(path: &Path) -> Result<Vec<CardDef>, String> {
    let content =
        std::fs::read_to_string(path).map_err(|e| format!("failed to read {:?}: {}", path, e))?;
    load_cards_from_str(&content)
}

/// Parse a deck entry like "4 Goblin Guide" -> ("Goblin Guide", 4).
fn parse_deck_entry(s: &str) -> Result<(String, u8), String> {
    let s = s.trim();
    let first_space = s
        .find(' ')
        .ok_or_else(|| format!("invalid deck entry '{}': expected 'N CardName'", s))?;
    let count_str = &s[..first_space];
    let name = s[first_space..].trim();
    let count: u8 = count_str
        .parse()
        .map_err(|_| format!("invalid count '{}' in deck entry '{}'", count_str, s))?;
    Ok((name.to_string(), count))
}

/// A loaded deck: name + list of (card_def_index, count).
#[derive(Debug, Clone)]
pub struct DeckList {
    pub name: String,
    pub cards: Vec<(usize, u8)>,
}

/// Load decks from a TOML string, resolving card names against the given pool.
pub fn load_decks_from_str(
    toml_str: &str,
    card_pool: &[CardDef],
) -> Result<Vec<DeckList>, String> {
    let file: DecksFile =
        toml::from_str(toml_str).map_err(|e| format!("TOML parse error: {}", e))?;

    let name_to_idx: HashMap<&str, usize> = card_pool
        .iter()
        .enumerate()
        .map(|(i, c)| (c.name.as_str(), i))
        .collect();

    let mut decks = Vec::new();
    for raw_deck in &file.deck {
        let mut entries = Vec::new();
        let mut total = 0u32;
        for entry_str in &raw_deck.cards {
            let (name, count) = parse_deck_entry(entry_str)?;
            let idx = *name_to_idx.get(name.as_str()).ok_or_else(|| {
                format!(
                    "deck '{}': unknown card '{}'. Check spelling or add it to cards.toml",
                    raw_deck.name, name
                )
            })?;
            entries.push((idx, count));
            total += count as u32;
        }
        if total != 60 {
            return Err(format!(
                "deck '{}': has {} cards, expected 60",
                raw_deck.name, total
            ));
        }
        decks.push(DeckList {
            name: raw_deck.name.clone(),
            cards: entries,
        });
    }
    Ok(decks)
}

/// Load decks from a TOML file.
pub fn load_decks_from_file(
    path: &Path,
    card_pool: &[CardDef],
) -> Result<Vec<DeckList>, String> {
    let content =
        std::fs::read_to_string(path).map_err(|e| format!("failed to read {:?}: {}", path, e))?;
    load_decks_from_str(&content, card_pool)
}

/// Load a complete card pool from a data directory.
/// Merges hardcoded cards with any cards defined in data_dir/cards.toml.
pub fn load_card_pool(data_dir: &Path) -> Result<Vec<CardDef>, String> {
    let cards_path = data_dir.join("cards.toml");
    if cards_path.exists() {
        load_cards_from_file(&cards_path)
    } else {
        Ok(cards::card_pool())
    }
}

/// Find a named deck from a data directory.
pub fn load_named_deck(
    data_dir: &Path,
    deck_name: &str,
    card_pool: &[CardDef],
) -> Result<DeckList, String> {
    let decks_path = data_dir.join("decks.toml");
    let decks = load_decks_from_file(&decks_path, card_pool)?;
    decks
        .into_iter()
        .find(|d| d.name == deck_name)
        .ok_or_else(|| format!("deck '{}' not found in {:?}", deck_name, decks_path))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards;

    // -- Mana cost parsing --

    #[test]
    fn test_parse_mana_cost_single_color() {
        let cost = parse_mana_cost("R").unwrap();
        assert_eq!(cost, ManaCost::new(0, 0, 0, 0, 1, 0));
    }

    #[test]
    fn test_parse_mana_cost_colorless_and_colored() {
        let cost = parse_mana_cost("2RR").unwrap();
        assert_eq!(cost, ManaCost::new(2, 0, 0, 0, 2, 0));
    }

    #[test]
    fn test_parse_mana_cost_multi_color() {
        let cost = parse_mana_cost("3WW").unwrap();
        assert_eq!(cost, ManaCost::new(3, 2, 0, 0, 0, 0));
    }

    #[test]
    fn test_parse_mana_cost_zero() {
        let cost = parse_mana_cost("0").unwrap();
        assert_eq!(cost, ManaCost::zero());
    }

    #[test]
    fn test_parse_mana_cost_empty() {
        let cost = parse_mana_cost("").unwrap();
        assert_eq!(cost, ManaCost::zero());
    }

    #[test]
    fn test_parse_mana_cost_all_colors() {
        let cost = parse_mana_cost("1WUBRG").unwrap();
        assert_eq!(cost, ManaCost::new(1, 1, 1, 1, 1, 1));
    }

    #[test]
    fn test_parse_mana_cost_invalid() {
        assert!(parse_mana_cost("2XX").is_err());
    }

    // -- Effect parsing --

    #[test]
    fn test_parse_effect_bolt() {
        assert_eq!(
            parse_effect("damage_opponent(3)").unwrap(),
            cards::EFFECT_LIGHTNING_BOLT
        );
    }

    #[test]
    fn test_parse_effect_shock() {
        assert_eq!(
            parse_effect("damage_opponent(2)").unwrap(),
            cards::EFFECT_SHOCK
        );
    }

    #[test]
    fn test_parse_effect_pump() {
        assert_eq!(
            parse_effect("pump(3,3)").unwrap(),
            cards::EFFECT_GIANT_GROWTH
        );
    }

    #[test]
    fn test_parse_effect_counter() {
        assert_eq!(
            parse_effect("counter_spell").unwrap(),
            cards::EFFECT_CANCEL
        );
    }

    #[test]
    fn test_parse_effect_unsupported() {
        let err = parse_effect("damage_opponent(5)").unwrap_err();
        assert!(err.contains("unsupported effect"));
        assert!(err.contains("CONTRIBUTING.md"));
    }

    // -- Card loading from TOML --

    #[test]
    fn test_load_single_creature() {
        let toml = r#"
[[card]]
name = "Goblin Guide"
type = "Creature"
cost = "R"
colors = ["Red"]
keywords = ["Haste"]
power = 2
toughness = 2
"#;
        let cards = load_cards_from_str(toml).unwrap();
        assert_eq!(cards.len(), 1);
        assert_eq!(cards[0].name, "Goblin Guide");
        assert_eq!(cards[0].card_type, CardType::Creature);
        assert_eq!(cards[0].cost, ManaCost::new(0, 0, 0, 0, 1, 0));
        assert_eq!(cards[0].colors, vec![Color::Red]);
        assert_eq!(cards[0].keywords, vec![Keyword::Haste]);
        assert_eq!(cards[0].power, Some(2));
        assert_eq!(cards[0].toughness, Some(2));
    }

    #[test]
    fn test_load_land() {
        let toml = r#"
[[card]]
name = "Mountain"
type = "Land"
colors = ["Red"]
produces = "Red"
"#;
        let cards = load_cards_from_str(toml).unwrap();
        assert_eq!(cards.len(), 1);
        assert_eq!(cards[0].card_type, CardType::Land);
        assert_eq!(cards[0].cost, ManaCost::zero());
        assert_eq!(cards[0].produces, Some(Color::Red));
    }

    #[test]
    fn test_load_spell_with_effect() {
        let toml = r#"
[[card]]
name = "Lightning Bolt"
type = "Instant"
cost = "R"
colors = ["Red"]
effect = "damage_opponent(3)"
"#;
        let cards = load_cards_from_str(toml).unwrap();
        assert_eq!(cards[0].effect, Some(cards::EFFECT_LIGHTNING_BOLT));
    }

    // -- Validation --

    #[test]
    fn test_validate_rejects_unsupported_keyword() {
        let toml = r#"
[[card]]
name = "Bogus Creature"
type = "Creature"
cost = "1G"
colors = ["Green"]
keywords = ["Hexproof"]
power = 2
toughness = 2
"#;
        let err = load_cards_from_str(toml).unwrap_err();
        assert!(err.contains("unsupported keyword"));
        assert!(err.contains("CONTRIBUTING.md"));
    }

    #[test]
    fn test_validate_rejects_unsupported_effect() {
        let toml = r#"
[[card]]
name = "Big Bolt"
type = "Instant"
cost = "R"
colors = ["Red"]
effect = "damage_opponent(5)"
"#;
        let err = load_cards_from_str(toml).unwrap_err();
        assert!(err.contains("unsupported effect"));
        assert!(err.contains("CONTRIBUTING.md"));
    }

    #[test]
    fn test_validate_creature_needs_power_toughness() {
        let toml = r#"
[[card]]
name = "No Stats"
type = "Creature"
cost = "R"
colors = ["Red"]
"#;
        let err = load_cards_from_str(toml).unwrap_err();
        assert!(err.contains("power and toughness"));
    }

    // -- Round-trip: TOML cards match hardcoded card_pool --

    #[test]
    fn test_round_trip_cards_toml() {
        let toml_content =
            std::fs::read_to_string("data/cards.toml").expect("data/cards.toml must exist");
        let toml_cards = load_cards_from_str(&toml_content).unwrap();
        let hardcoded = cards::card_pool();

        assert_eq!(
            toml_cards.len(),
            hardcoded.len(),
            "TOML card count ({}) != hardcoded card count ({})",
            toml_cards.len(),
            hardcoded.len()
        );

        for (i, (toml_card, hc_card)) in toml_cards.iter().zip(hardcoded.iter()).enumerate() {
            assert_eq!(
                toml_card.name, hc_card.name,
                "card {}: name mismatch: '{}' vs '{}'",
                i, toml_card.name, hc_card.name
            );
            assert_eq!(
                toml_card.card_type, hc_card.card_type,
                "card '{}': card_type mismatch",
                toml_card.name
            );
            assert_eq!(
                toml_card.cost, hc_card.cost,
                "card '{}': cost mismatch: {:?} vs {:?}",
                toml_card.name, toml_card.cost, hc_card.cost
            );
            assert_eq!(
                toml_card.colors, hc_card.colors,
                "card '{}': colors mismatch",
                toml_card.name
            );
            assert_eq!(
                toml_card.keywords, hc_card.keywords,
                "card '{}': keywords mismatch",
                toml_card.name
            );
            assert_eq!(
                toml_card.power, hc_card.power,
                "card '{}': power mismatch",
                toml_card.name
            );
            assert_eq!(
                toml_card.toughness, hc_card.toughness,
                "card '{}': toughness mismatch",
                toml_card.name
            );
            assert_eq!(
                toml_card.produces, hc_card.produces,
                "card '{}': produces mismatch",
                toml_card.name
            );
            assert_eq!(
                toml_card.effect, hc_card.effect,
                "card '{}': effect mismatch",
                toml_card.name
            );
        }
    }

    // -- Deck loading --

    #[test]
    fn test_deck_loading_izzet() {
        let cards_toml =
            std::fs::read_to_string("data/cards.toml").expect("data/cards.toml must exist");
        let pool = load_cards_from_str(&cards_toml).unwrap();

        let decks_toml =
            std::fs::read_to_string("data/decks.toml").expect("data/decks.toml must exist");
        let decks = load_decks_from_str(&decks_toml, &pool).unwrap();

        let izzet = decks.iter().find(|d| d.name == "Izzet Aggro").unwrap();
        let total: u32 = izzet.cards.iter().map(|(_, c)| *c as u32).sum();
        assert_eq!(total, 60, "Izzet Aggro should have 60 cards, got {}", total);
    }

    #[test]
    fn test_deck_loading_mono_red() {
        let cards_toml =
            std::fs::read_to_string("data/cards.toml").expect("data/cards.toml must exist");
        let pool = load_cards_from_str(&cards_toml).unwrap();

        let decks_toml =
            std::fs::read_to_string("data/decks.toml").expect("data/decks.toml must exist");
        let decks = load_decks_from_str(&decks_toml, &pool).unwrap();

        let mono_red = decks
            .iter()
            .find(|d| d.name == "Mono-Red Aggro")
            .unwrap();
        let total: u32 = mono_red.cards.iter().map(|(_, c)| *c as u32).sum();
        assert_eq!(
            total, 60,
            "Mono-Red Aggro should have 60 cards, got {}",
            total
        );
    }

    #[test]
    fn test_parse_deck_entry() {
        let (name, count) = parse_deck_entry("4 Goblin Guide").unwrap();
        assert_eq!(name, "Goblin Guide");
        assert_eq!(count, 4);
    }

    #[test]
    fn test_parse_deck_entry_multi_word() {
        let (name, count) = parse_deck_entry("12 Mountain").unwrap();
        assert_eq!(name, "Mountain");
        assert_eq!(count, 12);
    }

    // -- Deterministic game: hardcoded vs TOML pool same trace --

    #[test]
    fn test_deterministic_hardcoded_vs_toml() {
        use crate::env::MtgEnv;
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let seed = 42u64;

        // Run a game with hardcoded pool
        let hc_pool = cards::card_pool();
        let hc_deck = default_izzet_deck(&hc_pool);
        let mut hc_env = MtgEnv::new(hc_pool, hc_deck.clone(), hc_deck, seed);
        hc_env.reset_raw();

        let mut hc_rng = StdRng::seed_from_u64(seed + 1000);
        let mut hc_results = Vec::new();
        for _ in 0..200 {
            if hc_env.game.game_over {
                break;
            }
            let legal = hc_env.legal_actions();
            let filtered: Vec<_> = legal
                .into_iter()
                .filter(|a| !matches!(a, crate::actions::Action::Concede))
                .collect();
            if filtered.is_empty() {
                break;
            }
            let idx = hc_rng.gen_range(0..filtered.len());
            let (done, result) = hc_env.step_raw(filtered[idx].clone());
            hc_results.push((done, result));
            if done {
                break;
            }
        }

        // Run the same game with TOML pool
        let toml_content =
            std::fs::read_to_string("data/cards.toml").expect("data/cards.toml must exist");
        let toml_pool = load_cards_from_str(&toml_content).unwrap();
        let toml_deck = default_izzet_deck(&toml_pool);
        let mut toml_env = MtgEnv::new(toml_pool, toml_deck.clone(), toml_deck, seed);
        toml_env.reset_raw();

        let mut toml_rng = StdRng::seed_from_u64(seed + 1000);
        let mut toml_results = Vec::new();
        for _ in 0..200 {
            if toml_env.game.game_over {
                break;
            }
            let legal = toml_env.legal_actions();
            let filtered: Vec<_> = legal
                .into_iter()
                .filter(|a| !matches!(a, crate::actions::Action::Concede))
                .collect();
            if filtered.is_empty() {
                break;
            }
            let idx = toml_rng.gen_range(0..filtered.len());
            let (done, result) = toml_env.step_raw(filtered[idx].clone());
            toml_results.push((done, result));
            if done {
                break;
            }
        }

        assert_eq!(
            hc_results.len(),
            toml_results.len(),
            "different number of steps: {} vs {}",
            hc_results.len(),
            toml_results.len()
        );
        for (i, (hc, toml)) in hc_results.iter().zip(toml_results.iter()).enumerate() {
            assert_eq!(
                hc, toml,
                "step {}: hardcoded {:?} != toml {:?}",
                i, hc, toml
            );
        }
    }

    /// Helper: build the Izzet Aggro deck from a card pool (same as pybridge default_deck).
    fn default_izzet_deck(pool: &[CardDef]) -> Vec<(usize, u8)> {
        let find = |name: &str| cards::find_card(pool, name).unwrap();
        vec![
            (find("Mountain"), 12),
            (find("Island"), 10),
            (find("Goblin Guide"), 4),
            (find("Monastery Swiftspear"), 4),
            (find("Raging Goblin"), 4),
            (find("Wind Drake"), 4),
            (find("Spiketail Hatchling"), 4),
            (find("Lightning Bolt"), 4),
            (find("Shock"), 4),
            (find("Counterspell"), 4),
            (find("Goblin Piker"), 3),
            (find("Ember Hauler"), 3),
        ]
    }
}
