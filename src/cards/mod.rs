//! Card definitions for the initial card pool.
//! Start small: basic lands, vanilla/french-vanilla creatures, burn spells.

use crate::card::{CardDef, EffectId};
use crate::types::*;

// Effect IDs
pub const EFFECT_NONE: EffectId = 0;
pub const EFFECT_LIGHTNING_BOLT: EffectId = 1;
pub const EFFECT_SHOCK: EffectId = 2;
pub const EFFECT_GIANT_GROWTH: EffectId = 3;
pub const EFFECT_HEALING_SALVE: EffectId = 4;
pub const EFFECT_CANCEL: EffectId = 5;
pub const EFFECT_DIVINATION: EffectId = 6;

/// The starter card pool.
pub fn card_pool() -> Vec<CardDef> {
    vec![
        // === LANDS ===
        CardDef {
            name: "Mountain".into(),
            card_type: CardType::Land,
            cost: ManaCost::zero(),
            colors: vec![Color::Red],
            keywords: vec![],
            power: None,
            toughness: None,
            produces: Some(Color::Red),
            effect: None,
        },
        CardDef {
            name: "Forest".into(),
            card_type: CardType::Land,
            cost: ManaCost::zero(),
            colors: vec![Color::Green],
            keywords: vec![],
            power: None,
            toughness: None,
            produces: Some(Color::Green),
            effect: None,
        },
        CardDef {
            name: "Plains".into(),
            card_type: CardType::Land,
            cost: ManaCost::zero(),
            colors: vec![Color::White],
            keywords: vec![],
            power: None,
            toughness: None,
            produces: Some(Color::White),
            effect: None,
        },
        CardDef {
            name: "Island".into(),
            card_type: CardType::Land,
            cost: ManaCost::zero(),
            colors: vec![Color::Blue],
            keywords: vec![],
            power: None,
            toughness: None,
            produces: Some(Color::Blue),
            effect: None,
        },
        CardDef {
            name: "Swamp".into(),
            card_type: CardType::Land,
            cost: ManaCost::zero(),
            colors: vec![Color::Black],
            keywords: vec![],
            power: None,
            toughness: None,
            produces: Some(Color::Black),
            effect: None,
        },
        // === RED CREATURES ===
        CardDef {
            name: "Goblin Guide".into(),
            card_type: CardType::Creature,
            cost: ManaCost::new(0, 0, 0, 0, 1, 0),
            colors: vec![Color::Red],
            keywords: vec![Keyword::Haste],
            power: Some(2),
            toughness: Some(2),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "Monastery Swiftspear".into(),
            card_type: CardType::Creature,
            cost: ManaCost::new(0, 0, 0, 0, 1, 0),
            colors: vec![Color::Red],
            keywords: vec![Keyword::Haste],
            power: Some(1),
            toughness: Some(2),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "Goblin Piker".into(),
            card_type: CardType::Creature,
            cost: ManaCost::new(1, 0, 0, 0, 1, 0),
            colors: vec![Color::Red],
            keywords: vec![],
            power: Some(2),
            toughness: Some(1),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "Ember Hauler".into(),
            card_type: CardType::Creature,
            cost: ManaCost::new(0, 0, 0, 0, 2, 0),
            colors: vec![Color::Red],
            keywords: vec![],
            power: Some(2),
            toughness: Some(2),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "Canyon Wildcat".into(),
            card_type: CardType::Creature,
            cost: ManaCost::new(1, 0, 0, 0, 1, 0),
            colors: vec![Color::Red],
            keywords: vec![],
            power: Some(2),
            toughness: Some(2),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "Raging Goblin".into(),
            card_type: CardType::Creature,
            cost: ManaCost::new(0, 0, 0, 0, 1, 0),
            colors: vec![Color::Red],
            keywords: vec![Keyword::Haste],
            power: Some(1),
            toughness: Some(1),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "Furnace Whelp".into(),
            card_type: CardType::Creature,
            cost: ManaCost::new(2, 0, 0, 0, 2, 0),
            colors: vec![Color::Red],
            keywords: vec![Keyword::Flying],
            power: Some(2),
            toughness: Some(2),
            produces: None,
            effect: None,
        },
        // === GREEN CREATURES ===
        CardDef {
            name: "Llanowar Elves".into(),
            card_type: CardType::Creature,
            cost: ManaCost::new(0, 0, 0, 0, 0, 1),
            colors: vec![Color::Green],
            keywords: vec![],
            power: Some(1),
            toughness: Some(1),
            produces: Some(Color::Green), // tap ability
            effect: None,
        },
        CardDef {
            name: "Grizzly Bears".into(),
            card_type: CardType::Creature,
            cost: ManaCost::new(1, 0, 0, 0, 0, 1),
            colors: vec![Color::Green],
            keywords: vec![],
            power: Some(2),
            toughness: Some(2),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "Leatherback Baloth".into(),
            card_type: CardType::Creature,
            cost: ManaCost::new(0, 0, 0, 0, 0, 3),
            colors: vec![Color::Green],
            keywords: vec![],
            power: Some(4),
            toughness: Some(5),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "Garruk's Companion".into(),
            card_type: CardType::Creature,
            cost: ManaCost::new(0, 0, 0, 0, 0, 2),
            colors: vec![Color::Green],
            keywords: vec![Keyword::Trample],
            power: Some(3),
            toughness: Some(2),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "Giant Spider".into(),
            card_type: CardType::Creature,
            cost: ManaCost::new(3, 0, 0, 0, 0, 1),
            colors: vec![Color::Green],
            keywords: vec![Keyword::Reach],
            power: Some(2),
            toughness: Some(4),
            produces: None,
            effect: None,
        },
        // === WHITE CREATURES ===
        CardDef {
            name: "Savannah Lions".into(),
            card_type: CardType::Creature,
            cost: ManaCost::new(0, 1, 0, 0, 0, 0),
            colors: vec![Color::White],
            keywords: vec![],
            power: Some(2),
            toughness: Some(1),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "Serra Angel".into(),
            card_type: CardType::Creature,
            cost: ManaCost::new(3, 2, 0, 0, 0, 0),
            colors: vec![Color::White],
            keywords: vec![Keyword::Flying, Keyword::Vigilance],
            power: Some(4),
            toughness: Some(4),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "White Knight".into(),
            card_type: CardType::Creature,
            cost: ManaCost::new(0, 2, 0, 0, 0, 0),
            colors: vec![Color::White],
            keywords: vec![Keyword::FirstStrike],
            power: Some(2),
            toughness: Some(2),
            produces: None,
            effect: None,
        },
        // === SPELLS ===
        CardDef {
            name: "Lightning Bolt".into(),
            card_type: CardType::Instant,
            cost: ManaCost::new(0, 0, 0, 0, 1, 0),
            colors: vec![Color::Red],
            keywords: vec![],
            power: None,
            toughness: None,
            produces: None,
            effect: Some(EFFECT_LIGHTNING_BOLT), // deal 3 damage
        },
        CardDef {
            name: "Shock".into(),
            card_type: CardType::Instant,
            cost: ManaCost::new(0, 0, 0, 0, 1, 0),
            colors: vec![Color::Red],
            keywords: vec![],
            power: None,
            toughness: None,
            produces: None,
            effect: Some(EFFECT_SHOCK), // deal 2 damage
        },
        CardDef {
            name: "Giant Growth".into(),
            card_type: CardType::Instant,
            cost: ManaCost::new(0, 0, 0, 0, 0, 1),
            colors: vec![Color::Green],
            keywords: vec![],
            power: None,
            toughness: None,
            produces: None,
            effect: Some(EFFECT_GIANT_GROWTH), // +3/+3 until end of turn
        },
        // === BLUE CREATURES ===
        CardDef {
            name: "Wind Drake".into(),
            card_type: CardType::Creature,
            cost: ManaCost::new(1, 0, 1, 0, 0, 0),
            colors: vec![Color::Blue],
            keywords: vec![Keyword::Flying],
            power: Some(2),
            toughness: Some(2),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "Spiketail Hatchling".into(),
            card_type: CardType::Creature,
            cost: ManaCost::new(1, 0, 1, 0, 0, 0),
            colors: vec![Color::Blue],
            keywords: vec![Keyword::Flying],
            power: Some(1),
            toughness: Some(1),
            produces: None,
            effect: None,
        },
        // === BLUE SPELLS ===
        CardDef {
            name: "Counterspell".into(),
            card_type: CardType::Instant,
            cost: ManaCost::new(0, 0, 2, 0, 0, 0),
            colors: vec![Color::Blue],
            keywords: vec![],
            power: None,
            toughness: None,
            produces: None,
            effect: Some(EFFECT_CANCEL),
        },
    ]
}

/// Lookup a card definition index by name.
pub fn find_card(pool: &[CardDef], name: &str) -> Option<usize> {
    pool.iter().position(|c| c.name == name)
}

/// Full card pool: hardcoded cards merged with any TOML-loaded cards.
/// For now, identical to card_pool(). When DSL cards are loaded,
/// use dsl::load_card_pool() instead.
pub fn full_card_pool() -> Vec<CardDef> {
    card_pool()
}
