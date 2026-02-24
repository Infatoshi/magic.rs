//! Card definitions for the initial card pool.
//! Start small: basic lands, vanilla/french-vanilla creatures, burn spells.

use crate::card::{CardDef, EffectId};
use crate::types::*;

// Effect IDs for spells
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
            name: "Mountain",
            card_type: CardType::Land,
            cost: ManaCost::zero(),
            colors: &[Color::Red],
            keywords: &[],
            power: None,
            toughness: None,
            produces: Some(Color::Red),
            effect: None,
        },
        CardDef {
            name: "Forest",
            card_type: CardType::Land,
            cost: ManaCost::zero(),
            colors: &[Color::Green],
            keywords: &[],
            power: None,
            toughness: None,
            produces: Some(Color::Green),
            effect: None,
        },
        CardDef {
            name: "Plains",
            card_type: CardType::Land,
            cost: ManaCost::zero(),
            colors: &[Color::White],
            keywords: &[],
            power: None,
            toughness: None,
            produces: Some(Color::White),
            effect: None,
        },
        CardDef {
            name: "Island",
            card_type: CardType::Land,
            cost: ManaCost::zero(),
            colors: &[Color::Blue],
            keywords: &[],
            power: None,
            toughness: None,
            produces: Some(Color::Blue),
            effect: None,
        },
        CardDef {
            name: "Swamp",
            card_type: CardType::Land,
            cost: ManaCost::zero(),
            colors: &[Color::Black],
            keywords: &[],
            power: None,
            toughness: None,
            produces: Some(Color::Black),
            effect: None,
        },
        // === RED CREATURES ===
        CardDef {
            name: "Goblin Guide",
            card_type: CardType::Creature,
            cost: ManaCost::new(0, 0, 0, 0, 1, 0),
            colors: &[Color::Red],
            keywords: &[Keyword::Haste],
            power: Some(2),
            toughness: Some(2),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "Monastery Swiftspear",
            card_type: CardType::Creature,
            cost: ManaCost::new(0, 0, 0, 0, 1, 0),
            colors: &[Color::Red],
            keywords: &[Keyword::Haste],
            power: Some(1),
            toughness: Some(2),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "Goblin Piker",
            card_type: CardType::Creature,
            cost: ManaCost::new(1, 0, 0, 0, 1, 0),
            colors: &[Color::Red],
            keywords: &[],
            power: Some(2),
            toughness: Some(1),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "Ember Hauler",
            card_type: CardType::Creature,
            cost: ManaCost::new(0, 0, 0, 0, 2, 0),
            colors: &[Color::Red],
            keywords: &[],
            power: Some(2),
            toughness: Some(2),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "Canyon Wildcat",
            card_type: CardType::Creature,
            cost: ManaCost::new(1, 0, 0, 0, 1, 0),
            colors: &[Color::Red],
            keywords: &[],
            power: Some(2),
            toughness: Some(2),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "Raging Goblin",
            card_type: CardType::Creature,
            cost: ManaCost::new(0, 0, 0, 0, 1, 0),
            colors: &[Color::Red],
            keywords: &[Keyword::Haste],
            power: Some(1),
            toughness: Some(1),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "Furnace Whelp",
            card_type: CardType::Creature,
            cost: ManaCost::new(2, 0, 0, 0, 2, 0),
            colors: &[Color::Red],
            keywords: &[Keyword::Flying],
            power: Some(2),
            toughness: Some(2),
            produces: None,
            effect: None,
        },
        // === GREEN CREATURES ===
        CardDef {
            name: "Llanowar Elves",
            card_type: CardType::Creature,
            cost: ManaCost::new(0, 0, 0, 0, 0, 1),
            colors: &[Color::Green],
            keywords: &[],
            power: Some(1),
            toughness: Some(1),
            produces: Some(Color::Green), // tap ability
            effect: None,
        },
        CardDef {
            name: "Grizzly Bears",
            card_type: CardType::Creature,
            cost: ManaCost::new(1, 0, 0, 0, 0, 1),
            colors: &[Color::Green],
            keywords: &[],
            power: Some(2),
            toughness: Some(2),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "Leatherback Baloth",
            card_type: CardType::Creature,
            cost: ManaCost::new(0, 0, 0, 0, 0, 3),
            colors: &[Color::Green],
            keywords: &[],
            power: Some(4),
            toughness: Some(5),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "Garruk's Companion",
            card_type: CardType::Creature,
            cost: ManaCost::new(0, 0, 0, 0, 0, 2),
            colors: &[Color::Green],
            keywords: &[Keyword::Trample],
            power: Some(3),
            toughness: Some(2),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "Giant Spider",
            card_type: CardType::Creature,
            cost: ManaCost::new(3, 0, 0, 0, 0, 1),
            colors: &[Color::Green],
            keywords: &[Keyword::Reach],
            power: Some(2),
            toughness: Some(4),
            produces: None,
            effect: None,
        },
        // === WHITE CREATURES ===
        CardDef {
            name: "Savannah Lions",
            card_type: CardType::Creature,
            cost: ManaCost::new(0, 1, 0, 0, 0, 0),
            colors: &[Color::White],
            keywords: &[],
            power: Some(2),
            toughness: Some(1),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "Serra Angel",
            card_type: CardType::Creature,
            cost: ManaCost::new(3, 2, 0, 0, 0, 0),
            colors: &[Color::White],
            keywords: &[Keyword::Flying, Keyword::Vigilance],
            power: Some(4),
            toughness: Some(4),
            produces: None,
            effect: None,
        },
        CardDef {
            name: "White Knight",
            card_type: CardType::Creature,
            cost: ManaCost::new(0, 2, 0, 0, 0, 0),
            colors: &[Color::White],
            keywords: &[Keyword::FirstStrike],
            power: Some(2),
            toughness: Some(2),
            produces: None,
            effect: None,
        },
        // === SPELLS ===
        CardDef {
            name: "Lightning Bolt",
            card_type: CardType::Instant,
            cost: ManaCost::new(0, 0, 0, 0, 1, 0),
            colors: &[Color::Red],
            keywords: &[],
            power: None,
            toughness: None,
            produces: None,
            effect: Some(EFFECT_LIGHTNING_BOLT), // deal 3 damage
        },
        CardDef {
            name: "Shock",
            card_type: CardType::Instant,
            cost: ManaCost::new(0, 0, 0, 0, 1, 0),
            colors: &[Color::Red],
            keywords: &[],
            power: None,
            toughness: None,
            produces: None,
            effect: Some(EFFECT_SHOCK), // deal 2 damage
        },
        CardDef {
            name: "Giant Growth",
            card_type: CardType::Instant,
            cost: ManaCost::new(0, 0, 0, 0, 0, 1),
            colors: &[Color::Green],
            keywords: &[],
            power: None,
            toughness: None,
            produces: None,
            effect: Some(EFFECT_GIANT_GROWTH), // +3/+3 until end of turn
        },
    ]
}

/// Lookup a card definition index by name.
pub fn find_card(pool: &[CardDef], name: &str) -> Option<usize> {
    pool.iter().position(|c| c.name == name)
}
