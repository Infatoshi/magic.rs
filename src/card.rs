use serde::{Deserialize, Serialize};

use crate::types::*;

/// Card definition -- the template for a card.
/// This is the "blueprint" shared by all copies of a card.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CardDef {
    pub name: String,
    pub card_type: CardType,
    pub cost: ManaCost,
    pub colors: Vec<Color>,
    pub keywords: Vec<Keyword>,
    /// Base power (creatures only)
    pub power: Option<i16>,
    /// Base toughness (creatures only)
    pub toughness: Option<i16>,
    /// For lands: what color of mana this produces
    pub produces: Option<Color>,
    /// Effect when this spell resolves (index into effect table)
    pub effect: Option<EffectId>,
}

pub type EffectId = u16;

/// A card instance on the battlefield or in a zone.
/// Contains mutable per-instance state.
#[derive(Debug, Clone)]
pub struct CardInstance {
    /// Unique id for this instance in the game
    pub id: CardId,
    /// Index into the card definition table
    pub def_idx: usize,
    /// Current zone
    pub zone: Zone,
    /// Owner (player who started with this in their deck)
    pub owner: PlayerId,
    /// Controller (player who currently controls this)
    pub controller: PlayerId,
    /// Is this permanent tapped?
    pub tapped: bool,
    /// Summoning sickness (entered battlefield this turn)
    pub summoning_sick: bool,
    /// Damage marked on this creature this turn
    pub damage_marked: i16,
    /// +1/+1 counters
    pub p1p1_counters: i16,
    /// Has this creature been declared as an attacker this combat?
    pub attacking: bool,
    /// CardId of creature this is blocking (if any)
    pub blocking: Option<CardId>,
    /// Has this land been played this turn? (for tracking land drops)
    pub entered_this_turn: bool,
}

impl CardInstance {
    pub fn new(id: CardId, def_idx: usize, owner: PlayerId) -> Self {
        Self {
            id,
            def_idx,
            zone: Zone::Library,
            owner,
            controller: owner,
            tapped: false,
            summoning_sick: false,
            damage_marked: 0,
            p1p1_counters: 0,
            attacking: false,
            blocking: None,
            entered_this_turn: false,
        }
    }

    /// Get the effective power of this creature (base + counters).
    pub fn effective_power(&self, def: &CardDef) -> i16 {
        def.power.unwrap_or(0) + self.p1p1_counters
    }

    /// Get the effective toughness of this creature (base + counters).
    pub fn effective_toughness(&self, def: &CardDef) -> i16 {
        def.toughness.unwrap_or(0) + self.p1p1_counters
    }

    /// Check remaining toughness after damage.
    pub fn remaining_toughness(&self, def: &CardDef) -> i16 {
        self.effective_toughness(def) - self.damage_marked
    }
}
