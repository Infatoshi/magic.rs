use serde::{Deserialize, Serialize};

pub type CardId = u32;
pub type PlayerId = u8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Color {
    White,
    Blue,
    Black,
    Red,
    Green,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CardType {
    Land,
    Creature,
    Instant,
    Sorcery,
    Enchantment,
    Artifact,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Keyword {
    Flying,
    FirstStrike,
    DoubleStrike,
    Trample,
    Haste,
    Vigilance,
    Reach,
    Deathtouch,
    Lifelink,
    Defender,
    Flash,
    Menace,
    Hexproof,
    Indestructible,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Phase {
    Untap,
    Upkeep,
    Draw,
    PrecombatMain,
    BeginCombat,
    DeclareAttackers,
    DeclareBlockers,
    CombatDamage,
    EndCombat,
    PostcombatMain,
    EndStep,
    Cleanup,
}

impl Phase {
    pub fn next(self) -> Phase {
        match self {
            Phase::Untap => Phase::Upkeep,
            Phase::Upkeep => Phase::Draw,
            Phase::Draw => Phase::PrecombatMain,
            Phase::PrecombatMain => Phase::BeginCombat,
            Phase::BeginCombat => Phase::DeclareAttackers,
            Phase::DeclareAttackers => Phase::DeclareBlockers,
            Phase::DeclareBlockers => Phase::CombatDamage,
            Phase::CombatDamage => Phase::EndCombat,
            Phase::EndCombat => Phase::PostcombatMain,
            Phase::PostcombatMain => Phase::EndStep,
            Phase::EndStep => Phase::Cleanup,
            Phase::Cleanup => Phase::Untap, // new turn
        }
    }

    pub fn is_main(self) -> bool {
        matches!(self, Phase::PrecombatMain | Phase::PostcombatMain)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Zone {
    Library,
    Hand,
    Battlefield,
    Graveyard,
    Stack,
    Exile,
}

/// Mana cost representation. Each field is the count of that color required.
/// `colorless` is generic mana (payable with any color).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub struct ManaCost {
    pub colorless: u8,
    pub white: u8,
    pub blue: u8,
    pub black: u8,
    pub red: u8,
    pub green: u8,
}

impl ManaCost {
    pub fn cmc(&self) -> u8 {
        self.colorless + self.white + self.blue + self.black + self.red + self.green
    }

    pub fn zero() -> Self {
        Self::default()
    }

    pub fn new(colorless: u8, white: u8, blue: u8, black: u8, red: u8, green: u8) -> Self {
        Self { colorless, white, blue, black, red, green }
    }
}
