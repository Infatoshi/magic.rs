use crate::types::{CardId, Zone};

/// Per-player zone storage. Cards are tracked by CardId;
/// the actual CardInstance data lives in the game's card pool.
#[derive(Debug, Clone, Default)]
pub struct PlayerZones {
    pub library: Vec<CardId>,
    pub hand: Vec<CardId>,
    pub battlefield: Vec<CardId>,
    pub graveyard: Vec<CardId>,
    pub exile: Vec<CardId>,
}

impl PlayerZones {
    /// Remove a card from whatever zone it's in. Returns true if found.
    pub fn remove(&mut self, card_id: CardId) -> bool {
        for zone in [
            &mut self.library,
            &mut self.hand,
            &mut self.battlefield,
            &mut self.graveyard,
            &mut self.exile,
        ] {
            if let Some(pos) = zone.iter().position(|&id| id == card_id) {
                zone.swap_remove(pos);
                return true;
            }
        }
        false
    }

    /// Remove a card from a specific zone. Much faster than blind search.
    #[inline]
    pub fn remove_from(&mut self, zone: Zone, card_id: CardId) -> bool {
        let vec = match zone {
            Zone::Library => &mut self.library,
            Zone::Hand => &mut self.hand,
            Zone::Battlefield => &mut self.battlefield,
            Zone::Graveyard => &mut self.graveyard,
            Zone::Exile => &mut self.exile,
            Zone::Stack => return false, // stack tracked separately
        };
        if let Some(pos) = vec.iter().position(|&id| id == card_id) {
            vec.swap_remove(pos);
            return true;
        }
        false
    }
}
