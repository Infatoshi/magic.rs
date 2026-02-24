use crate::types::CardId;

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
}
