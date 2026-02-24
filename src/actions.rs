use crate::types::CardId;
use serde::{Deserialize, Serialize};

/// All possible actions a player can take at a decision point.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Action {
    /// Pass priority (do nothing)
    PassPriority,
    /// Play a land from hand
    PlayLand(CardId),
    /// Cast a spell from hand
    CastSpell(CardId),
    /// Activate an ability of a permanent (e.g., tap land for mana)
    ActivateAbility(CardId),
    /// Declare this creature as an attacker
    DeclareAttacker(CardId),
    /// Declare blocker: (blocker_id, attacker_id)
    DeclareBlocker { blocker: CardId, attacker: CardId },
    /// Submit current attackers / blockers (finalize declaration)
    ConfirmAttackers,
    ConfirmBlockers,
    /// Choose a target for a spell/ability
    ChooseTarget(CardId),
    /// Concede the game
    Concede,
}
