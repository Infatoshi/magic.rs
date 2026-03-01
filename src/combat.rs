use crate::card::{CardDef, CardInstance};
use crate::types::*;

/// Resolve combat damage for a single attacker and its blockers.
/// Returns (damage_to_defending_player, cards_that_died).
pub fn resolve_combat_damage(
    attacker: &mut CardInstance,
    attacker_def: &CardDef,
    blockers: &mut [(CardInstance, &CardDef)],
    _defs: &[CardDef],
) -> (i16, Vec<CardId>) {
    let mut dead: Vec<CardId> = Vec::new();
    let mut damage_to_player: i16 = 0;

    let atk_power = attacker.effective_power(attacker_def);
    let atk_keywords = &attacker_def.keywords;

    let has_trample = atk_keywords.contains(&Keyword::Trample);
    let has_deathtouch = atk_keywords.contains(&Keyword::Deathtouch);
    let _has_lifelink = atk_keywords.contains(&Keyword::Lifelink);
    let _has_first_strike = atk_keywords.contains(&Keyword::FirstStrike)
        || atk_keywords.contains(&Keyword::DoubleStrike);

    if blockers.is_empty() {
        // Unblocked -- all damage goes to player
        damage_to_player = atk_power;
    } else {
        // Blocked -- distribute damage across blockers
        let mut remaining_damage = atk_power;

        for (blocker, blocker_def) in blockers.iter_mut() {
            let needed = blocker.remaining_toughness(blocker_def);
            let assigned = if has_deathtouch {
                1.min(remaining_damage) // deathtouch: 1 damage is lethal
            } else {
                needed.min(remaining_damage)
            };
            blocker.damage_marked += assigned;
            remaining_damage -= assigned;

            if blocker.remaining_toughness(blocker_def) <= 0 {
                dead.push(blocker.id);
            }

            // Blocker deals damage back to attacker
            let blocker_power = blocker.effective_power(blocker_def);
            attacker.damage_marked += blocker_power;
        }

        // Trample: excess goes to player
        if has_trample && remaining_damage > 0 {
            damage_to_player = remaining_damage;
        }
    }

    // Check if attacker died
    if attacker.remaining_toughness(attacker_def) <= 0 {
        dead.push(attacker.id);
    }

    (damage_to_player, dead)
}
