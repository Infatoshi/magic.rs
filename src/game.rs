use rand::seq::SliceRandom;
use rand::Rng;

use crate::actions::Action;
use crate::card::{CardDef, CardInstance, EffectId};
use crate::cards;
use crate::mana::ManaPool;
use crate::stack::{GameStack, StackItem};
use crate::types::*;
use crate::zones::PlayerZones;

const STARTING_LIFE: i32 = 20;
const STARTING_HAND_SIZE: usize = 7;
const MAX_TURNS: u32 = 100; // draw if game goes too long

#[derive(Debug, Clone)]
pub struct Player {
    pub life: i32,
    pub zones: PlayerZones,
    pub mana_pool: ManaPool,
    pub lands_played_this_turn: u8,
    pub max_lands_per_turn: u8,
}

impl Player {
    pub fn new() -> Self {
        Self {
            life: STARTING_LIFE,
            zones: PlayerZones::default(),
            mana_pool: ManaPool::default(),
            lands_played_this_turn: 0,
            max_lands_per_turn: 1,
        }
    }
}

/// Result of a completed game.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameResult {
    /// Player 0 wins
    Win(PlayerId),
    /// Draw (e.g., max turns reached)
    Draw,
}

/// The core game state.
#[derive(Debug, Clone)]
pub struct GameState {
    /// Card definitions (shared, immutable)
    pub card_defs: Vec<CardDef>,
    /// All card instances in the game
    pub cards: Vec<CardInstance>,
    /// Two players
    pub players: [Player; 2],
    /// The stack
    pub stack: GameStack,
    /// Whose turn is it (0 or 1)
    pub active_player: PlayerId,
    /// Who has priority right now
    pub priority_player: PlayerId,
    /// Current phase
    pub phase: Phase,
    /// Turn counter
    pub turn: u32,
    /// Is the game over?
    pub game_over: bool,
    /// Result if game is over
    pub result: Option<GameResult>,
    /// Cards declared as attackers this combat
    pub declared_attackers: Vec<CardId>,
    /// Blocker assignments: (blocker_id, attacker_id)
    pub blocker_assignments: Vec<(CardId, CardId)>,
    /// Both players passed priority in succession (stack can resolve)
    pub both_passed: bool,
    /// Track if current priority holder has passed
    pub current_player_passed: bool,
    /// Next unique card id
    next_card_id: u32,
}

impl GameState {
    pub fn new(card_defs: Vec<CardDef>) -> Self {
        Self {
            card_defs,
            cards: Vec::new(),
            players: [Player::new(), Player::new()],
            stack: GameStack::default(),
            active_player: 0,
            priority_player: 0,
            phase: Phase::PrecombatMain,
            turn: 1,
            game_over: false,
            result: None,
            declared_attackers: Vec::new(),
            blocker_assignments: Vec::new(),
            both_passed: false,
            current_player_passed: false,
            next_card_id: 0,
        }
    }

    /// Create a card instance and return its id.
    pub fn create_card(&mut self, def_idx: usize, owner: PlayerId) -> CardId {
        let id = self.next_card_id;
        self.next_card_id += 1;
        let instance = CardInstance::new(id, def_idx, owner);
        self.cards.push(instance);
        id
    }

    /// Get a card instance by id. O(1) -- IDs are sequential indices.
    #[inline(always)]
    pub fn get_card(&self, id: CardId) -> Option<&CardInstance> {
        self.cards.get(id as usize)
    }

    /// Get a mutable card instance by id. O(1).
    #[inline(always)]
    pub fn get_card_mut(&mut self, id: CardId) -> Option<&mut CardInstance> {
        self.cards.get_mut(id as usize)
    }

    /// Get the card definition for a card instance.
    pub fn card_def(&self, id: CardId) -> Option<&CardDef> {
        self.get_card(id).map(|c| &self.card_defs[c.def_idx])
    }

    /// Load decks for both players and set up the game.
    /// Each deck is a list of (card_def_index, count).
    pub fn setup<R: Rng>(&mut self, decks: [&[(usize, u8)]; 2], rng: &mut R) {
        for (player_id, deck) in decks.iter().enumerate() {
            let pid = player_id as PlayerId;
            for &(def_idx, count) in *deck {
                for _ in 0..count {
                    let card_id = self.create_card(def_idx, pid);
                    self.get_card_mut(card_id).unwrap().zone = Zone::Library;
                    self.players[player_id].zones.library.push(card_id);
                }
            }
            // Shuffle library
            self.players[player_id].zones.library.shuffle(rng);

            // Draw opening hand
            for _ in 0..STARTING_HAND_SIZE {
                self.draw_card(pid);
            }
        }
    }

    /// Draw a card for a player. Returns None if library is empty (player loses).
    pub fn draw_card(&mut self, player: PlayerId) -> Option<CardId> {
        let p = &mut self.players[player as usize];
        if let Some(card_id) = p.zones.library.pop() {
            p.zones.hand.push(card_id);
            if let Some(card) = self.get_card_mut(card_id) {
                card.zone = Zone::Hand;
            }
            Some(card_id)
        } else {
            // Deck out -- this player loses
            self.game_over = true;
            self.result = Some(GameResult::Win(1 - player));
            None
        }
    }

    /// Enumerate all legal actions for the current priority player.
    pub fn legal_actions(&self) -> Vec<Action> {
        let mut actions = Vec::new();
        let pid = self.priority_player as usize;
        let player = &self.players[pid];

        match self.phase {
            Phase::DeclareAttackers if self.priority_player == self.active_player => {
                // Can declare untapped, non-summoning-sick creatures as attackers
                for &card_id in &player.zones.battlefield {
                    if let Some(card) = self.get_card(card_id) {
                        let def = &self.card_defs[card.def_idx];
                        if def.card_type == CardType::Creature
                            && !card.tapped
                            && (!card.summoning_sick
                                || def.keywords.contains(&Keyword::Haste))
                            && !self.declared_attackers.contains(&card_id)
                            && !def.keywords.contains(&Keyword::Defender)
                        {
                            actions.push(Action::DeclareAttacker(card_id));
                        }
                    }
                }
                actions.push(Action::ConfirmAttackers);
            }
            Phase::DeclareBlockers if self.priority_player != self.active_player => {
                // Defending player can assign blockers
                let defender = &self.players[self.priority_player as usize];
                for &card_id in &defender.zones.battlefield {
                    if let Some(card) = self.get_card(card_id) {
                        let def = &self.card_defs[card.def_idx];
                        if def.card_type == CardType::Creature
                            && !card.tapped
                            && card.blocking.is_none()
                        {
                            // Can block any attacker (simplified -- ignoring flying/reach for now
                            // in action enumeration, validated at resolution)
                            for &atk_id in &self.declared_attackers {
                                if self.can_block(card_id, atk_id) {
                                    actions.push(Action::DeclareBlocker {
                                        blocker: card_id,
                                        attacker: atk_id,
                                    });
                                }
                            }
                        }
                    }
                }
                actions.push(Action::ConfirmBlockers);
            }
            _ => {
                // Normal priority: can cast spells, play lands, activate abilities
                // Play lands (only during own main phase, stack empty)
                if self.phase.is_main()
                    && self.priority_player == self.active_player
                    && self.stack.is_empty()
                    && player.lands_played_this_turn < player.max_lands_per_turn
                {
                    for &card_id in &player.zones.hand {
                        if let Some(card) = self.get_card(card_id) {
                            if self.card_defs[card.def_idx].card_type == CardType::Land {
                                actions.push(Action::PlayLand(card_id));
                            }
                        }
                    }
                }

                // Cast spells
                for &card_id in &player.zones.hand {
                    if let Some(card) = self.get_card(card_id) {
                        let def = &self.card_defs[card.def_idx];
                        match def.card_type {
                            CardType::Land => {} // handled above
                            CardType::Instant => {
                                // Instants can be cast any time you have priority
                                if player.mana_pool.can_pay(&def.cost) {
                                    // Counterspell requires something on the stack to target
                                    if def.effect == Some(cards::EFFECT_CANCEL) {
                                        if !self.stack.is_empty() {
                                            actions.push(Action::CastSpell(card_id));
                                        }
                                    } else {
                                        actions.push(Action::CastSpell(card_id));
                                    }
                                }
                            }
                            CardType::Creature | CardType::Sorcery | CardType::Enchantment | CardType::Artifact => {
                                // Sorcery-speed: own main phase, stack empty
                                if self.phase.is_main()
                                    && self.priority_player == self.active_player
                                    && self.stack.is_empty()
                                    && player.mana_pool.can_pay(&def.cost)
                                {
                                    actions.push(Action::CastSpell(card_id));
                                }
                            }
                        }
                    }
                }

                // Activate mana abilities (tap lands)
                for &card_id in &player.zones.battlefield {
                    if let Some(card) = self.get_card(card_id) {
                        let def = &self.card_defs[card.def_idx];
                        if def.card_type == CardType::Land && !card.tapped {
                            actions.push(Action::ActivateAbility(card_id));
                        }
                        // Mana dorks (creatures that produce mana)
                        if def.card_type == CardType::Creature
                            && def.produces.is_some()
                            && !card.tapped
                            && !card.summoning_sick
                        {
                            actions.push(Action::ActivateAbility(card_id));
                        }
                    }
                }

                // Always can pass priority
                actions.push(Action::PassPriority);
            }
        }

        actions.push(Action::Concede);
        actions
    }

    /// Check if a creature can legally block another.
    fn can_block(&self, blocker_id: CardId, attacker_id: CardId) -> bool {
        let attacker_def = match self.card_def(attacker_id) {
            Some(d) => d,
            None => return false,
        };
        let blocker_def = match self.card_def(blocker_id) {
            Some(d) => d,
            None => return false,
        };

        // Flying: can only be blocked by flying or reach
        if attacker_def.keywords.contains(&Keyword::Flying) {
            if !blocker_def.keywords.contains(&Keyword::Flying)
                && !blocker_def.keywords.contains(&Keyword::Reach)
            {
                return false;
            }
        }

        // Menace: must be blocked by 2+ creatures (simplified: always allow, check at confirm)
        true
    }

    /// Apply an action from the current priority player.
    pub fn apply_action(&mut self, action: &Action) {
        if self.game_over {
            return;
        }

        let pid = self.priority_player as usize;

        match action {
            Action::PassPriority => {
                if self.current_player_passed {
                    // Both players passed in succession
                    self.both_passed = true;
                    self.current_player_passed = false;
                } else {
                    self.current_player_passed = true;
                    self.priority_player = 1 - self.priority_player;
                }
            }

            Action::PlayLand(card_id) => {
                let card_id = *card_id;
                self.move_card(card_id, Zone::Battlefield);
                self.players[pid].lands_played_this_turn += 1;
                if let Some(card) = self.get_card_mut(card_id) {
                    card.entered_this_turn = true;
                }
                self.current_player_passed = false;
            }

            Action::CastSpell(card_id) => {
                let card_id = *card_id;
                let def_idx = self.get_card(card_id).unwrap().def_idx;
                let def = &self.card_defs[def_idx];
                let cost = def.cost;
                let card_type = def.card_type;
                let effect = def.effect;

                // Pay mana
                self.players[pid].mana_pool.pay(&cost);

                match card_type {
                    CardType::Creature | CardType::Enchantment | CardType::Artifact => {
                        // Permanents always go on the stack, then resolve to battlefield.
                        // Previously only pushed a StackItem when effect.is_some(),
                        // which meant vanilla creatures were stranded in Zone::Stack
                        // and never resolved to the battlefield.
                        self.stack.push(StackItem {
                            source: card_id,
                            controller: self.priority_player,
                            effect: effect.unwrap_or(cards::EFFECT_NONE),
                            targets: Vec::new(),
                        });
                        self.move_card(card_id, Zone::Stack);
                    }
                    CardType::Instant | CardType::Sorcery => {
                        // Goes on stack
                        self.move_card(card_id, Zone::Stack);
                        if let Some(effect_id) = effect {
                            self.stack.push(StackItem {
                                source: card_id,
                                controller: self.priority_player,
                                effect: effect_id,
                                targets: Vec::new(), // TODO: target selection
                            });
                        }
                    }
                    _ => {}
                }
                self.current_player_passed = false;
                self.both_passed = false;
            }

            Action::ActivateAbility(card_id) => {
                let card_id = *card_id;
                if let Some(card) = self.get_card(card_id) {
                    let def = &self.card_defs[card.def_idx];
                    if let Some(color) = def.produces {
                        // Mana ability: tap and add mana
                        let controller = card.controller as usize;
                        if let Some(card) = self.get_card_mut(card_id) {
                            card.tapped = true;
                        }
                        self.players[controller].mana_pool.add(color, 1);
                    }
                }
                // Mana abilities don't use the stack and don't affect priority passing
            }

            Action::DeclareAttacker(card_id) => {
                let card_id = *card_id;
                self.declared_attackers.push(card_id);
                // Tap attacker (unless vigilance)
                if let Some(card) = self.get_card(card_id) {
                    let has_vigilance = self.card_defs[card.def_idx]
                        .keywords
                        .contains(&Keyword::Vigilance);
                    if !has_vigilance {
                        if let Some(card) = self.get_card_mut(card_id) {
                            card.tapped = true;
                            card.attacking = true;
                        }
                    } else if let Some(card) = self.get_card_mut(card_id) {
                        card.attacking = true;
                    }
                }
            }

            Action::ConfirmAttackers => {
                // Move to declare blockers, give priority to defending player
                self.phase = Phase::DeclareBlockers;
                self.priority_player = 1 - self.active_player;
                self.current_player_passed = false;
            }

            Action::DeclareBlocker { blocker, attacker } => {
                let blocker = *blocker;
                let attacker = *attacker;
                self.blocker_assignments.push((blocker, attacker));
                if let Some(card) = self.get_card_mut(blocker) {
                    card.blocking = Some(attacker);
                }
            }

            Action::ConfirmBlockers => {
                // Resolve combat damage
                self.resolve_combat();
                self.phase = Phase::EndCombat;
                self.priority_player = self.active_player;
                self.current_player_passed = false;
            }

            Action::ChooseTarget(_target) => {
                // TODO: target selection for spells
            }

            Action::Concede => {
                self.game_over = true;
                self.result = Some(GameResult::Win(1 - self.priority_player));
            }
        }
    }

    /// Resolve combat damage.
    fn resolve_combat(&mut self) {
        let defending_player = 1 - self.active_player;
        let mut total_damage_to_defender: i32 = 0;
        let mut dead_cards: Vec<CardId> = Vec::new();

        for &atk_id in &self.declared_attackers.clone() {
            // Find blockers for this attacker
            let blockers: Vec<CardId> = self
                .blocker_assignments
                .iter()
                .filter(|(_, a)| *a == atk_id)
                .map(|(b, _)| *b)
                .collect();

            if let Some(attacker) = self.get_card(atk_id) {
                let atk_def = &self.card_defs[attacker.def_idx];
                let atk_power = attacker.effective_power(atk_def);

                if blockers.is_empty() {
                    // Unblocked: damage to player
                    total_damage_to_defender += atk_power as i32;
                } else {
                    // Blocked: exchange damage
                    let has_trample = atk_def.keywords.contains(&Keyword::Trample);
                    let has_deathtouch = atk_def.keywords.contains(&Keyword::Deathtouch);
                    let mut remaining_atk_damage = atk_power;

                    for &blocker_id in &blockers {
                        if let Some(blocker) = self.get_card(blocker_id) {
                            let blk_def = &self.card_defs[blocker.def_idx];
                            let blk_toughness = blocker.effective_toughness(blk_def);
                            let blk_power = blocker.effective_power(blk_def);

                            // Attacker damages blocker
                            let dmg_to_blocker = if has_deathtouch {
                                1.min(remaining_atk_damage)
                            } else {
                                blk_toughness.min(remaining_atk_damage)
                            };
                            remaining_atk_damage -= dmg_to_blocker;

                            // Check if blocker dies
                            if dmg_to_blocker >= blk_toughness {
                                dead_cards.push(blocker_id);
                            }

                            // Blocker damages attacker
                            if let Some(atk_card) = self.get_card_mut(atk_id) {
                                atk_card.damage_marked += blk_power;
                            }
                        }
                    }

                    // Trample: excess to player
                    if has_trample && remaining_atk_damage > 0 {
                        total_damage_to_defender += remaining_atk_damage as i32;
                    }

                    // Check if attacker dies
                    if let Some(atk_card) = self.get_card(atk_id) {
                        let atk_def = &self.card_defs[atk_card.def_idx];
                        if atk_card.damage_marked >= atk_card.effective_toughness(atk_def) {
                            dead_cards.push(atk_id);
                        }
                    }
                }
            }
        }

        // Apply damage to defending player
        self.players[defending_player as usize].life -= total_damage_to_defender;

        // Move dead creatures to graveyard
        for card_id in dead_cards {
            self.move_card(card_id, Zone::Graveyard);
        }

        // Check for player death
        self.check_state_based_actions();

        // Clean up combat state
        self.declared_attackers.clear();
        self.blocker_assignments.clear();
        for card in &mut self.cards {
            card.attacking = false;
            card.blocking = None;
            card.damage_marked = 0;
        }
    }

    /// Resolve the top item on the stack.
    fn resolve_top_of_stack(&mut self) {
        if let Some(item) = self.stack.pop() {
            let source = item.source;
            if let Some(card) = self.get_card(source) {
                let def_idx = card.def_idx;
                let card_type = self.card_defs[def_idx].card_type;

                match card_type {
                    CardType::Creature | CardType::Enchantment | CardType::Artifact => {
                        // Permanent: resolve to battlefield
                        self.move_card(source, Zone::Battlefield);
                        if let Some(card) = self.get_card_mut(source) {
                            card.summoning_sick = true;
                            card.entered_this_turn = true;
                        }
                    }
                    CardType::Instant | CardType::Sorcery => {
                        // Resolve effect, then move to graveyard
                        if let Some(effect_id) = self.card_defs[def_idx].effect {
                            self.resolve_effect(effect_id, &item);
                        }
                        self.move_card(source, Zone::Graveyard);
                    }
                    _ => {}
                }
            }
        }
    }

    /// Resolve a spell effect.
    fn resolve_effect(&mut self, effect_id: EffectId, item: &StackItem) {
        match effect_id {
            cards::EFFECT_LIGHTNING_BOLT => {
                // Deal 3 damage to target creature or player
                if let Some(&target) = item.targets.first() {
                    if let Some(card) = self.get_card_mut(target) {
                        card.damage_marked += 3;
                    }
                } else {
                    // No target specified -- deal to opponent
                    let opponent = 1 - item.controller;
                    self.players[opponent as usize].life -= 3;
                }
            }
            cards::EFFECT_SHOCK => {
                if let Some(&target) = item.targets.first() {
                    if let Some(card) = self.get_card_mut(target) {
                        card.damage_marked += 2;
                    }
                } else {
                    let opponent = 1 - item.controller;
                    self.players[opponent as usize].life -= 2;
                }
            }
            cards::EFFECT_GIANT_GROWTH => {
                // +3/+3 until end of turn (simplified: just add counters that get removed)
                if let Some(&target) = item.targets.first() {
                    if let Some(card) = self.get_card_mut(target) {
                        card.p1p1_counters += 3; // TODO: temporary buff, not counters
                    }
                }
            }
            cards::EFFECT_CANCEL => {
                // Counter target spell -- pop the next item off the stack and graveyard it
                if let Some(countered) = self.stack.pop() {
                    self.move_card(countered.source, Zone::Graveyard);
                }
            }
            _ => {} // Unknown effect
        }
    }

    /// Move a card to a new zone, updating all bookkeeping.
    pub fn move_card(&mut self, card_id: CardId, to: Zone) {
        // Get owner/controller/current zone before mutating
        let (owner, controller, from) = match self.get_card(card_id) {
            Some(card) => (card.owner as usize, card.controller as usize, card.zone),
            None => return,
        };

        // Remove from current zone (targeted, not blind search)
        self.players[owner].zones.remove_from(from, card_id);
        if controller != owner {
            self.players[controller].zones.remove_from(from, card_id);
        }

        // Add to new zone
        if let Some(card) = self.get_card_mut(card_id) {
            let owner = card.owner as usize;
            card.zone = to;
            match to {
                Zone::Library => self.players[owner].zones.library.push(card_id),
                Zone::Hand => self.players[owner].zones.hand.push(card_id),
                Zone::Battlefield => {
                    let controller = card.controller as usize;
                    self.players[controller].zones.battlefield.push(card_id);
                }
                Zone::Graveyard => self.players[owner].zones.graveyard.push(card_id),
                Zone::Exile => self.players[owner].zones.exile.push(card_id),
                Zone::Stack => {} // stack is tracked separately
            }
        }
    }

    /// Check and apply state-based actions (player at 0 life, creature with lethal damage, etc.)
    pub fn check_state_based_actions(&mut self) {
        // Check for player death
        for i in 0..2 {
            if self.players[i].life <= 0 {
                self.game_over = true;
                self.result = Some(GameResult::Win(1 - i as PlayerId));
                return;
            }
        }

        // Check for creatures with lethal damage
        let mut to_graveyard = Vec::new();
        for card in &self.cards {
            if card.zone == Zone::Battlefield {
                let def = &self.card_defs[card.def_idx];
                if def.card_type == CardType::Creature
                    && card.remaining_toughness(def) <= 0
                {
                    to_graveyard.push(card.id);
                }
            }
        }
        for card_id in to_graveyard {
            self.move_card(card_id, Zone::Graveyard);
        }
    }

    /// Advance the game by processing phase transitions and stack resolution.
    /// Call this after both players have passed priority.
    pub fn advance(&mut self) {
        if self.game_over {
            return;
        }

        if self.both_passed {
            self.both_passed = false;

            if !self.stack.is_empty() {
                // Resolve top of stack
                self.resolve_top_of_stack();
                self.check_state_based_actions();
                // Active player gets priority again
                self.priority_player = self.active_player;
            } else {
                // Stack empty, both passed: advance phase
                self.advance_phase();
            }
        }
    }

    /// Check if the current priority player has no real choice and must take a
    /// forced action (PassPriority / ConfirmAttackers / ConfirmBlockers).
    /// Returns None when the agent has a meaningful decision to make.
    pub fn get_forced_action(&self) -> Option<Action> {
        if self.game_over {
            return None;
        }

        match self.phase {
            Phase::DeclareAttackers if self.priority_player == self.active_player => {
                // Check if any creature can still be declared as attacker
                let pid = self.priority_player as usize;
                for &cid in &self.players[pid].zones.battlefield {
                    let card = &self.cards[cid as usize];
                    let def = &self.card_defs[card.def_idx];
                    if def.card_type == CardType::Creature
                        && !card.tapped
                        && (!card.summoning_sick || def.keywords.contains(&Keyword::Haste))
                        && !self.declared_attackers.contains(&cid)
                        && !def.keywords.contains(&Keyword::Defender)
                    {
                        return None; // real attacker choice exists
                    }
                }
                // No more creatures to add -- auto-confirm
                Some(Action::ConfirmAttackers)
            }
            Phase::DeclareBlockers if self.priority_player != self.active_player => {
                let pid = self.priority_player as usize;
                for &cid in &self.players[pid].zones.battlefield {
                    let card = &self.cards[cid as usize];
                    let def = &self.card_defs[card.def_idx];
                    if def.card_type == CardType::Creature
                        && !card.tapped
                        && card.blocking.is_none()
                    {
                        for &atk_id in &self.declared_attackers {
                            if self.can_block(cid, atk_id) {
                                return None; // real blocker choice exists
                            }
                        }
                    }
                }
                Some(Action::ConfirmBlockers)
            }
            _ => {
                // Normal priority: check if any land/spell/ability is available
                let pid = self.priority_player as usize;
                let player = &self.players[pid];

                // Lands
                if self.phase.is_main()
                    && self.priority_player == self.active_player
                    && self.stack.is_empty()
                    && player.lands_played_this_turn < player.max_lands_per_turn
                {
                    for &cid in &player.zones.hand {
                        if self.card_defs[self.cards[cid as usize].def_idx].card_type
                            == CardType::Land
                        {
                            return None;
                        }
                    }
                }

                // Spells
                for &cid in &player.zones.hand {
                    let card = &self.cards[cid as usize];
                    let def = &self.card_defs[card.def_idx];
                    match def.card_type {
                        CardType::Land => {}
                        CardType::Instant => {
                            if player.mana_pool.can_pay(&def.cost) {
                                if def.effect == Some(cards::EFFECT_CANCEL) {
                                    if !self.stack.is_empty() {
                                        return None;
                                    }
                                } else {
                                    return None;
                                }
                            }
                        }
                        _ => {
                            if self.phase.is_main()
                                && self.priority_player == self.active_player
                                && self.stack.is_empty()
                                && player.mana_pool.can_pay(&def.cost)
                            {
                                return None;
                            }
                        }
                    }
                }

                // Abilities (tap lands/dorks)
                for &cid in &player.zones.battlefield {
                    let card = &self.cards[cid as usize];
                    let def = &self.card_defs[card.def_idx];
                    if def.card_type == CardType::Land && !card.tapped {
                        return None;
                    }
                    if def.card_type == CardType::Creature
                        && def.produces.is_some()
                        && !card.tapped
                        && !card.summoning_sick
                    {
                        return None;
                    }
                }

                Some(Action::PassPriority)
            }
        }
    }

    /// Move to the next phase, handling turn-based actions.
    fn advance_phase(&mut self) {
        let next = self.phase.next();

        match next {
            Phase::Untap => {
                // New turn
                self.active_player = 1 - self.active_player;
                self.turn += 1;

                if self.turn > MAX_TURNS {
                    self.game_over = true;
                    self.result = Some(GameResult::Draw);
                    return;
                }

                // Untap all permanents
                let pid = self.active_player as usize;
                let bf: Vec<CardId> = self.players[pid].zones.battlefield.clone();
                for card_id in bf {
                    if let Some(card) = self.get_card_mut(card_id) {
                        card.tapped = false;
                        card.summoning_sick = false;
                        card.entered_this_turn = false;
                    }
                }
                self.players[pid].lands_played_this_turn = 0;
                self.players[pid].mana_pool.clear();

                // Untap has no priority -- skip to draw
                self.phase = Phase::Upkeep;
                // Auto-skip upkeep (no triggered abilities yet)
                self.phase = Phase::Draw;
                self.draw_card(self.active_player);
                if self.game_over {
                    return;
                }
                // Auto-skip draw step priority, go to main
                self.phase = Phase::PrecombatMain;
                self.priority_player = self.active_player;
            }
            Phase::Draw => {
                self.phase = Phase::Draw;
                self.draw_card(self.active_player);
                if self.game_over {
                    return;
                }
                // Auto-skip to main
                self.phase = Phase::PrecombatMain;
                self.priority_player = self.active_player;
            }
            Phase::BeginCombat => {
                // Auto-skip to declare attackers
                self.phase = Phase::DeclareAttackers;
                self.priority_player = self.active_player;
                self.declared_attackers.clear();
                self.blocker_assignments.clear();
            }
            Phase::DeclareAttackers => {
                self.phase = Phase::DeclareAttackers;
                self.priority_player = self.active_player;
                self.declared_attackers.clear();
                self.blocker_assignments.clear();
            }
            Phase::EndCombat => {
                // Auto-skip to postcombat main
                self.phase = Phase::PostcombatMain;
                self.priority_player = self.active_player;
            }
            Phase::EndStep => {
                // Auto-skip end step (no triggered abilities yet)
                self.phase = Phase::Cleanup;
                // Cleanup
                for card in &mut self.cards {
                    card.damage_marked = 0;
                }
                for player in &mut self.players {
                    player.mana_pool.clear();
                }
                // Recurse into next turn
                self.phase = Phase::Cleanup;
                self.advance_phase();
                return;
            }
            Phase::Cleanup => {
                for card in &mut self.cards {
                    card.damage_marked = 0;
                }
                for player in &mut self.players {
                    player.mana_pool.clear();
                }
                self.phase = Phase::Cleanup;
                self.advance_phase();
                return;
            }
            _ => {
                self.phase = next;
                self.priority_player = self.active_player;
            }
        }

        self.current_player_passed = false;
    }
}
