//! Gym-style environment interface for RL agents.
//!
//! Usage:
//!   let mut env = MtgEnv::new(deck_a, deck_b, seed);
//!   let obs = env.reset();
//!   loop {
//!       let legal = env.legal_actions();
//!       let action = agent.choose(&obs, &legal);
//!       let step = env.step(action);
//!       if step.done { break; }
//!       obs = step.obs;
//!   }

use rand::rngs::StdRng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use crate::actions::Action;
use crate::card::CardDef;
use crate::game::{GameResult, GameState};
use crate::types::*;

/// Observation: what the current player can see.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Observation {
    /// Current player (whose turn to act)
    pub current_player: PlayerId,
    /// Life totals [player0, player1]
    pub life: [i32; 2],
    /// Number of cards in each player's hand
    pub hand_sizes: [usize; 2],
    /// Cards in current player's hand (card def indices)
    pub my_hand: Vec<usize>,
    /// Battlefield: (card_def_idx, controller, tapped, power, toughness) for each permanent
    pub battlefield: Vec<PermanentObs>,
    /// Current phase
    pub phase: Phase,
    /// Turn number
    pub turn: u32,
    /// Mana available (current player's pool)
    pub mana_available: [u8; 6], // W, U, B, R, G, C
    /// Number of cards in each player's library
    pub library_sizes: [usize; 2],
    /// Graveyard card def indices for each player
    pub graveyards: [Vec<usize>; 2],
    /// Currently declared attackers (card def indices)
    pub attackers: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PermanentObs {
    pub card_def_idx: usize,
    pub controller: PlayerId,
    pub tapped: bool,
    pub power: i16,
    pub toughness: i16,
    pub damage: i16,
    pub summoning_sick: bool,
    pub attacking: bool,
}

/// Result of a step.
#[derive(Debug, Clone)]
pub struct StepResult {
    pub obs: Observation,
    pub reward: [f32; 2], // reward for player 0 and player 1
    pub done: bool,
    pub legal_actions: Vec<Action>,
    pub info: StepInfo,
}

#[derive(Debug, Clone, Default)]
pub struct StepInfo {
    pub turn: u32,
    pub phase: Option<Phase>,
    pub result: Option<GameResult>,
}

/// The gym-style MTG environment.
pub struct MtgEnv {
    pub game: GameState,
    rng: StdRng,
    deck_a: Vec<(usize, u8)>,
    deck_b: Vec<(usize, u8)>,
    seed: u64,
}

impl MtgEnv {
    pub fn new(
        card_defs: Vec<CardDef>,
        deck_a: Vec<(usize, u8)>,
        deck_b: Vec<(usize, u8)>,
        seed: u64,
    ) -> Self {
        let rng = StdRng::seed_from_u64(seed);
        let game = GameState::new(card_defs);
        Self {
            game,
            rng,
            deck_a,
            deck_b,
            seed,
        }
    }

    /// Reset the environment. Returns the initial observation.
    pub fn reset(&mut self) -> Observation {
        self.rng = StdRng::seed_from_u64(self.seed);
        let defs = self.game.card_defs.clone();
        self.game = GameState::new(defs);

        let da = self.deck_a.clone();
        let db = self.deck_b.clone();
        self.game.setup([&da, &db], &mut self.rng);

        self.observe()
    }

    /// Reset with a new seed.
    pub fn reset_with_seed(&mut self, seed: u64) -> Observation {
        self.seed = seed;
        self.reset()
    }

    /// Minimal step: apply action, advance, auto-pass forced actions.
    /// No Observation or legal_actions built -- use for the hot path.
    pub fn step_raw(&mut self, action: Action) -> (bool, Option<GameResult>) {
        self.game.apply_action(&action);
        self.game.advance();
        self.game.check_state_based_actions();

        // Auto-skip forced actions (PassPriority, ConfirmAttackers/Blockers)
        let mut safety = 0u32;
        while !self.game.game_over && safety < 200 {
            match self.game.get_forced_action() {
                Some(forced) => {
                    self.game.apply_action(&forced);
                    self.game.advance();
                    self.game.check_state_based_actions();
                    safety += 1;
                }
                None => break,
            }
        }

        (self.game.game_over, self.game.result)
    }

    /// Reset without building an Observation.
    pub fn reset_raw(&mut self) {
        self.rng = StdRng::seed_from_u64(self.seed);
        let defs = self.game.card_defs.clone();
        self.game = GameState::new(defs);

        let da = self.deck_a.clone();
        let db = self.deck_b.clone();
        self.game.setup([&da, &db], &mut self.rng);
    }

    /// Reset with a new seed, no Observation.
    pub fn reset_with_seed_raw(&mut self, seed: u64) {
        self.seed = seed;
        self.reset_raw();
    }

    /// Take an action. Returns the step result.
    pub fn step(&mut self, action: Action) -> StepResult {
        self.game.apply_action(&action);

        // After action, check if we need to advance
        // (both passed priority, or phase transition)
        self.game.advance();

        // Check state-based actions
        self.game.check_state_based_actions();

        let done = self.game.game_over;
        let reward = match self.game.result {
            Some(GameResult::Win(0)) => [1.0, -1.0],
            Some(GameResult::Win(1)) => [-1.0, 1.0],
            Some(GameResult::Draw) => [0.0, 0.0],
            Some(GameResult::Win(_)) => [0.0, 0.0],
            None => [0.0, 0.0],
        };

        let obs = self.observe();
        let legal_actions = if done {
            Vec::new()
        } else {
            self.game.legal_actions()
        };

        StepResult {
            obs,
            reward,
            done,
            legal_actions,
            info: StepInfo {
                turn: self.game.turn,
                phase: Some(self.game.phase),
                result: self.game.result,
            },
        }
    }

    /// Get legal actions for the current player.
    pub fn legal_actions(&self) -> Vec<Action> {
        self.game.legal_actions()
    }

    /// Which player has priority (needs to act)?
    pub fn current_player(&self) -> PlayerId {
        self.game.priority_player
    }

    /// Build an observation from the current game state.
    pub fn observe(&self) -> Observation {
        let g = &self.game;
        let pid = g.priority_player as usize;

        // Current player's hand
        let my_hand: Vec<usize> = g.players[pid]
            .zones
            .hand
            .iter()
            .filter_map(|&id| g.get_card(id).map(|c| c.def_idx))
            .collect();

        // Battlefield (all permanents -- public information)
        let mut battlefield = Vec::new();
        for p in 0..2 {
            for &card_id in &g.players[p].zones.battlefield {
                if let Some(card) = g.get_card(card_id) {
                    let def = &g.card_defs[card.def_idx];
                    battlefield.push(PermanentObs {
                        card_def_idx: card.def_idx,
                        controller: card.controller,
                        tapped: card.tapped,
                        power: card.effective_power(def),
                        toughness: card.effective_toughness(def),
                        damage: card.damage_marked,
                        summoning_sick: card.summoning_sick,
                        attacking: card.attacking,
                    });
                }
            }
        }

        // Graveyards (public)
        let graveyards = [
            g.players[0]
                .zones
                .graveyard
                .iter()
                .filter_map(|&id| g.get_card(id).map(|c| c.def_idx))
                .collect(),
            g.players[1]
                .zones
                .graveyard
                .iter()
                .filter_map(|&id| g.get_card(id).map(|c| c.def_idx))
                .collect(),
        ];

        // Attackers
        let attackers = g
            .declared_attackers
            .iter()
            .filter_map(|&id| g.get_card(id).map(|c| c.def_idx))
            .collect();

        let mp = &g.players[pid].mana_pool;

        Observation {
            current_player: g.priority_player,
            life: [g.players[0].life, g.players[1].life],
            hand_sizes: [g.players[0].zones.hand.len(), g.players[1].zones.hand.len()],
            my_hand,
            battlefield,
            phase: g.phase,
            turn: g.turn,
            mana_available: [mp.white, mp.blue, mp.black, mp.red, mp.green, mp.colorless],
            library_sizes: [
                g.players[0].zones.library.len(),
                g.players[1].zones.library.len(),
            ],
            graveyards,
            attackers,
        }
    }
}
