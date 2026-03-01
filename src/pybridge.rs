use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::actions::Action;
use crate::card::CardDef;
use crate::cards;
use crate::dsl;
use crate::env::MtgEnv;
use crate::game::GameResult;
use crate::types::*;

// Flat observation layout:
// [0..2]   life_me, life_opp                          2
// [2..4]   hand_size_me, hand_size_opp               2
// [4..6]   library_size_me, library_size_opp         2
// [6..12]  mana available (W,U,B,R,G,C)              6
// [12..24] phase one-hot (12 phases)                  12
// [24]     current_player                             1
// [25]     turn number (normalized /100)              1
// [26]     lands_played_this_turn                     1
// [27..30] my_battlefield: num_creatures, total_power, total_toughness  3
// [30..32] opp_battlefield: num_creatures, total_power                  2
// [32]     stack item count (/5)                                        1
// [33]     my flying creature count (/10)                               1
// [34]     opp flying creature count (/10)                              1
// [35]     opp total toughness (/20)                                    1
// Total: 36
const OBS_DIM: usize = 36;
const MAX_ACTIONS: usize = 64;
const ACTION_FEAT_DIM: usize = 5; // [type, power/10, toughness/10, cmc/5, has_flying]

/// Encode observation directly into a pre-zeroed output slice. No heap allocation.
fn encode_obs_into(g: &crate::game::GameState, obs: &mut [f32; OBS_DIM]) {
    let pid = g.priority_player as usize;
    let oid = 1 - pid;

    obs[0] = g.players[pid].life as f32 / 20.0;
    obs[1] = g.players[oid].life as f32 / 20.0;
    obs[2] = g.players[pid].zones.hand.len() as f32 / 7.0;
    obs[3] = g.players[oid].zones.hand.len() as f32 / 7.0;
    obs[4] = g.players[pid].zones.library.len() as f32 / 50.0;
    obs[5] = g.players[oid].zones.library.len() as f32 / 50.0;

    let mp = &g.players[pid].mana_pool;
    obs[6] = mp.white as f32;
    obs[7] = mp.blue as f32;
    obs[8] = mp.black as f32;
    obs[9] = mp.red as f32;
    obs[10] = mp.green as f32;
    obs[11] = mp.colorless as f32;

    let phase_idx = match g.phase {
        Phase::Untap => 0,
        Phase::Upkeep => 1,
        Phase::Draw => 2,
        Phase::PrecombatMain => 3,
        Phase::BeginCombat => 4,
        Phase::DeclareAttackers => 5,
        Phase::DeclareBlockers => 6,
        Phase::CombatDamage => 7,
        Phase::EndCombat => 8,
        Phase::PostcombatMain => 9,
        Phase::EndStep => 10,
        Phase::Cleanup => 11,
    };
    // Zero the phase one-hot region (may have stale data from previous use)
    obs[12..24].fill(0.0);
    obs[12 + phase_idx] = 1.0;

    obs[24] = g.priority_player as f32;
    obs[25] = g.turn as f32 / 100.0;
    obs[26] = g.players[pid].lands_played_this_turn as f32;

    let mut my_creatures = 0.0f32;
    let mut my_power = 0.0f32;
    let mut my_toughness = 0.0f32;
    let mut my_flying = 0.0f32;
    for &cid in &g.players[pid].zones.battlefield {
        let card = &g.cards[cid as usize];
        let def = &g.card_defs[card.def_idx];
        if def.card_type == CardType::Creature {
            my_creatures += 1.0;
            my_power += card.effective_power(def) as f32;
            my_toughness += card.effective_toughness(def) as f32;
            if def.keywords.contains(&Keyword::Flying) {
                my_flying += 1.0;
            }
        }
    }
    obs[27] = my_creatures / 10.0;
    obs[28] = my_power / 20.0;
    obs[29] = my_toughness / 20.0;

    let mut opp_creatures = 0.0f32;
    let mut opp_power = 0.0f32;
    let mut opp_toughness = 0.0f32;
    let mut opp_flying = 0.0f32;
    for &cid in &g.players[oid].zones.battlefield {
        let card = &g.cards[cid as usize];
        let def = &g.card_defs[card.def_idx];
        if def.card_type == CardType::Creature {
            opp_creatures += 1.0;
            opp_power += card.effective_power(def) as f32;
            opp_toughness += card.effective_toughness(def) as f32;
            if def.keywords.contains(&Keyword::Flying) {
                opp_flying += 1.0;
            }
        }
    }
    obs[30] = opp_creatures / 10.0;
    obs[31] = opp_power / 20.0;
    obs[32] = g.stack.len() as f32 / 5.0;
    obs[33] = my_flying / 10.0;
    obs[34] = opp_flying / 10.0;
    obs[35] = opp_toughness / 20.0;
}

/// Legacy wrapper for code paths that still need a Vec.
fn encode_obs_flat(env: &MtgEnv) -> Vec<f32> {
    let mut obs = [0.0f32; OBS_DIM];
    encode_obs_into(&env.game, &mut obs);
    obs.to_vec()
}

// Action type encoding:
// 0 = padding (no action)
// 1 = PassPriority
// 2 = PlayLand
// 3 = CastCreature
// 4 = CastSpell (instant/sorcery/other)
// 5 = ActivateAbility (mana)
// 6 = DeclareAttacker
// 7 = DeclareBlocker
// 8 = ConfirmAttackers
// 9 = ConfirmBlockers
// 10 = ChooseTarget
// 11 = Concede
/// Encode action features directly into a pre-zeroed output slice. No heap allocation.
const AD_STRIDE: usize = MAX_ACTIONS * ACTION_FEAT_DIM;

fn encode_action_data_into(
    legal: &[Action],
    valid_count: usize,
    g: &crate::game::GameState,
    data: &mut [f32; AD_STRIDE],
) {
    for i in 0..valid_count.min(MAX_ACTIONS) {
        let base = i * ACTION_FEAT_DIM;
        match &legal[i] {
            Action::PassPriority => {
                data[base] = 1.0;
            }
            Action::PlayLand(_) => {
                data[base] = 2.0;
            }
            Action::CastSpell(cid) => {
                let card = &g.cards[*cid as usize];
                let def = &g.card_defs[card.def_idx];
                match def.card_type {
                    CardType::Creature => {
                        data[base] = 3.0;
                        data[base + 1] = def.power.unwrap_or(0) as f32 / 10.0;
                        data[base + 2] = def.toughness.unwrap_or(0) as f32 / 10.0;
                        if def.keywords.contains(&Keyword::Flying) {
                            data[base + 4] = 1.0;
                        }
                    }
                    _ => {
                        data[base] = 4.0;
                    }
                }
                data[base + 3] = def.cost.cmc() as f32 / 5.0;
            }
            Action::ActivateAbility(_) => {
                data[base] = 5.0;
            }
            Action::DeclareAttacker(cid) => {
                data[base] = 6.0;
                let card = &g.cards[*cid as usize];
                let def = &g.card_defs[card.def_idx];
                data[base + 1] = card.effective_power(def) as f32 / 10.0;
                data[base + 2] = card.effective_toughness(def) as f32 / 10.0;
                if def.keywords.contains(&Keyword::Flying) {
                    data[base + 4] = 1.0;
                }
            }
            Action::DeclareBlocker { blocker, .. } => {
                data[base] = 7.0;
                let card = &g.cards[*blocker as usize];
                let def = &g.card_defs[card.def_idx];
                data[base + 1] = card.effective_power(def) as f32 / 10.0;
                data[base + 2] = card.effective_toughness(def) as f32 / 10.0;
                if def.keywords.contains(&Keyword::Flying) {
                    data[base + 4] = 1.0;
                }
            }
            Action::ConfirmAttackers => {
                data[base] = 8.0;
            }
            Action::ConfirmBlockers => {
                data[base] = 9.0;
            }
            Action::ChooseTarget(_) => {
                data[base] = 10.0;
            }
            Action::Concede => {
                data[base] = 11.0;
            }
        }
    }
}

/// Resolve card pool and deck from optional data_dir/deck_name.
/// Falls back to hardcoded pool + default Izzet deck.
fn resolve_pool_and_deck(
    data_dir: Option<&str>,
    deck_name: Option<&str>,
) -> PyResult<(Vec<CardDef>, Vec<(usize, u8)>)> {
    match data_dir {
        Some(dir) => {
            let dir = std::path::Path::new(dir);
            let pool = dsl::load_card_pool(dir).map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("card pool load error: {}", e))
            })?;
            let deck_name = deck_name.unwrap_or("Izzet Aggro");
            let deck_list = dsl::load_named_deck(dir, deck_name, &pool).map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("deck load error: {}", e))
            })?;
            Ok((pool, deck_list.cards))
        }
        None => {
            let pool = cards::card_pool();
            let deck = default_deck(&pool);
            Ok((pool, deck))
        }
    }
}

fn default_deck(card_defs: &[CardDef]) -> Vec<(usize, u8)> {
    let mountain = cards::find_card(card_defs, "Mountain").unwrap();
    let island = cards::find_card(card_defs, "Island").unwrap();
    let goblin_guide = cards::find_card(card_defs, "Goblin Guide").unwrap();
    let swiftspear = cards::find_card(card_defs, "Monastery Swiftspear").unwrap();
    let raging_goblin = cards::find_card(card_defs, "Raging Goblin").unwrap();
    let piker = cards::find_card(card_defs, "Goblin Piker").unwrap();
    let ember = cards::find_card(card_defs, "Ember Hauler").unwrap();
    let bolt = cards::find_card(card_defs, "Lightning Bolt").unwrap();
    let shock = cards::find_card(card_defs, "Shock").unwrap();
    let wind_drake = cards::find_card(card_defs, "Wind Drake").unwrap();
    let spiketail = cards::find_card(card_defs, "Spiketail Hatchling").unwrap();
    let counterspell = cards::find_card(card_defs, "Counterspell").unwrap();

    // Izzet (red-blue) deck: 60 cards
    // 22 lands: 12 Mountain, 10 Island
    // 12 red hasty creatures: 4 Goblin Guide, 4 Swiftspear, 4 Raging Goblin
    //  8 blue flyers: 4 Wind Drake, 4 Spiketail Hatchling
    //  8 burn: 4 Lightning Bolt, 4 Shock
    //  4 counters: 4 Counterspell
    //  6 filler: 3 Goblin Piker, 3 Ember Hauler
    vec![
        (mountain, 12),
        (island, 10),
        (goblin_guide, 4),
        (swiftspear, 4),
        (raging_goblin, 4),
        (wind_drake, 4),
        (spiketail, 4),
        (bolt, 4),
        (shock, 4),
        (counterspell, 4),
        (piker, 3),
        (ember, 3),
    ]
}

// ---------------------------------------------------------------------------
// Single env (unchanged)
// ---------------------------------------------------------------------------

#[pyclass]
pub struct PyMtgEnv {
    env: MtgEnv,
}

#[pymethods]
impl PyMtgEnv {
    #[new]
    #[pyo3(signature = (seed=None, data_dir=None, deck_name=None))]
    fn new(seed: Option<u64>, data_dir: Option<&str>, deck_name: Option<&str>) -> PyResult<Self> {
        let (card_defs, deck) = resolve_pool_and_deck(data_dir, deck_name)?;
        let s = seed.unwrap_or_else(|| rand::thread_rng().gen());
        let env = MtgEnv::new(card_defs, deck.clone(), deck, s);
        Ok(Self { env })
    }

    fn reset(&mut self, py: Python<'_>) -> PyResult<PyObject> {
        let obs = self.env.reset();
        obs_to_dict(py, &obs)
    }

    fn reset_with_seed(&mut self, py: Python<'_>, seed: u64) -> PyResult<PyObject> {
        let obs = self.env.reset_with_seed(seed);
        obs_to_dict(py, &obs)
    }

    fn legal_actions(&self) -> Vec<(usize, String)> {
        self.env
            .legal_actions()
            .iter()
            .enumerate()
            .map(|(i, a)| (i, format!("{:?}", a)))
            .collect()
    }

    fn num_legal_actions(&self) -> usize {
        self.env.legal_actions().len()
    }

    fn step(
        &mut self,
        py: Python<'_>,
        action_idx: usize,
    ) -> PyResult<(PyObject, [f32; 2], bool, PyObject)> {
        let legal = self.env.legal_actions();
        if action_idx >= legal.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "action_idx {} out of range ({})",
                action_idx,
                legal.len()
            )));
        }
        let action = legal[action_idx].clone();
        let result = self.env.step(action);

        let obs = obs_to_dict(py, &result.obs)?;
        let info = PyDict::new_bound(py);
        info.set_item("turn", result.info.turn)?;
        info.set_item("phase", result.info.phase.map(|p| format!("{:?}", p)))?;
        info.set_item(
            "result",
            result.info.result.map(|r| match r {
                GameResult::Win(p) => format!("Player {} wins", p),
                GameResult::Draw => "Draw".to_string(),
            }),
        )?;

        Ok((obs, result.reward, result.done, info.into()))
    }

    fn current_player(&self) -> u8 {
        self.env.current_player()
    }

    #[staticmethod]
    #[pyo3(signature = (num_games, seed=42))]
    fn benchmark(py: Python<'_>, num_games: u32, seed: u64) -> PyResult<PyObject> {
        let card_defs = cards::card_pool();
        let deck = default_deck(&card_defs);

        let mut rng = StdRng::seed_from_u64(seed);
        let mut p0_wins = 0u32;
        let mut p1_wins = 0u32;
        let mut draws = 0u32;
        let mut total_turns = 0u64;
        let mut total_steps = 0u64;

        let start = std::time::Instant::now();

        for _ in 0..num_games {
            let game_seed = rng.gen::<u64>();
            let mut env = MtgEnv::new(card_defs.clone(), deck.clone(), deck.clone(), game_seed);
            env.reset_raw();

            let mut steps = 0u32;
            loop {
                let legal = env.legal_actions();
                let filtered: Vec<_> = legal
                    .into_iter()
                    .filter(|a| !matches!(a, Action::Concede))
                    .collect();
                if filtered.is_empty() {
                    draws += 1;
                    break;
                }

                let idx = rng.gen_range(0..filtered.len());
                let (done, result) = env.step_raw(filtered[idx].clone());
                steps += 1;

                if done || steps >= 5000 {
                    match result {
                        Some(GameResult::Win(0)) => p0_wins += 1,
                        Some(GameResult::Win(1)) => p1_wins += 1,
                        _ => draws += 1,
                    }
                    total_turns += env.game.turn as u64;
                    total_steps += steps as u64;
                    break;
                }
            }
        }

        let elapsed = start.elapsed().as_secs_f64();

        let dict = PyDict::new_bound(py);
        dict.set_item("num_games", num_games)?;
        dict.set_item("elapsed_secs", elapsed)?;
        dict.set_item("games_per_sec", num_games as f64 / elapsed)?;
        dict.set_item("p0_wins", p0_wins)?;
        dict.set_item("p1_wins", p1_wins)?;
        dict.set_item("draws", draws)?;
        dict.set_item("avg_turns", total_turns as f64 / num_games as f64)?;
        dict.set_item("avg_steps", total_steps as f64 / num_games as f64)?;
        Ok(dict.into())
    }
}

// ---------------------------------------------------------------------------
// Vectorized env -- N parallel games, auto-reset on done
// ---------------------------------------------------------------------------

#[pyclass]
pub struct PyVecEnv {
    envs: Vec<MtgEnv>,
    rng: StdRng,
    card_defs: Vec<CardDef>,
    deck_a: Vec<(usize, u8)>,
    deck_b: Vec<(usize, u8)>,
    /// Per-env: accumulated rewards for current episode [p0, p1]
    episode_rewards: Vec<[f32; 2]>,
    /// Per-env: step count in current episode
    episode_steps: Vec<u32>,
    /// Total completed games
    total_games_completed: u64,
    total_p0_wins: u64,
    total_p1_wins: u64,
    total_draws: u64,
    /// Dedicated rayon thread pool (controls core usage)
    pool: rayon::ThreadPool,
}

#[pymethods]
impl PyVecEnv {
    #[new]
    #[pyo3(signature = (num_envs, seed=42, num_threads=0, data_dir=None, deck_name=None))]
    fn new(
        num_envs: usize,
        seed: u64,
        num_threads: usize,
        data_dir: Option<&str>,
        deck_name: Option<&str>,
    ) -> PyResult<Self> {
        let (card_defs, deck) = resolve_pool_and_deck(data_dir, deck_name)?;
        let mut rng = StdRng::seed_from_u64(seed);

        let mut envs = Vec::with_capacity(num_envs);
        for _ in 0..num_envs {
            let s = rng.gen::<u64>();
            envs.push(MtgEnv::new(
                card_defs.clone(),
                deck.clone(),
                deck.clone(),
                s,
            ));
        }

        // 0 = auto-detect (use all cores)
        let threads = if num_threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        } else {
            num_threads
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("failed to build rayon thread pool");

        Ok(Self {
            envs,
            rng,
            card_defs,
            deck_a: deck.clone(),
            deck_b: deck,
            episode_rewards: vec![[0.0, 0.0]; num_envs],
            episode_steps: vec![0; num_envs],
            total_games_completed: 0,
            total_p0_wins: 0,
            total_p1_wins: 0,
            total_draws: 0,
            pool,
        })
    }

    /// Number of parallel environments.
    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    /// Reset all environments. Returns list of observation dicts.
    fn reset(&mut self, py: Python<'_>) -> PyResult<PyObject> {
        let mut obs_list = Vec::with_capacity(self.envs.len());
        for env in &mut self.envs {
            let new_seed = self.rng.gen::<u64>();
            env.reset_with_seed(new_seed);
            obs_list.push(obs_to_dict(py, &env.observe())?);
        }
        self.episode_rewards = vec![[0.0, 0.0]; self.envs.len()];
        self.episode_steps = vec![0; self.envs.len()];
        self.total_games_completed = 0;
        self.total_p0_wins = 0;
        self.total_p1_wins = 0;
        self.total_draws = 0;
        Ok(PyList::new_bound(py, obs_list).into())
    }

    /// Get legal actions for all envs.
    /// Returns list of list of (action_index, description).
    fn legal_actions_all(&self) -> Vec<Vec<(usize, String)>> {
        self.envs
            .iter()
            .map(|env| {
                env.legal_actions()
                    .iter()
                    .enumerate()
                    .map(|(i, a)| (i, format!("{:?}", a)))
                    .collect()
            })
            .collect()
    }

    /// Get number of legal actions per env.
    fn num_legal_actions_all(&self) -> Vec<usize> {
        self.envs.iter().map(|e| e.legal_actions().len()).collect()
    }

    /// Get current player for each env.
    fn current_players(&self) -> Vec<u8> {
        self.envs.iter().map(|e| e.current_player()).collect()
    }

    /// Step all environments in parallel.
    /// actions: list of action indices, one per env.
    /// Returns (obs_list, rewards, dones, infos).
    /// When an env is done, it auto-resets and returns the *new* episode's
    /// first observation. The reward/done still reflect the finished episode.
    fn step_all(
        &mut self,
        py: Python<'_>,
        actions: Vec<usize>,
    ) -> PyResult<(PyObject, Vec<[f32; 2]>, Vec<bool>, PyObject)> {
        let n = self.envs.len();
        if actions.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected {} actions, got {}",
                n,
                actions.len()
            )));
        }

        let mut obs_list = Vec::with_capacity(n);
        let mut rewards = Vec::with_capacity(n);
        let mut dones = Vec::with_capacity(n);
        let mut info_list = Vec::with_capacity(n);

        for i in 0..n {
            let legal = self.envs[i].legal_actions();
            let action_idx = actions[i];

            if action_idx >= legal.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "env {}: action_idx {} out of range ({})",
                    i,
                    action_idx,
                    legal.len()
                )));
            }

            let action = legal[action_idx].clone();
            let result = self.envs[i].step(action);

            self.episode_steps[i] += 1;

            let info = PyDict::new_bound(py);
            info.set_item("turn", result.info.turn)?;

            if result.done {
                // Record the terminal reward
                let terminal_reward = match result.info.result {
                    Some(GameResult::Win(0)) => {
                        self.total_p0_wins += 1;
                        [1.0f32, -1.0]
                    }
                    Some(GameResult::Win(1)) => {
                        self.total_p1_wins += 1;
                        [-1.0, 1.0]
                    }
                    _ => {
                        self.total_draws += 1;
                        [0.0, 0.0]
                    }
                };
                self.total_games_completed += 1;

                info.set_item("episode_steps", self.episode_steps[i])?;
                info.set_item(
                    "result",
                    result.info.result.map(|r| match r {
                        GameResult::Win(p) => format!("Player {} wins", p),
                        GameResult::Draw => "Draw".to_string(),
                    }),
                )?;

                rewards.push(terminal_reward);
                dones.push(true);

                // Auto-reset: new game, fresh seed
                let new_seed = self.rng.gen::<u64>();
                let obs = self.envs[i].reset_with_seed(new_seed);
                obs_list.push(obs_to_dict(py, &obs)?);

                self.episode_rewards[i] = [0.0, 0.0];
                self.episode_steps[i] = 0;
            } else {
                rewards.push([0.0, 0.0]);
                dones.push(false);

                let obs = self.envs[i].observe();
                obs_list.push(obs_to_dict(py, &obs)?);

                info.set_item("result", py.None())?;
            }

            info_list.push(info.into_any());
        }

        Ok((
            PyList::new_bound(py, obs_list).into(),
            rewards,
            dones,
            PyList::new_bound(py, info_list).into(),
        ))
    }

    /// Fast step: minimal Python overhead, rayon-parallelized.
    /// Takes flat action indices, returns flat vectors.
    /// Returns (num_legal_actions, rewards, dones, current_players, life_p0, life_p1)
    fn step_fast(
        &mut self,
        py: Python<'_>,
        actions: Vec<usize>,
    ) -> PyResult<(Vec<usize>, Vec<[f32; 2]>, Vec<bool>, Vec<u8>, Vec<i32>, Vec<i32>)> {
        use rayon::prelude::*;

        let n = self.envs.len();
        if actions.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected {} actions, got {}",
                n,
                actions.len()
            )));
        }

        // Pre-generate reset seeds (shared rng, must be sequential)
        let reset_seeds: Vec<u64> = (0..n).map(|_| self.rng.gen::<u64>()).collect();

        // Per-env result struct for rayon
        struct EnvStepResult {
            num_legal: usize,
            reward: [f32; 2],
            done: bool,
            current_player: u8,
            life_p0: i32,
            life_p1: i32,
            outcome: u8, // 0=ongoing, 1=p0 win, 2=p1 win, 3=draw
        }

        // Release GIL and step all envs in parallel across cores
        let pool = &self.pool;
        let results: Vec<EnvStepResult> = py.allow_threads(|| {
            pool.install(|| self.envs
                .par_iter_mut()
                .zip(actions.par_iter())
                .zip(reset_seeds.par_iter())
                .map(|((env, &action_idx), &reset_seed)| {
                    let legal = env.legal_actions();
                    let action_idx = action_idx.min(legal.len().saturating_sub(1));
                    let action = legal[action_idx].clone();
                    drop(legal);
                    let (done, result) = env.step_raw(action);

                    let (reward, outcome) = if done {
                        let (r, o) = match result {
                            Some(GameResult::Win(0)) => ([1.0f32, -1.0], 1u8),
                            Some(GameResult::Win(1)) => ([-1.0, 1.0], 2u8),
                            _ => ([0.0, 0.0], 3u8),
                        };
                        env.reset_with_seed_raw(reset_seed);
                        (r, o)
                    } else {
                        ([0.0, 0.0], 0u8)
                    };

                    let g = &env.game;
                    EnvStepResult {
                        num_legal: env.legal_actions().len(),
                        reward,
                        done,
                        current_player: g.priority_player,
                        life_p0: g.players[0].life,
                        life_p1: g.players[1].life,
                        outcome,
                    }
                })
                .collect()
            )
        });

        // Aggregate stats (sequential, cheap)
        let mut num_legal = Vec::with_capacity(n);
        let mut rewards = Vec::with_capacity(n);
        let mut dones = Vec::with_capacity(n);
        let mut current_players = Vec::with_capacity(n);
        let mut life_p0 = Vec::with_capacity(n);
        let mut life_p1 = Vec::with_capacity(n);

        for (i, r) in results.iter().enumerate() {
            num_legal.push(r.num_legal);
            rewards.push(r.reward);
            dones.push(r.done);
            current_players.push(r.current_player);
            life_p0.push(r.life_p0);
            life_p1.push(r.life_p1);

            match r.outcome {
                1 => {
                    self.total_p0_wins += 1;
                    self.total_games_completed += 1;
                }
                2 => {
                    self.total_p1_wins += 1;
                    self.total_games_completed += 1;
                }
                3 => {
                    self.total_draws += 1;
                    self.total_games_completed += 1;
                }
                _ => {}
            }

            if r.done {
                self.episode_rewards[i] = [0.0, 0.0];
                self.episode_steps[i] = 0;
            } else {
                self.episode_steps[i] += 1;
            }
        }

        Ok((num_legal, rewards, dones, current_players, life_p0, life_p1))
    }

    /// Get number of legal actions per env (fast, no strings).
    fn num_legal_fast(&self) -> Vec<usize> {
        self.envs.iter().map(|e| e.legal_actions().len()).collect()
    }

    /// Observation dimension for flat encoding.
    #[staticmethod]
    fn obs_dim() -> usize {
        OBS_DIM
    }

    /// Get flat observations for all envs.
    /// Returns a flat Vec<f32> of length num_envs * OBS_DIM.
    /// Reshape to (num_envs, OBS_DIM) on Python side.
    fn get_obs_flat(&self, py: Python<'_>) -> Vec<f32> {
        use rayon::prelude::*;
        let n = self.envs.len();
        let pool = &self.pool;

        py.allow_threads(|| {
            pool.install(|| {
                let chunks: Vec<Vec<f32>> = self.envs
                    .par_iter()
                    .map(|env| encode_obs_flat(env))
                    .collect();

                let mut flat = Vec::with_capacity(n * OBS_DIM);
                for chunk in chunks {
                    flat.extend_from_slice(&chunk);
                }
                flat
            })
        })
    }

    /// Max action slots for the flat mask.
    #[staticmethod]
    fn max_actions() -> usize {
        MAX_ACTIONS
    }

    /// Per-action feature dimension.
    #[staticmethod]
    fn action_feat_dim() -> usize {
        ACTION_FEAT_DIM
    }

    /// Combined step + obs + action mask + action features: everything the NN loop needs.
    /// Accepts actions as numpy int32 array (no .tolist() needed on Python side).
    /// Returns numpy arrays: obs (N,36), mask (N,64), action_data (N,64,5), rewards (N,2), dones (N,), players (N,)
    fn step_and_observe(
        &mut self,
        py: Python<'_>,
        actions: PyReadonlyArray1<i32>,
    ) -> PyResult<(PyObject, PyObject, PyObject, PyObject, PyObject, PyObject)> {
        use rayon::prelude::*;

        let n = self.envs.len();
        let actions_slice = actions.as_slice()?;
        if actions_slice.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected {} actions, got {}",
                n,
                actions_slice.len()
            )));
        }

        let actions_owned: Vec<usize> = actions_slice.iter().map(|&a| a as usize).collect();
        let reset_seeds: Vec<u64> = (0..n).map(|_| self.rng.gen::<u64>()).collect();

        // Per-env result with stack-allocated arrays (no heap allocs in hot loop)
        struct EnvResult {
            obs: [f32; OBS_DIM],
            ad: [f32; AD_STRIDE],
            valid_count: usize,
            reward: [f32; 2],
            done: bool,
            outcome: u8,
            player: u8,
        }

        // Step all envs in parallel -- uses step_raw (auto-passes forced actions)
        // and encodes directly into stack arrays (no per-env Vec allocations)
        let pool = &self.pool;
        let results: Vec<EnvResult> = py.allow_threads(|| {
            pool.install(|| self.envs
                .par_iter_mut()
                .zip(actions_owned.par_iter())
                .zip(reset_seeds.par_iter())
                .map(|((env, &action_idx), &reset_seed)| {
                    // Get legal actions and pick the chosen one
                    let legal = env.legal_actions();
                    let action_idx = action_idx.min(legal.len().saturating_sub(1));
                    let action = legal[action_idx].clone();
                    drop(legal); // free before step

                    // step_raw: no Observation built, auto-passes forced actions
                    let (done, result) = env.step_raw(action);

                    let (reward, outcome) = if done {
                        let (r, o) = match result {
                            Some(GameResult::Win(0)) => ([1.0f32, -1.0], 1u8),
                            Some(GameResult::Win(1)) => ([-1.0, 1.0], 2u8),
                            _ => ([0.0, 0.0], 3u8),
                        };
                        env.reset_with_seed_raw(reset_seed);
                        (r, o)
                    } else {
                        ([0.0, 0.0], 0u8)
                    };

                    // Encode obs directly into stack array
                    let mut obs = [0.0f32; OBS_DIM];
                    encode_obs_into(&env.game, &mut obs);

                    // Get new legal actions and encode into stack array
                    let new_legal = env.game.legal_actions();
                    let valid_count = if new_legal.len() > 1 {
                        new_legal.len() - 1 // exclude Concede
                    } else {
                        new_legal.len()
                    };
                    let mut ad = [0.0f32; AD_STRIDE];
                    encode_action_data_into(&new_legal, valid_count, &env.game, &mut ad);

                    EnvResult {
                        obs,
                        ad,
                        valid_count,
                        reward,
                        done,
                        outcome,
                        player: env.game.priority_player,
                    }
                })
                .collect()
            )
        });

        // Copy results into flat buffers (sequential, cheap memcpy)
        let mut obs_flat = vec![0.0f32; n * OBS_DIM];
        let mut mask_flat = vec![0.0f32; n * MAX_ACTIONS];
        let mut action_data_flat = vec![0.0f32; n * MAX_ACTIONS * ACTION_FEAT_DIM];
        let mut rewards_flat = vec![0.0f32; n * 2];
        let mut dones_flat = vec![0u8; n];
        let mut players_flat = vec![0u8; n];

        for (i, r) in results.iter().enumerate() {
            obs_flat[i * OBS_DIM..(i + 1) * OBS_DIM].copy_from_slice(&r.obs);
            for j in 0..r.valid_count.min(MAX_ACTIONS) {
                mask_flat[i * MAX_ACTIONS + j] = 1.0;
            }
            action_data_flat[i * AD_STRIDE..(i + 1) * AD_STRIDE]
                .copy_from_slice(&r.ad);
            rewards_flat[i * 2] = r.reward[0];
            rewards_flat[i * 2 + 1] = r.reward[1];
            dones_flat[i] = if r.done { 1 } else { 0 };
            players_flat[i] = r.player;

            match r.outcome {
                1 => { self.total_p0_wins += 1; self.total_games_completed += 1; }
                2 => { self.total_p1_wins += 1; self.total_games_completed += 1; }
                3 => { self.total_draws += 1; self.total_games_completed += 1; }
                _ => {}
            }
            if r.done {
                self.episode_rewards[i] = [0.0, 0.0];
                self.episode_steps[i] = 0;
            } else {
                self.episode_steps[i] += 1;
            }
        }

        let obs_np = PyArray1::from_vec_bound(py, obs_flat).reshape([n, OBS_DIM])?;
        let mask_np = PyArray1::from_vec_bound(py, mask_flat).reshape([n, MAX_ACTIONS])?;
        let action_data_np = PyArray1::from_vec_bound(py, action_data_flat)
            .reshape([n, MAX_ACTIONS, ACTION_FEAT_DIM])?;
        let rewards_np = PyArray1::from_vec_bound(py, rewards_flat).reshape([n, 2])?;
        let dones_np = PyArray1::from_vec_bound(py, dones_flat);
        let players_np = PyArray1::from_vec_bound(py, players_flat);

        Ok((
            obs_np.into_py(py),
            mask_np.into_py(py),
            action_data_np.into_py(py),
            rewards_np.into_py(py),
            dones_np.into_py(py),
            players_np.into_py(py),
        ))
    }

    /// Get stats on completed games.
    fn stats(&self, py: Python<'_>) -> PyResult<PyObject> {
        let dict = PyDict::new_bound(py);
        dict.set_item("total_games", self.total_games_completed)?;
        dict.set_item("p0_wins", self.total_p0_wins)?;
        dict.set_item("p1_wins", self.total_p1_wins)?;
        dict.set_item("draws", self.total_draws)?;
        let total = self.total_games_completed.max(1) as f64;
        dict.set_item("p0_winrate", self.total_p0_wins as f64 / total)?;
        dict.set_item("p1_winrate", self.total_p1_wins as f64 / total)?;
        Ok(dict.into())
    }
}

fn obs_to_dict(py: Python<'_>, obs: &crate::env::Observation) -> PyResult<PyObject> {
    let dict = PyDict::new_bound(py);
    dict.set_item("current_player", obs.current_player)?;
    dict.set_item("life", obs.life.to_vec())?;
    dict.set_item("hand_sizes", obs.hand_sizes.to_vec())?;
    dict.set_item("my_hand", obs.my_hand.clone())?;
    dict.set_item("phase", format!("{:?}", obs.phase))?;
    dict.set_item("turn", obs.turn)?;
    dict.set_item("mana_available", obs.mana_available.to_vec())?;
    dict.set_item("library_sizes", obs.library_sizes.to_vec())?;
    dict.set_item("num_battlefield", obs.battlefield.len())?;
    dict.set_item("num_attackers", obs.attackers.len())?;
    Ok(dict.into())
}

#[pymodule]
fn magic_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMtgEnv>()?;
    m.add_class::<PyVecEnv>()?;
    Ok(())
}
