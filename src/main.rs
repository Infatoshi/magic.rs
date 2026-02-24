use magic_rs::cards;
use magic_rs::env::MtgEnv;
use rand::Rng;
use std::time::Instant;

fn main() {
    let card_defs = cards::card_pool();

    // Build two simple red aggro decks
    let mountain_idx = cards::find_card(&card_defs, "Mountain").unwrap();
    let goblin_guide = cards::find_card(&card_defs, "Goblin Guide").unwrap();
    let swiftspear = cards::find_card(&card_defs, "Monastery Swiftspear").unwrap();
    let raging_goblin = cards::find_card(&card_defs, "Raging Goblin").unwrap();
    let piker = cards::find_card(&card_defs, "Goblin Piker").unwrap();
    let ember = cards::find_card(&card_defs, "Ember Hauler").unwrap();
    let bolt = cards::find_card(&card_defs, "Lightning Bolt").unwrap();
    let shock = cards::find_card(&card_defs, "Shock").unwrap();

    let deck_a: Vec<(usize, u8)> = vec![
        (mountain_idx, 22),
        (goblin_guide, 4),
        (swiftspear, 4),
        (raging_goblin, 4),
        (piker, 4),
        (ember, 4),
        (bolt, 4),
        (shock, 4),
    ];

    let deck_b = deck_a.clone(); // mirror match

    let num_games = 10_000;
    let mut rng = rand::thread_rng();

    let mut p0_wins = 0u32;
    let mut p1_wins = 0u32;
    let mut draws = 0u32;
    let mut total_turns = 0u64;

    println!("Running {} random self-play games...", num_games);
    let start = Instant::now();

    for game_idx in 0..num_games {
        let seed = rng.gen::<u64>();
        let mut env = MtgEnv::new(card_defs.clone(), deck_a.clone(), deck_b.clone(), seed);
        let _obs = env.reset();

        let mut steps = 0u32;
        let max_steps = 5000;

        loop {
            let legal = env.legal_actions();
            if legal.is_empty() {
                break;
            }

            // Random agent: pick a random legal action (exclude Concede)
            let filtered: Vec<_> = legal
                .into_iter()
                .filter(|a| !matches!(a, magic_rs::actions::Action::Concede))
                .collect();
            if filtered.is_empty() {
                break;
            }
            let action_idx = rng.gen_range(0..filtered.len());
            let action = filtered[action_idx].clone();

            let result = env.step(action);
            steps += 1;

            if result.done {
                match result.info.result {
                    Some(magic_rs::game::GameResult::Win(0)) => p0_wins += 1,
                    Some(magic_rs::game::GameResult::Win(1)) => p1_wins += 1,
                    _ => draws += 1,
                }
                total_turns += result.info.turn as u64;
                break;
            }

            if steps >= max_steps {
                draws += 1;
                total_turns += result.info.turn as u64;
                break;
            }
        }

        if (game_idx + 1) % 1000 == 0 {
            let elapsed = start.elapsed().as_secs_f64();
            let gps = (game_idx + 1) as f64 / elapsed;
            println!(
                "  {} games in {:.1}s ({:.0} games/sec)",
                game_idx + 1,
                elapsed,
                gps
            );
        }
    }

    let elapsed = start.elapsed().as_secs_f64();
    let gps = num_games as f64 / elapsed;
    let avg_turns = total_turns as f64 / num_games as f64;

    println!("\n=== Results ===");
    println!("Games:     {}", num_games);
    println!("Time:      {:.2}s", elapsed);
    println!("Speed:     {:.0} games/sec", gps);
    println!("P0 wins:   {} ({:.1}%)", p0_wins, 100.0 * p0_wins as f64 / num_games as f64);
    println!("P1 wins:   {} ({:.1}%)", p1_wins, 100.0 * p1_wins as f64 / num_games as f64);
    println!("Draws:     {} ({:.1}%)", draws, 100.0 * draws as f64 / num_games as f64);
    println!("Avg turns: {:.1}", avg_turns);
}
