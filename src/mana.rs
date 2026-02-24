use crate::types::{Color, ManaCost};

/// Mana pool for a player. Tracks available mana by color.
#[derive(Debug, Clone, Default)]
pub struct ManaPool {
    pub white: u8,
    pub blue: u8,
    pub black: u8,
    pub red: u8,
    pub green: u8,
    pub colorless: u8,
}

impl ManaPool {
    pub fn add(&mut self, color: Color, amount: u8) {
        match color {
            Color::White => self.white += amount,
            Color::Blue => self.blue += amount,
            Color::Black => self.black += amount,
            Color::Red => self.red += amount,
            Color::Green => self.green += amount,
        }
    }

    pub fn total(&self) -> u8 {
        self.white + self.blue + self.black + self.red + self.green + self.colorless
    }

    /// Check if this pool can pay the given cost.
    pub fn can_pay(&self, cost: &ManaCost) -> bool {
        if self.white < cost.white
            || self.blue < cost.blue
            || self.black < cost.black
            || self.red < cost.red
            || self.green < cost.green
        {
            return false;
        }
        // Remaining mana after paying colored costs must cover generic
        let remaining = (self.white - cost.white)
            + (self.blue - cost.blue)
            + (self.black - cost.black)
            + (self.red - cost.red)
            + (self.green - cost.green)
            + self.colorless;
        remaining >= cost.colorless
    }

    /// Pay a mana cost. Returns true if successful.
    /// For generic costs, pays from colorless first, then from the most abundant color.
    pub fn pay(&mut self, cost: &ManaCost) -> bool {
        if !self.can_pay(cost) {
            return false;
        }

        self.white -= cost.white;
        self.blue -= cost.blue;
        self.black -= cost.black;
        self.red -= cost.red;
        self.green -= cost.green;

        let mut generic_remaining = cost.colorless;

        // Pay generic from colorless first
        let from_colorless = generic_remaining.min(self.colorless);
        self.colorless -= from_colorless;
        generic_remaining -= from_colorless;

        // Then pay from colors (largest pool first to preserve optionality -- simple heuristic)
        while generic_remaining > 0 {
            let _pools = [
                (&mut self.white, 0),
                (&mut self.blue, 1),
                (&mut self.black, 2),
                (&mut self.red, 3),
                (&mut self.green, 4),
            ];

            // Find the largest non-zero pool
            let mut max_val = 0u8;
            let mut max_idx = 0usize;
            let pool_vals = [self.white, self.blue, self.black, self.red, self.green];
            for (i, &v) in pool_vals.iter().enumerate() {
                if v > max_val {
                    max_val = v;
                    max_idx = i;
                }
            }

            if max_val == 0 {
                return false; // should not happen if can_pay was true
            }

            match max_idx {
                0 => self.white -= 1,
                1 => self.blue -= 1,
                2 => self.black -= 1,
                3 => self.red -= 1,
                4 => self.green -= 1,
                _ => unreachable!(),
            }
            generic_remaining -= 1;
        }

        true
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_can_pay_exact() {
        let pool = ManaPool { red: 2, ..Default::default() };
        let cost = ManaCost::new(0, 0, 0, 0, 2, 0);
        assert!(pool.can_pay(&cost));
    }

    #[test]
    fn test_can_pay_generic() {
        let pool = ManaPool { red: 3, ..Default::default() };
        // Cost: 1R (1 generic + 1 red)
        let cost = ManaCost::new(1, 0, 0, 0, 1, 0);
        assert!(pool.can_pay(&cost));
    }

    #[test]
    fn test_cannot_pay() {
        let pool = ManaPool { red: 1, ..Default::default() };
        let cost = ManaCost::new(0, 0, 0, 0, 2, 0);
        assert!(!pool.can_pay(&cost));
    }

    #[test]
    fn test_pay_deducts() {
        let mut pool = ManaPool { red: 3, green: 1, ..Default::default() };
        let cost = ManaCost::new(1, 0, 0, 0, 2, 0);
        assert!(pool.pay(&cost));
        // Paid 2R + 1 generic (from remaining R or G)
        assert_eq!(pool.red + pool.green, 1);
    }
}
