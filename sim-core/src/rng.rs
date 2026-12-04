// Seeded 64-bit xorshift pseudo-random number generator for deterministic simulation runs.

/// A lightweight, deterministic xorshift64 random number generator.
#[derive(Debug, Clone)]
pub struct Xorshift64 {
    state: u64,
}

impl Xorshift64 {
    // Creates a new RNG from a 64-bit seed so simulation runs are reproducible.
    // Substitutes a non-zero constant if seed is 0 because xorshift gets stuck at 0.
    pub fn new(seed: u64) -> Self {
        let state = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        };
        Self { state }
    }

    // Advances the xorshift64 state and returns the next 64-bit integer.
    // Uses shift triplet (13, 7, 17) to produce fast, well-distributed pseudo-random bits.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    // Returns a uniform floating-point number in [0, 1) for probabilistic spawning.
    // Uses the top 53 bits divided by 2^53 so the result is exact in f64 and strictly < 1.0.
    pub fn next_f64(&mut self) -> f64 {
        let upper_53 = self.next_u64() >> 11;
        (upper_53 as f64) / ((1u64 << 53) as f64)
    }
}
