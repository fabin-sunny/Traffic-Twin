// wasm-bindgen World wrapper managing four single-lane Simulation arms and a flat f32 export buffer.

use wasm_bindgen::prelude::*;

use crate::sim::Simulation;

/// Default vehicle arrival rate in cars per second for each approach arm.
const DEFAULT_SPAWN_RATE: f64 = 0.25;

/// Fixed-size WASM-exported traffic world containing four independent approach arms.
#[wasm_bindgen]
pub struct World {
    sims: [Simulation; 4],
    seed: u64,
    stop_lines: [f64; 4],
    buffer: Vec<f32>,
}

// Derives a distinct 64-bit seed per arm from the base world seed using SplitMix64 mixing.
// Prevents the four arms from sharing identical RNG sequences and mirroring each other's spawns.
fn derive_arm_seed(base_seed: u64, arm_index: usize) -> u64 {
    let mut z = base_seed.wrapping_add(((arm_index as u64) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[wasm_bindgen]
impl World {
    // Creates a World with four Simulation instances (one per arm) and derived per-arm seeds.
    // Records each arm's stop line at the end of its road while keeping sim.stop_line as None so cars flow through.
    #[wasm_bindgen(constructor)]
    pub fn new(seed: u32, arm_lengths: &[f64]) -> World {
        assert_eq!(arm_lengths.len(), 4, "World expects exactly 4 arm lengths");

        let base_seed = u64::from(seed);
        let sims = std::array::from_fn(|i| {
            let arm_seed = derive_arm_seed(base_seed, i);
            Simulation::new(arm_lengths[i], DEFAULT_SPAWN_RATE, arm_seed)
        });
        let stop_lines = std::array::from_fn(|i| arm_lengths[i]);

        let mut world = World {
            sims,
            seed: base_seed,
            stop_lines,
            buffer: Vec::new(),
        };
        world.refresh_buffer();
        world
    }

    // Advances all four arm simulations by one fixed 0.1 s step and refreshes the flat car buffer.
    // Keeping all arms synchronized ensures the browser reads one consistent snapshot per tick.
    pub fn step(&mut self) {
        for sim in &mut self.sims {
            sim.step();
        }
        self.refresh_buffer();
    }

    // Rebuilds the reusable Vec<f32> buffer with (arm_index, position_m, speed_mps) per car.
    // Reusing the same Vec allocation avoids per-frame heap churn across WASM calls.
    pub fn refresh_buffer(&mut self) {
        self.buffer.clear();
        for (arm_idx, sim) in self.sims.iter().enumerate() {
            for car in &sim.cars {
                self.buffer.push(arm_idx as f32);
                self.buffer.push(car.position as f32);
                self.buffer.push(car.speed as f32);
            }
        }
    }

    // Returns the WASM linear memory pointer to the start of the flat f32 car buffer.
    // Used by JavaScript to construct a zero-copy Float32Array view over WASM memory.
    pub fn buffer_ptr(&self) -> *const f32 {
        self.buffer.as_ptr()
    }

    // Returns the number of f32 elements currently stored in the flat car buffer (3 per car).
    // Tells JavaScript the exact length of the Float32Array slice to read each frame.
    pub fn buffer_len(&self) -> usize {
        self.buffer.len()
    }

    // Returns the current simulated time in seconds from the synchronized simulation arms.
    // Displayed in the browser HUD overlay to track simulation progress.
    pub fn time(&self) -> f64 {
        self.sims[0].time
    }

    // Returns the total number of active cars currently across all four arms.
    // Avoids recomputing car count manually when updating the HUD overlay.
    pub fn car_count(&self) -> usize {
        self.sims.iter().map(|sim| sim.cars.len()).sum()
    }

    // Returns the configured stop-line distance in meters along the specified arm.
    // Allows the frontend renderer to place each arm's red stop-line marker accurately.
    pub fn stop_line(&self, arm_index: usize) -> f32 {
        self.stop_lines.get(arm_index).copied().unwrap_or(0.0) as f32
    }

    // Returns the base 64-bit seed used to initialize the World.
    // Useful for verifying or displaying which simulation seed is running.
    pub fn seed(&self) -> u64 {
        self.seed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Verifies that each arm receives a distinct derived seed and does not mirror other arms.
    // Ensures realistic, independent traffic arrivals on the four approaches.
    #[test]
    fn arms_do_not_mirror_each_other() {
        let lengths = [183.8, 250.0, 236.9, 250.0];
        let mut world = World::new(42, &lengths);

        for _ in 0..400 {
            world.step();
        }

        // At least two arms of identical length (arms 1 and 3, both 250 m) must differ.
        assert_ne!(world.sims[1].cars, world.sims[3].cars);
        assert_eq!(world.buffer_len(), world.car_count() * 3);
    }

    // Verifies that stop lines start permanently open (None) while recording end-of-road stop positions.
    // Confirms cars flow through the intersection instead of queuing before signals are activated.
    #[test]
    fn stop_lines_start_open_at_end_of_road() {
        let lengths = [180.0, 250.0, 230.0, 250.0];
        let mut world = World::new(7, &lengths);

        for (i, &len) in lengths.iter().enumerate() {
            assert_eq!(world.stop_line(i), len as f32);
            assert_eq!(world.sims[i].stop_line, None);
        }

        for _ in 0..600 {
            world.step();
        }
        assert!(world.car_count() > 0);
        assert_eq!(world.buffer_len(), world.car_count() * 3);
    }
}
