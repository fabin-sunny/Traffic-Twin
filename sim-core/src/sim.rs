// Pure-Rust single-lane traffic simulation using a fixed time step, FIFO pending-arrival queue, and IDM.

use std::collections::VecDeque;

use crate::car::{Car, DEFAULT_CAR_LENGTH};
use crate::metrics::DELAY_SPEED_MPS;
use crate::rng::Xorshift64;

/// Fixed integration time step in seconds (10 Hz simulation tick).
pub const FIXED_DT: f64 = 0.1;

/// Desired free-flow speed in km/h and converted to m/s for IDM calculations.
pub const DESIRED_SPEED_KMH: f64 = 40.0;
pub const DESIRED_SPEED_MPS: f64 = DESIRED_SPEED_KMH / 3.6;

/// Intelligent Driver Model (IDM) parameters.
pub const MIN_GAP_S0: f64 = 2.0;
pub const TIME_HEADWAY_T: f64 = 1.5;
pub const MAX_ACCEL_A: f64 = 1.5;
pub const COMFORT_DECEL_B: f64 = 2.0;
pub const IDM_EXPONENT_DELTA: f64 = 4.0;

/// Single-lane road traffic simulation driven by IDM car-following physics and FIFO entry queuing.
#[derive(Debug, Clone)]
pub struct Simulation {
    pub road_length: f64,
    pub dt: f64,
    pub time: f64,
    pub warmup_time: f64,
    pub cars: Vec<Car>,
    pub spawn_rate: f64,
    pub stop_line: Option<f64>,
    pub total_generated: usize,
    pub total_inserted: usize,
    pub total_discharged: usize,
    pending_arrivals: VecDeque<f64>,
    rng: Xorshift64,
    next_car_id: u64,
}

impl Simulation {
    // Creates a new single-lane Simulation with a fixed 0.1 s step and a deterministic RNG seed.
    // Initializes an empty road, empty FIFO pending-arrival queue, and 0.0 s delay warmup.
    pub fn new(road_length: f64, spawn_rate: f64, seed: u64) -> Self {
        Self {
            road_length,
            dt: FIXED_DT,
            time: 0.0,
            warmup_time: 0.0,
            cars: Vec::new(),
            spawn_rate,
            stop_line: None,
            total_generated: 0,
            total_inserted: 0,
            total_discharged: 0,
            pending_arrivals: VecDeque::new(),
            rng: Xorshift64::new(seed),
            next_car_id: 1,
        }
    }

    // Returns the number of generated vehicles currently waiting in the entry backlog queue.
    // Reported at the end of runs and used to verify vehicle conservation.
    pub fn pending_len(&self) -> usize {
        self.pending_arrivals.len()
    }

    // Returns a slice/copy of generation timestamps for all vehicles currently waiting in the entry backlog.
    // Used at the end of a run to add unfinished backlog waiting time into the overall delay metric.
    pub fn pending_timestamps(&self) -> Vec<f64> {
        self.pending_arrivals.iter().copied().collect()
    }

    // Measures steady-state single-lane saturation flow (veh/h) under permanent green with a standing queue.
    // Initializes a packed queue behind the stop line, keeps feeding at 3600 veh/h, skips the first 10 s,
    // and measures the discharge rate over the next 120 s.
    pub fn measure_saturation_flow(road_length: f64) -> f64 {
        let mut sim = Self::new(road_length, 1.0, 1);
        sim.stop_line = None;
        let spacing = DEFAULT_CAR_LENGTH + MIN_GAP_S0;
        let count = ((road_length - 5.0) / spacing).floor() as usize;
        for i in 0..count {
            let pos = road_length - 1.0 - (i as f64) * spacing;
            let id = sim.next_car_id;
            sim.next_car_id += 1;
            sim.cars.push(Car::new(id, pos, 0.0, DEFAULT_CAR_LENGTH));
        }

        let mut discharged_after_10s = 0usize;
        for tick in 0..1_300 {
            let prev_discharged = sim.total_discharged;
            sim.step();
            let t = (tick + 1) as f64 * sim.dt;
            if t > 10.0 + 1e-6 {
                discharged_after_10s += sim.total_discharged - prev_discharged;
            }
        }
        (discharged_after_10s as f64) * (3600.0 / 120.0)
    }

    // Computes free-road IDM acceleration for a car with no obstacle ahead.
    // Smoothly tapers acceleration to zero as speed approaches the 40 km/h desired speed.
    fn idm_free_accel(speed: f64) -> f64 {
        let ratio = (speed / DESIRED_SPEED_MPS).max(0.0);
        MAX_ACCEL_A * (1.0 - ratio.powf(IDM_EXPONENT_DELTA))
    }

    // Computes IDM acceleration when following a leader (car or stationary stop line) at `gap` meters.
    // Balances free-road acceleration against braking needed to maintain safe time headway and s0 gap.
    fn idm_follow_accel(speed: f64, gap: f64, leader_speed: f64) -> f64 {
        let free_term = (speed / DESIRED_SPEED_MPS).max(0.0).powf(IDM_EXPONENT_DELTA);
        let delta_v = speed - leader_speed;
        let braking_term = (speed * delta_v) / (2.0 * (MAX_ACCEL_A * COMFORT_DECEL_B).sqrt());
        let desired_gap = MIN_GAP_S0 + (speed * TIME_HEADWAY_T + braking_term).max(0.0);
        let safe_gap = gap.max(1e-3);
        MAX_ACCEL_A * (1.0 - free_term - (desired_gap / safe_gap).powi(2))
    }

    // Computes a car's acceleration considering both any car ahead and an optional stop line ahead.
    // Committed cars (unable to stop comfortably at yellow onset) ignore the stop line while still obeying leaders.
    fn compute_acceleration(&self, car: &Car, leader: Option<&Car>) -> f64 {
        let mut accel = Self::idm_free_accel(car.speed);

        if let Some(ahead) = leader {
            let gap_to_car = ahead.position - ahead.length - car.position;
            accel = accel.min(Self::idm_follow_accel(car.speed, gap_to_car, ahead.speed));
        }

        if let Some(line_pos) = self.stop_line {
            if !car.committed && car.position <= line_pos {
                let gap_to_line = line_pos - car.position;
                accel = accel.min(Self::idm_follow_accel(car.speed, gap_to_line, 0.0));
            }
        }

        accel
    }

    // Applies the yellow-light commitment rule when an arm leaves its green phase.
    // Marks any car whose stopping distance v^2/(2b) exceeds its distance to `line_pos` as committed.
    pub fn mark_yellow_committed(&mut self, line_pos: f64) {
        for car in &mut self.cars {
            let dist_to_line = line_pos - car.position;
            let braking_dist = (car.speed * car.speed) / (2.0 * COMFORT_DECEL_B);
            car.committed = dist_to_line <= 0.0 || braking_dist > dist_to_line;
        }
    }

    // Clears committed flags on all cars (called when an arm turns green again).
    // Ensures cars remaining on the approach re-evaluate fresh if a future yellow occurs.
    pub fn clear_committed(&mut self) {
        for car in &mut self.cars {
            car.committed = false;
        }
    }

    // Counts the number of vehicles currently moving slower than `speed_threshold` m/s.
    // Used by World and Metrics to measure halting queue length per approach arm.
    pub fn halting_count(&self, speed_threshold: f64) -> usize {
        self.cars
            .iter()
            .filter(|car| car.speed < speed_threshold)
            .count()
    }

    // Checks whether a new car can safely spawn at position 0 without overlapping cars or a stop line.
    // Requires at least one car length plus minimum gap s0 before the rearmost car's back bumper.
    fn has_spawn_space(&self) -> bool {
        let min_entry_clearance = DEFAULT_CAR_LENGTH + MIN_GAP_S0;

        if let Some(line_pos) = self.stop_line {
            if line_pos < MIN_GAP_S0 {
                return false;
            }
        }

        match self.cars.last() {
            Some(rearmost) => (rearmost.position - rearmost.length) >= min_entry_clearance,
            None => true,
        }
    }

    // Samples a new arrival into the FIFO pending queue and inserts the oldest waiting vehicle if clear.
    // Preserves demand during spillback and adds post-warmup backlog waiting time to initial car.delay.
    fn process_arrivals(&mut self) {
        let spawn_prob = (self.spawn_rate * self.dt).clamp(0.0, 1.0);
        if self.rng.next_f64() < spawn_prob {
            self.pending_arrivals.push_back(self.time);
            self.total_generated += 1;
        }

        if !self.pending_arrivals.is_empty() && self.has_spawn_space() {
            let generated_at = self.pending_arrivals.pop_front().unwrap();
            let backlog_delay = (self.time - generated_at.max(self.warmup_time)).max(0.0);

            let mut clearance = self.road_length;
            if let Some(rearmost) = self.cars.last() {
                clearance = clearance.min(rearmost.position - rearmost.length);
            }
            if let Some(line_pos) = self.stop_line {
                clearance = clearance.min(line_pos);
            }
            let safe_speed = (2.0 * COMFORT_DECEL_B * (clearance - MIN_GAP_S0).max(0.0))
                .sqrt()
                .min(DESIRED_SPEED_MPS);

            let id = self.next_car_id;
            self.next_car_id += 1;
            let mut car = Car::new(id, 0.0, safe_speed, DEFAULT_CAR_LENGTH);
            car.delay = backlog_delay;
            self.cars.push(car);
            self.total_inserted += 1;
        }
    }

    // Advances the simulation by one fixed 0.1 s step and returns delays of cars crossing the stop line.
    // Computes all accelerations synchronously before moving cars so cars react to the same tick state.
    pub fn step(&mut self) -> Vec<f64> {
        // Keep cars ordered from frontmost (index 0) to rearmost so leader lookup is cars[i - 1].
        self.cars.sort_by(|a, b| {
            b.position
                .partial_cmp(&a.position)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let accels: Vec<f64> = self
            .cars
            .iter()
            .enumerate()
            .map(|(i, car)| {
                let leader = if i > 0 { Some(&self.cars[i - 1]) } else { None };
                self.compute_acceleration(car, leader)
            })
            .collect();

        let crossing_line = self.stop_line.unwrap_or(self.road_length);
        let record_delay = self.time + 1e-6 >= self.warmup_time;
        let mut crossed_delays = Vec::new();

        // Update speed first (clamped >= 0), then integrate position using the updated speed.
        for (car, accel) in self.cars.iter_mut().zip(accels.into_iter()) {
            car.speed = (car.speed + accel * self.dt).max(0.0);
            car.position += car.speed * self.dt;

            if record_delay && car.speed < DELAY_SPEED_MPS {
                car.delay += self.dt;
            }

            if !car.crossed && car.position > crossing_line {
                car.crossed = true;
                crossed_delays.push(car.delay);
            }
        }

        // Remove cars that have driven past the end of the road and count discharges.
        let road_length = self.road_length;
        let before_len = self.cars.len();
        self.cars.retain(|car| car.position <= road_length);
        self.total_discharged += before_len - self.cars.len();

        // Generate and insert queued arrivals in FIFO order before advancing clock.
        self.process_arrivals();

        self.time += self.dt;
        crossed_delays
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Verifies that no two cars ever overlap across 10,000 steps of heavy spawning and queuing.
    // Includes a temporary stop line mid-run to stress-test car-following compression and release.
    #[test]
    fn no_cars_ever_overlap_over_10000_steps() {
        let mut sim = Simulation::new(500.0, 0.6, 12345);

        for step_idx in 0..10_000 {
            if step_idx == 2_000 {
                sim.stop_line = Some(300.0);
            } else if step_idx == 4_000 {
                sim.stop_line = None;
            }

            sim.step();

            // Cars are kept sorted frontmost-first; verify rear of leader stays ahead of follower front.
            for pair in sim.cars.windows(2) {
                let leader = &pair[0];
                let follower = &pair[1];
                let gap = (leader.position - leader.length) - follower.position;
                assert!(
                    gap > 0.0,
                    "Overlap at step {step_idx}: leader={leader:?}, follower={follower:?}, gap={gap}"
                );
            }
        }
    }

    // Verifies that a lone car on an open road accelerates smoothly near the 40 km/h desired speed.
    // Confirms free-road IDM acceleration and fixed-step integration converge toward DESIRED_SPEED_MPS.
    #[test]
    fn lone_car_reaches_near_desired_speed() {
        let mut sim = Simulation::new(1000.0, 0.0, 1);
        sim.cars.push(Car::new(1, 0.0, 0.0, DEFAULT_CAR_LENGTH));

        for _ in 0..400 {
            sim.step();
        }

        assert_eq!(sim.cars.len(), 1);
        let speed = sim.cars[0].speed;
        assert!(
            speed > DESIRED_SPEED_MPS - 0.1 && speed <= DESIRED_SPEED_MPS + 1e-6,
            "Expected speed near {DESIRED_SPEED_MPS:.3} m/s, got {speed:.3} m/s"
        );
    }

    // Verifies that a car approaching a stop line decelerates, halts before it, and never crosses it.
    // Validates that stop_line acts as a stationary obstacle (representing a red traffic light).
    #[test]
    fn car_halts_before_stop_line_and_does_not_cross() {
        let stop_pos = 150.0;
        let mut sim = Simulation::new(300.0, 0.0, 1);
        sim.stop_line = Some(stop_pos);
        sim.cars
            .push(Car::new(1, 0.0, DESIRED_SPEED_MPS, DEFAULT_CAR_LENGTH));

        for step_idx in 0..500 {
            sim.step();
            assert_eq!(sim.cars.len(), 1);
            assert!(
                sim.cars[0].position < stop_pos,
                "Car crossed stop line at step {step_idx}: pos={}",
                sim.cars[0].position
            );
            assert!(sim.cars[0].speed >= 0.0);
        }

        let final_car = &sim.cars[0];
        assert!(
            final_car.speed < 0.05,
            "Expected car to halt, but speed was {}",
            final_car.speed
        );
        assert!(
            final_car.position < stop_pos && final_car.position > stop_pos - MIN_GAP_S0 - 1.0,
            "Expected car stopped just before {stop_pos}, got {}",
            final_car.position
        );
    }

    // Verifies that two simulations initialized with the same seed produce identical positions after 1,000 steps.
    // Ensures xorshift64 and synchronous IDM updates yield 100% reproducible trajectories.
    #[test]
    fn same_seed_produces_identical_positions_after_1000_steps() {
        let mut sim_a = Simulation::new(500.0, 0.4, 987654321);
        let mut sim_b = Simulation::new(500.0, 0.4, 987654321);

        for _ in 0..1_000 {
            sim_a.step();
            sim_b.step();
        }

        assert!(!sim_a.cars.is_empty(), "Expected cars to have spawned");
        assert_eq!(sim_a.cars, sim_b.cars);
    }

    // Verifies steady-state single-lane saturation flow lies in a realistic IDM range (1200..2200 veh/h).
    // Also prints the measured Rust saturation flow so cross-simulator comparisons can inspect it.
    #[test]
    fn measure_rust_saturation_flow() {
        let sat = Simulation::measure_saturation_flow(250.0);
        println!("Measured Rust saturation flow = {sat:.1} veh/h");
        assert!(sat > 1200.0 && sat < 2200.0, "Unexpected saturation flow: {sat}");
    }
}
