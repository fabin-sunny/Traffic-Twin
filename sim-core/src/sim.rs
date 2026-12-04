// Pure-Rust single-lane traffic simulation using a fixed time step and the Intelligent Driver Model (IDM).

use crate::car::{Car, DEFAULT_CAR_LENGTH};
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

/// Single-lane road traffic simulation driven by IDM car-following physics.
#[derive(Debug, Clone)]
pub struct Simulation {
    pub road_length: f64,
    pub dt: f64,
    pub time: f64,
    pub cars: Vec<Car>,
    pub spawn_rate: f64,
    pub stop_line: Option<f64>,
    rng: Xorshift64,
    next_car_id: u64,
}

impl Simulation {
    // Creates a new single-lane Simulation with a fixed 0.1 s step and a deterministic RNG seed.
    // Initializes an empty road with no active stop line so callers can configure obstacles as needed.
    pub fn new(road_length: f64, spawn_rate: f64, seed: u64) -> Self {
        Self {
            road_length,
            dt: FIXED_DT,
            time: 0.0,
            cars: Vec::new(),
            spawn_rate,
            stop_line: None,
            rng: Xorshift64::new(seed),
            next_car_id: 1,
        }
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
    // Taking the minimum acceleration ensures the car neither rear-ends a leader nor crosses a stop line.
    fn compute_acceleration(&self, car: &Car, leader: Option<&Car>) -> f64 {
        let mut accel = Self::idm_free_accel(car.speed);

        if let Some(ahead) = leader {
            let gap_to_car = ahead.position - ahead.length - car.position;
            accel = accel.min(Self::idm_follow_accel(car.speed, gap_to_car, ahead.speed));
        }

        if let Some(line_pos) = self.stop_line {
            if car.position <= line_pos {
                let gap_to_line = line_pos - car.position;
                accel = accel.min(Self::idm_follow_accel(car.speed, gap_to_line, 0.0));
            }
        }

        accel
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

    // Advances the simulation by one fixed 0.1 s step: updates speeds/positions, despawns, and spawns.
    // Computes all accelerations synchronously before moving cars so cars react to the same tick state.
    pub fn step(&mut self) {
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

        // Update speed first (clamped >= 0), then integrate position using the updated speed.
        for (car, accel) in self.cars.iter_mut().zip(accels.into_iter()) {
            car.speed = (car.speed + accel * self.dt).max(0.0);
            car.position += car.speed * self.dt;
        }

        // Remove cars that have driven past the end of the road.
        let road_length = self.road_length;
        self.cars.retain(|car| car.position <= road_length);

        // Probabilistically spawn a car at position 0 with probability spawn_rate * dt if space allows.
        let spawn_prob = (self.spawn_rate * self.dt).clamp(0.0, 1.0);
        if self.rng.next_f64() < spawn_prob && self.has_spawn_space() {
            let id = self.next_car_id;
            self.next_car_id += 1;
            self.cars.push(Car::new(id, 0.0, 0.0, DEFAULT_CAR_LENGTH));
        }

        self.time += self.dt;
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
}
