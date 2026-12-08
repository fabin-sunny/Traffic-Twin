// World orchestrator combining four Simulation arms, signal state machine, safety layer, yellow rule, and metrics.

use wasm_bindgen::prelude::*;

use crate::metrics::{Metrics, MetricsSummary, HALTING_SPEED_MPS};
use crate::scenario::{vph_to_rate, Scenario};
use crate::signal::{Controller, FixedTimeController, Observation, Phase, SignalTiming};
use crate::sim::{Simulation, FIXED_DT};

/// Default green duration in seconds for browser-initialized fixed-time control.
const DEFAULT_GREEN_DURATION: f64 = 30.0;

/// Default road arm lengths (m) and signal phases matching web/public/arms.json.
pub const KALADY_ARM_LENGTHS: [f64; 4] = [183.772, 250.0, 236.9, 250.0];
pub const KALADY_ARM_PHASES: [usize; 4] = [1, 0, 1, 0];

/// WASM-exported multi-arm junction world with signal state machine, safety enforcement, and metrics.
#[wasm_bindgen]
pub struct World {
    sims: [Simulation; 4],
    arm_phases: [usize; 4],
    seed: u64,
    stop_lines: [f64; 4],
    phase_state: Phase,
    time_in_state: f64,
    target_phase: usize,
    timing: SignalTiming,
    controller: Box<dyn Controller>,
    scenario: Scenario,
    metrics: Metrics,
    phase_changes: usize,
    longest_green_s: f64,
    switch_requests: usize,
    green_decisions: usize,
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

impl World {
    // Creates a World with custom controller, scenario, timing, and warmup duration for native runs/tests.
    // Keeps WASM constructor ergonomic while letting Rust experiments plug in any Controller or Scenario.
    pub fn with_options(
        seed: u64,
        arm_lengths: [f64; 4],
        arm_phases: [usize; 4],
        controller: Box<dyn Controller>,
        scenario: Scenario,
        timing: SignalTiming,
        warmup_seconds: f64,
    ) -> Self {
        let initial_demand = scenario.demand_vph(0.0, &arm_phases);
        let sims = std::array::from_fn(|i| {
            let arm_seed = derive_arm_seed(seed, i);
            let mut sim = Simulation::new(arm_lengths[i], vph_to_rate(initial_demand[i]), arm_seed);
            sim.warmup_time = warmup_seconds;
            sim
        });

        let mut world = Self {
            sims,
            arm_phases,
            seed,
            stop_lines: arm_lengths,
            phase_state: Phase::Green(0),
            time_in_state: 0.0,
            target_phase: 0,
            timing,
            controller,
            scenario,
            metrics: Metrics::new(warmup_seconds),
            phase_changes: 0,
            longest_green_s: 0.0,
            switch_requests: 0,
            green_decisions: 0,
            buffer: Vec::new(),
        };
        world.apply_signal_stop_lines();
        world.refresh_buffer();
        world
    }

    // Returns a reference to the current Phase state (Green, Yellow, or AllRed).
    // Used by native tests and inspection tools to verify signal state transitions.
    pub fn phase_state(&self) -> Phase {
        self.phase_state
    }

    // Returns a read-only reference to the accumulated Metrics collector.
    // Used by the native experiment binary to inspect post-warmup stats.
    pub fn metrics(&self) -> &Metrics {
        &self.metrics
    }

    // Computes final MetricsSummary including vehicles still on the road and in the entry backlog.
    // Ensures oversaturated runs account for stuck vehicles' waiting times alongside served vehicles.
    pub fn final_summary(&self) -> MetricsSummary {
        let on_road_delays: Vec<f64> = self
            .sims
            .iter()
            .flat_map(|sim| sim.cars.iter().map(|car| car.delay))
            .collect();
        let pending_gen_times: Vec<f64> = self
            .sims
            .iter()
            .flat_map(|sim| sim.pending_timestamps())
            .collect();
        self.metrics
            .summary_with_unfinished(self.time(), &on_road_delays, &pending_gen_times)
    }

    // Returns completed green-to-green phase transitions observed over the simulation.
    // Used alongside longest_green_s and switch_frac to compare controller switching behavior.
    pub fn phase_changes(&self) -> usize {
        self.phase_changes
    }

    // Returns the longest continuous green duration (seconds) observed in this simulation.
    // Used to detect greedy over-switching or phase-starvation behavior.
    pub fn longest_green_s(&self) -> f64 {
        self.longest_green_s
    }

    // Returns the fraction of green decision ticks on which the controller requested a switch.
    // Provides a direct counterpart to SUMO's switch-request fraction diagnostic.
    pub fn switch_frac(&self) -> f64 {
        if self.green_decisions == 0 {
            0.0
        } else {
            self.switch_requests as f64 / self.green_decisions as f64
        }
    }

    // Returns mutable access to a specific arm's Simulation for unit test setup.
    // Allows tests to place cars at exact positions/speeds when testing the yellow rule.
    pub fn sim_mut(&mut self, arm_index: usize) -> &mut Simulation {
        &mut self.sims[arm_index]
    }

    // Returns read-only access to a specific arm's Simulation for unit test assertions.
    // Allows tests to inspect per-arm stop lines and vehicle states directly.
    pub fn sim(&self, arm_index: usize) -> &Simulation {
        &self.sims[arm_index]
    }

    // Applies the current Phase state to each arm's stop_line (None for active green, Some(len) otherwise).
    // Ensures conflicting approaches always have a physical stop line barrier active.
    fn apply_signal_stop_lines(&mut self) {
        for (i, sim) in self.sims.iter_mut().enumerate() {
            let is_green = matches!(self.phase_state, Phase::Green(p) if self.arm_phases[i] == p);
            sim.stop_line = if is_green {
                None
            } else {
                Some(self.stop_lines[i])
            };
        }
    }

    // Updates the signal state machine by asking the controller and enforcing min-green, yellow, and all-red.
    // Triggers the yellow-light commitment rule when an arm transitions out of Green.
    fn update_signal_state(&mut self, queue_lengths: [usize; 4]) {
        match self.phase_state {
            Phase::Green(active_phase) => {
                let obs = Observation {
                    queue_lengths,
                    current_phase: active_phase,
                    time_in_phase: self.time_in_state,
                    time: self.sims[0].time,
                };
                let desired = self.controller.decide(&obs);
                self.green_decisions += 1;
                if desired != active_phase {
                    self.switch_requests += 1;
                }

                // Safety layer: only allow switching after minimum green duration has elapsed.
                if desired != active_phase && self.time_in_state + 1e-6 >= self.timing.min_green_duration
                {
                    self.target_phase = desired;
                    self.phase_state = Phase::Yellow(active_phase);
                    self.time_in_state = 0.0;

                    // Yellow rule: commit cars that cannot stop comfortably before their stop line.
                    for (i, sim) in self.sims.iter_mut().enumerate() {
                        if self.arm_phases[i] == active_phase {
                            sim.mark_yellow_committed(self.stop_lines[i]);
                        }
                    }
                    self.apply_signal_stop_lines();
                }
            }
            Phase::Yellow(_) => {
                if self.time_in_state + 1e-6 >= self.timing.yellow_duration {
                    self.phase_state = Phase::AllRed;
                    self.time_in_state = 0.0;
                    self.apply_signal_stop_lines();
                }
            }
            Phase::AllRed => {
                if self.time_in_state + 1e-6 >= self.timing.all_red_duration {
                    let next_phase = self.target_phase;
                    self.phase_state = Phase::Green(next_phase);
                    self.time_in_state = 0.0;
                    self.phase_changes += 1;
                    for (i, sim) in self.sims.iter_mut().enumerate() {
                        if self.arm_phases[i] == next_phase {
                            sim.clear_committed();
                        }
                    }
                    self.apply_signal_stop_lines();
                }
            }
        }
    }
}

#[wasm_bindgen]
impl World {
    // Creates a WASM World with four Simulation instances, per-arm phases, and a 30 s FixedTimeController.
    // Uses 0.0 s warmup so live delay, queue, and throughput metrics update immediately in the browser HUD.
    #[wasm_bindgen(constructor)]
    pub fn new(seed: u32, arm_lengths: &[f64], arm_phases: &[usize]) -> World {
        assert_eq!(arm_lengths.len(), 4, "World expects exactly 4 arm lengths");
        assert_eq!(arm_phases.len(), 4, "World expects exactly 4 arm phases");

        let lengths = [arm_lengths[0], arm_lengths[1], arm_lengths[2], arm_lengths[3]];
        let phases = [arm_phases[0], arm_phases[1], arm_phases[2], arm_phases[3]];
        let controller = Box::new(FixedTimeController::new(DEFAULT_GREEN_DURATION, 2));

        Self::with_options(
            u64::from(seed),
            lengths,
            phases,
            controller,
            Scenario::Balanced,
            SignalTiming::default(),
            0.0,
        )
    }

    // Advances the signal controller/state machine, updates demand rates, steps all four arms, and records metrics.
    // Synchronizing signal updates, physics, metrics, and the f32 export buffer keeps every frame consistent.
    pub fn step(&mut self) {
        let queue_lengths: [usize; 4] =
            std::array::from_fn(|i| self.sims[i].halting_count(HALTING_SPEED_MPS));

        self.update_signal_state(queue_lengths);

        // Update time-varying demand rates (veh/h -> cars/s) before stepping each arm.
        let current_time = self.sims[0].time;
        let demands_vph = self.scenario.demand_vph(current_time, &self.arm_phases);
        for (i, sim) in self.sims.iter_mut().enumerate() {
            sim.spawn_rate = vph_to_rate(demands_vph[i]);
        }

        let mut all_crossed_delays = Vec::new();
        for sim in &mut self.sims {
            let mut crossed = sim.step();
            all_crossed_delays.append(&mut crossed);
        }

        let post_step_queues: [usize; 4] =
            std::array::from_fn(|i| self.sims[i].halting_count(HALTING_SPEED_MPS));
        self.metrics
            .record_step(self.sims[0].time, post_step_queues, &all_crossed_delays);

        self.time_in_state += FIXED_DT;
        if matches!(self.phase_state, Phase::Green(_)) && self.time_in_state > self.longest_green_s
        {
            self.longest_green_s = self.time_in_state;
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
    // Allows the frontend renderer to place each arm's stop-line bar and signal light accurately.
    pub fn stop_line(&self, arm_index: usize) -> f32 {
        self.stop_lines.get(arm_index).copied().unwrap_or(0.0) as f32
    }

    // Returns the signal color code for the requested arm: 0 = Green, 1 = Yellow, 2 = Red.
    // Gives JavaScript a simple integer per arm for drawing colored traffic light indicators.
    pub fn arm_signal_color(&self, arm_index: usize) -> u8 {
        let Some(&arm_phase) = self.arm_phases.get(arm_index) else {
            return 2;
        };
        match self.phase_state {
            Phase::Green(p) if p == arm_phase => 0,
            Phase::Yellow(p) if p == arm_phase => 1,
            _ => 2,
        }
    }

    // Returns a human-readable label for the current intersection signal state.
    // Displayed in the browser overlay so users can see Green, Yellow, and All-Red transitions.
    pub fn phase_state_label(&self) -> String {
        match self.phase_state {
            Phase::Green(p) => format!("Phase {p}: Green"),
            Phase::Yellow(p) => format!("Phase {p}: Yellow"),
            Phase::AllRed => "All-Red".to_string(),
        }
    }

    // Updates the active traffic demand scenario from a UI dropdown selection (0, 1, or 2).
    // Lets the user switch between Balanced, Asymmetric, and Shifting demand live in the browser.
    pub fn set_scenario(&mut self, scenario_id: u32) {
        self.scenario = Scenario::from_id(scenario_id);
    }

    // Updates the fixed-time controller's green duration in seconds from the browser UI slider.
    // Lets the user experiment with short vs. long green splits in real time.
    pub fn set_green_duration(&mut self, green_seconds: f64) {
        self.controller.set_green_duration(green_seconds);
    }

    // Returns the average approach delay including vehicles currently still waiting on the road or backlog.
    // Exposed to the browser HUD overlay and matches the final experiment delay definition.
    pub fn avg_delay(&self) -> f64 {
        self.final_summary().avg_delay
    }

    // Returns the current total number of halting cars (< 0.5 m/s) across all four arms.
    // Exposed to the browser HUD overlay as live queue length.
    pub fn queue_length(&self) -> usize {
        self.metrics.current_queue()
    }

    // Returns the mean halting queue length over the collected window.
    // Exposed to JS for summary display alongside instantaneous queue length.
    pub fn avg_queue(&self) -> f64 {
        self.metrics.avg_queue()
    }

    // Returns the peak halting queue length observed so far.
    // Exposed to JS for monitoring worst-case queue buildup.
    pub fn max_queue(&self) -> usize {
        self.metrics.max_queue()
    }

    // Returns the total number of cars served across their stop line after warmup.
    // Exposed to the browser HUD overlay as live throughput.
    pub fn throughput(&self) -> usize {
        self.metrics.vehicles_served()
    }

    // Returns the total number of generated vehicles still waiting in entry backlogs across all arms.
    // Used by native experiments, conservation checks, and agreement scripts.
    pub fn backlog_len(&self) -> usize {
        self.sims.iter().map(|sim| sim.pending_len()).sum()
    }

    // Returns the total number of vehicles generated across all four arms since time 0.
    // Used to verify vehicle conservation and report generated demand counts.
    pub fn total_generated(&self) -> usize {
        self.sims.iter().map(|sim| sim.total_generated).sum()
    }

    // Returns the total number of vehicles inserted onto the four roads since time 0.
    // Equals total_generated minus remaining entry backlog.
    pub fn total_inserted(&self) -> usize {
        self.sims.iter().map(|sim| sim.total_inserted).sum()
    }

    // Returns the total number of vehicles discharged past road ends since time 0.
    // Used alongside on-road count and backlog to verify exact vehicle conservation.
    pub fn total_discharged(&self) -> usize {
        self.sims.iter().map(|sim| sim.total_discharged).sum()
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
    use crate::car::{Car, DEFAULT_CAR_LENGTH};
    use crate::metrics::DEFAULT_WARMUP_SECONDS;
    use crate::sim::COMFORT_DECEL_B;

    // Dummy controller that immediately requests switching phases every single step.
    // Used to verify World's safety layer enforces minimum green, yellow, and all-red durations.
    struct EagerSwitchController;

    impl Controller for EagerSwitchController {
        // Always requests the opposite phase to test minimum-green enforcement.
        fn decide(&mut self, obs: &Observation) -> usize {
            (obs.current_phase + 1) % 2
        }
    }

    // Verifies that each arm receives a distinct derived seed and does not mirror other arms.
    // Ensures realistic, independent traffic arrivals on the four approaches.
    #[test]
    fn arms_do_not_mirror_each_other() {
        let mut world = World::new(42, &KALADY_ARM_LENGTHS, &KALADY_ARM_PHASES);

        for _ in 0..400 {
            world.step();
        }

        // At least two arms of identical length (arms 1 and 3, both 250 m) must differ.
        assert_ne!(world.sims[1].cars, world.sims[3].cars);
        assert_eq!(world.buffer_len(), world.car_count() * 3);
    }

    // Verifies that a FixedTimeController cycle lasts the exact expected duration (green + yellow + all_red).
    // With 15 s green, 3 s yellow, and 2 s all-red per phase, a full 2-phase cycle must last exactly 40.0 s.
    #[test]
    fn signal_cycle_lasts_exact_duration() {
        let controller = Box::new(FixedTimeController::new(15.0, 2));
        let mut world = World::with_options(
            1,
            KALADY_ARM_LENGTHS,
            KALADY_ARM_PHASES,
            controller,
            Scenario::Balanced,
            SignalTiming::default(),
            0.0,
        );

        assert_eq!(world.phase_state(), Phase::Green(0));

        // 150 steps = 15.0 s: still Green(0) during steps 0..149, switches to Yellow(0) on step 150.
        for _ in 0..150 {
            world.step();
            assert_eq!(world.phase_state(), Phase::Green(0));
        }
        world.step();
        assert_eq!(world.phase_state(), Phase::Yellow(0));

        // Yellow(0) lasts 30 steps (3.0 s), switching to AllRed on the 30th step after transition.
        for _ in 0..29 {
            world.step();
            assert_eq!(world.phase_state(), Phase::Yellow(0));
        }
        world.step();
        assert_eq!(world.phase_state(), Phase::AllRed);

        // AllRed lasts 20 steps (2.0 s), switching to Green(1) at 20.0 s.
        for _ in 0..19 {
            world.step();
            assert_eq!(world.phase_state(), Phase::AllRed);
        }
        world.step();
        assert_eq!(world.phase_state(), Phase::Green(1));
        assert!((world.time() - 20.1).abs() < 1e-6);

        // Phase 1 takes another 200 steps (20.0 s) to cycle back to Green(0) at 40.0 s.
        for _ in 0..199 {
            world.step();
        }
        assert_eq!(world.phase_state(), Phase::AllRed);
        world.step();
        assert_eq!(world.phase_state(), Phase::Green(0));
        assert!((world.time() - 40.1).abs() < 1e-6);
    }

    // Verifies that conflicting phases are never green simultaneously and min green is enforced.
    // Tests an eager controller requesting immediate switches and confirms safety intervals hold.
    #[test]
    fn conflicting_phases_are_never_green_together() {
        let mut world = World::with_options(
            7,
            KALADY_ARM_LENGTHS,
            KALADY_ARM_PHASES,
            Box::new(EagerSwitchController),
            Scenario::Balanced,
            SignalTiming::default(),
            0.0,
        );

        // Even with EagerSwitchController, Green(0) must last at least 7.0 s (70 steps).
        for step_idx in 0..70 {
            world.step();
            assert_eq!(
                world.phase_state(),
                Phase::Green(0),
                "Minimum green violated at step {step_idx}"
            );
        }

        for step_idx in 0..2_000 {
            world.step();
            let phase0_open = world
                .sims
                .iter()
                .enumerate()
                .any(|(i, sim)| world.arm_phases[i] == 0 && sim.stop_line.is_none());
            let phase1_open = world
                .sims
                .iter()
                .enumerate()
                .any(|(i, sim)| world.arm_phases[i] == 1 && sim.stop_line.is_none());

            assert!(
                !(phase0_open && phase1_open),
                "Conflicting phases open simultaneously at step {step_idx}"
            );
        }
    }

    // Verifies the yellow rule and confirms no uncommitted car ever crosses a red/yellow stop line.
    // Tests both an explicit committed-vs-uncommitted pair at yellow onset and a full multi-cycle run.
    #[test]
    fn no_uncommitted_car_crosses_red_stop_line() {
        // Explicit yellow-rule unit check on arm 1 (phase 0, length 250 m):
        // Car A is 10 m from the line at 11 m/s (braking dist = 121 / 4 = 30.25 m > 10 m -> committed).
        // Car B is 40 m behind at 11 m/s (braking dist = 30.25 m < 40 m -> must stop before 250 m).
        let controller = Box::new(FixedTimeController::new(7.0, 2));
        let mut world = World::with_options(
            1,
            KALADY_ARM_LENGTHS,
            KALADY_ARM_PHASES,
            controller,
            Scenario::Balanced,
            SignalTiming::default(),
            0.0,
        );
        // Disable spawning so only our two test cars are evaluated.
        world.sims[1].spawn_rate = 0.0;
        // Advance 70 steps (7.0 s) so the next step triggers Green(0) -> Yellow(0).
        for _ in 0..70 {
            world.step();
            world.sims[1].cars.clear();
        }
        world.sims[1]
            .cars
            .push(Car::new(100, 240.0, 11.0, DEFAULT_CAR_LENGTH));
        world.sims[1]
            .cars
            .push(Car::new(101, 210.0, 11.0, DEFAULT_CAR_LENGTH));

        // Step 70 triggers Green(0) -> Yellow(0) and marks Car 100 committed, Car 101 uncommitted.
        world.step();
        assert_eq!(world.phase_state(), Phase::Yellow(0));
        let committed_flag = world.sims[1].cars.iter().find(|c| c.id == 100).unwrap().committed;
        let uncommitted_flag = world.sims[1].cars.iter().find(|c| c.id == 101).unwrap().committed;
        assert!(committed_flag, "Close car exceeding braking dist must be committed");
        assert!(!uncommitted_flag, "Far car within braking dist must not be committed");

        // Run through Yellow + AllRed + Phase 1 Green (11.5 s total < 12.0 s Phase 0 red window);
        // Car 100 crosses and despawns, while Car 101 halts cleanly before 250 m.
        for _ in 0..115 {
            world.step();
            for car in &world.sims[1].cars {
                if !car.committed {
                    assert!(
                        car.position <= 250.0,
                        "Uncommitted car crossed stop line: {car:?}"
                    );
                }
            }
        }
        assert!(world.sims[1].cars.iter().all(|c| c.id != 100));
        let stopped_car = world.sims[1].cars.iter().find(|c| c.id == 101).unwrap();
        assert!(stopped_car.position < 250.0);
        assert!(stopped_car.speed < 0.2);

        // Full multi-seed, multi-cycle stress check with live arrivals.
        let mut stress = World::with_options(
            99,
            KALADY_ARM_LENGTHS,
            KALADY_ARM_PHASES,
            Box::new(FixedTimeController::new(20.0, 2)),
            Scenario::Asymmetric,
            SignalTiming::default(),
            0.0,
        );
        for step_idx in 0..3_000 {
            stress.step();
            for (arm_idx, sim) in stress.sims.iter().enumerate() {
                if let Some(line) = sim.stop_line {
                    for car in &sim.cars {
                        if !car.committed {
                            let bd = (car.speed * car.speed) / (2.0 * COMFORT_DECEL_B);
                            assert!(
                                car.position <= line,
                                "Uncommitted car crossed stop line on arm {arm_idx} at step {step_idx}: pos={}, line={line}, speed={}, bd={bd}",
                                car.position,
                                car.speed
                            );
                        }
                    }
                }
            }
        }
    }

    // Verifies that two Worlds initialized with the same seed and settings yield identical metrics.
    // Confirms deterministic experiment reproducibility across 6,000 steps (past the 300 s warmup).
    #[test]
    fn same_seed_produces_identical_metrics() {
        let mut world_a = World::with_options(
            2026,
            KALADY_ARM_LENGTHS,
            KALADY_ARM_PHASES,
            Box::new(FixedTimeController::new(25.0, 2)),
            Scenario::Shifting,
            SignalTiming::default(),
            DEFAULT_WARMUP_SECONDS,
        );
        let mut world_b = World::with_options(
            2026,
            KALADY_ARM_LENGTHS,
            KALADY_ARM_PHASES,
            Box::new(FixedTimeController::new(25.0, 2)),
            Scenario::Shifting,
            SignalTiming::default(),
            DEFAULT_WARMUP_SECONDS,
        );

        for _ in 0..6_000 {
            world_a.step();
            world_b.step();
        }

        assert!(world_a.metrics().vehicles_served() > 0);
        assert_eq!(world_a.final_summary(), world_b.final_summary());
    }

    // Verifies exact vehicle conservation over a full 3,600 s run (generated == discharged + on_road + backlog)
    // and confirms backlog wait time is included in vehicle delay when entry space is temporarily full.
    #[test]
    fn conservation_of_vehicles_over_full_run() {
        let mut world = World::with_options(
            100_000,
            KALADY_ARM_LENGTHS,
            KALADY_ARM_PHASES,
            Box::new(FixedTimeController::new(15.0, 2)),
            Scenario::Asymmetric,
            SignalTiming::default(),
            DEFAULT_WARMUP_SECONDS,
        );

        for _ in 0..36_000 {
            world.step();
        }

        let generated = world.total_generated();
        let inserted = world.total_inserted();
        let discharged = world.total_discharged();
        let on_road = world.car_count();
        let backlog = world.backlog_len();

        assert!(generated > 0);
        assert_eq!(generated, inserted + backlog);
        assert_eq!(inserted, discharged + on_road);
        assert_eq!(generated, discharged + on_road + backlog);

        // Also verify backlog delay attribution directly on a single saturated road.
        let mut sim = Simulation::new(30.0, 10.0, 7);
        sim.stop_line = Some(30.0);
        for _ in 0..200 {
            sim.step();
        }
        assert!(sim.pending_len() > 0, "Expected entry backlog when road is saturated");
        sim.stop_line = None;
        let mut crossed_with_backlog = Vec::new();
        for _ in 0..400 {
            crossed_with_backlog.extend(sim.step());
        }
        assert!(
            crossed_with_backlog.iter().any(|&d| d > 5.0),
            "Expected vehicles released from backlog to include backlog wait time in delay"
        );
    }
}
