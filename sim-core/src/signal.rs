// Traffic signal phase state machine, timing configuration, plug-in Controller trait, and FixedTimeController.

/// Default clearance and safety timing durations in seconds.
pub const DEFAULT_YELLOW_DURATION: f64 = 3.0;
pub const DEFAULT_ALL_RED_DURATION: f64 = 2.0;
pub const DEFAULT_MIN_GREEN_DURATION: f64 = 7.0;

/// Represents the active state of the intersection signal state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Green(usize),
    Yellow(usize),
    AllRed,
}

/// Configurable safety timing parameters enforced by World regardless of controller requests.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignalTiming {
    pub yellow_duration: f64,
    pub all_red_duration: f64,
    pub min_green_duration: f64,
}

impl Default for SignalTiming {
    // Returns standard signal timing defaults: 3 s yellow, 2 s all-red, and 7 s minimum green.
    // Provides safe clearance intervals so conflicting movements never share a green light.
    fn default() -> Self {
        Self {
            yellow_duration: DEFAULT_YELLOW_DURATION,
            all_red_duration: DEFAULT_ALL_RED_DURATION,
            min_green_duration: DEFAULT_MIN_GREEN_DURATION,
        }
    }
}

/// Read-only intersection snapshot passed to a traffic signal controller each step.
#[derive(Debug, Clone, PartialEq)]
pub struct Observation {
    pub queue_lengths: [usize; 4],
    pub current_phase: usize,
    pub time_in_phase: f64,
    pub time: f64,
}

/// Plug-in interface for signal control strategies (fixed-time, heuristic, or learned policies).
pub trait Controller {
    // Given the current traffic observation, returns the phase index the controller wants active.
    // World's safety layer decides when switching is actually permitted.
    fn decide(&mut self, obs: &Observation) -> usize;

    // Optional hook to update symmetric green duration dynamically (used by fixed-time UI controls).
    // Non-fixed controllers can keep this default no-op implementation.
    fn set_green_duration(&mut self, _seconds: f64) {}
}

/// Classic fixed-time signal controller supporting independent green durations for phase 0 and phase 1.
#[derive(Debug, Clone)]
pub struct FixedTimeController {
    pub green_durations: [f64; 2],
    pub num_phases: usize,
}

impl FixedTimeController {
    // Creates a symmetric FixedTimeController using the same green duration for both phases.
    // Preserves convenience for equal-split baselines and browser slider adjustments.
    pub fn new(green_duration: f64, num_phases: usize) -> Self {
        Self {
            green_durations: [green_duration, green_duration],
            num_phases: num_phases.max(1),
        }
    }

    // Creates a two-phase FixedTimeController with independent phase-0 and phase-1 green times.
    // Used by Webster timing and the two-parameter (green_A, green_B) grid sweep.
    pub fn with_greens(green_phase0: f64, green_phase1: f64) -> Self {
        Self {
            green_durations: [green_phase0, green_phase1],
            num_phases: 2,
        }
    }
}

impl Controller for FixedTimeController {
    // Requests the next phase once `time_in_phase` reaches the current phase's green duration.
    // Uses a 1e-6 epsilon so 0.1 s floating-point sums don't overshoot by an extra tick.
    fn decide(&mut self, obs: &Observation) -> usize {
        let target_green = self.green_durations[obs.current_phase % 2];
        if obs.time_in_phase + 1e-6 >= target_green {
            (obs.current_phase + 1) % self.num_phases
        } else {
            obs.current_phase
        }
    }

    // Updates both phases' green duration when adjusted by the user in the browser UI.
    // Allows live tuning of signal cycle timing without recreating the simulation world.
    fn set_green_duration(&mut self, seconds: f64) {
        let clamped = seconds.max(1.0);
        self.green_durations = [clamped, clamped];
    }
}

/// Queue-based heuristic controller switching when opposing-phase queues exceed active queues by >= k.
#[derive(Debug, Clone)]
pub struct QueueHeuristicController {
    pub k_threshold: isize,
    pub arm_phases: [usize; 4],
}

impl QueueHeuristicController {
    // Creates a QueueHeuristicController with threshold `k_threshold` and known arm-to-phase mapping.
    // Matches the heuristic evaluated in SUMO baselines so both simulators can compare identically.
    pub fn new(k_threshold: isize, arm_phases: [usize; 4]) -> Self {
        Self {
            k_threshold,
            arm_phases,
        }
    }
}

impl Controller for QueueHeuristicController {
    // Switches to the opposing phase whenever total opposing halting cars exceed active halting cars by >= k.
    // Relies on World's safety layer to enforce minimum green, yellow, and all-red clearance intervals.
    fn decide(&mut self, obs: &Observation) -> usize {
        let mut current_q: isize = 0;
        let mut other_q: isize = 0;
        for (idx, &q) in obs.queue_lengths.iter().enumerate() {
            if self.arm_phases[idx] == obs.current_phase {
                current_q += q as isize;
            } else {
                other_q += q as isize;
            }
        }
        if (other_q - current_q) >= self.k_threshold {
            (obs.current_phase + 1) % 2
        } else {
            obs.current_phase
        }
    }
}
