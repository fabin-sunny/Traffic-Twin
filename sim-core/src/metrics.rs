// Simulation metrics collector tracking halting queues, per-vehicle delay (including unfinished), max queue, and vehicles served.

/// Speed threshold (m/s) below which a vehicle is considered queued/halting.
pub const HALTING_SPEED_MPS: f64 = 0.5;

/// Speed threshold (m/s) below which a vehicle accumulates approach delay.
pub const DELAY_SPEED_MPS: f64 = 5.0;

/// Default warmup duration (seconds) ignored before collecting steady-state metrics.
pub const DEFAULT_WARMUP_SECONDS: f64 = 300.0;

/// Immutable summary of aggregated simulation performance metrics including unfinished vehicles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetricsSummary {
    pub avg_delay: f64,
    pub avg_queue: f64,
    pub max_queue: usize,
    pub vehicles_served: usize,
    pub end_backlog: usize,
}

/// Collects per-step queue statistics, completed-vehicle delays, and stop-line throughput.
#[derive(Debug, Clone, PartialEq)]
pub struct Metrics {
    pub warmup_seconds: f64,
    queue_sum: usize,
    sample_count: usize,
    max_queue: usize,
    current_queue: usize,
    total_delay: f64,
    completed_vehicles: usize,
    vehicles_served: usize,
}

impl Metrics {
    // Creates a Metrics collector that ignores statistics before `warmup_seconds`.
    // Allows headless experiments to skip initial empty-road warmup while live UIs can use 0.0 s.
    pub fn new(warmup_seconds: f64) -> Self {
        Self {
            warmup_seconds,
            queue_sum: 0,
            sample_count: 0,
            max_queue: 0,
            current_queue: 0,
            total_delay: 0.0,
            completed_vehicles: 0,
            vehicles_served: 0,
        }
    }

    // Records halting vehicle counts and any vehicles that crossed the stop line on this tick.
    // Updates current_queue continuously for live display while gating cumulative stats by warmup_seconds.
    pub fn record_step(
        &mut self,
        time: f64,
        halting_per_arm: [usize; 4],
        crossed_delays: &[f64],
    ) {
        let total_halting: usize = halting_per_arm.iter().sum();
        self.current_queue = total_halting;

        if time + 1e-6 < self.warmup_seconds {
            return;
        }

        self.queue_sum += total_halting;
        self.sample_count += 1;
        if total_halting > self.max_queue {
            self.max_queue = total_halting;
        }

        for &delay in crossed_delays {
            self.total_delay += delay;
            self.completed_vehicles += 1;
            self.vehicles_served += 1;
        }
    }

    // Returns average delay in seconds across vehicles that completed their approach after warmup.
    // Returns 0.0 before any vehicles have crossed the stop line.
    pub fn avg_delay(&self) -> f64 {
        if self.completed_vehicles == 0 {
            0.0
        } else {
            self.total_delay / (self.completed_vehicles as f64)
        }
    }

    // Computes average delay including vehicles still on the road and still in the entry backlog at `end_time`.
    // Prevents oversaturated runs with stuck queues from under-reporting delay.
    pub fn avg_delay_with_unfinished(
        &self,
        end_time: f64,
        on_road_delays: &[f64],
        pending_gen_times: &[f64],
    ) -> f64 {
        let mut sum_delay = self.total_delay;
        for &d in on_road_delays {
            sum_delay += d;
        }
        for &gen_t in pending_gen_times {
            sum_delay += (end_time - gen_t.max(self.warmup_seconds)).max(0.0);
        }
        let denom = self.completed_vehicles + on_road_delays.len() + pending_gen_times.len();
        if denom == 0 {
            0.0
        } else {
            sum_delay / (denom as f64)
        }
    }

    // Returns mean total halting cars across the four arms over all post-warmup steps.
    // Gives a single steady-state congestion metric for comparing controller timings.
    pub fn avg_queue(&self) -> f64 {
        if self.sample_count == 0 {
            0.0
        } else {
            (self.queue_sum as f64) / (self.sample_count as f64)
        }
    }

    // Returns the instantaneous total number of halting cars on the current step.
    // Used by the browser HUD to show live queue buildup as lights change.
    pub fn current_queue(&self) -> usize {
        self.current_queue
    }

    // Returns the peak total halting queue length observed after warmup.
    // Highlights worst-case spillback risk under a given signal plan.
    pub fn max_queue(&self) -> usize {
        self.max_queue
    }

    // Returns the total count of vehicles served past their stop line after warmup.
    // Measures junction capacity served during the evaluation window.
    pub fn vehicles_served(&self) -> usize {
        self.vehicles_served
    }

    // Packages headline metrics including unfinished on-road and entry-backlog vehicle delays.
    // Matches the exact final summary definition implemented in training/sumo/metrics_sumo.py.
    pub fn summary_with_unfinished(
        &self,
        end_time: f64,
        on_road_delays: &[f64],
        pending_gen_times: &[f64],
    ) -> MetricsSummary {
        MetricsSummary {
            avg_delay: self.avg_delay_with_unfinished(end_time, on_road_delays, pending_gen_times),
            avg_queue: self.avg_queue(),
            max_queue: self.max_queue(),
            vehicles_served: self.vehicles_served(),
            end_backlog: pending_gen_times.len(),
        }
    }
}
