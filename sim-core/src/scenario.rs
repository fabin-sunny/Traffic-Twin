// Traffic demand scenarios calibrated by critical flow ratio Y (0.60-0.85 normal, >0.9 overload stress test).

/// Supported arrival demand profiles for evaluating signal timing strategies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scenario {
    Balanced,
    Asymmetric,
    Shifting,
    Overload,
}

impl Scenario {
    // Converts an integer UI/CLI identifier into a Scenario variant.
    // Defaults to Balanced for unrecognized IDs so invalid inputs stay safe.
    pub fn from_id(id: u32) -> Self {
        match id {
            0 => Self::Balanced,
            1 => Self::Asymmetric,
            2 => Self::Shifting,
            3 => Self::Overload,
            _ => Self::Balanced,
        }
    }

    // Returns the lowercase scenario name used in CSV output and UI labels.
    // Keeps experiment results readable and consistent across scripts.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Balanced => "balanced",
            Self::Asymmetric => "asymmetric",
            Self::Shifting => "shifting",
            Self::Overload => "overload",
        }
    }

    // Returns the three primary calibrated scenarios (Y in 0.60-0.85) for standard sweeps.
    // Overload is kept separately as an explicit stress-test scenario.
    pub fn primary_all() -> [Self; 3] {
        [Self::Balanced, Self::Asymmetric, Self::Shifting]
    }

    // Returns all four scenarios including the Overload stress test.
    // Used when reporting flow ratios, capacity utilization, and Y > 0.9 warnings.
    pub fn all() -> [Self; 4] {
        [Self::Balanced, Self::Asymmetric, Self::Shifting, Self::Overload]
    }

    // Computes per-arm arrival demand in vehicles per hour at simulated `time` (seconds).
    // Calibrated against measured saturation flow (~1410-1440 veh/h):
    //   balanced   : 450 / 450   -> Y ≈ 0.625-0.638
    //   asymmetric : 750 / 250   -> Y ≈ 0.694-0.709
    //   shifting   : 750 / 250 swapped halfway at 1800 s -> Y ≈ 0.694-0.709
    //   overload   : 950 / 400   -> Y ≈ 0.938-0.957 (> 0.90 stress test)
    pub fn demand_vph(&self, time: f64, arm_phases: &[usize; 4]) -> [f64; 4] {
        match self {
            Self::Balanced => [450.0; 4],
            Self::Asymmetric => std::array::from_fn(|i| {
                if arm_phases[i] == 0 {
                    750.0
                } else {
                    250.0
                }
            }),
            Self::Shifting => {
                // Swap heavy demand from phase 0 to phase 1 halfway through a 3,600 s episode (at 1,800 s).
                let heavy_phase = if time < 1800.0 { 0 } else { 1 };
                std::array::from_fn(|i| {
                    if arm_phases[i] == heavy_phase {
                        750.0
                    } else {
                        250.0
                    }
                })
            }
            Self::Overload => std::array::from_fn(|i| {
                if arm_phases[i] == 0 {
                    950.0
                } else {
                    400.0
                }
            }),
        }
    }
}

// Converts an hourly vehicle demand rate (veh/h) into per-second spawn rate (veh/s).
// Simulation::step() multiplies spawn_rate by dt (0.1 s) to get per-step arrival probability.
pub fn vph_to_rate(vph: f64) -> f64 {
    vph.max(0.0) / 3600.0
}
