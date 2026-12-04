// Vehicle state struct representing a single car moving along a one-lane road.

/// Default passenger car length in meters used when spawning vehicles.
pub const DEFAULT_CAR_LENGTH: f64 = 4.5;

/// Represents a vehicle along a 1D road segment.
/// `position` tracks the front bumper in meters from the start of the road.
#[derive(Debug, Clone, PartialEq)]
pub struct Car {
    pub id: u64,
    pub position: f64,
    pub speed: f64,
    pub length: f64,
}

impl Car {
    // Constructs a new Car with the given identifier, front-bumper position, speed, and length.
    // Tracking the front bumper makes gap checks to stop lines and leading vehicles direct.
    pub fn new(id: u64, position: f64, speed: f64, length: f64) -> Self {
        Self {
            id,
            position,
            speed,
            length,
        }
    }
}
