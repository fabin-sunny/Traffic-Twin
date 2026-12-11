// Parity and alignment tests for v2 observation math, signal state machine, arm metadata, and hand-built car configs.
use serde_json::Value;
use sim_core::car::Car;
use sim_core::scenario::Scenario;
use sim_core::signal::{FixedTimeController, Phase, SignalTiming};
use sim_core::sim::Simulation;
use sim_core::world::{
    build_obs_v2, RawFeatures, World, KALADY_ARM_LENGTHS, KALADY_ARM_PHASES,
};

const OBS_GOLDEN: &[u8] = include_bytes!("data/obs_golden.bin");
const SIGNAL_GOLDEN: &[u8] = include_bytes!("data/signal_golden.bin");
const ARMS_JSON: &str = include_str!("../../web/public/arms.json");
const META_JSON: &str = include_str!("../../training/sumo/junction_meta.json");

fn read_f32_le(bytes: &[u8], idx: usize) -> f32 {
    let off = idx * 4;
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[test]
fn arm_constants_match_arms_json_and_junction_meta() {
    let arms_doc: Value = serde_json::from_str(ARMS_JSON).expect("parse arms.json");
    let meta_doc: Value = serde_json::from_str(META_JSON).expect("parse junction_meta.json");

    let arms = arms_doc["arms"].as_array().expect("arms.json arms array");
    let meta_arms = meta_doc["arms"].as_array().expect("junction_meta.json arms array");
    assert_eq!(arms.len(), 4);
    assert_eq!(meta_arms.len(), 4);

    for i in 0..4 {
        let a_id = arms[i]["id"].as_str().unwrap();
        let m_id = meta_arms[i]["id"].as_str().unwrap();
        assert_eq!(a_id, m_id, "arm {i} id mismatch");

        let a_len = arms[i]["length"].as_f64().unwrap();
        let m_len = meta_arms[i]["length"].as_f64().unwrap();
        assert!((KALADY_ARM_LENGTHS[i] - a_len).abs() < 1e-6, "arm {i} arms.json length");
        assert!((KALADY_ARM_LENGTHS[i] - m_len).abs() < 1e-6, "arm {i} meta length");

        let a_phase = arms[i]["phase"].as_u64().unwrap() as usize;
        let m_phase = meta_arms[i]["phase"].as_u64().unwrap() as usize;
        assert_eq!(KALADY_ARM_PHASES[i], a_phase, "arm {i} arms.json phase");
        assert_eq!(KALADY_ARM_PHASES[i], m_phase, "arm {i} meta phase");
    }
}

#[test]
fn build_obs_v2_matches_obs_golden() {
    let rec_floats = 46usize;
    let rec_bytes = rec_floats * 4;
    assert_eq!(OBS_GOLDEN.len(), 700 * rec_bytes);

    let mut max_err = 0.0_f32;
    for (rec_idx, chunk) in OBS_GOLDEN.chunks_exact(rec_bytes).enumerate() {
        let f = |i: usize| read_f32_le(chunk, i);
        let queues = [f(0) as f64, f(1) as f64, f(2) as f64, f(3) as f64];
        let near_100m = [f(4) as f64, f(5) as f64, f(6) as f64, f(7) as f64];
        let lead_waits = [f(8) as f64, f(9) as f64, f(10) as f64, f(11) as f64];
        let backlog = [f(12) as f64, f(13) as f64, f(14) as f64, f(15) as f64];
        let arm_lengths = [f(16) as f64, f(17) as f64, f(18) as f64, f(19) as f64];
        let active_phase = f(20).round() as usize;
        let time_in_state = f(21) as f64;
        let mode_code = f(22).round() as i32;
        let phase_state = match mode_code {
            0 => Phase::Green(active_phase),
            1 => Phase::Yellow(active_phase),
            2 => Phase::AllRed,
            other => panic!("unexpected signal_mode code {other}"),
        };
        let yellow_duration = f(23) as f64;
        let all_red_duration = f(24) as f64;

        let got = build_obs_v2(&RawFeatures {
            queues,
            near_100m,
            lead_waits,
            backlog,
            arm_lengths,
            active_phase,
            time_in_state,
            phase_state,
            yellow_duration,
            all_red_duration,
        });

        for k in 0..21 {
            let expected = f(25 + k);
            let err = (got[k] - expected).abs();
            max_err = max_err.max(err);
            assert!(
                err < 1e-5,
                "obs_golden record {rec_idx} feat {k}: got {}, expected {expected} (err={err})",
                got[k]
            );
        }
    }
    println!("build_obs_v2 vs obs_golden (700 records): max_err={max_err:.6e}");
}

#[test]
fn learned_signal_machine_matches_signal_golden() {
    let rec_bytes = 6 * 4;
    assert_eq!(SIGNAL_GOLDEN.len(), 720 * rec_bytes);

    let mut world = World::with_options(
        77,
        KALADY_ARM_LENGTHS,
        KALADY_ARM_PHASES,
        Box::new(FixedTimeController::new(30.0, 2)),
        Scenario::Balanced,
        SignalTiming::default(),
        0.0,
    );
    world.set_controller_mode(2);

    let mut max_err = 0.0_f32;
    for (step_idx, chunk) in SIGNAL_GOLDEN.chunks_exact(rec_bytes).enumerate() {
        let action = read_f32_le(chunk, 0).round() as u8;
        world.apply_action_for_test(action);
        for _ in 0..50 {
            world.step();
        }
        let obs = world.observation_v2();
        for k in 0..5 {
            let expected = read_f32_le(chunk, 1 + k);
            let err = (obs[16 + k] - expected).abs();
            max_err = max_err.max(err);
            assert!(
                err < 1e-6,
                "signal_golden step {step_idx} obs[{}]: got {}, expected {expected} (err={err})",
                16 + k,
                obs[16 + k]
            );
        }
    }
    println!("learned signal machine vs signal_golden (720 steps): max_err={max_err:.6e}");
}

#[test]
fn hand_built_car_features_near_100m_frontmost_wait_and_halting_queue() {
    let mut sim = Simulation::new(250.0, 0.0, 1);
    sim.stop_line = Some(250.0);

    // Place 4 cars:
    // - car 1 at pos 245.0 (5 m from stop line, <=100 m), speed 0.0 -> halted, wait 4.2 s (frontmost!)
    // - car 2 at pos 190.0 (60 m from stop line, <=100 m), speed 0.4 -> halted (<0.5), wait 9.9 s
    // - car 3 at pos 150.0 (100 m from stop line, <=100 m), speed 3.0 -> moving (>=0.5)
    // - car 4 at pos 100.0 (150 m from stop line, >100 m), speed 0.0 -> halted (<0.5)
    let mut c1 = Car::new(1, 245.0, 0.0, 4.5);
    c1.halted_wait = 4.2;
    let mut c2 = Car::new(2, 190.0, 0.4, 4.5);
    c2.halted_wait = 9.9;
    let mut c3 = Car::new(3, 150.0, 3.0, 4.5);
    c3.halted_wait = 0.0;
    let mut c4 = Car::new(4, 100.0, 0.0, 4.5);
    c4.halted_wait = 1.5;

    // Insert out of position order to verify frontmost_halted_wait picks max position (245.0).
    sim.cars = vec![c3, c1, c4, c2];

    assert_eq!(sim.near_100m_count(), 3);
    assert_eq!(sim.halting_count(0.5), 3);
    assert!((sim.frontmost_halted_wait() - 4.2).abs() < 1e-12);

    // Stepping 1 tick with stop line at 250.0: c1 stays <0.1 m/s (+0.1 s), while a moving car resets to 0.
    let mut sim_wait = Simulation::new(250.0, 0.0, 2);
    sim_wait.stop_line = None;
    let mut moving = Car::new(10, 50.0, 0.0, 4.5);
    moving.halted_wait = 3.0;
    sim_wait.cars = vec![moving];
    sim_wait.step();
    assert!(sim_wait.cars[0].speed >= 0.1);
    assert!((sim_wait.cars[0].halted_wait - 0.0).abs() < 1e-12);
}
