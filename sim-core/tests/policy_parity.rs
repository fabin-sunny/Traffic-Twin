// Parity integration tests verifying Rust Policy::from_bytes/logits/action against PyTorch golden outputs.
use sim_core::policy::Policy;

const V2_S0_BIN: &[u8] = include_bytes!("../../web/public/policies/v2_s0.bin");
const V2_S0_GOLDEN: &[u8] = include_bytes!("data/v2_s0_golden.bin");

const V2_S100_BIN: &[u8] = include_bytes!("../../web/public/policies/v2_s100.bin");
const V2_S100_GOLDEN: &[u8] = include_bytes!("data/v2_s100_golden.bin");

const V2_S200_BIN: &[u8] = include_bytes!("../../web/public/policies/v2_s200.bin");
const V2_S200_GOLDEN: &[u8] = include_bytes!("data/v2_s200_golden.bin");

fn check_parity(name: &str, policy_bytes: &[u8], golden_bytes: &[u8]) {
    let policy = Policy::from_bytes(policy_bytes).expect("failed to parse exported policy");
    assert_eq!(golden_bytes.len(), 1000 * 23 * 4, "{name}: unexpected golden byte length");

    let mut max_diff = 0.0_f32;
    let mut non_tie_total = 0usize;
    let mut non_tie_agree = 0usize;

    for (idx, rec) in golden_bytes.chunks_exact(23 * 4).enumerate() {
        let mut obs = [0.0_f32; 21];
        for (i, chunk) in rec[..21 * 4].chunks_exact(4).enumerate() {
            obs[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        let g0 = f32::from_le_bytes([rec[21 * 4], rec[21 * 4 + 1], rec[21 * 4 + 2], rec[21 * 4 + 3]]);
        let g1 = f32::from_le_bytes([rec[22 * 4], rec[22 * 4 + 1], rec[22 * 4 + 2], rec[22 * 4 + 3]]);

        let rust_logits = policy.logits(&obs);
        let d0 = (rust_logits[0] - g0).abs();
        let d1 = (rust_logits[1] - g1).abs();
        max_diff = max_diff.max(d0).max(d1);

        assert!(
            d0 < 1e-4 && d1 < 1e-4,
            "{name} sample {idx}: logit diff ({d0}, {d1}) exceeds 1e-4"
        );

        if (g0 - g1).abs() > 1e-4 {
            non_tie_total += 1;
            let golden_action: u8 = if g1 > g0 { 1 } else { 0 };
            let rust_action = policy.action(&obs);
            if rust_action == golden_action {
                non_tie_agree += 1;
            }
            assert_eq!(
                rust_action, golden_action,
                "{name} sample {idx}: action mismatch (rust={rust_action}, golden={golden_action})"
            );
        }
    }

    println!("{name}: max_logit_diff={max_diff:.6e}, action_agreement={non_tie_agree}/{non_tie_total}");
}

#[test]
fn parity_v2_s0_s100_s200() {
    check_parity("v2_s0", V2_S0_BIN, V2_S0_GOLDEN);
    check_parity("v2_s100", V2_S100_BIN, V2_S100_GOLDEN);
    check_parity("v2_s200", V2_S200_BIN, V2_S200_GOLDEN);
}
