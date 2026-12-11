// Plain-f32 MLP policy inference matching the exported Stable-Baselines3 PPO ActorCriticPolicy.

const MAGIC: &[u8; 4] = b"KPOL";
const FORMAT_VERSION: u32 = 1;
const OBS_DIM: usize = 21;
const HIDDEN_DIM: usize = 64;
const N_ACTIONS: usize = 2;
const HEADER_BYTES: usize = 20;

/// Compact two-hidden-layer Tanh MLP policy with a linear 2-action head.
#[derive(Debug, Clone)]
pub struct Policy {
    hidden: usize,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    w3: Vec<f32>,
    b3: Vec<f32>,
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let slice: [u8; 4] = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| format!("Unexpected EOF reading u32 at offset {offset}"))?
        .try_into()
        .map_err(|_| format!("Invalid u32 slice at offset {offset}"))?;
    Ok(u32::from_le_bytes(slice))
}

fn read_f32_vec(bytes: &[u8], offset: &mut usize, count: usize) -> Result<Vec<f32>, String> {
    let byte_len = count
        .checked_mul(4)
        .ok_or_else(|| "Float array size overflow".to_string())?;
    let end = *offset + byte_len;
    let slice = bytes
        .get(*offset..end)
        .ok_or_else(|| format!("Unexpected EOF reading {count} floats at offset {}", *offset))?;
    let mut out = Vec::with_capacity(count);
    for chunk in slice.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    *offset = end;
    Ok(out)
}

impl Policy {
    /// Parses and validates a little-endian `.bin` policy exported by `export_policy.py`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Policy, String> {
        if bytes.len() < HEADER_BYTES {
            return Err(format!(
                "Policy buffer too short: {} bytes (expected at least {HEADER_BYTES})",
                bytes.len()
            ));
        }
        if &bytes[0..4] != MAGIC {
            return Err(format!("Invalid magic bytes: {:?}", &bytes[0..4]));
        }

        let version = read_u32_le(bytes, 4)?;
        if version != FORMAT_VERSION {
            return Err(format!("Unsupported policy version: {version} (expected {FORMAT_VERSION})"));
        }

        let obs_dim = read_u32_le(bytes, 8)? as usize;
        let hidden = read_u32_le(bytes, 12)? as usize;
        let n_actions = read_u32_le(bytes, 16)? as usize;
        if obs_dim != OBS_DIM || hidden != HIDDEN_DIM || n_actions != N_ACTIONS {
            return Err(format!(
                "Dimension mismatch: got ({obs_dim}, {hidden}, {n_actions}), expected ({OBS_DIM}, {HIDDEN_DIM}, {N_ACTIONS})"
            ));
        }

        let expected_floats =
            hidden * obs_dim + hidden + hidden * hidden + hidden + n_actions * hidden + n_actions;
        let expected_bytes = HEADER_BYTES + expected_floats * 4;
        if bytes.len() != expected_bytes {
            return Err(format!(
                "Policy byte length mismatch: got {} bytes, expected {expected_bytes}",
                bytes.len()
            ));
        }

        let mut offset = HEADER_BYTES;
        let w1 = read_f32_vec(bytes, &mut offset, hidden * obs_dim)?;
        let b1 = read_f32_vec(bytes, &mut offset, hidden)?;
        let w2 = read_f32_vec(bytes, &mut offset, hidden * hidden)?;
        let b2 = read_f32_vec(bytes, &mut offset, hidden)?;
        let w3 = read_f32_vec(bytes, &mut offset, n_actions * hidden)?;
        let b3 = read_f32_vec(bytes, &mut offset, n_actions)?;

        Ok(Self {
            hidden,
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
        })
    }

    /// Evaluates the 2-layer Tanh MLP and returns raw `[keep, switch]` action logits.
    pub fn logits(&self, obs: &[f32; OBS_DIM]) -> [f32; N_ACTIONS] {
        let mut h1 = [0.0_f32; HIDDEN_DIM];
        for (j, h_val) in h1.iter_mut().enumerate().take(self.hidden) {
            let row = &self.w1[j * OBS_DIM..(j + 1) * OBS_DIM];
            let mut acc = self.b1[j];
            for (w, x) in row.iter().zip(obs.iter()) {
                acc += w * x;
            }
            *h_val = acc.tanh();
        }

        let mut h2 = [0.0_f32; HIDDEN_DIM];
        for (j, h_val) in h2.iter_mut().enumerate().take(self.hidden) {
            let row = &self.w2[j * self.hidden..(j + 1) * self.hidden];
            let mut acc = self.b2[j];
            for (w, x) in row.iter().zip(h1.iter()) {
                acc += w * x;
            }
            *h_val = acc.tanh();
        }

        let mut out = [0.0_f32; N_ACTIONS];
        for (a, out_val) in out.iter_mut().enumerate() {
            let row = &self.w3[a * self.hidden..(a + 1) * self.hidden];
            let mut acc = self.b3[a];
            for (w, x) in row.iter().zip(h2.iter()) {
                acc += w * x;
            }
            *out_val = acc;
        }
        out
    }

    /// Returns deterministic argmax action (`0` = keep, `1` = switch; ties resolve to `0`).
    pub fn action(&self, obs: &[f32; OBS_DIM]) -> u8 {
        let [l0, l1] = self.logits(obs);
        if l1 > l0 {
            1
        } else {
            0
        }
    }
}
