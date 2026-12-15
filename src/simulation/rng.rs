//! Small, explicit deterministic random generator used for reproducible
//! initial velocities and future thermostat noise.
//!
//! The generator is xoshiro256**. Its original seed and complete 256-bit state
//! are serializable, so a persisted scene can resume the same sequence instead
//! of relying on opaque platform randomness. This generator is deterministic
//! and suitable for simulation noise, but it is **not** cryptographic.

use serde::Serialize;
use std::fmt;

use crate::i18n::tr_args;

/// Stable algorithm identifier used in versioned persistence documents.
pub const XOSHIRO256_STAR_STAR_ALGORITHM: &str = "xoshiro256starstar";

/// Error returned when restoring an invalid random-generator state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RngStateError {
    /// xoshiro256** has a zero period at the all-zero state and cannot use it.
    AllZeroState,
}

impl fmt::Display for RngStateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::AllZeroState => tr_args(
                "simulation-error-rng-state-all-zero",
                &crate::i18n_args!("algorithm" => "xoshiro256**"),
            ),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for RngStateError {}

/// Deterministic xoshiro256** random generator with explicit persistent state.
///
/// `seed` records the seed used to expand the initial state. `state` is the
/// current generator state and advances with every draw. Both must be persisted
/// together; persisting only the seed would restart the sequence.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct Xoshiro256StarStar {
    seed: u64,
    state: [u64; 4],
}

impl Xoshiro256StarStar {
    /// Creates a generator by deterministically expanding `seed` with
    /// SplitMix64. Every `u64` seed, including zero, is valid.
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut splitmix_state = seed;
        let mut state = [0_u64; 4];
        for word in &mut state {
            *word = splitmix64(&mut splitmix_state);
        }

        // SplitMix64 seeding should never produce this state, but xoshiro's
        // all-zero fixed point is invalid. Substituting one nonzero bit keeps
        // even that impossible input deterministic.
        if state == [0; 4] {
            state[0] = 1;
        }

        Self { seed, state }
    }

    /// Restores a generator from a persisted seed and exact current state.
    pub fn from_parts(seed: u64, state: [u64; 4]) -> Result<Self, RngStateError> {
        if state == [0; 4] {
            return Err(RngStateError::AllZeroState);
        }
        Ok(Self { seed, state })
    }

    /// Returns the seed originally used to construct this sequence.
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the exact current xoshiro256** state.
    pub const fn state(&self) -> [u64; 4] {
        self.state
    }

    /// Advances the generator and returns the next 64-bit word.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.state[1] << 17;

        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];

        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);

        result
    }

    /// Advances the generator and returns the next 32-bit word.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Fills `bytes` deterministically, advancing the generator only as many
    /// 64-bit words as necessary.
    pub fn fill_bytes(&mut self, bytes: &mut [u8]) {
        let mut word = 0_u64;
        for (index, byte) in bytes.iter_mut().enumerate() {
            if index % 8 == 0 {
                word = self.next_u64();
            } else {
                word >>= 8;
            }
            *byte = word as u8;
        }
    }

    /// Returns a uniformly distributed finite `f64` in the open interval
    /// `(0, 1)`.
    ///
    /// The open interval is useful for logarithms in transformations such as
    /// Box–Muller. A zero draw is simply redrawn; this does not affect the
    /// statistical distribution.
    pub fn next_f64_open_open(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
        loop {
            let value = ((self.next_u64() >> 11) as f64) * SCALE;
            if value > 0.0 {
                return value;
            }
        }
    }

    /// Returns one independent standard-normal sample using the Box–Muller
    /// transform.
    ///
    /// The paired sine sample is intentionally discarded. Thus every call
    /// consumes fresh uniform randomness and there is no hidden cached normal
    /// value whose ownership could become unclear. Transcendental functions are
    /// platform library functions; the integer generator state is exact, while
    /// the last bit of floating-point transcendental results may vary across
    /// platforms.
    pub fn standard_normal(&mut self) -> f64 {
        let u1 = self.next_f64_open_open();
        let u2 = self.next_f64_open_open();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

impl<'de> serde::Deserialize<'de> for Xoshiro256StarStar {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct Representation {
            seed: u64,
            state: [u64; 4],
        }

        let representation = Representation::deserialize(deserializer)?;
        Self::from_parts(representation.seed, representation.state)
            .map_err(serde::de::Error::custom)
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_reproduces_same_sequence() {
        let mut first = Xoshiro256StarStar::seed_from_u64(42);
        let mut second = Xoshiro256StarStar::seed_from_u64(42);

        for _ in 0..128 {
            assert_eq!(first.next_u64(), second.next_u64());
        }
    }

    #[test]
    fn state_advances_and_exact_state_restore_continues_sequence() {
        let mut original = Xoshiro256StarStar::seed_from_u64(7);
        let initial_state = original.state();
        let _ = original.next_u64();
        assert_ne!(initial_state, original.state());

        let state_before_split = original.state();
        let mut restored = Xoshiro256StarStar::from_parts(original.seed(), state_before_split)
            .expect("nonzero state should restore");

        for _ in 0..32 {
            assert_eq!(original.next_u64(), restored.next_u64());
        }
    }

    #[test]
    fn serialized_seed_and_state_round_trip() {
        let mut rng = Xoshiro256StarStar::seed_from_u64(99);
        let _ = rng.next_u64();
        let _ = rng.next_u64();

        let json = serde_json::to_value(&rng).expect("generator should serialize");
        assert!(json.get("seed").is_some(), "seed must be persisted");
        assert!(json.get("state").is_some(), "state must be persisted");

        let encoded = serde_json::to_string(&rng).expect("generator should encode");
        let mut decoded: Xoshiro256StarStar =
            serde_json::from_str(&encoded).expect("generator should decode");

        for _ in 0..32 {
            assert_eq!(rng.next_u64(), decoded.next_u64());
        }
    }

    #[test]
    fn all_zero_state_is_rejected() {
        assert_eq!(
            Xoshiro256StarStar::from_parts(1, [0; 4]),
            Err(RngStateError::AllZeroState)
        );

        let invalid = r#"{"seed":1,"state":[0,0,0,0]}"#;
        assert!(serde_json::from_str::<Xoshiro256StarStar>(invalid).is_err());
    }

    #[test]
    fn normal_draws_are_finite_and_reproducible() {
        let mut first = Xoshiro256StarStar::seed_from_u64(123);
        let mut second = Xoshiro256StarStar::seed_from_u64(123);

        for _ in 0..64 {
            let a = first.standard_normal();
            let b = second.standard_normal();
            assert!(a.is_finite());
            assert_eq!(a, b);
        }
    }

    #[test]
    fn standard_normal_advances_state_by_two_uniform_draws() {
        let mut measured = Xoshiro256StarStar::seed_from_u64(31415);
        let mut expected = Xoshiro256StarStar::seed_from_u64(31415);

        let sample = measured.standard_normal();
        assert!(sample.is_finite());
        let _ = expected.next_u64();
        let _ = expected.next_u64();
        assert_eq!(measured.state(), expected.state());
    }

    #[test]
    fn byte_filling_is_deterministic() {
        let mut first = Xoshiro256StarStar::seed_from_u64(5);
        let mut second = Xoshiro256StarStar::seed_from_u64(5);
        let mut a = [0_u8; 31];
        let mut b = [0_u8; 31];

        first.fill_bytes(&mut a);
        second.fill_bytes(&mut b);

        assert_eq!(a, b);
        assert_ne!(a, [0_u8; 31]);
    }

    #[test]
    fn rng_state_error_display_matches_default_english_exactly() {
        let error = RngStateError::AllZeroState;
        assert_eq!(error.to_string(), "xoshiro256** state must not be all zero");
        assert!(std::error::Error::source(&error).is_none());
    }
}
