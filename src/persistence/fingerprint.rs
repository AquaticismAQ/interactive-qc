//! Content fingerprinting for the bond-analysis cache.
//!
//! The cache fingerprint is a 64-bit token summarizing the *authoritative
//! input* a bond analysis was derived from. It exists so that a cache written
//! into a scene file can be proven to correspond to the authoritative content
//! of that same file — or rejected as inconsistent. It is a consistency
//! token, not a cryptographic hash, and it is deliberately simple so that its
//! exact definition can be part of the stable file format.
//!
//! # Algorithm `fnv1a64-scene-v2`
//!
//! FNV-1a 64-bit (offset basis `0xcbf29ce484222325`, prime
//! `0x100000001b3`) over the following canonical byte encoding, in order:
//!
//! 1. The tag byte `0x02` (version discriminator for this scene fingerprint
//!    encoding).
//! 2. Atom count as a little-endian `u64`, then for each atom **sorted
//!    ascending by atom ID** (so the fingerprint does not depend on array
//!    order):
//!    - atom ID, proton count, neutron count: little-endian `i64`;
//!    - position x/y/z: little-endian `u64` of the `f64::to_bits` value.
//! 3. Total electron count and total multiplicity: little-endian `i64`.
//! 4. Solvation environment: `0x00` for gas phase. For implicit solvation,
//!    `0x01` followed by the canonical lowercase model identifier and solvent
//!    identifier, each length-prefixed (little-endian `u64` byte length
//!    followed by UTF-8 bytes). The closed inventory and length prefixes make
//!    this encoding unambiguous; no user-supplied spelling is fingerprinted.
//! 5. Method identity strings, each length-prefixed (little-endian `u64`
//!    byte length followed by UTF-8 bytes): backend, backend version, method
//!    name, method version, periodic table data version. An absent string is
//!    encoded as length `u64::MAX` with no bytes, so `None` never collides
//!    with an empty string.
//! 6. Bond-analysis settings: mode (`0x00` quantum, `0x01` distance), then
//!    the four thresholds/factors in schema order as little-endian bit
//!    patterns.
//!
//! The byte encoding is canonical and injective for representable scene
//! content: counts, fixed-width fields, explicit discriminants and
//! length-prefixed strings prevent two different supported inputs from
//! producing the same pre-hash byte stream. The 64-bit FNV-1a output itself
//! remains a non-cryptographic consistency token and therefore cannot promise
//! cryptographic collision resistance.
//!
//! Deliberately **excluded** (because they do not affect bond analysis):
//! velocities, configured per-atom input electron/fragment-multiplicity
//! bookkeeping, simulation time, timestep, thermostat settings, requested
//! speed, random state, and the cache itself. Note what this implies: a scene
//! that differs only in those excluded values validly reuses the same
//! analysis, while any change to positions, nuclear identities, total
//! electronic state, solvation environment, method identity or analysis
//! thresholds invalidates it.
//!
//! Because the fingerprint covers analysis settings, solvation and method
//! identity, the fingerprint check is robust even if a consumer fails to bump
//! the calculation generation for those edits.
//!
//! # Legacy migration only
//!
//! Schema-version-2 scenes had no solvation field and were fingerprinted with
//! `fnv1a64-scene-v1`. The v1 implementation is retained privately only so a
//! v2 cache can be proven valid before it is migrated to the v2 fingerprint
//! encoding with explicit gas phase. Current schema-version-3 documents never
//! accept the v1 algorithm identifier.

use crate::persistence::scene::{
    AtomDto, BondAnalysisModeDto, BondAnalysisSettingsDto, MethodInfoDto, SceneDto,
    SolvationEnvironmentDto,
};

/// Identifier written into `BondAnalysisCacheDto::fingerprint_algorithm`.
pub const FINGERPRINT_ALGORITHM: &str = "fnv1a64-scene-v2";

/// Legacy schema-v2 cache algorithm identifier, accepted only while migrating
/// an exact schema-v2 document and never accepted in a current v3 document.
pub(crate) const FINGERPRINT_ALGORITHM_V1: &str = "fnv1a64-scene-v1";

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Stateful FNV-1a 64-bit hasher over the canonical encoding.
struct Fnv1a {
    state: u64,
}

impl Fnv1a {
    fn new() -> Self {
        Self {
            state: FNV_OFFSET_BASIS,
        }
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.state ^= u64::from(byte);
            self.state = self.state.wrapping_mul(FNV_PRIME);
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.write(&[value]);
    }

    fn write_i64(&mut self, value: i64) {
        self.write(&value.to_le_bytes());
    }

    fn write_u64(&mut self, value: u64) {
        self.write(&value.to_le_bytes());
    }

    fn write_f64_bits(&mut self, value: f64) {
        self.write(&value.to_bits().to_le_bytes());
    }

    /// Length-prefixed canonical string encoding.
    fn write_str(&mut self, value: &str) {
        self.write_u64(value.len() as u64);
        self.write(value.as_bytes());
    }

    /// Length-prefixed string encoding; `None` uses the reserved length
    /// `u64::MAX` so it cannot collide with any real string.
    fn write_optional_str(&mut self, value: Option<&str>) {
        match value {
            Some(text) => {
                self.write_u64(text.len() as u64);
                self.write(text.as_bytes());
            }
            None => self.write_u64(u64::MAX),
        }
    }

    fn finish(&self) -> u64 {
        self.state
    }
}

fn sorted_atoms(scene: &SceneDto) -> Vec<&AtomDto> {
    let mut atoms: Vec<&AtomDto> = scene.atoms.iter().collect();
    atoms.sort_by_key(|atom| atom.id);
    atoms
}

fn hash_atom(hasher: &mut Fnv1a, atom: &AtomDto) {
    hasher.write_i64(atom.id);
    hasher.write_i64(atom.proton_count);
    hasher.write_i64(atom.neutron_count);
    hasher.write_f64_bits(atom.position_angstrom.x);
    hasher.write_f64_bits(atom.position_angstrom.y);
    hasher.write_f64_bits(atom.position_angstrom.z);
}

fn hash_method(hasher: &mut Fnv1a, method: &MethodInfoDto) {
    hasher.write_optional_str(method.backend.as_deref());
    hasher.write_optional_str(method.backend_version.as_deref());
    hasher.write_optional_str(method.method_name.as_deref());
    hasher.write_optional_str(method.method_version.as_deref());
    hasher.write_optional_str(method.periodic_table_data_version.as_deref());
}

fn hash_bond_settings(hasher: &mut Fnv1a, settings: &BondAnalysisSettingsDto) {
    hasher.write_u8(match settings.mode {
        BondAnalysisModeDto::Quantum => 0x00,
        BondAnalysisModeDto::Distance => 0x01,
    });
    hasher.write_f64_bits(settings.quantum_formation_threshold);
    hasher.write_f64_bits(settings.quantum_removal_threshold);
    hasher.write_f64_bits(settings.distance_formation_factor);
    hasher.write_f64_bits(settings.distance_removal_factor);
}

fn hash_solvation(hasher: &mut Fnv1a, solvation: SolvationEnvironmentDto) {
    match solvation {
        SolvationEnvironmentDto::GasPhase => hasher.write_u8(0x00),
        SolvationEnvironmentDto::Implicit(implicit) => {
            hasher.write_u8(0x01);
            hasher.write_str(implicit.model.identifier());
            hasher.write_str(implicit.solvent.identifier());
        }
    }
}

/// Compute the legacy `fnv1a64-scene-v1` fingerprint for migration validation.
///
/// This intentionally reproduces the pre-solvation algorithm exactly: no atom
/// count, no solvation section, tag `0x01`, atoms sorted by ID, electronic
/// state, method identity and analysis settings. It is crate-private and must
/// not be used for current cache writes or validation.
pub(crate) fn compute_scene_fingerprint_v1_for_migration(scene: &SceneDto) -> u64 {
    let mut hasher = Fnv1a::new();
    hasher.write_u8(0x01);

    for atom in sorted_atoms(scene) {
        hash_atom(&mut hasher, atom);
    }

    hasher.write_i64(scene.electronic_state.total_electron_count);
    hasher.write_i64(scene.electronic_state.total_multiplicity);
    hash_method(&mut hasher, &scene.method);
    hash_bond_settings(&mut hasher, &scene.settings.bond_analysis);

    hasher.finish()
}

/// Compute the `fnv1a64-scene-v2` fingerprint of the authoritative,
/// analysis-relevant content of `scene` as specified in the module docs.
///
/// This function does not validate the scene; callers fingerprinting
/// invalid content still get a deterministic value. Writers building a cache
/// use this to fill `BondAnalysisCacheDto::fingerprint`; validation uses it
/// to check consistency.
pub fn compute_scene_fingerprint(scene: &SceneDto) -> u64 {
    let mut hasher = Fnv1a::new();
    hasher.write_u8(0x02);

    let atoms = sorted_atoms(scene);
    hasher.write_u64(atoms.len() as u64);
    for atom in atoms {
        hash_atom(&mut hasher, atom);
    }

    hasher.write_i64(scene.electronic_state.total_electron_count);
    hasher.write_i64(scene.electronic_state.total_multiplicity);
    hash_solvation(&mut hasher, scene.solvation);
    hash_method(&mut hasher, &scene.method);
    hash_bond_settings(&mut hasher, &scene.settings.bond_analysis);

    hasher.finish()
}

/// Canonical lowercase-hex encoding of a fingerprint as written to JSON:
/// exactly 16 lowercase hex digits.
pub fn format_fingerprint(fingerprint: u64) -> String {
    format!("{fingerprint:016x}")
}

/// Parse a hex-encoded fingerprint. Accepts upper- or lowercase hex digits
/// but requires exactly 16 of them; anything else returns `None` so the
/// caller can report a malformed fingerprint rather than a mere mismatch.
pub fn parse_fingerprint(text: &str) -> Option<u64> {
    if text.len() != 16 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u64::from_str_radix(text, 16).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persistence::scene::{
        CanonicalSolventDto, ImplicitSolvationDto, ImplicitSolvationModelDto,
    };

    #[test]
    fn fnv1a_matches_reference_vector() {
        // FNV-1a/64 of the ASCII string "a" is a published reference value.
        let mut hasher = Fnv1a::new();
        hasher.write(b"a");
        assert_eq!(hasher.finish(), 0xaf63_dc4c_8601_ec8c);
    }

    #[test]
    fn fingerprint_hex_round_trip() {
        let value = 0x0123_4567_89ab_cdef;
        let text = format_fingerprint(value);
        assert_eq!(text, "0123456789abcdef");
        assert_eq!(parse_fingerprint(&text), Some(value));
    }

    #[test]
    fn parse_fingerprint_rejects_bad_shape() {
        assert_eq!(parse_fingerprint(""), None);
        assert_eq!(parse_fingerprint("0123456789abcde"), None); // 15 chars
        assert_eq!(parse_fingerprint("0123456789abcdef0"), None); // 17 chars
        assert_eq!(parse_fingerprint("zzzzzzzzzzzzzzzz"), None);
        assert_eq!(parse_fingerprint("0123456789abcde\n"), None);
        // Uppercase hex parses to the same value.
        assert_eq!(
            parse_fingerprint("0123456789ABCDEF"),
            Some(0x0123_4567_89ab_cdef)
        );
    }

    #[test]
    fn solvation_encoding_distinguishes_environment_model_and_solvent() {
        let gas = SolvationEnvironmentDto::GasPhase;
        let alpb_water = SolvationEnvironmentDto::Implicit(ImplicitSolvationDto {
            model: ImplicitSolvationModelDto::Alpb,
            solvent: CanonicalSolventDto::Water,
        });
        let gbsa_water = SolvationEnvironmentDto::Implicit(ImplicitSolvationDto {
            model: ImplicitSolvationModelDto::Gbsa,
            solvent: CanonicalSolventDto::Water,
        });
        let alpbmethanol = SolvationEnvironmentDto::Implicit(ImplicitSolvationDto {
            model: ImplicitSolvationModelDto::Alpb,
            solvent: CanonicalSolventDto::Methanol,
        });

        let mut encoded_gas = Fnv1a::new();
        hash_solvation(&mut encoded_gas, gas);
        let mut encoded_alpb_water = Fnv1a::new();
        hash_solvation(&mut encoded_alpb_water, alpb_water);
        let mut encoded_gbsa_water = Fnv1a::new();
        hash_solvation(&mut encoded_gbsa_water, gbsa_water);
        let mut encoded_alpb_methanol = Fnv1a::new();
        hash_solvation(&mut encoded_alpb_methanol, alpbmethanol);

        assert_ne!(encoded_gas.finish(), encoded_alpb_water.finish());
        assert_ne!(encoded_alpb_water.finish(), encoded_gbsa_water.finish());
        assert_ne!(encoded_alpb_water.finish(), encoded_alpb_methanol.finish());
    }
}
