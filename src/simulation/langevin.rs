//! Backend-independent Langevin dynamics using an `O(dt/2)-VV(dt)-O(dt/2)`
//! operator splitting.
//!
//! A full step is:
//!
//! 1. an exact Ornstein–Uhlenbeck (OU) velocity update over `dt/2`,
//! 2. one genuine velocity-Verlet step over `dt`, including a caller-visible
//!    end-position force evaluation, and
//! 3. a second exact OU velocity update over `dt/2`.
//!
//! The module is deliberately phrased in terms of that splitting rather than a
//! shorthand integrator name. It does not evaluate forces and does not know
//! about quantum backends, scenes, sessions, or rendering. Callers must supply
//! keyed force batches exactly as they do for
//! [`crate::simulation::integrator`]. Randomness is also explicit input: one
//! keyed six-component pre/post noise record per atom, normally produced by
//! [`sample_langevin_noise`].

use std::fmt;

use crate::i18n::tr_args;
use crate::simulation::integrator::{
    IntegratedAtomState, IntegratedPosition, IntegrationError, IntegratorAtomInput, KeyedForce,
    velocity_verlet_finish, velocity_verlet_positions,
};
use crate::simulation::rng::Xoshiro256StarStar;
use crate::simulation::thermostat::{
    KeyedLangevinNoise, LangevinNoisePhase, LangevinSettings, OrnsteinUhlenbeckError,
    ThermostatAtomInput, ornstein_uhlenbeck_velocity_update, sample_langevin_noise,
};

/// Validation or numerical failure in the Langevin splitting.
#[derive(Clone, Debug, PartialEq)]
pub enum LangevinIntegrationError {
    /// The pre-Verlet or post-Verlet exact OU velocity update failed.
    OrnsteinUhlenbeck(OrnsteinUhlenbeckError),

    /// The bracketed velocity-Verlet position or finish phase failed.
    VelocityVerlet(IntegrationError),
}

impl fmt::Display for LangevinIntegrationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::OrnsteinUhlenbeck(source) => tr_args(
                "simulation-error-langevin-ornstein-uhlenbeck-update-failed",
                &crate::i18n_args!(
                    "algorithm" => "Ornstein-Uhlenbeck",
                    "source" => source.to_string(),
                ),
            ),
            Self::VelocityVerlet(source) => tr_args(
                "simulation-error-langevin-velocity-verlet-integration-failed",
                &crate::i18n_args!(
                    "algorithm" => "velocity-Verlet",
                    "source" => source.to_string(),
                ),
            ),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for LangevinIntegrationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::OrnsteinUhlenbeck(source) => Some(source),
            Self::VelocityVerlet(source) => Some(source),
        }
    }
}

impl From<OrnsteinUhlenbeckError> for LangevinIntegrationError {
    fn from(source: OrnsteinUhlenbeckError) -> Self {
        Self::OrnsteinUhlenbeck(source)
    }
}

impl From<IntegrationError> for LangevinIntegrationError {
    fn from(source: IntegrationError) -> Self {
        Self::VelocityVerlet(source)
    }
}

/// Intermediate state produced after the pre-Verlet OU half-step and the
/// velocity-Verlet position phase.
///
/// The end positions are the positions at which callers must evaluate the
/// end-of-step force batch `F1`. The pre-Verlet atom states are retained because
/// their velocities—not the original unthermostatted velocities—are the correct
/// initial velocities for [`velocity_verlet_finish`].
#[derive(Clone, Debug, PartialEq)]
pub struct LangevinPositionStep {
    pre_verlet_atoms: Vec<IntegratorAtomInput>,
    end_positions: Vec<IntegratedPosition>,
    timestep_fs: f64,
}

impl LangevinPositionStep {
    fn new(
        pre_verlet_atoms: Vec<IntegratorAtomInput>,
        end_positions: Vec<IntegratedPosition>,
        timestep_fs: f64,
    ) -> Self {
        Self {
            pre_verlet_atoms,
            end_positions,
            timestep_fs,
        }
    }

    /// Atom states after the pre-step OU update and before velocity Verlet.
    ///
    /// Their positions are unchanged from the original input positions; only
    /// velocities were thermostatted. The order follows the original atom input
    /// order.
    pub fn pre_verlet_atoms(&self) -> &[IntegratorAtomInput] {
        &self.pre_verlet_atoms
    }

    /// Keyed end positions produced by the velocity-Verlet position phase.
    /// End-of-step forces must be evaluated at these positions.
    pub fn end_positions(&self) -> &[IntegratedPosition] {
        &self.end_positions
    }

    /// Full velocity-Verlet timestep in femtoseconds.
    pub const fn timestep_fs(&self) -> f64 {
        self.timestep_fs
    }
}

/// Convenience wrapper that samples keyed noise for integrator atom inputs.
///
/// IDs are forwarded to [`sample_langevin_noise`], which sorts them into stable
/// atom-ID order and consumes exactly six standard-normal draws per atom in the
/// documented pre-x/y/z then post-x/y/z order. Duplicate IDs are rejected before
/// any randomness is consumed.
pub fn sample_langevin_noise_for_atoms(
    atoms: &[IntegratorAtomInput],
    rng: &mut Xoshiro256StarStar,
) -> Result<Vec<KeyedLangevinNoise>, OrnsteinUhlenbeckError> {
    let atom_ids = atoms.iter().map(|atom| atom.atom_id()).collect::<Vec<_>>();
    sample_langevin_noise(&atom_ids, rng)
}

fn thermostat_inputs_from_integrator_atoms(
    atoms: &[IntegratorAtomInput],
) -> Vec<ThermostatAtomInput> {
    atoms
        .iter()
        .map(|atom| {
            ThermostatAtomInput::from_raw_parts(
                atom.atom_id(),
                atom.velocity(),
                atom.mass_atomic_mass_units(),
            )
        })
        .collect()
}

fn recombine_positions_and_masses(
    original_atoms: &[IntegratorAtomInput],
    updated_thermostat_atoms: &[ThermostatAtomInput],
) -> Vec<IntegratorAtomInput> {
    debug_assert_eq!(original_atoms.len(), updated_thermostat_atoms.len());
    original_atoms
        .iter()
        .zip(updated_thermostat_atoms.iter())
        .map(|(original, updated)| {
            debug_assert_eq!(original.atom_id(), updated.atom_id());
            IntegratorAtomInput::from_raw_parts(
                original.atom_id(),
                original.position(),
                updated.velocity(),
                original.mass_atomic_mass_units(),
            )
        })
        .collect()
}

/// Applies the pre-Verlet OU half-step and computes velocity-Verlet end positions.
///
/// This is the first externally visible phase of the splitting because force
/// evaluation at the end positions belongs to the caller. `initial_forces` must
/// be `F0`, evaluated at the original input positions. The OU update does not
/// move positions, so those same positions remain the correct force-evaluation
/// point after the velocity-only pre-step.
///
/// `noise` must be the keyed pre/post batch for the full step. Only its
/// pre-step vectors are used in this phase, but all six components per atom are
/// validated for finiteness before any numerical update. The same noise batch
/// must be passed to [`langevin_finish`] so the matching post-step vectors are
/// used. This data-flow requirement cannot be proved by this API, matching the
/// existing velocity-Verlet initial-force contract.
///
/// The OU half interval is `timestep_fs * 0.5`. If that half interval underflows
/// to zero or the full timestep is otherwise invalid, the OU validation error is
/// returned before velocity Verlet is attempted.
pub fn langevin_positions(
    atoms: &[IntegratorAtomInput],
    timestep_fs: f64,
    settings: LangevinSettings,
    noise: &[KeyedLangevinNoise],
    initial_forces: &[KeyedForce],
) -> Result<LangevinPositionStep, LangevinIntegrationError> {
    let half_timestep_fs = timestep_fs * 0.5;
    let thermostat_inputs = thermostat_inputs_from_integrator_atoms(atoms);
    let pre_updated = ornstein_uhlenbeck_velocity_update(
        &thermostat_inputs,
        half_timestep_fs,
        settings,
        noise,
        LangevinNoisePhase::PreStep,
    )?;
    let pre_verlet_atoms = recombine_positions_and_masses(atoms, &pre_updated);
    let end_positions = velocity_verlet_positions(&pre_verlet_atoms, timestep_fs, initial_forces)?;

    Ok(LangevinPositionStep::new(
        pre_verlet_atoms,
        end_positions,
        timestep_fs,
    ))
}

/// Finishes one Langevin step after end-position forces are known.
///
/// `initial_forces`, `final_forces`, and the timestep/end positions carried by
/// `position_step` must obey the same temporal data-flow contract as
/// [`velocity_verlet_finish`]: the initial forces are `F0` at the original
/// positions, and the final forces are `F1` evaluated at
/// [`LangevinPositionStep::end_positions`]. Velocity Verlet starts from the
/// retained pre-Verlet OU velocities, not from the unthermostatted original
/// velocities.
///
/// After velocity Verlet finishes, the post-step vectors from `noise` are used
/// in a second exact OU update over half the timestep. The returned states
/// follow the original atom input order and preserve the velocity-Verlet end
/// positions; only velocities are changed by the post-step OU update.
pub fn langevin_finish(
    position_step: &LangevinPositionStep,
    settings: LangevinSettings,
    noise: &[KeyedLangevinNoise],
    initial_forces: &[KeyedForce],
    final_forces: &[KeyedForce],
) -> Result<Vec<IntegratedAtomState>, LangevinIntegrationError> {
    let verlet_states = velocity_verlet_finish(
        &position_step.pre_verlet_atoms,
        position_step.timestep_fs,
        initial_forces,
        &position_step.end_positions,
        final_forces,
    )?;

    // velocity_verlet_finish contractually preserves input atom order, so the
    // corresponding mass is available in pre_verlet_atoms at the same index.
    // The OU update itself validates the complete keyed set again.
    let post_inputs = verlet_states
        .iter()
        .zip(position_step.pre_verlet_atoms.iter())
        .map(|(state, pre_verlet_atom)| {
            debug_assert_eq!(state.atom_id(), pre_verlet_atom.atom_id());
            ThermostatAtomInput::from_raw_parts(
                state.atom_id(),
                state.velocity(),
                pre_verlet_atom.mass_atomic_mass_units(),
            )
        })
        .collect::<Vec<_>>();

    let post_updated = ornstein_uhlenbeck_velocity_update(
        &post_inputs,
        position_step.timestep_fs * 0.5,
        settings,
        noise,
        LangevinNoisePhase::PostStep,
    )?;

    debug_assert_eq!(verlet_states.len(), post_updated.len());
    Ok(verlet_states
        .into_iter()
        .zip(post_updated)
        .map(|(state, post)| {
            debug_assert_eq!(state.atom_id(), post.atom_id());
            state.with_velocity(post.velocity())
        })
        .collect())
}

/// Computes a complete Langevin step when both force batches are already known.
///
/// This convenience function is exactly [`langevin_positions`] followed by
/// [`langevin_finish`]. It does not evaluate forces itself: `final_forces` must
/// already have been evaluated at the end positions produced by the position
/// phase. Production force-evaluation workflows should normally use the
/// two-phase API so the end-position single point is genuinely computed between
/// the phases.
pub fn langevin_step(
    atoms: &[IntegratorAtomInput],
    timestep_fs: f64,
    settings: LangevinSettings,
    noise: &[KeyedLangevinNoise],
    initial_forces: &[KeyedForce],
    final_forces: &[KeyedForce],
) -> Result<Vec<IntegratedAtomState>, LangevinIntegrationError> {
    let position_step = langevin_positions(atoms, timestep_fs, settings, noise, initial_forces)?;
    langevin_finish(
        &position_step,
        settings,
        noise,
        initial_forces,
        final_forces,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{AtomId, Position, Velocity};
    use crate::simulation::maxwell::component_sigma_angstrom_per_fs;
    use crate::simulation::thermostat::Friction;
    use crate::simulation::units::{AtomicMass, Kelvin};

    fn atom_id(raw_id: u64) -> AtomId {
        AtomId::new(raw_id).expect("test IDs are nonzero")
    }

    fn atom(
        raw_id: u64,
        position: [f64; 3],
        velocity: [f64; 3],
        mass_atomic_mass_units: f64,
    ) -> IntegratorAtomInput {
        IntegratorAtomInput::from_raw_parts(
            atom_id(raw_id),
            Position::new(position[0], position[1], position[2])
                .expect("test positions are finite"),
            Velocity::new(velocity[0], velocity[1], velocity[2])
                .expect("test velocities are finite"),
            mass_atomic_mass_units,
        )
    }

    fn force(raw_id: u64, components: [f64; 3]) -> KeyedForce {
        KeyedForce::new(atom_id(raw_id), components)
    }

    fn zero_noise(raw_id: u64) -> KeyedLangevinNoise {
        KeyedLangevinNoise::new(atom_id(raw_id), [0.0; 3], [0.0; 3])
    }

    fn settings(temperature_kelvin: f64, friction_per_fs: f64) -> LangevinSettings {
        LangevinSettings::new(
            Kelvin::new(temperature_kelvin).expect("test temperature is valid"),
            Friction::from_per_fs(friction_per_fs).expect("test friction is valid"),
        )
    }

    fn position_components(position: Position) -> [f64; 3] {
        [
            position.x().value(),
            position.y().value(),
            position.z().value(),
        ]
    }

    fn velocity_components(velocity: Velocity) -> [f64; 3] {
        [
            velocity.x().value(),
            velocity.y().value(),
            velocity.z().value(),
        ]
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual {actual}, expected {expected}, tolerance {tolerance}"
        );
    }

    fn noise_scale(
        temperature: f64,
        mass: f64,
        friction_per_fs: f64,
        half_interval_fs: f64,
    ) -> f64 {
        let sigma = component_sigma_angstrom_per_fs(
            AtomicMass::new(mass).expect("test mass is valid"),
            Kelvin::new(temperature).expect("test temperature is valid"),
        )
        .expect("test width is representable");
        let gamma_tau = friction_per_fs * half_interval_fs;
        sigma * (-(-2.0 * gamma_tau).exp_m1()).sqrt()
    }

    #[test]
    fn zero_force_zero_noise_two_phase_step_obeys_ou_vv_ou_splitting() {
        let initial_position = [1.0, -2.0, 0.5];
        let initial_velocity = [0.2, -0.1, 0.05];
        let atoms = vec![atom(1, initial_position, initial_velocity, 12.0)];
        let zero_forces = vec![force(1, [0.0, 0.0, 0.0])];
        let noise = vec![zero_noise(1)];
        let dt = 0.8;
        let friction_per_fs = 0.002;
        let thermostat_settings = settings(300.0, friction_per_fs);

        let step =
            langevin_positions(&atoms, dt, thermostat_settings, &noise, &zero_forces).unwrap();
        let states = langevin_finish(
            &step,
            thermostat_settings,
            &noise,
            &zero_forces,
            &zero_forces,
        )
        .unwrap();

        let half_gamma_tau = friction_per_fs * (dt * 0.5);
        let half_decay = (-half_gamma_tau).exp();
        let full_decay = (-2.0 * half_gamma_tau).exp();

        let pre_velocity = velocity_components(step.pre_verlet_atoms()[0].velocity());
        for component in 0..3 {
            assert_close(
                pre_velocity[component],
                half_decay * initial_velocity[component],
                2.0e-15,
            );

            let expected_position =
                initial_position[component] + (half_decay * initial_velocity[component]) * dt;
            assert_close(
                position_components(step.end_positions()[0].position())[component],
                expected_position,
                4.0e-15,
            );
            assert_close(
                position_components(states[0].position())[component],
                expected_position,
                4.0e-15,
            );
            assert_close(
                velocity_components(states[0].velocity())[component],
                full_decay * initial_velocity[component],
                4.0e-15,
            );
        }
    }

    #[test]
    fn constant_force_velocity_verlet_stage_uses_pre_ou_velocity() {
        use crate::simulation::integrator::EV_PER_ANGSTROM_PER_U_TO_ANGSTROM_PER_FS_SQUARED;

        let mass = 2.0;
        let initial_position = [1.0, 0.0, 0.0];
        let initial_velocity = [0.1, 0.0, 0.0];
        let atoms = vec![atom(1, initial_position, initial_velocity, mass)];
        // F/m is 1 (eV/Å)/u in x, so acceleration is the documented conversion
        // coefficient. Constant forces are valid at both positions.
        let constant_forces = vec![force(1, [2.0, 0.0, 0.0])];
        let noise = vec![zero_noise(1)];
        let dt = 0.5;
        let friction_per_fs = 0.002;
        let thermostat_settings = settings(300.0, friction_per_fs);

        let states = langevin_step(
            &atoms,
            dt,
            thermostat_settings,
            &noise,
            &constant_forces,
            &constant_forces,
        )
        .unwrap();

        let gamma_tau = friction_per_fs * (dt * 0.5);
        let decay = (-gamma_tau).exp();
        let acceleration = EV_PER_ANGSTROM_PER_U_TO_ANGSTROM_PER_FS_SQUARED;
        let pre_velocity = decay * initial_velocity[0];
        let verlet_velocity = pre_velocity + acceleration * dt;
        let expected_position =
            initial_position[0] + pre_velocity * dt + 0.5 * acceleration * dt * dt;
        let expected_velocity = decay * verlet_velocity;

        assert_close(
            position_components(states[0].position())[0],
            expected_position,
            4.0e-15,
        );
        assert_close(
            velocity_components(states[0].velocity())[0],
            expected_velocity,
            4.0e-15,
        );
    }

    #[test]
    fn pre_noise_moves_verlet_positions_but_post_noise_does_not() {
        let mass = 12.0;
        let temperature = 300.0;
        let friction_per_fs = 0.001;
        let dt = 0.5;
        let thermostat_settings = settings(temperature, friction_per_fs);
        let atoms = vec![atom(1, [2.0, 0.0, 0.0], [0.0, 0.0, 0.0], mass)];
        let zero_forces = vec![force(1, [0.0, 0.0, 0.0])];

        let pre_only_noise = vec![KeyedLangevinNoise::new(
            atom_id(1),
            [1.0, 0.0, 0.0],
            [0.0; 3],
        )];
        let pre_only = langevin_step(
            &atoms,
            dt,
            thermostat_settings,
            &pre_only_noise,
            &zero_forces,
            &zero_forces,
        )
        .unwrap();

        let post_only_noise = vec![KeyedLangevinNoise::new(
            atom_id(1),
            [0.0; 3],
            [1.0, 0.0, 0.0],
        )];
        let post_only = langevin_step(
            &atoms,
            dt,
            thermostat_settings,
            &post_only_noise,
            &zero_forces,
            &zero_forces,
        )
        .unwrap();

        let half_interval = dt * 0.5;
        let gamma_tau = friction_per_fs * half_interval;
        let decay = (-gamma_tau).exp();
        let scale = noise_scale(temperature, mass, friction_per_fs, half_interval);

        assert_close(
            position_components(pre_only[0].position())[0],
            2.0 + scale * dt,
            2.0e-15,
        );
        assert_close(
            velocity_components(pre_only[0].velocity())[0],
            decay * scale,
            2.0e-15,
        );

        // The post-step noise is velocity-only and occurs after the position
        // phase, so it cannot retroactively alter the already committed position.
        assert_close(
            position_components(post_only[0].position())[0],
            2.0,
            2.0e-15,
        );
        assert_close(
            velocity_components(post_only[0].velocity())[0],
            scale,
            2.0e-15,
        );
    }

    #[test]
    fn same_seed_and_inputs_replay_full_step_bit_for_bit() {
        let atoms = vec![
            atom(2, [1.0, 0.0, 0.0], [0.02, 0.0, 0.0], 12.0),
            atom(1, [0.0, 1.0, 0.0], [-0.01, 0.03, 0.0], 1.008),
        ];
        let initial_forces = vec![force(2, [0.05, -0.01, 0.0]), force(1, [-0.02, 0.04, 0.01])];
        let final_forces = vec![
            force(1, [-0.018, 0.039, 0.01]),
            force(2, [0.049, -0.011, 0.0]),
        ];
        let thermostat_settings = settings(298.15, 0.001);
        let mut rng = Xoshiro256StarStar::seed_from_u64(1234);
        let noise = sample_langevin_noise_for_atoms(&atoms, &mut rng).unwrap();

        let first = langevin_step(
            &atoms,
            0.5,
            thermostat_settings,
            &noise,
            &initial_forces,
            &final_forces,
        )
        .unwrap();
        let second = langevin_step(
            &atoms,
            0.5,
            thermostat_settings,
            &noise,
            &initial_forces,
            &final_forces,
        )
        .unwrap();

        assert_eq!(first, second);

        let mut replay_rng = Xoshiro256StarStar::seed_from_u64(1234);
        let replay_noise = sample_langevin_noise_for_atoms(&atoms, &mut replay_rng).unwrap();
        assert_eq!(noise, replay_noise);
        assert_eq!(rng.state(), replay_rng.state());
    }

    #[test]
    fn keyed_noise_validation_errors_are_preserved_in_langevin_error() {
        let atoms = vec![atom(1, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 12.0)];
        let forces = vec![force(1, [0.0, 0.0, 0.0])];

        match langevin_positions(&atoms, 0.5, settings(300.0, 0.001), &[], &forces).unwrap_err() {
            LangevinIntegrationError::OrnsteinUhlenbeck(
                OrnsteinUhlenbeckError::NoiseCountMismatch { expected, actual },
            ) => {
                assert_eq!(expected, 1);
                assert_eq!(actual, 0);
            }
            other => panic!("expected noise count mismatch, got {other:?}"),
        }
    }

    #[test]
    fn velocity_verlet_validation_errors_are_preserved_in_langevin_error() {
        let atoms = vec![atom(1, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 12.0)];
        let noise = vec![zero_noise(1)];

        match langevin_positions(&atoms, 0.5, settings(300.0, 0.001), &noise, &[]).unwrap_err() {
            LangevinIntegrationError::VelocityVerlet(IntegrationError::ForceCountMismatch {
                expected,
                actual,
                ..
            }) => {
                assert_eq!(expected, 1);
                assert_eq!(actual, 0);
            }
            other => panic!("expected force count mismatch, got {other:?}"),
        }
    }

    #[test]
    fn finish_validates_post_step_noise_keyed_set() {
        let atoms = vec![atom(1, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 12.0)];
        let forces = vec![force(1, [0.0, 0.0, 0.0])];
        let noise = vec![zero_noise(1)];
        let thermostat_settings = settings(300.0, 0.001);
        let step = langevin_positions(&atoms, 0.5, thermostat_settings, &noise, &forces).unwrap();

        match langevin_finish(&step, thermostat_settings, &[], &forces, &forces).unwrap_err() {
            LangevinIntegrationError::OrnsteinUhlenbeck(
                OrnsteinUhlenbeckError::NoiseCountMismatch { expected, actual },
            ) => {
                assert_eq!(expected, 1);
                assert_eq!(actual, 0);
            }
            other => panic!("expected post-step noise count mismatch, got {other:?}"),
        }
    }

    #[test]
    fn empty_atom_batch_is_a_valid_empty_langevin_step() {
        let states = langevin_step(&[], 0.5, settings(300.0, 0.001), &[], &[], &[]).unwrap();
        assert!(states.is_empty());
    }

    #[test]
    fn langevin_error_display_from_conversion_and_source_chain_are_exact() {
        let ou_source = OrnsteinUhlenbeckError::NoiseCountMismatch {
            expected: 2,
            actual: 1,
        };
        let ou_wrapped = LangevinIntegrationError::from(ou_source.clone());
        assert_eq!(
            ou_wrapped.to_string(),
            "Ornstein-Uhlenbeck velocity update failed: Langevin noise batch has 1 records but 2 were expected"
        );
        let ou_chain = std::error::Error::source(&ou_wrapped)
            .expect("the OU #[from] variant had and retains an Error::source link");
        assert_eq!(
            ou_chain.downcast_ref::<OrnsteinUhlenbeckError>(),
            Some(&ou_source)
        );

        let vv_source = IntegrationError::NonPositiveTimestep { value: 0.0 };
        let vv_wrapped = LangevinIntegrationError::from(vv_source.clone());
        assert_eq!(
            vv_wrapped.to_string(),
            "velocity-Verlet integration failed: timestep must be positive, got 0 fs"
        );
        let vv_chain = std::error::Error::source(&vv_wrapped)
            .expect("the velocity-Verlet #[from] variant had and retains an Error::source link");
        assert_eq!(
            vv_chain.downcast_ref::<IntegrationError>(),
            Some(&vv_source)
        );
    }
}
