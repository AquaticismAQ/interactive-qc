//! Graph and aggregate derivations from authoritative atoms plus cached bonds.
//!
//! Formulas, components, masses and charges are derived on demand. They are
//! not parallel sources of truth. Formula generation requires caller-supplied
//! element symbols; mass aggregation requires caller-supplied isotope masses.
//! The domain deliberately returns explicit missing/invalid-data inventories
//! instead of substituting mass numbers or invented periodic-table entries.

use std::collections::{BTreeMap, BTreeSet};

use crate::domain::{
    AtomId, BondEndpoints, DomainError, ElementSymbolLookup, IsotopeMassLookup, NuclearSpecies,
    UnifiedAtomicMassUnit,
};

/// Count of atoms for one isotope whose mass was unavailable or invalid.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SpeciesMassGap {
    species: NuclearSpecies,
    atom_count: u64,
}

impl SpeciesMassGap {
    pub(crate) const fn new(species: NuclearSpecies, atom_count: u64) -> Self {
        Self {
            species,
            atom_count,
        }
    }

    /// Isotope `(Z, N)` affected by the gap.
    pub const fn species(self) -> NuclearSpecies {
        self.species
    }

    /// Number of atoms of this isotope in the aggregate.
    pub const fn atom_count(self) -> u64 {
        self.atom_count
    }
}

/// Explicit isotope-mass inventory for a set of atoms.
///
/// `total_mass_u()` is `Some` only when every atom had finite positive sourced
/// isotope mass data. `known_mass_u` is a partial subtotal and must be labeled
/// as such if displayed while the inventory is incomplete.
#[derive(Clone, Debug, PartialEq)]
pub struct MassInventory {
    known_mass_u: UnifiedAtomicMassUnit,
    missing_species: Vec<SpeciesMassGap>,
    invalid_species: Vec<SpeciesMassGap>,
}

impl MassInventory {
    /// Partial subtotal for atoms with valid mass data, in unified atomic mass units.
    pub const fn known_mass_u(&self) -> UnifiedAtomicMassUnit {
        self.known_mass_u
    }

    /// Isotopes for which no mass was supplied.
    pub fn missing_species(&self) -> &[SpeciesMassGap] {
        &self.missing_species
    }

    /// Isotopes for which supplied mass data was non-finite or non-positive.
    pub fn invalid_species(&self) -> &[SpeciesMassGap] {
        &self.invalid_species
    }

    /// True only when all atoms have valid sourced isotope masses.
    pub fn is_complete(&self) -> bool {
        self.missing_species.is_empty() && self.invalid_species.is_empty()
    }

    /// Total mass in unified atomic mass units when complete, otherwise `None`.
    pub fn total_mass_u(&self) -> Option<UnifiedAtomicMassUnit> {
        if self.is_complete() {
            Some(self.known_mass_u)
        } else {
            None
        }
    }
}

/// Aggregates actual isotope masses using caller-supplied data.
///
/// No mass-number fallback is used. Invalid positive/finiteness data are
/// inventoried separately from unavailable data.
pub fn mass_inventory_for_species<I, L>(
    species: I,
    lookup: &L,
) -> Result<MassInventory, DomainError>
where
    I: IntoIterator<Item = NuclearSpecies>,
    L: IsotopeMassLookup + ?Sized,
{
    let mut known_mass = 0.0_f64;
    let mut missing: BTreeMap<NuclearSpecies, u64> = BTreeMap::new();
    let mut invalid: BTreeMap<NuclearSpecies, u64> = BTreeMap::new();

    for item in species {
        match lookup.isotope_mass_u(item.z(), item.neutron_count()) {
            Some(mass) if mass.is_finite() && mass > 0.0 => {
                known_mass += mass;
                if !known_mass.is_finite() {
                    return Err(DomainError::NonFiniteCalculation {
                        field: "total isotope mass",
                    });
                }
            }
            Some(_) => {
                *invalid.entry(item).or_insert(0) += 1;
            }
            None => {
                *missing.entry(item).or_insert(0) += 1;
            }
        }
    }

    Ok(MassInventory {
        known_mass_u: UnifiedAtomicMassUnit::new(known_mass)?,
        missing_species: missing
            .into_iter()
            .map(|(species, count)| SpeciesMassGap::new(species, count))
            .collect(),
        invalid_species: invalid
            .into_iter()
            .map(|(species, count)| SpeciesMassGap::new(species, count))
            .collect(),
    })
}

/// Generates a molecular/stoichiometric formula using the Hill ordering
/// convention.
///
/// Hill ordering puts carbon first and hydrogen second when carbon is present,
/// then orders remaining elements alphabetically by symbol; without carbon all
/// symbols are alphabetical. Element symbols must be supplied externally. If
/// any are missing, the function returns an error rather than using `E` or
/// atomic numbers as fake symbols.
pub fn molecular_formula_for_species<I, L>(species: I, lookup: &L) -> Result<String, DomainError>
where
    I: IntoIterator<Item = NuclearSpecies>,
    L: ElementSymbolLookup + ?Sized,
{
    const CARBON_Z: u16 = 6; // fixed by the Hill ordering convention
    const HYDROGEN_Z: u16 = 1; // fixed by the Hill ordering convention

    let mut counts: BTreeMap<u16, u64> = BTreeMap::new();
    for item in species {
        *counts.entry(item.z()).or_insert(0) += 1;
    }

    let mut entries = Vec::with_capacity(counts.len());
    let mut missing = Vec::new();
    for (z, count) in counts {
        match lookup.element_symbol(z) {
            Some(symbol) if !symbol.trim().is_empty() => entries.push((z, symbol, count)),
            _ => missing.push(z),
        }
    }
    if !missing.is_empty() {
        return Err(DomainError::MissingElementSymbols {
            atomic_numbers: missing,
        });
    }

    let carbon_present = entries.iter().any(|(z, _, _)| *z == CARBON_Z);
    let hill_rank = |z: u16, symbol: &str| {
        if carbon_present && z == CARBON_Z {
            (0, String::new(), z)
        } else if carbon_present && z == HYDROGEN_Z {
            (1, String::new(), z)
        } else {
            (2, symbol.to_owned(), z)
        }
    };
    entries.sort_by(|(z_a, symbol_a, _), (z_b, symbol_b, _)| {
        hill_rank(*z_a, symbol_a).cmp(&hill_rank(*z_b, symbol_b))
    });

    let mut formula = String::new();
    for (_, symbol, count) in entries {
        formula.push_str(symbol);
        if count > 1 {
            formula.push_str(&count.to_string());
        }
    }
    Ok(formula)
}

/// Computes deterministic connected components from atom IDs and cached bond
/// endpoint pairs. Isolated atoms are one-atom components. Missing endpoints
/// are ignored here because scene-level validation rejects them before this
/// helper is used.
pub(crate) fn connected_components_from_edges<I, E>(atom_ids: I, endpoints: E) -> Vec<Vec<AtomId>>
where
    I: IntoIterator<Item = AtomId>,
    E: IntoIterator<Item = BondEndpoints>,
{
    let atom_list: Vec<AtomId> = atom_ids.into_iter().collect();
    let atom_set: BTreeSet<AtomId> = atom_list.iter().copied().collect();
    let mut adjacency: BTreeMap<AtomId, Vec<AtomId>> = atom_list
        .iter()
        .copied()
        .map(|id| (id, Vec::new()))
        .collect();

    for pair in endpoints {
        if atom_set.contains(&pair.first()) && atom_set.contains(&pair.second()) {
            adjacency
                .entry(pair.first())
                .or_default()
                .push(pair.second());
            adjacency
                .entry(pair.second())
                .or_default()
                .push(pair.first());
        }
    }
    for neighbors in adjacency.values_mut() {
        neighbors.sort_unstable();
        neighbors.dedup();
    }

    let mut visited = BTreeSet::new();
    let mut components = Vec::new();
    for start in atom_list {
        if !visited.insert(start) {
            continue;
        }
        let mut component = Vec::new();
        let mut stack = vec![start];
        while let Some(atom) = stack.pop() {
            component.push(atom);
            if let Some(neighbors) = adjacency.get(&atom) {
                for neighbor in neighbors {
                    if visited.insert(*neighbor) {
                        stack.push(*neighbor);
                    }
                }
            }
        }
        component.sort_unstable();
        components.push(component);
    }
    components.sort();
    components
}
