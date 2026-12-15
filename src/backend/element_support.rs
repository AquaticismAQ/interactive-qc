//! Negative-only per-element exclusion verdicts for backend adapters.
//!
//! This module answers exactly one narrow question: "does this backend
//! adapter's input validation statically reject this atomic number before any
//! calculation, independent of geometry, charge, spin state and installation
//! state?" The answer is a restatement of each adapter's own input-validation
//! facts in queryable form, implemented from the same shared constants and
//! helpers those adapters use, so the two cannot drift apart.
//!
//! # What this is not
//!
//! This is **not** scientific element support and **not** validation evidence.
//! [`ElementBackendVerdict::NoKnownExclusion`] must never be presented as
//! "supported", "validated", "available" or "compatible". It means only that
//! the adapter does not statically refuse the atomic number at its input
//! boundary. In particular it does **not** mean that:
//!
//! * the backend can actually calculate the element,
//! * a basis set or parameter set covers the element (for PySCF, def2-SVP
//!   basis availability is deliberately delegated to PySCF runtime errors and
//!   is not hardcoded here),
//! * the method is scientifically meaningful for the element, or
//! * any backend comparison or validation has been performed for it.
//!
//! Positive element support remains unevaluated. The packaged dataset's
//! `crate::data::BackendSupport::NotEvaluated` rows are unchanged by this
//! module; nothing here may be used to upgrade any of them.

use crate::backend::BackendKind;

/// Largest atomic number representable in the pinned native xtb adapter's
/// GFN2 element tables.
///
/// The xtb adapter's element symbol and GFN2 valence-electron tables are
/// statically sized by this constant, so the input-validation range rejection
/// and [`element_backend_verdict`] cannot drift apart: changing this constant
/// without regenerating the tables is a compile error in the adapter.
pub(crate) const XTB_GFN2_MAX_ATOMIC_NUMBER: u16 = 86;

/// First atomic number of xTB's fixed f-in-core lanthanide range (Ce).
pub(crate) const XTB_F_IN_CORE_MIN_Z: u16 = 58;

/// Last atomic number of xTB's fixed f-in-core lanthanide range (Yb).
pub(crate) const XTB_F_IN_CORE_MAX_Z: u16 = 70;

/// Exact adapter-pinned rationale for atomic numbers outside native xTB GFN2's
/// element range. This is the verbatim reason clause used by the xtb adapter's
/// input validation; the per-element query exposes the same text so the two
/// cannot diverge.
pub(crate) const XTB_Z_RANGE_EXCLUSION_REASON: &str =
    "native xTB GFN2 supports only elements with 1 <= Z <= 86";

/// Exact adapter-pinned rationale for the Ce-Yb exclusion. This is the
/// verbatim reason clause used by the xtb adapter's input validation; the
/// per-element query exposes the same text so the two cannot diverge.
pub(crate) const XTB_F_IN_CORE_EXCLUSION_REASON: &str = "native GFN2-xTB treats Ce-Yb with a fixed f-in-core three-valence-electron representation, while this interface's multiplicity is the total physical spin multiplicity. Because xtb's --uhf acts only in the explicit valence space and the implicit partially occupied 4f shell is not represented, no unambiguous spin-state mapping exists for this element";

/// Largest atomic number representable in the tblite adapter's GFN2 element
/// tables. tblite 0.8.x uses the same H-Rn GFN parameter boundary as native
/// xTB, but this separate constant keeps the adapters' facts auditable.
pub(crate) const TBLITE_GFN2_MAX_ATOMIC_NUMBER: u16 = 86;

/// Exact adapter-pinned rationale for atomic numbers outside tblite GFN2's
/// element range.
pub(crate) const TBLITE_Z_RANGE_EXCLUSION_REASON: &str =
    "tblite GFN2 supports only elements with 1 <= Z <= 86";

/// Exact adapter-pinned rationale for the tblite Ce-Yb exclusion.
pub(crate) const TBLITE_F_IN_CORE_EXCLUSION_REASON: &str = "tblite GFN2-xTB treats Ce-Yb with a fixed f-in-core three-valence-electron representation, while this interface's multiplicity is the total physical spin multiplicity. Because tblite's unpaired-electron input acts only in the explicit valence space and the implicit partially occupied 4f shell is not represented, no unambiguous spin-state mapping exists for this element";

/// Whether tblite's fixed f-in-core lanthanide treatment makes the total
/// physical spin multiplicity ambiguous for this atomic number (Ce-Yb).
pub(crate) const fn tblite_z_is_f_in_core_excluded(z: u16) -> bool {
    z >= XTB_F_IN_CORE_MIN_Z && z <= XTB_F_IN_CORE_MAX_Z
}

/// Largest atomic number representable in the PySCF adapter's element identity
/// table (Og).
///
/// This is an identity-table bound only. It is not an element-support claim:
/// basis availability is decided by PySCF at runtime and reported as an
/// explicit unsupported-input error when absent. The adapter's identity table
/// is statically sized by this constant, so the input-validation rejection and
/// [`element_backend_verdict`] cannot drift apart.
pub(crate) const PYSCF_MAX_ATOMIC_NUMBER: u16 = 118;

/// Exact adapter-pinned rationale for atomic numbers outside the PySCF
/// adapter's element identity table. This is the verbatim reason clause used
/// by the PySCF adapter's input validation; the per-element query exposes the
/// same text so the two cannot diverge.
pub(crate) const PYSCF_Z_RANGE_EXCLUSION_REASON: &str =
    "only exact identities H..Og are representable by this adapter";

/// Whether native xTB's fixed f-in-core lanthanide treatment makes the total
/// physical spin multiplicity ambiguous for this atomic number (Ce-Yb).
///
/// This single predicate is used both by the xtb adapter's input validation
/// and by [`element_backend_verdict`] so the two cannot drift apart.
pub(crate) const fn xtb_z_is_f_in_core_excluded(z: u16) -> bool {
    z >= XTB_F_IN_CORE_MIN_Z && z <= XTB_F_IN_CORE_MAX_Z
}

/// Negative-only per-element input exclusion verdict for one backend adapter.
///
/// This is an adapter-input-filter fact, not a scientific statement. See the
/// module documentation: positive support is unevaluated for every element,
/// and no variant of this enum may be presented as support or validation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ElementBackendVerdict {
    /// The adapter does not statically exclude this atomic number at its input
    /// boundary.
    ///
    /// **This is not a support claim of any kind.** It does not mean the
    /// backend can calculate the element, that a basis or parameter set covers
    /// it, that the method is scientifically meaningful for it, or that any
    /// validation was performed. Positive element support is unevaluated and
    /// must never be inferred from this variant. The only honest reading is:
    /// "this adapter's input validation has no pinned static rejection for
    /// this atomic number."
    NoKnownExclusion,
    /// The adapter statically rejects this atomic number for every input,
    /// independent of geometry, charge, multiplicity or installation state.
    ///
    /// This is the only affirmative statement this enum may carry, and it is a
    /// negative one: a calculation request containing this atomic number is
    /// refused by the adapter before any backend process is spawned.
    Excluded {
        /// Exact adapter-pinned rationale, shared verbatim with the adapter's
        /// input validation and suitable for display.
        reason: &'static str,
    },
}

impl ElementBackendVerdict {
    /// Whether the adapter statically excludes this atomic number.
    ///
    /// The `false` case is [`ElementBackendVerdict::NoKnownExclusion`], which
    /// is not evidence of support; see the variant documentation.
    pub const fn is_excluded(self) -> bool {
        matches!(self, Self::Excluded { .. })
    }

    /// The adapter-pinned exclusion rationale, or `None` when the adapter has
    /// no known static exclusion for the atomic number. `None` is not a
    /// support statement; see [`ElementBackendVerdict::NoKnownExclusion`].
    pub const fn exclusion_reason(self) -> Option<&'static str> {
        match self {
            Self::NoKnownExclusion => None,
            Self::Excluded { reason } => Some(reason),
        }
    }
}

/// Per-element static exclusion verdict for one backend family.
///
/// This is a pure query over adapter-pinned input-validation facts; it does
/// not inspect installations, run backend processes, or evaluate scientific
/// support. The per-backend facts are:
///
/// * [`BackendKind::Xtb`]: native xTB GFN2 is pinned to `1 <= Z <= 86`, so
///   `Z = 0` and `Z > 86` are excluded. Ce-Yb (`Z = 58..=70`) are additionally
///   excluded because xTB's fixed f-in-core three-valence-electron treatment
///   leaves no unambiguous mapping for the total physical spin multiplicity
///   this interface requires. La, Lu and every other element in `1..=86` are
///   [`ElementBackendVerdict::NoKnownExclusion`] — which is not a support
///   claim.
/// * [`BackendKind::Pyscf`]: only identity-table impossibilities (`Z = 0` or
///   `Z > 118`) are statically excluded. Every element in `1..=118` is
///   [`ElementBackendVerdict::NoKnownExclusion`]. def2-SVP basis coverage is
///   deliberately **not** hardcoded here; basis availability remains delegated
///   to PySCF runtime errors, so this verdict says nothing about whether a
///   calculation for the element can actually run.
pub const fn element_backend_verdict(kind: BackendKind, z: u16) -> ElementBackendVerdict {
    match kind {
        BackendKind::Pyscf => pyscf_element_backend_verdict(z),
        BackendKind::Xtb => xtb_element_backend_verdict(z),
        BackendKind::Tblite => tblite_element_backend_verdict(z),
    }
}

const fn tblite_element_backend_verdict(z: u16) -> ElementBackendVerdict {
    if z == 0 || z > TBLITE_GFN2_MAX_ATOMIC_NUMBER {
        ElementBackendVerdict::Excluded {
            reason: TBLITE_Z_RANGE_EXCLUSION_REASON,
        }
    } else if tblite_z_is_f_in_core_excluded(z) {
        ElementBackendVerdict::Excluded {
            reason: TBLITE_F_IN_CORE_EXCLUSION_REASON,
        }
    } else {
        ElementBackendVerdict::NoKnownExclusion
    }
}

const fn xtb_element_backend_verdict(z: u16) -> ElementBackendVerdict {
    if z == 0 || z > XTB_GFN2_MAX_ATOMIC_NUMBER {
        ElementBackendVerdict::Excluded {
            reason: XTB_Z_RANGE_EXCLUSION_REASON,
        }
    } else if xtb_z_is_f_in_core_excluded(z) {
        ElementBackendVerdict::Excluded {
            reason: XTB_F_IN_CORE_EXCLUSION_REASON,
        }
    } else {
        ElementBackendVerdict::NoKnownExclusion
    }
}

const fn pyscf_element_backend_verdict(z: u16) -> ElementBackendVerdict {
    if z == 0 || z > PYSCF_MAX_ATOMIC_NUMBER {
        ElementBackendVerdict::Excluded {
            reason: PYSCF_Z_RANGE_EXCLUSION_REASON,
        }
    } else {
        ElementBackendVerdict::NoKnownExclusion
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xtb_excludes_z_zero_and_every_z_above_86_with_the_shared_range_reason() {
        for z in [0, 87, 88, 118, 119, 255, 1024, u16::MAX] {
            assert_eq!(
                element_backend_verdict(BackendKind::Xtb, z),
                ElementBackendVerdict::Excluded {
                    reason: XTB_Z_RANGE_EXCLUSION_REASON
                },
                "Z={z} must be range-excluded for xTB"
            );
        }
    }

    #[test]
    fn xtb_excludes_every_ce_to_yb_with_the_shared_f_in_core_reason() {
        for z in XTB_F_IN_CORE_MIN_Z..=XTB_F_IN_CORE_MAX_Z {
            assert_eq!(
                element_backend_verdict(BackendKind::Xtb, z),
                ElementBackendVerdict::Excluded {
                    reason: XTB_F_IN_CORE_EXCLUSION_REASON
                },
                "Z={z} must be f-in-core-excluded for xTB"
            );
        }
    }

    #[test]
    fn xtb_has_no_known_exclusion_for_la_lu_and_all_other_in_range_elements() {
        // La (57) and Lu (71) are the unambiguous endpoints of the lanthanide
        // series: their implicit 4f shells are empty or full in xTB's
        // three-valence-electron model, so no static exclusion is pinned.
        // This remains a negative-only statement, not support.
        for z in 1..=XTB_GFN2_MAX_ATOMIC_NUMBER {
            if xtb_z_is_f_in_core_excluded(z) {
                continue;
            }
            assert_eq!(
                element_backend_verdict(BackendKind::Xtb, z),
                ElementBackendVerdict::NoKnownExclusion,
                "Z={z} must have no known xTB exclusion (which is not support)"
            );
        }
        assert_eq!(
            element_backend_verdict(BackendKind::Xtb, 57),
            ElementBackendVerdict::NoKnownExclusion
        );
        assert_eq!(
            element_backend_verdict(BackendKind::Xtb, 71),
            ElementBackendVerdict::NoKnownExclusion
        );
    }

    #[test]
    fn xtb_exclusion_reasons_are_the_exact_adapter_validation_clauses() {
        assert_eq!(
            XTB_Z_RANGE_EXCLUSION_REASON,
            "native xTB GFN2 supports only elements with 1 <= Z <= 86"
        );
        assert!(
            XTB_F_IN_CORE_EXCLUSION_REASON.contains("f-in-core"),
            "the f-in-core rationale must keep its defining term"
        );
        assert!(
            XTB_F_IN_CORE_EXCLUSION_REASON.contains("no unambiguous spin-state mapping"),
            "the f-in-core rationale must keep its spin-mapping justification"
        );
    }

    #[test]
    fn pyscf_excludes_only_identity_table_impossibilities() {
        for z in [0, 119, 120, 255, 1024, u16::MAX] {
            assert_eq!(
                element_backend_verdict(BackendKind::Pyscf, z),
                ElementBackendVerdict::Excluded {
                    reason: PYSCF_Z_RANGE_EXCLUSION_REASON
                },
                "Z={z} is not representable in the PySCF adapter identity table"
            );
        }
    }

    #[test]
    fn pyscf_has_no_known_exclusion_for_every_element_in_1_to_118() {
        // Every exact identity H..Og passes the adapter's static input
        // validation element checks. This includes the lanthanides: PySCF has
        // no f-in-core spin-mapping restriction at this interface. None of
        // these are support claims, and no def2-SVP basis coverage is encoded:
        // basis availability is delegated to PySCF runtime errors.
        for z in 1..=PYSCF_MAX_ATOMIC_NUMBER {
            assert_eq!(
                element_backend_verdict(BackendKind::Pyscf, z),
                ElementBackendVerdict::NoKnownExclusion,
                "Z={z} must have no known PySCF exclusion (which is not support)"
            );
        }
    }

    #[test]
    fn pyscf_carries_no_xtb_f_in_core_exclusion() {
        // The Ce-Yb exclusion is an xTB-specific adapter fact. It must not
        // leak into the PySCF verdict, where spin is mapped exactly and any
        // element-level failure is a runtime basis/method error instead.
        for z in XTB_F_IN_CORE_MIN_Z..=XTB_F_IN_CORE_MAX_Z {
            assert_eq!(
                element_backend_verdict(BackendKind::Pyscf, z),
                ElementBackendVerdict::NoKnownExclusion,
                "Z={z} must not inherit xTB's f-in-core exclusion in PySCF"
            );
        }
    }

    #[test]
    fn verdict_accessors_are_negative_only() {
        let excluded = element_backend_verdict(BackendKind::Xtb, 58);
        assert!(excluded.is_excluded());
        assert_eq!(
            excluded.exclusion_reason(),
            Some(XTB_F_IN_CORE_EXCLUSION_REASON)
        );

        let no_known_exclusion = element_backend_verdict(BackendKind::Xtb, 1);
        assert!(!no_known_exclusion.is_excluded());
        assert!(no_known_exclusion.exclusion_reason().is_none());
        assert_eq!(
            no_known_exclusion,
            ElementBackendVerdict::NoKnownExclusion,
            "NoKnownExclusion is the absence of a static rejection, never a support claim"
        );
    }

    #[test]
    fn verdicts_are_backend_specific_not_global() {
        // The two backends intentionally disagree inside Ce-Yb: identical
        // atomic numbers have different adapter-pinned input-filter facts.
        assert_ne!(
            element_backend_verdict(BackendKind::Xtb, 64),
            element_backend_verdict(BackendKind::Pyscf, 64)
        );
        // Outside the backend-specific ranges they agree where the underlying
        // adapter facts agree: hydrogen has no static exclusion in either
        // adapter (still not a support claim in either). Z=0 is excluded by
        // both adapters, but with different adapter-pinned reason text.
        assert_eq!(
            element_backend_verdict(BackendKind::Xtb, 1),
            element_backend_verdict(BackendKind::Pyscf, 1)
        );
        assert!(element_backend_verdict(BackendKind::Xtb, 0).is_excluded());
        assert!(element_backend_verdict(BackendKind::Pyscf, 0).is_excluded());
        // Z=87..=118 separate the xTB range exclusion from the PySCF identity
        // table: francium is outside native xTB GFN2's pinned parameter range
        // but is an exact identity for the PySCF adapter (which is not a
        // def2-SVP availability claim).
        assert!(element_backend_verdict(BackendKind::Xtb, 87).is_excluded());
        assert_eq!(
            element_backend_verdict(BackendKind::Pyscf, 87),
            ElementBackendVerdict::NoKnownExclusion
        );
    }
}
