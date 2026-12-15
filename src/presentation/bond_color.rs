//! Renderer-independent illustrative colors for quantum bond-order display.
//!
//! These colors are a visualization aid only. A quantum bond order remains
//! approximate backend analysis output: the color does not establish an
//! authoritative bond, an integer bond class, confidence, provenance, or
//! scientific accuracy. Exact orders remain available as text in the bond
//! inspector; color is never the sole semantic representation.
//!
//! The ramp is deliberately quantized into a small fixed number of bands.
//! Continuous backend values therefore cannot cause unbounded material creation
//! in render integrations. Values above [`BOND_ORDER_COLOR_DISPLAY_MAXIMUM`]
//! are clamped into the highest band rather than being treated as special
//! chemistry.

use crate::domain::BondOrder;

/// Number of fixed low-to-high color bands.
pub const BOND_ORDER_COLOR_BAND_COUNT: u8 = 8;

/// Display value at which the illustrative scale saturates.
///
/// This is a presentation scaling choice only. Higher finite bond orders are
/// still exact data in the inspector; they merely share the highest color band.
pub const BOND_ORDER_COLOR_DISPLAY_MAXIMUM: f64 = 3.0;

/// Fixed low-to-high sRGB color bands, loosely based on a perceptually ordered
/// viridis-style ramp. Increasing luminance provides a non-hue-dependent cue,
/// while exact numeric values remain textual rather than color-encoded only.
pub const BOND_ORDER_COLOR_BAND_RGBS: [[u8; 3]; 8] = [
    [72, 35, 116],
    [55, 92, 140],
    [31, 150, 139],
    [53, 183, 121],
    [109, 205, 89],
    [173, 220, 48],
    [230, 245, 55],
    [253, 231, 37],
];

/// Returns the fixed color band for a finite non-negative quantum bond order.
///
/// The scale is linear from zero through [`BOND_ORDER_COLOR_DISPLAY_MAXIMUM`]
/// and clamps larger finite values to the highest band. Because [`BondOrder`]
/// is validated finite and non-negative, no failure or fallback case exists.
pub fn bond_order_color_band(order: BondOrder) -> u8 {
    let scaled = (order.value() / BOND_ORDER_COLOR_DISPLAY_MAXIMUM).clamp(0.0, 1.0);
    let band = (scaled * f64::from(BOND_ORDER_COLOR_BAND_COUNT)).floor() as u8;
    band.min(BOND_ORDER_COLOR_BAND_COUNT - 1)
}

/// Returns the sRGB color for a bond order's fixed display band.
pub fn bond_order_color_rgb(order: BondOrder) -> [u8; 3] {
    BOND_ORDER_COLOR_BAND_RGBS[usize::from(bond_order_color_band(order))]
}

/// Returns the sRGB color for an explicit valid band index, or `None` when the
/// index is outside the fixed palette.
pub fn bond_order_color_band_rgb(band: u8) -> Option<[u8; 3]> {
    BOND_ORDER_COLOR_BAND_RGBS.get(usize::from(band)).copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn order(value: f64) -> BondOrder {
        BondOrder::new(value).expect("test orders are finite and non-negative")
    }

    #[test]
    fn low_values_start_in_the_lowest_band_and_boundary_is_half_open() {
        assert_eq!(bond_order_color_band(order(0.0)), 0);
        assert_eq!(bond_order_color_band(order(0.374999)), 0);
        assert_eq!(bond_order_color_band(order(0.375)), 1);
    }

    #[test]
    fn high_values_saturate_in_the_highest_band() {
        for value in [2.999, 3.0, 3.5, 100.0] {
            assert_eq!(
                bond_order_color_band(order(value)),
                BOND_ORDER_COLOR_BAND_COUNT - 1,
                "value {value} must clamp to the highest display band"
            );
        }
    }

    #[test]
    fn band_colors_are_fixed_distinct_and_lookup_is_checked() {
        assert_eq!(
            BOND_ORDER_COLOR_BAND_RGBS.len(),
            usize::from(BOND_ORDER_COLOR_BAND_COUNT)
        );
        assert_eq!(
            bond_order_color_band_rgb(0),
            Some(BOND_ORDER_COLOR_BAND_RGBS[0])
        );
        assert_eq!(
            bond_order_color_band_rgb(BOND_ORDER_COLOR_BAND_COUNT - 1),
            Some(BOND_ORDER_COLOR_BAND_RGBS[usize::from(BOND_ORDER_COLOR_BAND_COUNT - 1)])
        );
        assert_eq!(bond_order_color_band_rgb(BOND_ORDER_COLOR_BAND_COUNT), None);
        let unique = BOND_ORDER_COLOR_BAND_RGBS
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        assert_eq!(unique, usize::from(BOND_ORDER_COLOR_BAND_COUNT));
    }

    #[test]
    fn representative_order_uses_its_exact_fixed_band_color() {
        let value = order(1.0);
        let band = bond_order_color_band(value);
        assert_eq!(
            bond_order_color_rgb(value),
            BOND_ORDER_COLOR_BAND_RGBS[usize::from(band)]
        );
    }

    #[test]
    fn luminance_is_broadly_ordered_for_a_non_hue_dependent_cue() {
        // This is not a color-science validation. It is a regression guard that
        // the ramp retains a broad low-to-high luminance trend, so hue is not
        // the only practical visual difference between low and high orders.
        fn relative_luminance_proxy([red, green, blue]: [u8; 3]) -> u32 {
            u32::from(red) * 299 + u32::from(green) * 587 + u32::from(blue) * 114
        }

        let lowest = relative_luminance_proxy(BOND_ORDER_COLOR_BAND_RGBS[0]);
        let middle = relative_luminance_proxy(BOND_ORDER_COLOR_BAND_RGBS[4]);
        let highest = relative_luminance_proxy(BOND_ORDER_COLOR_BAND_RGBS[7]);
        assert!(middle > lowest);
        assert!(highest > middle);
    }
}
