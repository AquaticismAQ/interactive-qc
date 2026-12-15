//! Periodic-table panel and atom-addition UI state.
//!
//! The table renders every element in the versioned reference data using the
//! canonical split-f-block layout, including the two detached-series
//! placeholders. Scientific availability is always represented by text as well
//! as styling: the palette is decorative and is never the sole availability
//! cue. Quick add is controlled only by reference-data availability and carries
//! its disabled reason verbatim. Detailed configuration is delegated to
//! [`AddAtomForm`]; this module does not duplicate its isotope, electron-count
//! or multiplicity validation.
//!
//! Backend support is displayed separately and honestly. At the time this UI
//! was written every row is `NotEvaluated`, so no control here implies that an
//! added atom can be simulated predictively by a quantum backend.

use crate::i18n::{tr, tr_args};
use bevy_egui::egui::{self, Color32, Pos2, RichText, Sense, Vec2};
use egui_extras::{Column, TableBuilder};

use crate::data::{
    BackendSupport, Element, LayoutPlaceholder, QuickAddError, element_at_layout_position,
    element_by_number, input_ion_charge, isotope_by_mass_number, layout_placeholder_at,
    periodic_table_layout, quick_add_default_isotope_by_number,
};
use crate::presentation::add_atom::{
    AddAtomForm, AddAtomMode, AddAtomValidationErrors, BohrAtomDiagramModel,
    BohrAtomPreviewUnavailable, BohrAtomValueSource, BohrNucleusRenderingModel, FinishContext,
    MultiplicityInputMode, ValidatedAtomAddition,
};
use crate::presentation::ui_common::backend_support_detail;

const CELL_SIZE: Vec2 = Vec2::new(58.0, 50.0);
const SEARCH_MATCH_ALPHA: u8 = 255;
const SEARCH_NON_MATCH_ALPHA: u8 = 82;
const BOHR_DIAGRAM_DETAIL_WIDTH: f32 = 280.0;
const BOHR_DIAGRAM_HOVER_WIDTH: f32 = 190.0;
const BOHR_MAX_SHELL_GUIDES: usize = 7;
const BOHR_MAX_ELECTRON_MARKERS: usize = 256;

/// One cell in the canonical display grid.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum TableCell {
    /// A genuinely empty position in the 18-column layout.
    Empty {
        /// One-based display row.
        row: u8,
        /// One-based display column.
        column: u8,
    },
    /// A non-element placeholder for a detached f-block series.
    Placeholder(&'static LayoutPlaceholder),
    /// A real element cell.
    Element(&'static Element),
}

/// Builds the canonical row-major table layout from the versioned data.
///
/// The returned vector is the presentation projection of the data-layer layout;
/// it does not synthesize elements or omit placeholders.
pub fn table_layout_cells() -> Vec<Vec<TableCell>> {
    let layout = periodic_table_layout();
    (1..=layout.rows)
        .map(|row| {
            (1..=layout.columns)
                .map(|column| {
                    if let Some(element) = element_at_layout_position(row, column) {
                        TableCell::Element(element)
                    } else if let Some(placeholder) = layout_placeholder_at(row, column) {
                        TableCell::Placeholder(placeholder)
                    } else {
                        TableCell::Empty { row, column }
                    }
                })
                .collect()
        })
        .collect()
}

fn normalized_search(query: &str) -> String {
    query.trim().to_lowercase()
}

/// Whether an element matches the panel search query by English name or
/// canonical symbol. Empty and whitespace-only queries match every element.
///
/// Matching is case-insensitive. Atomic-number matching is deliberately not a
/// substitute for the documented name/symbol search, although a number-only
/// query can still be typed without hiding unrelated functionality.
pub fn element_matches_search(element: &Element, query: &str) -> bool {
    let query = normalized_search(query);
    query.is_empty()
        || element.name.to_lowercase().contains(&query)
        || element.symbol.to_lowercase().contains(&query)
}

/// Return all elements matching a name/symbol query in atomic-number order.
pub fn matching_elements(query: &str) -> Vec<&'static Element> {
    crate::data::elements()
        .iter()
        .filter(|element| element_matches_search(element, query))
        .collect()
}

/// The quick-add disabled reason carried by the reference data, if any.
pub const fn quick_add_disabled_reason(element: &Element) -> Option<&'static str> {
    element.quick_add.unavailable_reason()
}

/// User-presentable reason the natural-default isotope shortcut is refused.
///
/// For the ordinary case the verbatim reference-data reason is carried
/// without the quick-add-specific wrapping of the error's `Display`, because
/// the detailed-add shortcut is a separate control. The theoretically
/// impossible data-inconsistency variants fall back to the full error text so
/// a data bug is never hidden behind a generic message.
fn natural_default_shortcut_refusal_reason(error: &QuickAddError) -> String {
    match error {
        QuickAddError::Unavailable { reason, .. } => (*reason).to_owned(),
        other => other.to_string(),
    }
}

/// Which validated form workflow supplies the draggable atom preview.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum PreviewDragSource {
    /// Quick-add reference-data defaults.
    QuickAdd,
    /// User-validated detailed-add configuration.
    DetailedAdd,
}

/// State of a drag/keyboard-armed atom placement preview.
///
/// The panel reports transitions to the viewport integration. The viewport
/// remains responsible for converting the pointer to a world-space placement
/// plane, drawing the final world-space ghost/depth marker, and cancelling the
/// drop when the pointer is over UI or outside the viewport.
#[derive(Clone, Debug, PartialEq)]
pub struct AtomPreviewDrag {
    atomic_number: u8,
    source: PreviewDragSource,
    pointer_position: Option<Pos2>,
}

impl AtomPreviewDrag {
    /// Atomic number of the element being placed.
    pub const fn atomic_number(&self) -> u8 {
        self.atomic_number
    }

    /// Whether this preview came from quick or detailed add.
    pub const fn source(&self) -> PreviewDragSource {
        self.source
    }

    /// Latest egui pointer position in points, if a pointer position is known.
    pub const fn pointer_position(&self) -> Option<Pos2> {
        self.pointer_position
    }
}

/// UI state owned by the periodic-table panel.
#[derive(Clone, Debug, Default)]
pub struct PeriodicTableState {
    search_text: String,
    detailed_form: Option<AddAtomForm>,
    drag_preview: Option<AtomPreviewDrag>,
    status_message: Option<String>,
}

impl PeriodicTableState {
    /// Current verbatim search text.
    pub fn search_text(&self) -> &str {
        &self.search_text
    }

    /// Replace the search text verbatim.
    pub fn set_search_text(&mut self, text: impl Into<String>) {
        self.search_text = text.into();
    }

    /// Clear the search field.
    pub fn clear_search(&mut self) {
        self.search_text.clear();
    }

    /// Currently open detailed-add form.
    pub fn detailed_form(&self) -> Option<&AddAtomForm> {
        self.detailed_form.as_ref()
    }

    /// Mutable access to the open detailed-add form.
    pub fn detailed_form_mut(&mut self) -> Option<&mut AddAtomForm> {
        self.detailed_form.as_mut()
    }

    /// Open detailed configuration for an element. Re-clicking the already
    /// open element does not discard in-progress input.
    pub fn open_detailed_add(&mut self, element: &'static Element) -> bool {
        if self
            .detailed_form
            .as_ref()
            .is_some_and(|form| form.atomic_number() == element.atomic_number)
        {
            return false;
        }
        self.detailed_form = Some(AddAtomForm::detailed_add(element));
        true
    }

    /// Close detailed configuration and retain no editor state.
    pub fn close_detailed_add(&mut self) -> bool {
        self.detailed_form.take().is_some()
    }

    /// Validate the current detailed form against the scene's existing total
    /// electron count.
    pub fn validate_detailed_add(
        &self,
        existing_total_electron_count: u64,
    ) -> Option<AddAtomValidationErrors> {
        self.detailed_form
            .as_ref()
            .map(|form| form.validation_errors(existing_total_electron_count))
    }

    /// Finish the current detailed form using externally supplied placement
    /// values. The form is not mutated or discarded by validation.
    pub fn finish_detailed_add(
        &self,
        context: FinishContext,
    ) -> Option<Result<ValidatedAtomAddition, AddAtomValidationErrors>> {
        self.detailed_form.as_ref().map(|form| form.finish(context))
    }

    /// Current atom-preview drag/arm state.
    pub fn drag_preview(&self) -> Option<&AtomPreviewDrag> {
        self.drag_preview.as_ref()
    }

    /// Begin or arm an atom preview. Quick add refuses to start when the
    /// reference data carry no natural default. Detailed add is expected to
    /// have been validated by [`AddAtomForm`] before the caller invokes this.
    pub fn begin_preview_drag(
        &mut self,
        element: &'static Element,
        source: PreviewDragSource,
        pointer_position: Option<Pos2>,
    ) -> bool {
        if source == PreviewDragSource::QuickAdd && !element.quick_add.is_available() {
            self.status_message = quick_add_disabled_reason(element).map(|reason| {
                tr_args(
                    "periodic-table-quick-add-unavailable-for-element",
                    &crate::i18n_args!(
                        "symbol" => element.symbol,
                        "reason" => reason.to_string(),
                    ),
                )
            });
            return false;
        }

        self.drag_preview = Some(AtomPreviewDrag {
            atomic_number: element.atomic_number,
            source,
            pointer_position,
        });
        self.status_message = Some(tr_args(
            "periodic-table-placing-input-atom-preview",
            &crate::i18n_args!("symbol" => element.symbol),
        ));
        true
    }

    /// Update the pointer position of the active preview. Returns false when
    /// no preview is active.
    pub fn update_preview_drag_pointer(&mut self, pointer_position: Pos2) -> bool {
        let Some(drag) = &mut self.drag_preview else {
            return false;
        };
        drag.pointer_position = Some(pointer_position);
        true
    }

    /// Release the active preview and return it for viewport placement. This
    /// method does not decide whether the release point is a valid viewport
    /// drop; hit-testing UI exclusion belongs to viewport integration.
    pub fn release_preview_drag(&mut self, pointer_position: Pos2) -> Option<AtomPreviewDrag> {
        let mut drag = self.drag_preview.take()?;
        drag.pointer_position = Some(pointer_position);
        Some(drag)
    }

    /// Cancel and return the active preview, if any.
    pub fn cancel_preview_drag(&mut self) -> Option<AtomPreviewDrag> {
        let drag = self.drag_preview.take();
        if drag.is_some() {
            self.status_message = Some(tr("presentation-atom-placement-preview-cancelled"));
        }
        drag
    }

    /// Latest user-facing panel status. Integration may mirror this into an
    /// accessibility live region while avoiding rapid repeats.
    pub fn status_message(&self) -> Option<&str> {
        self.status_message.as_deref()
    }

    /// Clear the current status after it has been announced or displayed.
    pub fn clear_status_message(&mut self) {
        self.status_message = None;
    }
}

/// Input supplied by scene/viewport integration for one frame.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PeriodicTableInput {
    /// Total electron count before any new atom is added.
    pub existing_total_electron_count: u64,
    /// A currently valid placement context if the integration already has one.
    /// When absent, final validation/placement remains disabled while editing
    /// and live validation stay available.
    pub detailed_finish_context: Option<FinishContext>,
}

impl PeriodicTableInput {
    /// Construct frame input without a final placement target.
    pub const fn editing_only(existing_total_electron_count: u64) -> Self {
        Self {
            existing_total_electron_count,
            detailed_finish_context: None,
        }
    }
}

/// Events emitted by the periodic-table panel.
#[derive(Clone, Debug)]
pub enum PeriodicTableEvent {
    /// Detailed configuration opened for an element.
    DetailedAddOpened {
        /// Atomic number.
        atomic_number: u8,
    },
    /// Detailed configuration was closed.
    DetailedAddClosed,
    /// A preview drag was started or keyboard-armed.
    PreviewDragStarted {
        /// Element being placed.
        atomic_number: u8,
        /// Quick or detailed workflow.
        source: PreviewDragSource,
    },
    /// The active preview pointer moved.
    PreviewDragMoved {
        /// Element being placed.
        atomic_number: u8,
        /// Quick or detailed workflow.
        source: PreviewDragSource,
        /// Latest pointer position in egui points.
        pointer_position: Pos2,
    },
    /// The preview was released. Integration must reject drops over UI or
    /// outside the viewport before converting this into an atom command.
    PreviewDragReleased {
        /// Complete drag state at release.
        drag: AtomPreviewDrag,
    },
    /// The preview was cancelled, normally by Escape.
    PreviewDragCancelled {
        /// Complete drag state at cancellation.
        drag: AtomPreviewDrag,
    },
    /// A detailed/quick form was fully validated against a supplied placement.
    /// This remains input bookkeeping; it is not backend-support evidence.
    DetailedAddValidated {
        /// Validated addition and its domain-command conversion method.
        addition: ValidatedAtomAddition,
    },
    /// Final validation failed unexpectedly after live validation had passed.
    DetailedAddRejected {
        /// User-presentable validation text.
        message: String,
    },
}

/// Output of one periodic-table frame.
#[derive(Clone, Debug, Default)]
pub struct PeriodicTableOutput {
    /// Events in the order they occurred.
    pub events: Vec<PeriodicTableEvent>,
}

impl PeriodicTableOutput {
    fn push(&mut self, event: PeriodicTableEvent) {
        self.events.push(event);
    }
}

fn contrasting_text_color(element: &Element) -> Color32 {
    // A simple sRGB luminance heuristic. This affects legibility only; the
    // textual QA/BE indicators carry all availability semantics.
    let red = f32::from(element.color.red) / 255.0;
    let green = f32::from(element.color.green) / 255.0;
    let blue = f32::from(element.color.blue) / 255.0;
    let luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue;
    if luminance > 0.46 {
        Color32::BLACK
    } else {
        Color32::WHITE
    }
}

fn element_fill(element: &Element, is_search_dimmed: bool) -> Color32 {
    let alpha = if is_search_dimmed {
        SEARCH_NON_MATCH_ALPHA
    } else {
        SEARCH_MATCH_ALPHA
    };
    Color32::from_rgba_unmultiplied(
        element.color.red,
        element.color.green,
        element.color.blue,
        alpha,
    )
}

fn backend_compact_marker(support: BackendSupport) -> String {
    match support {
        BackendSupport::NotEvaluated { .. } => tr("presentation-be"),
        BackendSupport::Supported { .. } => tr("presentation-be-2"),
        BackendSupport::Unsupported { .. } => tr("presentation-be-x"),
    }
}

fn element_cell_text(element: &Element) -> String {
    let quick = if element.quick_add.is_available() {
        tr("presentation-qa")
    } else {
        tr("presentation-qa-2")
    };
    format!(
        "{}\n{}\n{} {}",
        element.atomic_number,
        element.symbol,
        quick,
        backend_compact_marker(element.backend_support)
    )
}

/// Display context for the prose identifying the source of Bohr-preview values.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum BohrPreviewDisplaySource {
    /// Hover has no detailed input, so only the representative natural default
    /// and neutral input count are used.
    HoverNaturalDefault,
    /// Quick-add mode in the configuration editor.
    QuickNaturalDefault,
    /// Detailed mode in the configuration editor.
    DetailedCurrentInput,
}

/// Drawing totals needed to disclose any visual truncation honestly.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct BohrDrawingStats {
    drawn_shell_guides: usize,
    drawn_electron_markers: u32,
}

fn bohr_preview_width(ui: &egui::Ui, preferred_width: f32) -> f32 {
    let available_width = ui.available_width();
    let width = if available_width.is_finite() {
        available_width.min(preferred_width)
    } else {
        // Horizontal scroll areas report an unbounded width. Use the bounded
        // preferred width there so the diagram never makes the outer panel
        // wider; the existing scroll area remains responsible for overflow.
        preferred_width
    };
    width.max(1.0)
}

fn shell_ring_radius(index: usize, count: usize, inner_radius: f32, outer_radius: f32) -> f32 {
    if count <= 1 {
        return inner_radius + (outer_radius - inner_radius) * 0.55;
    }
    inner_radius + (outer_radius - inner_radius) * index as f32 / (count - 1) as f32
}

/// Deterministically distribute proton membership through the nucleon sequence.
///
/// The drawing positions use a Vogel spiral. If all protons were simply drawn
/// first they would occupy the center and all neutrons the edge, falsely
/// suggesting structure. This integer Bresenham-style sequence interleaves the
/// two kinds evenly while remaining exactly reproducible.
fn individual_nucleon_is_proton(index: u16, proton_count: u16, nucleon_count: u16) -> bool {
    let index = u32::from(index);
    let protons = u32::from(proton_count);
    let nucleons = u32::from(nucleon_count);
    nucleons > 0 && ((index + 1) * protons) / nucleons > (index * protons) / nucleons
}

fn bohr_nucleus_radius(nucleus: BohrNucleusRenderingModel, max_radius: f32) -> f32 {
    match nucleus {
        BohrNucleusRenderingModel::IndividualNucleons { .. } => {
            let nucleons = f32::from(nucleus.nucleon_count());
            // Up to 39 individual markers need a somewhat larger cluster, but
            // the cluster remains small enough to leave room for shell guides.
            let scale = 0.145 + 0.075 * (nucleons / 39.0).sqrt();
            (max_radius * scale).clamp(max_radius * 0.12, max_radius * 0.25)
        }
        BohrNucleusRenderingModel::SimplifiedNucleus { .. } => (max_radius * 0.16).clamp(1.0, 26.0),
    }
}

fn paint_individual_nucleus(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    proton_count: u16,
    neutron_count: u16,
) {
    let nucleon_count = proton_count + neutron_count;
    if nucleon_count == 0 {
        return;
    }

    let particle_radius = (radius / (f32::from(nucleon_count).sqrt() + 1.65)).clamp(1.4, 5.2);
    let center_radius = (radius - particle_radius).max(0.0);
    // Golden angle in radians. The deterministic Vogel spiral avoids both
    // random per-frame motion and a crystalline lattice claim.
    let golden_angle = 2.399_963_2_f32;
    let proton_fill = Color32::from_rgb(220, 78, 66);
    let neutron_fill = Color32::from_rgb(78, 142, 224);
    let marker_stroke = Color32::from_black_alpha(150);

    for index in 0..nucleon_count {
        let position = if nucleon_count == 1 {
            center
        } else {
            let radial_fraction = ((f32::from(index) + 0.5) / f32::from(nucleon_count)).sqrt();
            let angle = f32::from(index) * golden_angle;
            center + egui::vec2(angle.cos(), angle.sin()) * center_radius * radial_fraction
        };
        let is_proton = individual_nucleon_is_proton(index, proton_count, nucleon_count);
        let fill = if is_proton { proton_fill } else { neutron_fill };
        painter.circle_filled(position, particle_radius, fill);
        painter.circle_stroke(
            position,
            particle_radius,
            egui::Stroke::new(0.55_f32, marker_stroke),
        );
        // The letters are scientific symbols rather than prose. At very small
        // sizes the adjacent textual legend remains the accessible label.
        if particle_radius >= 3.0 {
            painter.text(
                position,
                egui::Align2::CENTER_CENTER,
                if is_proton { "p" } else { "n" },
                egui::FontId::proportional(particle_radius * 1.2),
                Color32::WHITE,
            );
        }
    }
}

fn paint_simplified_nucleus(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    proton_count: u16,
    neutron_count: u16,
) {
    painter.circle_filled(center, radius, Color32::from_rgb(132, 78, 132));
    painter.circle_stroke(
        center,
        radius,
        egui::Stroke::new(1.4_f32, Color32::from_white_alpha(180)),
    );
    let font_size = (radius * 0.38).clamp(5.5, 10.0);
    let proton_text = tr_args(
        "periodic-table-bohr-preview-proton-count-marker",
        &crate::i18n_args!("proton-count" => proton_count.to_string()),
    );
    let neutron_text = tr_args(
        "periodic-table-bohr-preview-neutron-count-marker",
        &crate::i18n_args!("neutron-count" => neutron_count.to_string()),
    );
    painter.text(
        center + egui::vec2(0.0, -font_size * 0.46),
        egui::Align2::CENTER_CENTER,
        proton_text,
        egui::FontId::proportional(font_size),
        Color32::WHITE,
    );
    painter.text(
        center + egui::vec2(0.0, font_size * 0.56),
        egui::Align2::CENTER_CENTER,
        neutron_text,
        egui::FontId::proportional(font_size),
        Color32::WHITE,
    );
}

fn paint_bohr_nucleus(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    nucleus: BohrNucleusRenderingModel,
) {
    match nucleus {
        BohrNucleusRenderingModel::IndividualNucleons {
            proton_count,
            neutron_count,
        } => paint_individual_nucleus(painter, center, radius, proton_count, neutron_count),
        BohrNucleusRenderingModel::SimplifiedNucleus {
            proton_count,
            neutron_count,
        } => paint_simplified_nucleus(painter, center, radius, proton_count, neutron_count),
    }
}

fn paint_bohr_diagram(
    ui: &mut egui::Ui,
    model: &BohrAtomDiagramModel,
    preferred_width: f32,
) -> BohrDrawingStats {
    let width = bohr_preview_width(ui, preferred_width);
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, width), Sense::hover());
    response.on_hover_text(tr("periodic-table-bohr-preview-caveat"));
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 6.0, ui.visuals().extreme_bg_color);
    painter.rect_stroke(
        rect,
        6.0,
        egui::Stroke::new(1.0_f32, ui.visuals().widgets.noninteractive.bg_stroke.color),
        egui::StrokeKind::Inside,
    );

    let center = rect.center();
    let inset = (width * 0.035).clamp(2.0, 8.0);
    let max_radius = (rect.width().min(rect.height()) * 0.5 - inset).max(1.0);
    let nucleus = model.nucleus_rendering();
    let nucleus_radius = bohr_nucleus_radius(nucleus, max_radius);
    let electron_radius = (max_radius * 0.018).clamp(1.2, 2.6);
    let shell_gap = (max_radius * 0.045).max(2.0);
    let inner_radius = (nucleus_radius + electron_radius + shell_gap).min(max_radius * 0.72);
    let outer_radius = (max_radius - electron_radius - 1.0).max(inner_radius);

    let shell_filling = model.shell_filling();
    let drawn_shell_guides = shell_filling.len().min(BOHR_MAX_SHELL_GUIDES);
    // Even a zero-electron input gets one empty circular guide so the drawing
    // remains recognizably a schematic shell canvas without assigning any
    // electron occupancy to that shell.
    let ring_count = drawn_shell_guides.max(1);
    let shell_stroke = egui::Stroke::new(1.0_f32, Color32::from_gray(118));
    let shell_label_color = ui.visuals().weak_text_color();
    let shell_label_size = (width * 0.034).clamp(7.0, 9.5);
    for index in 0..ring_count {
        let radius = shell_ring_radius(index, ring_count, inner_radius, outer_radius);
        painter.circle_stroke(center, radius, shell_stroke);
        if width >= 110.0 {
            let shell_number = shell_filling
                .get(index)
                .map_or(index as u32 + 1, |shell| shell.shell_number());
            let label_position = center
                + egui::vec2(
                    radius * core::f32::consts::FRAC_1_SQRT_2,
                    -radius * core::f32::consts::FRAC_1_SQRT_2,
                );
            painter.text(
                label_position,
                egui::Align2::CENTER_CENTER,
                format!("n={shell_number}"),
                egui::FontId::proportional(shell_label_size),
                shell_label_color,
            );
        }
    }

    let electron_fill = Color32::from_rgb(96, 199, 244);
    let electron_stroke = Color32::from_rgb(10, 67, 96);
    let mut drawn_electron_markers = 0_usize;
    for (shell_index, shell) in shell_filling.iter().take(drawn_shell_guides).enumerate() {
        if drawn_electron_markers >= BOHR_MAX_ELECTRON_MARKERS {
            break;
        }
        let remaining_budget = BOHR_MAX_ELECTRON_MARKERS - drawn_electron_markers;
        let shell_markers = usize::try_from(shell.electron_count())
            .unwrap_or(usize::MAX)
            .min(remaining_budget);
        if shell_markers == 0 {
            continue;
        }
        let radius = shell_ring_radius(shell_index, ring_count, inner_radius, outer_radius);
        for electron_index in 0..shell_markers {
            let angle = -std::f32::consts::FRAC_PI_2
                + shell_index as f32 * 0.41
                + electron_index as f32 * std::f32::consts::TAU / shell_markers as f32;
            let position = center + egui::vec2(angle.cos() * radius, angle.sin() * radius);
            painter.circle_filled(position, electron_radius, electron_fill);
            painter.circle_stroke(
                position,
                electron_radius,
                egui::Stroke::new(0.5_f32, electron_stroke),
            );
        }
        drawn_electron_markers += shell_markers;
    }

    paint_bohr_nucleus(&painter, center, nucleus_radius, nucleus);

    BohrDrawingStats {
        drawn_shell_guides,
        drawn_electron_markers: drawn_electron_markers as u32,
    }
}

fn bohr_preview_source_text(source: BohrPreviewDisplaySource) -> String {
    match source {
        BohrPreviewDisplaySource::HoverNaturalDefault => {
            tr("periodic-table-bohr-preview-source-hover")
        }
        BohrPreviewDisplaySource::QuickNaturalDefault => {
            tr("periodic-table-bohr-preview-source-quick")
        }
        BohrPreviewDisplaySource::DetailedCurrentInput => {
            tr("periodic-table-bohr-preview-source-detailed")
        }
    }
}

fn show_bohr_atom_diagram(
    ui: &mut egui::Ui,
    model: &BohrAtomDiagramModel,
    source: BohrPreviewDisplaySource,
    preferred_width: f32,
) {
    let width = bohr_preview_width(ui, preferred_width);
    ui.allocate_ui(Vec2::new(width, 1.0), |ui| {
        ui.set_max_width(width);
        ui.label(RichText::new(tr("periodic-table-bohr-preview-heading")).strong());
        ui.small(tr("periodic-table-bohr-preview-caveat"));
        ui.small(tr("periodic-table-bohr-preview-shell-model"));
        ui.small(bohr_preview_source_text(source));

        let stats = paint_bohr_diagram(ui, model, width);
        ui.small(tr_args(
            "periodic-table-bohr-preview-particle-labels",
            &crate::i18n_args!(
                "proton-count" => model.proton_count().to_string(),
                "electron-count" => model.electron_count().to_string(),
                "charge" => format!("{:+}", model.input_charge_e()),
            ),
        ));
        ui.small(tr_args(
            "periodic-table-bohr-preview-mass-label",
            &crate::i18n_args!(
                "mass-number" => model.mass_number().to_string(),
                "neutral-atomic-mass" => format!("{:.9}", model.neutral_atomic_mass_u()),
            ),
        ));
        match model.nucleus_rendering() {
            BohrNucleusRenderingModel::IndividualNucleons {
                proton_count,
                neutron_count,
            } => {
                ui.small(tr_args(
                    "periodic-table-bohr-preview-nucleus-individual",
                    &crate::i18n_args!(
                        "proton-count" => proton_count.to_string(),
                        "neutron-count" => neutron_count.to_string(),
                        "mass-number" => model.mass_number().to_string(),
                    ),
                ));
            }
            BohrNucleusRenderingModel::SimplifiedNucleus {
                proton_count,
                neutron_count,
            } => {
                ui.small(tr_args(
                    "periodic-table-bohr-preview-nucleus-simplified",
                    &crate::i18n_args!(
                        "proton-count" => proton_count.to_string(),
                        "neutron-count" => neutron_count.to_string(),
                        "nucleon-count" => (u32::from(proton_count) + u32::from(neutron_count)).to_string(),
                        "mass-number" => model.mass_number().to_string(),
                    ),
                ));
            }
        }
        ui.small(tr("periodic-table-bohr-preview-electron-legend"));

        let electron_markers_truncated =
            stats.drawn_electron_markers < model.electron_count();
        let shell_guides_truncated = model.shell_filling().len() > BOHR_MAX_SHELL_GUIDES;
        if electron_markers_truncated || shell_guides_truncated {
            ui.small(tr_args(
                "periodic-table-bohr-preview-drawing-truncated",
                &crate::i18n_args!(
                    "drawn-electron-count" => stats.drawn_electron_markers.to_string(),
                    "electron-count" => model.electron_count().to_string(),
                    "drawn-shell-count" => stats.drawn_shell_guides.to_string(),
                    "shell-count" => model.shell_filling().len().to_string(),
                ),
            ));
        }
    });
}

fn show_bohr_preview_unavailable(ui: &mut egui::Ui, message: String, preferred_width: f32) {
    let width = bohr_preview_width(ui, preferred_width);
    ui.allocate_ui(Vec2::new(width, 1.0), |ui| {
        ui.set_max_width(width);
        ui.label(RichText::new(tr("periodic-table-bohr-preview-heading")).strong());
        ui.label(message);
    });
}

fn bohr_preview_unavailable_text(error: &BohrAtomPreviewUnavailable) -> String {
    match error {
        BohrAtomPreviewUnavailable::NaturalDefault { error } => tr_args(
            "periodic-table-bohr-preview-unavailable-no-natural-default",
            &crate::i18n_args!(
                "reason" => natural_default_shortcut_refusal_reason(error),
            ),
        ),
        BohrAtomPreviewUnavailable::IsotopeInputUnavailable => {
            tr("periodic-table-bohr-preview-unavailable-detailed-isotope")
        }
        BohrAtomPreviewUnavailable::ElectronCountInputUnavailable => {
            tr("periodic-table-bohr-preview-unavailable-electron-count")
        }
        BohrAtomPreviewUnavailable::IsotopeAndElectronCountInputUnavailable => {
            tr("periodic-table-bohr-preview-unavailable-detailed-inputs")
        }
    }
}

fn show_form_bohr_preview(ui: &mut egui::Ui, form: &AddAtomForm) {
    match form.bohr_atom_preview() {
        Ok(preview) => {
            let source = match preview.value_source() {
                BohrAtomValueSource::RepresentativeNaturalDefaultNeutralInput => {
                    BohrPreviewDisplaySource::QuickNaturalDefault
                }
                BohrAtomValueSource::DetailedFormCurrentInput => {
                    BohrPreviewDisplaySource::DetailedCurrentInput
                }
            };
            show_bohr_atom_diagram(ui, preview.model(), source, BOHR_DIAGRAM_DETAIL_WIDTH);
        }
        Err(error) => {
            show_bohr_preview_unavailable(
                ui,
                bohr_preview_unavailable_text(&error),
                BOHR_DIAGRAM_DETAIL_WIDTH,
            );
        }
    }
}

fn show_hover_bohr_preview(ui: &mut egui::Ui, element: &Element) {
    match quick_add_default_isotope_by_number(element.atomic_number) {
        Ok(isotope) => {
            let model = BohrAtomDiagramModel::new(isotope, u32::from(element.atomic_number));
            show_bohr_atom_diagram(
                ui,
                &model,
                BohrPreviewDisplaySource::HoverNaturalDefault,
                BOHR_DIAGRAM_HOVER_WIDTH,
            );
        }
        Err(error) => {
            show_bohr_preview_unavailable(
                ui,
                tr_args(
                    "periodic-table-bohr-preview-unavailable-no-natural-default",
                    &crate::i18n_args!(
                        "reason" => natural_default_shortcut_refusal_reason(&error),
                    ),
                ),
                BOHR_DIAGRAM_HOVER_WIDTH,
            );
        }
    }
}

fn element_hover_contents(ui: &mut egui::Ui, element: &Element) {
    ui.heading(tr_args(
        "periodic-table-element-hover-heading",
        &crate::i18n_args!(
            "name" => element.name,
            "symbol" => element.symbol,
            "atomic-number" => element.atomic_number.to_string(),
        ),
    ));
    if element.quick_add.is_available() {
        if let Some(default_mass_number) = element.quick_add.default_mass_number() {
            ui.label(tr_args(
                "periodic-table-quick-add-natural-default",
                &crate::i18n_args!("mass-number" => default_mass_number.to_string()),
            ));
        }
    } else if let Some(reason) = quick_add_disabled_reason(element) {
        ui.label(tr_args(
            "periodic-table-quick-add-unavailable-reason",
            &crate::i18n_args!("reason" => reason.to_string()),
        ));
        ui.label(tr(
            "presentation-detailed-add-remains-available-for-explicit-tabulated-isotope-selection",
        ));
    }
    ui.label(backend_support_detail(element.backend_support));
    ui.small(tr(
        "presentation-legend-qa-scientific-quick-add-data-availability-be-backend-support",
    ));
    ui.separator();
    show_hover_bohr_preview(ui, element);
}

fn show_element_cell(
    ui: &mut egui::Ui,
    element: &'static Element,
    is_search_dimmed: bool,
    state: &mut PeriodicTableState,
    output: &mut PeriodicTableOutput,
) {
    let has_isotope_rows = !crate::data::isotopes_for_element(element.atomic_number)
        .is_none_or(|rows| rows.is_empty());
    let fill = element_fill(element, is_search_dimmed);
    let text_color = contrasting_text_color(element);
    let button = egui::Button::new(
        RichText::new(element_cell_text(element))
            .size(10.5)
            .color(text_color),
    )
    .fill(fill)
    .sense(Sense::click_and_drag())
    .min_size(CELL_SIZE);

    let response = ui.add_enabled(has_isotope_rows, button);
    if response.clicked() && state.open_detailed_add(element) {
        output.push(PeriodicTableEvent::DetailedAddOpened {
            atomic_number: element.atomic_number,
        });
    }

    if response.drag_started() {
        let pointer = response.interact_pointer_pos();
        if state.begin_preview_drag(element, PreviewDragSource::QuickAdd, pointer) {
            output.push(PeriodicTableEvent::PreviewDragStarted {
                atomic_number: element.atomic_number,
                source: PreviewDragSource::QuickAdd,
            });
        }
    }

    if has_isotope_rows {
        response.on_hover_ui(|ui| element_hover_contents(ui, element));
    } else {
        response.on_disabled_hover_text(tr(
            "presentation-no-tabulated-isotope-mass-rows-are-available-for-this-element",
        ));
    }
}

fn show_placeholder_cell(ui: &mut egui::Ui, placeholder: &'static LayoutPlaceholder) {
    let text = format!(
        "{}\nZ={}–{}\n{}",
        placeholder.label,
        placeholder.first_atomic_number,
        placeholder.last_atomic_number,
        tr("periodic-table-placeholder-series-label")
    );
    let response = ui.add_enabled(
        false,
        egui::Button::new(RichText::new(text).size(10.5))
            .sense(Sense::hover())
            .min_size(CELL_SIZE),
    );
    response.on_disabled_hover_text(tr_args(
        "periodic-table-placeholder-hover",
        &crate::i18n_args!(
            "first" => placeholder.first_atomic_number.to_string(),
            "last" => placeholder.last_atomic_number.to_string(),
        ),
    ));
}

fn validation_error_lines(errors: &AddAtomValidationErrors) -> Vec<String> {
    let mut lines = Vec::new();
    if let Some(error) = errors.quick_add() {
        lines.push(tr_args(
            "periodic-table-validation-quick-add",
            &crate::i18n_args!("error" => error.to_string()),
        ));
    }
    if let Some(error) = errors.mass_number() {
        lines.push(tr_args(
            "periodic-table-validation-mass-number",
            &crate::i18n_args!("error" => error.to_string()),
        ));
    }
    if let Some(error) = errors.neutron_count() {
        lines.push(tr_args(
            "periodic-table-validation-neutron-count",
            &crate::i18n_args!("error" => error.to_string()),
        ));
    }
    if let Some(error) = errors.electron_count() {
        lines.push(tr_args(
            "periodic-table-validation-electron-count",
            &crate::i18n_args!("error" => error.to_string()),
        ));
    }
    if let Some(error) = errors.fragment_multiplicity() {
        lines.push(tr_args(
            "periodic-table-validation-fragment-multiplicity",
            &crate::i18n_args!("error" => error.to_string()),
        ));
    }
    if let Some(error) = errors.total_multiplicity() {
        lines.push(tr_args(
            "periodic-table-validation-total-multiplicity",
            &crate::i18n_args!("error" => error.to_string()),
        ));
    }
    lines
}

fn show_validation_errors(ui: &mut egui::Ui, errors: &AddAtomValidationErrors) {
    if errors.has_errors() {
        for line in validation_error_lines(errors) {
            ui.colored_label(
                Color32::LIGHT_RED,
                tr_args(
                    "periodic-table-error-line",
                    &crate::i18n_args!("line" => line.clone()),
                ),
            );
        }
    } else {
        ui.label(tr(
            "presentation-validation-status-all-visible-inputs-are-internally-consistent-with-the",
        ));
    }
}

fn multiplicity_mode_controls(
    ui: &mut egui::Ui,
    label: impl Into<egui::WidgetText>,
    mode: &mut MultiplicityInputMode,
) -> bool {
    let before = *mode;
    ui.horizontal(|ui| {
        ui.label(label);
        ui.radio_value(
            mode,
            MultiplicityInputMode::AutomaticLowestValid,
            tr("presentation-automatic-lowest-valid"),
        );
        ui.radio_value(
            mode,
            MultiplicityInputMode::Manual,
            tr("presentation-manual"),
        );
    });
    before != *mode
}

struct DetailedEditorResult {
    events: Vec<PeriodicTableEvent>,
    start_preview: Option<(PreviewDragSource, Option<Pos2>)>,
    close: bool,
}

impl DetailedEditorResult {
    fn new() -> Self {
        Self {
            events: Vec::new(),
            start_preview: None,
            close: false,
        }
    }
}

fn show_detailed_fields(
    ui: &mut egui::Ui,
    form: &mut AddAtomForm,
    result: &mut DetailedEditorResult,
) {
    let element = form.element();
    let mut mass_text = form.mass_number_text().to_owned();
    let mut neutron_text = form.neutron_count_text().to_owned();
    let mut electron_text = form.electron_count_text().to_owned();
    let mut mass_label_id = None;
    let mut neutron_label_id = None;
    let mut electrons_label_id = None;
    let mut mass_response_changed = false;
    let mut neutron_response_changed = false;
    let mut electron_response_changed = false;
    let mut reset_neutral = false;
    let mut select_natural_default = false;
    // The inspection result is independent of the form borrow: the isotope
    // row is static reference data and the error is an owned value, so the
    // availability state can be consulted inside the table rows and again
    // for the explanatory text below them.
    let natural_default = form.natural_default_isotope();

    TableBuilder::new(ui)
        .id_salt("detailed_add_fields")
        .striped(false)
        .resizable(true)
        .vscroll(false)
        .auto_shrink([false, true])
        .column(Column::initial(150.0).at_least(90.0))
        .column(Column::remainder().at_least(90.0))
        .body(|mut body| {
            body.row(28.0, |mut row| {
                row.col(|ui| {
                    mass_label_id = Some(ui.label(tr("presentation-mass-number-a")).id);
                });
                row.col(|ui| {
                    let response = ui.add(
                        egui::TextEdit::singleline(&mut mass_text)
                            .id_salt("detailed_add_mass_number")
                            .desired_width(72.0)
                            .hint_text(tr("presentation-integer-a")),
                    );
                    let response = if let Some(id) = mass_label_id {
                        response.labelled_by(id)
                    } else {
                        response
                    };
                    mass_response_changed = response.changed();
                });
            });
            body.row(28.0, |mut row| {
                row.col(|ui| {
                    neutron_label_id = Some(ui.label(tr("presentation-neutron-count-n")).id);
                });
                row.col(|ui| {
                    let response = ui.add(
                        egui::TextEdit::singleline(&mut neutron_text)
                            .id_salt("detailed_add_neutron_count")
                            .desired_width(72.0)
                            .hint_text(tr("presentation-integer-n")),
                    );
                    let response = if let Some(id) = neutron_label_id {
                        response.labelled_by(id)
                    } else {
                        response
                    };
                    neutron_response_changed = response.changed();
                });
            });
            body.row(28.0, |mut row| {
                row.col(|ui| {
                    electrons_label_id =
                        Some(ui.label(tr("presentation-atom-input-electrons-e")).id);
                });
                row.col(|ui| {
                    let response = ui.add(
                        egui::TextEdit::singleline(&mut electron_text)
                            .id_salt("detailed_add_electron_count")
                            .desired_width(72.0)
                            .hint_text(tr("presentation-0-or-positive-integer")),
                    );
                    let response = if let Some(id) = electrons_label_id {
                        response.labelled_by(id)
                    } else {
                        response
                    };
                    electron_response_changed = response.changed();
                });
            });
            body.row(30.0, |mut row| {
                row.col(|ui| {
                    ui.label(tr("presentation-neutral-input"));
                });
                row.col(|ui| {
                    if ui
                        .button(tr_args(
                            "periodic-table-set-neutral-electrons",
                            &crate::i18n_args!("atomic-number" => element.atomic_number.to_string()),
                        ))
                        .clicked()
                    {
                        reset_neutral = true;
                    }
                });
            });
            body.row(30.0, |mut row| {
                row.col(|ui| {
                    ui.label(tr("presentation-natural-default-isotope"));
                });
                row.col(|ui| {
                    match &natural_default {
                        Ok(isotope) => {
                            if ui
                                .button(tr_args(
                                    "periodic-table-set-natural-default-mass",
                                    &crate::i18n_args!(
                                        "mass-number" => isotope.mass_number.to_string(),
                                    ),
                                ))
                                .clicked()
                            {
                                select_natural_default = true;
                            }
                        }
                        Err(error) => {
                            let response = ui.add_enabled(
                                false,
                                egui::Button::new(tr(
                                    "periodic-table-set-natural-default-mass-unavailable",
                                )),
                            );
                            response.on_disabled_hover_text(tr_args(
                                "periodic-table-natural-default-shortcut-unavailable",
                                &crate::i18n_args!(
                                    "reason" => natural_default_shortcut_refusal_reason(error),
                                ),
                            ));
                        }
                    }
                });
            });
        });

    if mass_response_changed {
        form.set_mass_number_text(mass_text);
    }
    if neutron_response_changed {
        form.set_neutron_count_text(neutron_text);
    }
    if electron_response_changed {
        form.set_electron_count_text(electron_text);
    }
    if reset_neutral {
        form.reset_electron_count_to_neutral();
    }
    if select_natural_default {
        // The button is only clickable when the inspection query succeeded,
        // and the reference data are static, so the refusal path is
        // unreachable here. The form method still owns the availability
        // check, so no substitute isotope is ever invented at this layer.
        let outcome = form.select_natural_default_isotope();
        debug_assert!(
            outcome.is_ok(),
            "the natural-default shortcut button is disabled when no default exists"
        );
    }

    match &natural_default {
        Ok(_) => {
            ui.small(tr("periodic-table-natural-default-shortcut-caveat"));
        }
        Err(error) => {
            ui.colored_label(
                Color32::LIGHT_RED,
                tr_args(
                    "periodic-table-natural-default-shortcut-unavailable",
                    &crate::i18n_args!(
                        "reason" => natural_default_shortcut_refusal_reason(error),
                    ),
                ),
            );
        }
    }

    let current_mass_number = form.mass_number_text().trim_ascii().parse::<u16>().ok();
    if let Some(mass_number) = current_mass_number
        && let Some(isotope) = isotope_by_mass_number(element.atomic_number, mass_number)
    {
        ui.label(tr_args(
            "periodic-table-selected-isotope-notation",
            &crate::i18n_args!(
                "symbol" => element.symbol,
                "mass-number" => isotope.mass_number.to_string(),
                "atomic-number" => isotope.atomic_number.to_string(),
                "neutron-count" => isotope.neutron_count.to_string(),
                "mass" => format!("{:.9}", isotope.atomic_mass.mass_u),
            ),
        ));
    }

    if let Ok(electron_count) = form.electron_count_text().trim_ascii().parse::<u32>()
        && let Some(charge) = input_ion_charge(element.atomic_number, electron_count)
    {
        ui.label(tr_args(
            "periodic-table-input-ion-bookkeeping-charge",
            &crate::i18n_args!("charge" => format!("{charge:+}")),
        ));
    }

    let selected_isotope_text = current_mass_number
        .map(|mass| format!("A={mass}"))
        .unwrap_or_else(|| tr("presentation-choose-a-tabulated-isotope"));
    egui::ComboBox::from_label(tr("presentation-tabulated-isotope-shortcuts"))
        .selected_text(selected_isotope_text)
        .show_ui(ui, |ui| {
            for isotope in form.tabulated_isotopes() {
                let label = if let Some(abundance) = isotope.natural_abundance {
                    tr_args(
                        "periodic-table-isotope-shortcut-with-natural-fraction",
                        &crate::i18n_args!(
                            "mass-number" => isotope.mass_number.to_string(),
                            "neutron-count" => isotope.neutron_count.to_string(),
                            "fraction" => format!("{:.6}", abundance.atom_fraction),
                        ),
                    )
                } else {
                    tr_args(
                        "periodic-table-isotope-shortcut-without-natural-fraction",
                        &crate::i18n_args!(
                            "mass-number" => isotope.mass_number.to_string(),
                            "neutron-count" => isotope.neutron_count.to_string(),
                        ),
                    )
                };
                if ui
                    .selectable_label(current_mass_number == Some(isotope.mass_number), label)
                    .clicked()
                {
                    form.set_mass_number_text(isotope.mass_number.to_string());
                }
            }
        });

    ui.separator();
    // Keep the schematic isotope/electron preview adjacent to the input
    // bookkeeping it reflects, before the separate multiplicity controls.
    show_form_bohr_preview(ui, form);

    ui.separator();
    ui.small(tr(
        "presentation-automatic-multiplicity-means-only-the-lowest-mathematically-valid-value-sing",
    ));

    let mut fragment_mode = form.fragment_multiplicity_mode();
    multiplicity_mode_controls(
        ui,
        tr("presentation-atom-fragment-multiplicity-intent"),
        &mut fragment_mode,
    );
    if fragment_mode != form.fragment_multiplicity_mode() {
        form.set_fragment_multiplicity_mode(fragment_mode);
    }
    let fragment_label = ui.label(tr("presentation-manual-fragment-multiplicity"));
    let mut fragment_text = form.fragment_multiplicity_text().to_owned();
    let fragment_edit = egui::TextEdit::singleline(&mut fragment_text)
        .id_salt("fragment_multiplicity")
        .desired_width(72.0)
        .hint_text(tr("presentation-positive-integer"));
    let fragment_response = ui
        .add_enabled(
            form.fragment_multiplicity_mode() == MultiplicityInputMode::Manual,
            fragment_edit,
        )
        .labelled_by(fragment_label.id);
    if fragment_response.changed() {
        form.set_fragment_multiplicity_text(fragment_text);
    }
    ui.small(tr(
        "presentation-fragment-multiplicity-is-input-intent-for-the-isolated-atom-only",
    ));

    let mut total_mode = form.total_multiplicity_mode();
    multiplicity_mode_controls(
        ui,
        tr("presentation-resulting-total-system-multiplicity"),
        &mut total_mode,
    );
    if total_mode != form.total_multiplicity_mode() {
        form.set_total_multiplicity_mode(total_mode);
    }
    let total_label = ui.label(tr("presentation-manual-total-system-multiplicity"));
    let mut total_text = form.total_multiplicity_text().to_owned();
    let total_edit = egui::TextEdit::singleline(&mut total_text)
        .id_salt("total_multiplicity")
        .desired_width(72.0)
        .hint_text(tr("presentation-positive-integer"));
    let total_response = ui
        .add_enabled(
            form.total_multiplicity_mode() == MultiplicityInputMode::Manual,
            total_edit,
        )
        .labelled_by(total_label.id);
    if total_response.changed() {
        form.set_total_multiplicity_text(total_text);
    }
    ui.small(tr(
        "presentation-only-the-total-system-multiplicity-controls-the-combined-calculation",
    ));

    // Keep the parameter meaningfully used even though validation is rendered
    // by the caller after all fields have been updated.
    let _ = result;
}

fn show_detailed_add_editor(
    ui: &mut egui::Ui,
    form: &mut AddAtomForm,
    input: PeriodicTableInput,
) -> DetailedEditorResult {
    let mut result = DetailedEditorResult::new();
    let element = form.element();
    ui.group(|ui| {
        ui.horizontal(|ui| {
            ui.heading(tr_args(
                "periodic-table-configure-element-heading",
                &crate::i18n_args!(
                    "name" => element.name,
                    "symbol" => element.symbol,
                ),
            ));
            if ui.small_button(tr("presentation-close")).clicked() {
                result.close = true;
            }
        });
        ui.label(backend_support_detail(element.backend_support));
        ui.small(
            tr("presentation-a-valid-form-creates-authoritative-input-bookkeeping-only-it-does"),
        );

        let mut mode = form.mode();
        ui.horizontal(|ui| {
            ui.radio_value(&mut mode, AddAtomMode::Quick, tr("presentation-quick-add"));
            ui.radio_value(&mut mode, AddAtomMode::Detailed, tr("presentation-detailed-add"));
        });
        if mode != form.mode() {
            form.set_mode(mode);
        }

        match form.mode() {
            AddAtomMode::Quick => {
                match quick_add_default_isotope_by_number(element.atomic_number) {
                    Ok(isotope) => {
                        ui.label(tr_args(
                            "periodic-table-quick-add-uses-natural-default",
                            &crate::i18n_args!(
                                "symbol" => element.symbol,
                                "mass-number" => isotope.mass_number.to_string(),
                            ),
                        ));
                    }
                    Err(error) => {
                        ui.colored_label(
                            Color32::LIGHT_RED,
                            tr_args(
                                "periodic-table-quick-add-unavailable-error",
                                &crate::i18n_args!("error" => error.to_string()),
                            ),
                        );
                        ui.label(
                            tr("presentation-detailed-add-remains-available-for-explicit-tabulated-isotope-selection"),
                        );
                    }
                }
            }
            AddAtomMode::Detailed => {
                show_detailed_fields(ui, form, &mut result);
            }
        }

        if form.mode() == AddAtomMode::Quick {
            ui.separator();
            show_form_bohr_preview(ui, form);
        }

        let errors = form.validation_errors(input.existing_total_electron_count);
        ui.separator();
        show_validation_errors(ui, &errors);

        let valid = !errors.has_errors();
        let preview_text = format!(
            "{}\n{}\n{}",
            element.symbol,
            tr("periodic-table-drag-atom-input-label"),
            match form.mode() {
                AddAtomMode::Quick => tr("presentation-quick-defaults"),
                AddAtomMode::Detailed => tr("presentation-detailed-configuration"),
            }
        );
        let preview_button = egui::Button::new(preview_text)
            .sense(Sense::click_and_drag())
            .min_size(Vec2::new(132.0, 58.0));
        let preview_response = ui.add_enabled(valid, preview_button);
        if valid {
            preview_response.clone().on_hover_text(
                tr("presentation-drag-this-preview-into-the-viewport-or-click-it-to"),
            );
        } else {
            preview_response.clone().on_disabled_hover_text(
                tr("presentation-correct-the-validation-errors-shown-above-before-using-this-atom"),
            );
        }
        let start_requested = preview_response.drag_started() || preview_response.clicked();
        if start_requested && valid {
            let source = match form.mode() {
                AddAtomMode::Quick => PreviewDragSource::QuickAdd,
                AddAtomMode::Detailed => PreviewDragSource::DetailedAdd,
            };
            result.start_preview = Some((source, preview_response.interact_pointer_pos()));
        }

        ui.horizontal(|ui| {
            let finish_text = tr("presentation-validate-for-current-placement");
            let finish_enabled = valid && input.detailed_finish_context.is_some();
            let finish_response = ui.add_enabled(finish_enabled, egui::Button::new(finish_text));
            if !valid {
                finish_response.clone().on_disabled_hover_text(
                    tr("presentation-correct-validation-errors-before-finishing-this-atom-addition"),
                );
            } else if input.detailed_finish_context.is_none() {
                finish_response.clone().on_disabled_hover_text(
                    tr("presentation-no-viewport-placement-target-is-currently-active-drag-the-preview"),
                );
            }
            if finish_response.clicked()
                && let Some(context) = input.detailed_finish_context
            {
                match form.finish(context) {
                    Ok(addition) => {
                        result
                            .events
                            .push(PeriodicTableEvent::DetailedAddValidated { addition });
                    }
                    Err(finish_errors) => {
                        result.events.push(PeriodicTableEvent::DetailedAddRejected {
                            message: finish_errors.to_string(),
                        });
                    }
                }
            }
        });
    });
    result
}

fn update_active_preview_drag(
    ui: &mut egui::Ui,
    state: &mut PeriodicTableState,
    output: &mut PeriodicTableOutput,
) {
    let Some(active) = state.drag_preview().cloned() else {
        return;
    };

    let escape_cancelled =
        ui.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::Escape));
    if escape_cancelled {
        if let Some(drag) = state.cancel_preview_drag() {
            output.push(PeriodicTableEvent::PreviewDragCancelled { drag });
        }
        return;
    }

    if let Some(pointer) = ui.input(|input| input.pointer.latest_pos()) {
        if active.pointer_position() != Some(pointer) {
            state.update_preview_drag_pointer(pointer);
            output.push(PeriodicTableEvent::PreviewDragMoved {
                atomic_number: active.atomic_number(),
                source: active.source(),
                pointer_position: pointer,
            });
        }
        if ui.input(|input| input.pointer.any_released())
            && let Some(drag) = state.release_preview_drag(pointer)
        {
            output.push(PeriodicTableEvent::PreviewDragReleased { drag });
        }
    }
}

fn draw_preview_ghost(ctx: &egui::Context, state: &PeriodicTableState) {
    let Some(drag) = state.drag_preview() else {
        return;
    };
    let Some(pointer) = drag.pointer_position() else {
        return;
    };
    let Some(element) = element_by_number(drag.atomic_number()) else {
        return;
    };
    let ghost_pos = egui::pos2(pointer.x + 18.0, pointer.y + 18.0);
    egui::Area::new(egui::Id::new("atom_preview_drag_ghost"))
        .order(egui::Order::Foreground)
        .interactable(false)
        .fixed_pos(ghost_pos)
        .constrain(true)
        .show(ctx, |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                ui.label(
                    RichText::new(tr_args("periodic-table-input-atom-ghost-label", &crate::i18n_args!("symbol" => element.symbol)))
                        .strong()
                        .size(16.0),
                );
                ui.small(tr("presentation-placement-preview-final-world-ghost-depth-marker-is-viewport-owned"));
                ui.monospace(tr("presentation-depth"));
                ui.small(tr("presentation-drop-outside-ui-to-place-escape-cancels"));
            });
        });
}

/// Render the periodic-table panel contents.
///
/// The returned drag events are intentionally not atom commands. Viewport
/// integration must reject releases over UI/outside the viewport, construct a
/// placement [`FinishContext`], finish the relevant [`AddAtomForm`] (or the
/// quick-add equivalent), and only then apply the resulting domain command.
pub fn show_periodic_table_panel(
    ui: &mut egui::Ui,
    state: &mut PeriodicTableState,
    input: PeriodicTableInput,
) -> PeriodicTableOutput {
    let mut output = PeriodicTableOutput::default();

    ui.heading(tr("presentation-periodic-table"));
    ui.label(tr(
        "presentation-all-118-elements-are-shown-scientific-quick-add-availability-detailed",
    ));

    ui.horizontal(|ui| {
        let search_label = ui.label(tr("presentation-search-by-name-or-symbol"));
        let response = ui
            .add(
                egui::TextEdit::singleline(&mut state.search_text)
                    .id_salt("periodic_table_search")
                    .desired_width(180.0)
                    .hint_text(tr("presentation-for-example-carbon-or-c")),
            )
            .labelled_by(search_label.id);
        if response.changed() {
            state.status_message = None;
        }
        if ui.small_button(tr("presentation-clear")).clicked() {
            state.clear_search();
        }
    });

    let query = state.search_text().to_owned();
    let matches = matching_elements(&query);
    if normalized_search(&query).is_empty() {
        ui.small(tr(
            "presentation-search-matches-by-english-element-name-or-canonical-symbol-enter",
        ));
    } else {
        ui.label(tr_args(
            "periodic-table-search-result-count",
            &crate::i18n_args!("count" => matches.len().to_string()),
        ));
    }

    ui.separator();
    egui::ScrollArea::both()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            egui::Grid::new("periodic_table_split_f_block_grid")
                .num_columns(usize::from(periodic_table_layout().columns))
                .spacing([3.0, 3.0])
                .show(ui, |ui| {
                    for row in table_layout_cells() {
                        for cell in row {
                            match cell {
                                TableCell::Empty { .. } => {
                                    ui.allocate_space(CELL_SIZE);
                                }
                                TableCell::Placeholder(placeholder) => {
                                    show_placeholder_cell(ui, placeholder);
                                }
                                TableCell::Element(element) => {
                                    let search_active = !normalized_search(&query).is_empty();
                                    let dimmed =
                                        search_active && !element_matches_search(element, &query);
                                    show_element_cell(ui, element, dimmed, state, &mut output);
                                }
                            }
                        }
                        ui.end_row();
                    }
                });

            ui.add_space(8.0);
            ui.small(tr(
                "presentation-la-lu-and-ac-lr-placeholder-cells-are-non-interactive",
            ));

            if state.detailed_form().is_some() {
                ui.separator();
                let editor_result = state
                    .detailed_form_mut()
                    .map(|form| show_detailed_add_editor(ui, form, input));
                if let Some(editor_result) = editor_result {
                    output.events.extend(editor_result.events);
                    if let Some((source, pointer)) = editor_result.start_preview
                        && let Some(element) = state.detailed_form().map(|form| form.element())
                        && state.begin_preview_drag(element, source, pointer)
                    {
                        output.push(PeriodicTableEvent::PreviewDragStarted {
                            atomic_number: element.atomic_number,
                            source,
                        });
                    }
                    if editor_result.close && state.close_detailed_add() {
                        output.push(PeriodicTableEvent::DetailedAddClosed);
                    }
                }
            }
        });

    update_active_preview_drag(ui, state, &mut output);
    draw_preview_ghost(ui.ctx(), state);

    if let Some(message) = state.status_message() {
        ui.separator();
        ui.label(tr_args(
            "periodic-table-status-message",
            &crate::i18n_args!("message" => message),
        ));
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{ELEMENT_COUNT, elements};

    #[test]
    fn table_layout_contains_every_element_exactly_once_and_two_placeholders() {
        let rows = table_layout_cells();
        assert_eq!(rows.len(), usize::from(periodic_table_layout().rows));
        assert!(
            rows.iter()
                .all(|row| row.len() == usize::from(periodic_table_layout().columns))
        );

        let mut numbers = Vec::new();
        let mut placeholder_count = 0;
        for cell in rows.iter().flatten() {
            match cell {
                TableCell::Element(element) => numbers.push(element.atomic_number),
                TableCell::Placeholder(_) => placeholder_count += 1,
                TableCell::Empty { .. } => {}
            }
        }
        numbers.sort_unstable();
        numbers.dedup();
        assert_eq!(numbers.len(), ELEMENT_COUNT);
        assert_eq!(numbers.first(), Some(&1));
        assert_eq!(numbers.last(), Some(&118));
        assert_eq!(placeholder_count, 2);
    }

    #[test]
    fn search_matches_name_or_symbol_case_insensitively() {
        let carbon = element_by_number(6).expect("carbon exists");
        assert!(element_matches_search(carbon, "car"));
        assert!(element_matches_search(carbon, "c"));
        assert!(element_matches_search(carbon, " C "));
        assert!(!element_matches_search(carbon, "oxygen"));
        assert!(element_matches_search(carbon, "  "));

        let matches = matching_elements("ox");
        assert!(matches.iter().any(|element| element.symbol == "O"));
    }

    #[test]
    fn isotope_shortcut_without_natural_fraction_preserves_exact_default_english_wording() {
        let text = crate::i18n::tr_args(
            "periodic-table-isotope-shortcut-without-natural-fraction",
            &crate::i18n_args!(
                "mass-number" => "16",
                "neutron-count" => "8",
            ),
        );
        assert_eq!(text, "A=16, N=8, not in representative natural composition");
    }

    #[test]
    fn natural_default_mass_shortcut_preserves_exact_default_english_wording() {
        let text = crate::i18n::tr_args(
            "periodic-table-set-natural-default-mass",
            &crate::i18n_args!("mass-number" => "12"),
        );
        assert_eq!(text, "set A = 12");
    }

    #[test]
    fn natural_default_mass_unavailable_preserves_exact_default_english_wording() {
        assert_eq!(
            crate::i18n::tr("periodic-table-set-natural-default-mass-unavailable"),
            "set natural default A — unavailable"
        );
    }

    #[test]
    fn natural_default_isotope_row_label_preserves_exact_default_english_wording() {
        assert_eq!(
            crate::i18n::tr("presentation-natural-default-isotope"),
            "Natural default isotope"
        );
    }

    #[test]
    fn natural_default_shortcut_unavailable_preserves_exact_default_english_wording() {
        let text = crate::i18n::tr_args(
            "periodic-table-natural-default-shortcut-unavailable",
            &crate::i18n_args!(
                "reason" => "no defensible representative natural isotopic composition in the CIAAW 2021 adaptation used by this dataset",
            ),
        );
        assert_eq!(
            text,
            "Natural default isotope shortcut unavailable: no defensible representative natural isotopic composition in the CIAAW 2021 adaptation used by this dataset; select a tabulated isotope explicitly."
        );
    }

    #[test]
    fn natural_default_shortcut_caveat_preserves_scientific_caveats() {
        let text = crate::i18n::tr("periodic-table-natural-default-shortcut-caveat");
        assert_eq!(
            text,
            "The natural default is the most abundant representative natural isotope; natural abundance is representative rather than universal. Presence in AME2020 does not imply stability or backend support."
        );
        assert!(
            text.contains("representative rather than universal"),
            "the representative-rather-than-universal caveat must be preserved"
        );
        assert!(
            text.contains("Presence in AME2020 does not imply stability or backend support"),
            "the AME2020 caveat must be preserved"
        );
    }

    #[test]
    fn bohr_individual_nucleon_sequence_is_deterministic_and_preserves_counts() {
        for (protons, nucleons) in [(1_u16, 1_u16), (6, 12), (6, 13), (19, 39)] {
            let sequence = (0..nucleons)
                .map(|index| individual_nucleon_is_proton(index, protons, nucleons))
                .collect::<Vec<_>>();
            let repeated = (0..nucleons)
                .map(|index| individual_nucleon_is_proton(index, protons, nucleons))
                .collect::<Vec<_>>();
            assert_eq!(sequence, repeated, "the sequence is deterministic");
            assert_eq!(
                sequence.iter().filter(|is_proton| **is_proton).count(),
                usize::from(protons),
                "the interleaving must preserve the exact proton count"
            );
        }

        let carbon = (0..12)
            .map(|index| individual_nucleon_is_proton(index, 6, 12))
            .collect::<Vec<_>>();
        assert_eq!(
            carbon,
            vec![
                false, true, false, true, false, true, false, true, false, true, false, true
            ],
            "equal proton/neutron counts alternate rather than clustering by kind"
        );
    }

    #[test]
    fn bohr_shell_ring_radii_are_monotonic_and_bounded() {
        let inner = 30.0;
        let outer = 120.0;
        let radii = (0..5)
            .map(|index| shell_ring_radius(index, 5, inner, outer))
            .collect::<Vec<_>>();
        assert_eq!(radii.first().copied(), Some(inner));
        assert_eq!(radii.last().copied(), Some(outer));
        assert!(
            radii.windows(2).all(|pair| pair[0] < pair[1]),
            "multiple shell guides move outward monotonically"
        );
        let single = shell_ring_radius(0, 1, inner, outer);
        assert!(single > inner && single < outer);
    }

    #[test]
    fn bohr_caveat_preserves_exact_default_english_wording() {
        assert_eq!(
            crate::i18n::tr("periodic-table-bohr-preview-caveat"),
            "Educational schematic only: the flat circular guides and simple sequential shell filling are not physically accurate quantum orbital shapes or calculated electronic structure. They do not represent lone pairs, hybridization, correct angular orbital shapes, or backend validation."
        );
    }

    #[test]
    fn bohr_shell_model_preserves_exact_default_english_wording() {
        assert_eq!(
            crate::i18n::tr("periodic-table-bohr-preview-shell-model"),
            "Shell occupancy uses the simplified educational capacity 2n² per shell, filled sequentially from n=1. This is not a tabulated or calculated quantum electron configuration, especially for heavy atoms."
        );
    }

    #[test]
    fn bohr_particle_and_mass_labels_preserve_exact_default_english_wording() {
        let particles = crate::i18n::tr_args(
            "periodic-table-bohr-preview-particle-labels",
            &crate::i18n_args!(
                "proton-count" => "6",
                "electron-count" => "5",
                "charge" => "+1",
            ),
        );
        assert_eq!(
            particles,
            "Protons Z=6; electrons E=5; input charge Z−E=+1 e."
        );

        let mass = crate::i18n::tr_args(
            "periodic-table-bohr-preview-mass-label",
            &crate::i18n_args!(
                "mass-number" => "13",
                "neutral-atomic-mass" => "13.003354835",
            ),
        );
        assert_eq!(
            mass,
            "Mass number A=13 is the integer nucleon count; tabulated neutral atomic mass is 13.003354835 u. These are distinct quantities: A is not a mass in u."
        );
    }

    #[test]
    fn bohr_nucleus_labels_preserve_exact_default_english_wording() {
        let individual = crate::i18n::tr_args(
            "periodic-table-bohr-preview-nucleus-individual",
            &crate::i18n_args!(
                "proton-count" => "19",
                "neutron-count" => "20",
                "mass-number" => "39",
            ),
        );
        assert_eq!(
            individual,
            "Nucleus: 19 protons and 20 neutrons are drawn as individual clustered markers because A=39 is below 40. Red/p markers are protons; blue/n markers are neutrons. Marker positions are schematic, not nuclear structure."
        );

        let simplified = crate::i18n::tr_args(
            "periodic-table-bohr-preview-nucleus-simplified",
            &crate::i18n_args!(
                "proton-count" => "20",
                "neutron-count" => "20",
                "nucleon-count" => "40",
                "mass-number" => "40",
            ),
        );
        assert_eq!(
            simplified,
            "Nucleus: one simplified marker represents 20 protons and 20 neutrons (40 nucleons) because A=40 is 40 or above."
        );
    }

    #[test]
    fn bohr_unavailable_isotope_explanation_preserves_exact_default_english_wording() {
        assert_eq!(
            crate::i18n::tr("periodic-table-bohr-preview-unavailable-detailed-isotope"),
            "Schematic Bohr-shell preview unavailable because the current mass-number and neutron-count inputs do not consistently identify one tabulated isotope. Select or correct a tabulated isotope; no substitute isotope is invented."
        );
    }

    #[test]
    fn natural_default_refusal_reason_prefers_the_verbatim_dataset_reason() {
        let error = QuickAddError::Unavailable {
            atomic_number: 43,
            symbol: "Tc",
            reason: crate::data::NO_NATURAL_ABUNDANCE_REASON,
        };
        assert_eq!(
            natural_default_shortcut_refusal_reason(&error),
            crate::data::NO_NATURAL_ABUNDANCE_REASON,
            "the detailed shortcut carries the dataset reason without quick-add wrapping"
        );
    }

    #[test]
    fn natural_default_refusal_reason_surfaces_data_inconsistencies_in_full() {
        let error = QuickAddError::MissingDefaultIsotopeData {
            atomic_number: 6,
            mass_number: 12,
        };
        let text = natural_default_shortcut_refusal_reason(&error);
        assert!(
            text.contains("internal data error"),
            "a data bug must never be hidden behind a generic message, got: {text}"
        );
    }

    #[test]
    fn quick_add_disabled_reason_is_textual_and_not_color_dependent() {
        let technetium = element_by_number(43).expect("technetium exists");
        let reason = quick_add_disabled_reason(technetium).expect("Tc has no natural default");
        assert!(reason.contains("no defensible representative natural isotopic composition"));
        assert!(!element_cell_text(technetium).contains("QA ✓"));
        assert!(element_cell_text(technetium).contains("QA —"));
    }

    #[test]
    fn backend_marker_does_not_upgrade_not_evaluated() {
        for element in elements().iter().take(ELEMENT_COUNT) {
            assert!(matches!(
                element.backend_support,
                BackendSupport::NotEvaluated { .. }
            ));
            assert_eq!(backend_compact_marker(element.backend_support), "BE ?");
        }
    }

    #[test]
    fn quick_preview_refuses_unavailable_quick_add() {
        let technetium = element_by_number(43).expect("technetium exists");
        let mut state = PeriodicTableState::default();
        assert!(!state.begin_preview_drag(technetium, PreviewDragSource::QuickAdd, None));
        assert!(state.drag_preview().is_none());
        assert!(
            state
                .status_message()
                .is_some_and(|message| message.contains("Quick add is unavailable"))
        );
    }

    #[test]
    fn detailed_opening_same_element_does_not_discard_form_input() {
        let carbon = element_by_number(6).expect("carbon exists");
        let mut state = PeriodicTableState::default();
        assert!(state.open_detailed_add(carbon));
        state
            .detailed_form_mut()
            .expect("form open")
            .set_mass_number_text("13");
        assert!(!state.open_detailed_add(carbon));
        assert_eq!(
            state
                .detailed_form()
                .expect("form remains open")
                .mass_number_text(),
            "13"
        );
    }
}
