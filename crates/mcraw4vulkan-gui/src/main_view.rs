use crate::style;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MainLayoutMode {
    Condensed,
    Expanded,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MainLayout {
    pub mode: MainLayoutMode,
    pub primary_controls_width: f32,
    pub more_options_width: f32,
    pub display_width: f32,
    pub outer_margin: f32,
    pub column_gap: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaylistEntryVisualState {
    Normal,
    IntendedMounted,
    MountedByGui,
    UnmountedByGui,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaylistEntryTextTone {
    Gray,
    White,
    BrightBlue,
}

pub const BASE_PRIMARY_CONTROLS_WIDTH: f32 = 560.0;
pub const BUTTON_THREE_CHARACTER_EXTRA_WIDTH: f32 = 56.0;
pub const ORDINARY_BUTTON_HEIGHT: f32 = 34.0;
pub const COLUMN_FRAME_INNER_MARGIN: f32 = 18.0;
pub const STANDARD_ITEM_SPACING: f32 = 8.0;
pub const CONTROL_ROW_TOP_PADDING: f32 = STANDARD_ITEM_SPACING;
pub const CONTROL_ROW_BOTTOM_PADDING: f32 = STANDARD_ITEM_SPACING;
pub const FOOTER_ROW_TOP_PADDING: f32 = STANDARD_ITEM_SPACING;
pub const FOOTER_BOTTOM_INSET: f32 = STANDARD_ITEM_SPACING;

pub fn client_layout(mode: MainLayoutMode, width: f32, density: style::Density) -> MainLayout {
    let (primary, options) = if density == style::Density::Compact {
        let extra = (width - 1280.0).clamp(0.0, 40.0);
        (544.0 + 0.4 * extra, 336.0 + 0.6 * extra)
    } else {
        let extra = (width - 1656.0).clamp(0.0, 120.0);
        (648.0 + 2.0 * extra / 3.0, 432.0 + extra / 3.0)
    };
    let options = if mode == MainLayoutMode::Expanded {
        options
    } else {
        0.0
    };
    let margin = density.margin();
    let gap = density.gutter();
    MainLayout {
        mode,
        primary_controls_width: primary,
        more_options_width: options,
        display_width: (non_negative_finite(width)
            - 2.0 * margin
            - primary
            - options
            - gap * active_gap_count(mode) as f32)
            .max(0.0),
        outer_margin: margin,
        column_gap: gap,
    }
}

/// Required section allocations, measured without input through the shared widgets.
#[derive(Debug, Clone, Copy)]
pub struct ControlHeights {
    pub playlist_fixed: f32,
    pub options_body: f32,
    pub quick: f32,
    pub dng: f32,
    pub status: f32,
    pub footer: f32,
}

impl ControlHeights {
    pub fn rows(
        self,
        available: f32,
        density: style::Density,
        roomy: bool,
    ) -> SharedControlsRowLayout {
        let available_height = non_negative_finite(available);
        let roomy = roomy && density == style::Density::Normal;
        let preferred_gap: f32 = if density == style::Density::Compact {
            8.0
        } else if roomy {
            25.0
        } else {
            20.0
        };
        let quick = self.quick.max(if roomy { 142.0 } else { 0.0 });
        let dng = self.dng.max(if roomy { 206.0 } else { 0.0 });
        let status = self.status.max(if roomy { 72.0 } else { 0.0 });
        let controls = quick + dng + status + self.footer;
        let pitch = density.font(32.0) + density.item_gap() + density.space(4.0);
        let list_min = 2.0 * density.list_inset() + 2.0 * pitch + density.font(32.0) + 2.0;
        // The middle column flows continuously above the shared footer.
        let min_top =
            (self.options_body - quick - dng - status).max(self.playlist_fixed + list_min);
        let gap = preferred_gap.min(((available_height - controls - min_top) / 4.0).max(0.0));
        let lower = controls + 4.0 * gap;
        let top = (available_height - lower).max(min_top);
        SharedControlsRowLayout {
            gap,
            top_height: top,
            playlist_list_height: (top - self.playlist_fixed).max(0.0),
            quick_preview_height: quick,
            dng_height: dng,
            status_height: status,
            footer_height: self.footer,
            total_used_height: top + lower,
            outer_scroll_required: top + lower > available_height + 0.01,
        }
    }
}

pub fn base_primary_three_button_width(item_spacing: f32) -> f32 {
    equal_row_button_width(
        BASE_PRIMARY_CONTROLS_WIDTH - COLUMN_FRAME_INNER_MARGIN * 2.0,
        item_spacing,
        3,
    )
}

pub fn ordinary_primary_three_button_width(item_spacing: f32) -> f32 {
    base_primary_three_button_width(item_spacing) + BUTTON_THREE_CHARACTER_EXTRA_WIDTH
}

fn active_gap_count(mode: MainLayoutMode) -> usize {
    match mode {
        MainLayoutMode::Condensed => 1,
        MainLayoutMode::Expanded => 2,
    }
}

fn non_negative_finite(value: f32) -> f32 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SharedControlsRowLayout {
    pub gap: f32,
    pub top_height: f32,
    pub playlist_list_height: f32,
    pub quick_preview_height: f32,
    pub dng_height: f32,
    pub status_height: f32,
    pub footer_height: f32,
    pub total_used_height: f32,
    pub outer_scroll_required: bool,
}

fn equal_row_button_width(available_width: f32, item_spacing: f32, button_count: usize) -> f32 {
    if button_count == 0 {
        return 0.0;
    }
    let gaps = button_count.saturating_sub(1) as f32 * item_spacing.max(0.0);
    ((available_width.max(0.0) - gaps) / button_count as f32).max(0.0)
}

pub fn playlist_entry_text_tone(state: PlaylistEntryVisualState) -> PlaylistEntryTextTone {
    match state {
        PlaylistEntryVisualState::Normal | PlaylistEntryVisualState::UnmountedByGui => {
            PlaylistEntryTextTone::Gray
        }
        PlaylistEntryVisualState::IntendedMounted => PlaylistEntryTextTone::White,
        PlaylistEntryVisualState::MountedByGui => PlaylistEntryTextTone::BrightBlue,
    }
}
