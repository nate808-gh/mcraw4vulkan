#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewTiming {
    VsyncOn,
    MaxSpeed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeMode {
    Gpu,
    Cpu,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OptimizerProfile {
    #[default]
    Default,
    Optimized,
}

impl OptimizerProfile {
    pub fn cli_flag(self) -> &'static str {
        match self {
            Self::Default => "--default",
            Self::Optimized => "--optimized",
        }
    }

    pub fn display_settings(self) -> mcraw4vulkan::display_window::DisplayCliSettings {
        match self {
            Self::Default => mcraw4vulkan::display_window::DisplayCliSettings::Default,
            Self::Optimized => mcraw4vulkan::display_window::DisplayCliSettings::Optimized,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Default => "Default Settings",
            Self::Optimized => "Optimized Settings",
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Appearance {
    #[default]
    Match,
    Dark,
    Light,
}

impl Appearance {
    pub(crate) fn theme_preference(self) -> egui::ThemePreference {
        match self {
            Self::Match => egui::ThemePreference::System,
            Self::Dark => egui::ThemePreference::Dark,
            Self::Light => egui::ThemePreference::Light,
        }
    }
}

#[derive(Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Preferences {
    pub appearance: Appearance,
    pub optimizer_profile: OptimizerProfile,
    #[serde(default)]
    pub quick_preview_vignette_correction: bool,
}

impl Preferences {
    fn read(path: &std::path::Path) -> std::io::Result<Self> {
        Ok(serde_json::from_slice(&std::fs::read(path)?)?)
    }

    pub(crate) fn load_or_create(playlist: &std::path::Path) -> std::io::Result<Self> {
        // Readers see complete atomic writes, even in a read-only directory.
        match Self::read(&playlist.with_file_name("gui-settings.json")) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Self::update(playlist, |_| {}),
            result => result,
        }
    }

    /// Read the latest file and merge just the changed field under the store lock.
    pub(crate) fn update(
        playlist: &std::path::Path,
        change: impl FnOnce(&mut Self),
    ) -> std::io::Result<Self> {
        use mcraw4vulkan::playlist_store::{with_store_lock, write_atomic};
        use std::{fs, io};
        let path = playlist.with_file_name("gui-settings.json");
        with_store_lock(playlist, || {
            let previous = match Self::read(&path) {
                Ok(preferences) => Some(preferences),
                Err(e) if e.kind() == io::ErrorKind::NotFound && !path.is_symlink() => None,
                Err(e) => return Err(e),
            };
            let mut next = previous.unwrap_or_default();
            change(&mut next);
            if previous != Some(next) {
                if previous.is_some() {
                    // A rename in a writable directory could replace a read-only file.
                    fs::OpenOptions::new().write(true).open(&path)?;
                }
                write_atomic(&path, &serde_json::to_vec_pretty(&next)?)?;
            }
            Ok(next)
        })
    }
}

// Preview, PIPE, and DNG read the same decode-mode selection, so changing it
// cannot leave sink-specific GPU/CPU choices out of sync.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuiSettings {
    pub(crate) match_desktop: bool,
    pub(crate) manual_theme: egui::Theme,
    pub quick_preview_timing: PreviewTiming,
    pub decode_mode: DecodeMode,
    pub quick_preview_vignette: bool,
    pub quick_preview_fps_overlay: bool,
    pub optimizer_profile: OptimizerProfile,
    pub dng_vignette: bool,
}

impl Default for GuiSettings {
    fn default() -> Self {
        Self {
            match_desktop: true,
            manual_theme: egui::Theme::Dark,
            quick_preview_timing: PreviewTiming::VsyncOn,
            decode_mode: DecodeMode::Gpu,
            quick_preview_vignette: false,
            quick_preview_fps_overlay: true,
            optimizer_profile: OptimizerProfile::Default,
            dng_vignette: true,
        }
    }
}

impl GuiSettings {
    pub(crate) fn appearance(self) -> Appearance {
        if self.match_desktop {
            return Appearance::Match;
        }
        match self.manual_theme {
            egui::Theme::Dark => Appearance::Dark,
            egui::Theme::Light => Appearance::Light,
        }
    }

    pub(crate) fn load_preferences(&mut self, preferences: Preferences) {
        self.optimizer_profile = preferences.optimizer_profile;
        self.quick_preview_vignette = preferences.quick_preview_vignette_correction;
        self.match_desktop = preferences.appearance == Appearance::Match;
        self.manual_theme = match preferences.appearance {
            Appearance::Match | Appearance::Dark => egui::Theme::Dark,
            Appearance::Light => egui::Theme::Light,
        };
    }

    pub fn select_quick_preview_timing(&mut self, timing: PreviewTiming) {
        self.quick_preview_timing = timing;
    }

    pub fn decode_mode(&self) -> DecodeMode {
        self.decode_mode
    }

    pub fn select_decode_mode(&mut self, mode: DecodeMode) {
        self.decode_mode = mode;
    }

    pub fn toggle_quick_preview_vignette(&mut self) {
        self.quick_preview_vignette = !self.quick_preview_vignette;
    }

    pub fn toggle_quick_preview_fps_overlay(&mut self) {
        self.quick_preview_fps_overlay = !self.quick_preview_fps_overlay;
    }

    pub fn select_optimizer_profile(&mut self, profile: OptimizerProfile) {
        self.optimizer_profile = profile;
    }

    pub fn toggle_dng_vignette(&mut self) {
        self.dng_vignette = !self.dng_vignette;
    }
}
