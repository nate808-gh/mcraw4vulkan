use std::io;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::playlist::{DesiredMountState, LiveMountState, Playlist, PlaylistEntry, display_stem};

use files::PLAYLIST_VERSION;
use files::default_playlist_path;
use mcraw4vulkan::playlist_store as files;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlaylistLoadOutcome {
    Missing,
    Loaded { playlist: Playlist },
    Unavailable { message: String },
    Invalid { message: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlaylistSaveOutcome {
    Saved { path: PathBuf },
    Unavailable { message: String },
    Failed { message: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaylistStore {
    path: Option<PathBuf>,
}

impl PlaylistStore {
    pub fn from_default_config() -> Self {
        Self {
            path: default_playlist_path(),
        }
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn load(&self) -> PlaylistLoadOutcome {
        let Some(path) = &self.path else {
            return PlaylistLoadOutcome::Unavailable {
                message: "Playlist path unavailable; playlist will be in memory only.".to_string(),
            };
        };

        match files::read_document(path) {
            Ok(document) => PlaylistLoadOutcome::Loaded {
                playlist: from_document(document),
            },
            Err(error) if error.kind() == io::ErrorKind::NotFound => PlaylistLoadOutcome::Missing,
            Err(error) => PlaylistLoadOutcome::Invalid {
                message: format!("Could not load playlist {}: {error}", path.display()),
            },
        }
    }

    fn config_path(&self) -> Result<&Path, String> {
        self.path()
            .ok_or_else(|| "Playlist storage is unavailable.".to_owned())
    }

    pub fn ensure_exists(&self) -> Result<(), String> {
        files::create_empty_if_missing(self.config_path()?).map_err(|e| e.to_string())
    }

    pub fn names(&self) -> Result<Vec<String>, String> {
        files::snapshot_names(self.config_path()?).map_err(|e| e.to_string())
    }

    pub fn save_named(&self, name: &str) -> Result<(), String> {
        files::save_named(self.config_path()?, name).map_err(|e| e.to_string())
    }

    pub(crate) fn save_custom_vignette(
        &self,
        enabled: bool,
        path: Option<&Path>,
    ) -> Result<(), String> {
        files::save_custom_vignette(self.config_path()?, enabled, path)
            .map_err(|error| format!("Could not save custom vignette selection: {error}"))
    }

    pub fn remove_named(&self, name: &str) -> Result<(), String> {
        files::remove_named(self.config_path()?, name).map_err(|e| match e.kind() {
            io::ErrorKind::NotFound => format!("Saved playlist {name} no longer exists."),
            _ => format!("Could not remove saved playlist {name}: {e}"),
        })
    }

    pub fn restore_named(&self, name: &str) -> Result<Playlist, String> {
        files::restore_named(self.config_path()?, name)
            .map(from_document)
            .map_err(|e| e.to_string())
    }

    pub fn save(&self, playlist: &Playlist) -> PlaylistSaveOutcome {
        let Some(path) = &self.path else {
            return PlaylistSaveOutcome::Unavailable {
                message: "Playlist path unavailable; playlist is in memory only.".to_string(),
            };
        };

        match files::save_active(path, to_document(playlist)) {
            Ok(()) => PlaylistSaveOutcome::Saved { path: path.clone() },
            Err(error) => PlaylistSaveOutcome::Failed {
                message: format!("Could not save playlist {}: {error}", path.display()),
            },
        }
    }
}

fn from_document(mut value: Value) -> Playlist {
    let mut playlist = Playlist::new();
    playlist.custom_vignette_enabled = value[files::CUSTOM_VIGNETTE_ENABLED]
        .as_bool()
        .unwrap_or(false);
    playlist.custom_vignette_map = value[files::CUSTOM_VIGNETTE_MAP]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    playlist.pipe_output_folder_location = value[files::PIPE_OUTPUT_FOLDER_LOCATION]
        .as_str()
        .map(PathBuf::from);
    playlist.gyroflow_lens_profile_path = value["gyroflow_lens_profile_path"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let entries = value["entries"].as_array().expect("validated entries");
    for entry in entries {
        let Some(source_path) = files::source_path(entry).map(Path::to_owned) else {
            continue;
        };
        let display_name = entry
            .get("display_name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map_or_else(|| display_stem(&source_path), ToOwned::to_owned);
        let desired_mount_state = entry
            .get("desired_mount_state")
            .and_then(Value::as_str)
            .and_then(DesiredMountState::parse_json_value)
            .unwrap_or_default();

        let mut other_fields = entry.as_object().expect("entry with source path").clone();
        for key in [
            "source_path",
            "display_name",
            "clip_identity",
            "folder_name",
            "last_seen_file_len",
            "last_seen_modified_time",
            "desired_mount_state",
            "thumbnail_path",
        ] {
            other_fields.remove(key);
        }
        playlist.push_loaded_entry(PlaylistEntry {
            id: 0,
            source_path: source_path.clone(),
            thumbnail_path: entry["thumbnail_path"]
                .as_str()
                .map(PathBuf::from)
                .filter(|p| p.is_relative()),
            other_fields,
            display_name,
            clip_identity: string_field(entry, "clip_identity")
                .unwrap_or_else(|| source_path.to_string_lossy().to_string()),
            folder_name: string_field(entry, "folder_name")
                .unwrap_or_else(|| display_stem(&source_path)),
            last_seen_file_len: entry
                .get("last_seen_file_len")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            last_seen_modified_time: entry
                .get("last_seen_modified_time")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            desired_mount_state,
            live_mount_state: LiveMountState::NotLive,
        });
    }

    let mut settings = value
        .as_object_mut()
        .map(std::mem::take)
        .unwrap_or_default();
    for field in [
        "version",
        "entries",
        "gyroflow_lens_profile_path",
        files::CUSTOM_VIGNETTE_ENABLED,
        files::CUSTOM_VIGNETTE_MAP,
        files::PIPE_OUTPUT_FOLDER_LOCATION,
        files::PIPE_OUTPUT_FOLDER_ID,
    ] {
        settings.remove(field);
    }
    playlist.other_settings = settings;
    playlist
}

fn string_field(value: &Value, field: &str) -> Option<String> {
    value
        .get(field)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

// Persist desired state only. Session-local live state is not restored because
// the process handles that established it do not survive a GUI restart.
fn to_document(playlist: &Playlist) -> Value {
    let entries = playlist
        .entries()
        .iter()
        .map(|entry| {
            let mut fields = Value::Object(entry.other_fields.clone());
            fields["source_path"] = json!(entry.source_path.to_string_lossy());
            fields["display_name"] = json!(entry.display_name);
            fields["clip_identity"] = json!(entry.clip_identity);
            fields["folder_name"] = json!(entry.folder_name);
            fields["last_seen_file_len"] = json!(entry.last_seen_file_len);
            fields["last_seen_modified_time"] = json!(entry.last_seen_modified_time);
            fields["desired_mount_state"] = json!(entry.desired_mount_state.as_str());
            if let Some(relative) = entry.thumbnail_path.as_deref().and_then(Path::to_str) {
                fields["thumbnail_path"] = json!(relative);
            }
            fields
        })
        .collect();
    let mut value = Value::Object(playlist.other_settings.clone());
    value["version"] = json!(PLAYLIST_VERSION);
    value["entries"] = Value::Array(entries);
    if let Some(path) = &playlist.gyroflow_lens_profile_path {
        value["gyroflow_lens_profile_path"] = json!(path.to_string_lossy());
    }
    value
}
