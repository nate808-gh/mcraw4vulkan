//! Per-user playlist files shared by the CLI and GUI.
use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use crate::movie_export::{self, PipeOutputRoot};

pub const PLAYLIST_FILE_NAME: &str = "playlist.json";
pub const PIPE_OUTPUT_FOLDER_ID: &str = "pipe_output_folder_id";
pub const PLAYLIST_VERSION: u64 = 1;
pub const PIPE_OUTPUT_FOLDER_LOCATION: &str = "pipe_output_folder_location";
pub const CUSTOM_VIGNETTE_ENABLED: &str = "custom_vignette_enabled";
pub const CUSTOM_VIGNETTE_MAP: &str = "custom_vignette_map";
const SNAPSHOT_PREFIX: &str = "user-playlist-";

pub fn default_playlist_path() -> Option<PathBuf> {
    if cfg!(target_os = "windows") {
        windows_playlist_path(env::var_os("APPDATA"), env::var_os("USERPROFILE"))
    } else if cfg!(target_os = "macos") {
        macos_playlist_path(env::var_os("HOME"))
    } else {
        linux_playlist_path(env::var_os("XDG_CONFIG_HOME"), env::var_os("HOME"))
    }
}

pub fn linux_playlist_path(
    xdg_config_home: Option<impl Into<PathBuf>>,
    home: Option<impl Into<PathBuf>>,
) -> Option<PathBuf> {
    if let Some(xdg_config_home) = xdg_config_home {
        let path = xdg_config_home.into();
        if !path.as_os_str().is_empty() {
            return Some(path.join("mcraw4vulkan").join(PLAYLIST_FILE_NAME));
        }
    }

    home.map(|home| {
        home.into()
            .join(".config")
            .join("mcraw4vulkan")
            .join(PLAYLIST_FILE_NAME)
    })
}

pub fn macos_playlist_path(home: Option<impl Into<PathBuf>>) -> Option<PathBuf> {
    home.map(|home| {
        home.into()
            .join("Library")
            .join("Application Support")
            .join("mcraw4vulkan")
            .join(PLAYLIST_FILE_NAME)
    })
}

pub fn windows_playlist_path(
    appdata: Option<impl Into<PathBuf>>,
    userprofile: Option<impl Into<PathBuf>>,
) -> Option<PathBuf> {
    if let Some(appdata) = appdata {
        let path = appdata.into();
        if !path.as_os_str().is_empty() {
            return Some(path.join("mcraw4vulkan").join(PLAYLIST_FILE_NAME));
        }
    }

    userprofile.map(|userprofile| {
        userprofile
            .into()
            .join("AppData")
            .join("Roaming")
            .join("mcraw4vulkan")
            .join(PLAYLIST_FILE_NAME)
    })
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn parse(bytes: &[u8]) -> io::Result<Value> {
    let value: Value = serde_json::from_slice(bytes).map_err(invalid_json)?;
    validate(&value)?;
    Ok(value)
}

fn validate(value: &Value) -> io::Result<()> {
    match value["version"].as_u64() {
        Some(PLAYLIST_VERSION) => {}
        Some(version) => return Err(invalid(format!("unsupported playlist version {version}"))),
        None => return Err(invalid("missing version")),
    }
    if !value["entries"].is_array() {
        return Err(invalid("missing entries array"));
    }
    Ok(())
}

fn invalid_json(error: serde_json::Error) -> io::Error {
    invalid(format!("invalid playlist JSON: {error}"))
}

pub fn read_document(path: &Path) -> io::Result<Value> {
    parse(&fs::read(path)?)
}

fn entries_mut(document: &mut Value) -> &mut Vec<Value> {
    document["entries"]
        .as_array_mut()
        .expect("validated entries")
}

pub fn source_path(entry: &Value) -> Option<&Path> {
    entry["source_path"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(Path::new)
}

pub fn active_sources(path: &Path) -> io::Result<Vec<PathBuf>> {
    let document = read_document(path)?;
    document["entries"]
        .as_array()
        .expect("validated entries")
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            source_path(entry)
                .map(Path::to_path_buf)
                .ok_or_else(|| invalid(format!("playlist entry {} has no source_path", index + 1)))
        })
        .collect()
}

fn directory(path: &Path) -> io::Result<&Path> {
    path.parent()
        .ok_or_else(|| invalid("playlist path has no parent"))
}

/// All participants open the same persistent file. The OS releases the lock
/// when the handle closes, including when a process exits abnormally.
fn lock_store(playlist: &Path) -> io::Result<File> {
    let parent = directory(playlist)?;
    fs::create_dir_all(parent)?;
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(parent.join(".mcraw4vulkan-playlist.lock"))?;
    fs2::FileExt::lock_exclusive(&lock)?;
    Ok(lock)
}

pub fn with_store_lock<T>(
    playlist: &Path,
    operation: impl FnOnce() -> io::Result<T>,
) -> io::Result<T> {
    let _lock = lock_store(playlist)?;
    operation()
}

/// Write beside the destination so a single rename publishes complete bytes.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let parent = directory(path)?;
    let (temp, mut file) = loop {
        let sequence = NEXT.fetch_add(1, Ordering::Relaxed);
        let temp = parent.join(format!(
            ".mcraw4vulkan-tmp-{}-{sequence}",
            std::process::id()
        ));
        match File::create_new(&temp) {
            Ok(file) => break (temp, file),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let written = file.write_all(bytes);
    drop(file);
    let result = written.and_then(|()| fs::rename(&temp, path));
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
}

fn write_document(path: &Path, document: &Value) -> io::Result<()> {
    write_atomic(
        path,
        &serde_json::to_vec_pretty(document).map_err(invalid_json)?,
    )
}

pub fn create_empty_if_missing(path: &Path) -> io::Result<()> {
    with_store_lock(path, || match fs::symlink_metadata(path) {
        Ok(_) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            write_document(path, &json!({"version": PLAYLIST_VERSION, "entries":[]}))
        }
        Err(e) => Err(e),
    })
}

// An existing path that cannot be read (including a dangling symlink) is not a
// missing playlist. Never destroy its contents as a side effect of a GUI edit.
fn current_document(path: &Path) -> io::Result<Option<Value>> {
    match read_document(path) {
        Ok(document) => Ok(Some(document)),
        Err(e)
            if e.kind() == io::ErrorKind::NotFound
                && fs::symlink_metadata(path)
                    .is_err_and(|err| err.kind() == io::ErrorKind::NotFound) =>
        {
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

fn pipe_output_parent(document: &Value) -> io::Result<Option<PathBuf>> {
    document
        .get(PIPE_OUTPUT_FOLDER_LOCATION)
        .filter(|value| !value.is_null())
        .map(|value| {
            value
                .as_str()
                .map(PathBuf::from)
                .filter(|path| path.is_absolute())
                .ok_or_else(|| invalid("pipe_output_folder_location must be an absolute path"))
        })
        .transpose()
}

/// Display the saved choice even if the drive is offline or predates root identification.
pub fn load_pipe_output_folder_location(path: &Path) -> io::Result<Option<PathBuf>> {
    current_document(path)?
        .as_ref()
        .map(pipe_output_parent)
        .transpose()
        .map(Option::flatten)
}

pub fn load_pipe_output_root(path: &Path) -> anyhow::Result<PipeOutputRoot> {
    let Some(document) = current_document(path)? else {
        return movie_export::admitted_output_root(None, None);
    };
    movie_export::admitted_output_root(
        pipe_output_parent(&document)?.as_deref(),
        document[PIPE_OUTPUT_FOLDER_ID].as_str(),
    )
}

fn active_or_empty(path: &Path) -> io::Result<Value> {
    Ok(current_document(path)?
        .unwrap_or_else(|| json!({"version": PLAYLIST_VERSION, "entries": []})))
}

pub(crate) fn admit_inline_output_folder(
    path: &Path,
    parent: &Path,
) -> anyhow::Result<PipeOutputRoot> {
    let requested = std::path::absolute(parent)?;
    let _lock = lock_store(path)?;
    let document = active_or_empty(path)?;
    if let Some(id) = document.get(PIPE_OUTPUT_FOLDER_ID) {
        if let Some(saved) = pipe_output_parent(&document)?.filter(|p| same_folder(p, &requested)) {
            // A repeated flag pins this job to the established volume, even if
            // an unrelated directory is now visible at its mountpoint.
            return movie_export::admitted_output_root(Some(&saved), id.as_str());
        }
    }
    select_output_folder_locked(path, document, Some(&requested))
}

fn same_folder(saved: &Path, requested: &Path) -> bool {
    if saved == requested {
        return true;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        // Two bind mounts of one directory can have different canonical paths.
        saved
            .metadata()
            .ok()
            .zip(requested.metadata().ok())
            .is_some_and(|(a, b)| a.dev() == b.dev() && a.ino() == b.ino())
    }
    #[cfg(not(unix))]
    {
        saved
            .canonicalize()
            .ok()
            .zip(requested.canonicalize().ok())
            .is_some_and(|(a, b)| a == b)
    }
}

/// The chooser and standalone CLI command may deliberately adopt the visible root.
pub fn select_pipe_output_folder(
    path: &Path,
    parent: Option<&Path>,
) -> anyhow::Result<PipeOutputRoot> {
    let _lock = lock_store(path)?;
    select_output_folder_locked(path, active_or_empty(path)?, parent)
}

fn select_output_folder_locked(
    path: &Path,
    mut document: Value,
    parent: Option<&Path>,
) -> anyhow::Result<PipeOutputRoot> {
    if parent.is_some_and(|p| p.to_str().is_none()) {
        anyhow::bail!("PIPE output folder must be representable in JSON");
    }
    let selection = parent
        .map(movie_export::validate_output_parent)
        .transpose()?;
    let root = movie_export::admitted_output_root(
        selection.as_ref().map(|(p, _)| p.as_path()),
        selection.as_ref().map(|(_, id)| id.as_str()),
    )?;
    if let Some((parent, id)) = &selection {
        document[PIPE_OUTPUT_FOLDER_LOCATION] =
            serde_json::to_value(parent).map_err(invalid_json)?;
        document[PIPE_OUTPUT_FOLDER_ID] = json!(id);
    } else {
        let settings = document.as_object_mut().expect("validated playlist");
        settings.remove(PIPE_OUTPUT_FOLDER_LOCATION);
        settings.remove(PIPE_OUTPUT_FOLDER_ID);
    }
    write_document(path, &document)?;
    Ok(root)
}

fn available_thumbnail(parent: &Path, source: &Path) -> Option<Value> {
    let relative = crate::thumbnails::relative_path(source).ok()?;
    parent.join(&relative).is_file().then(|| json!(relative))
}

/// Persist only the playlist-wide selection. The profile is opened at sink admission.
pub fn save_custom_vignette(path: &Path, enabled: bool, selected: Option<&Path>) -> io::Result<()> {
    let selected = selected
        .map(|p| {
            p.to_str()
                .ok_or_else(|| invalid("Custom vignette path must be representable in JSON."))
        })
        .transpose()?;
    with_store_lock(path, || {
        let mut document = active_or_empty(path)?;
        document[CUSTOM_VIGNETTE_ENABLED] = json!(enabled);
        if let Some(selected) = selected {
            document[CUSTOM_VIGNETTE_MAP] = json!(selected);
        } else {
            document
                .as_object_mut()
                .expect("validated playlist")
                .remove(CUSTOM_VIGNETTE_MAP);
        }
        write_document(path, &document)
    })
}

/// Save a GUI mutation under the same lock used for thumbnail completion and
/// Clear. Retain newer CLI thumbnail references when the GUI loaded earlier.
pub fn save_active(path: &Path, mut document: Value) -> io::Result<()> {
    validate(&document)?;
    let parent = directory(path)?;
    with_store_lock(path, || {
        let previous = current_document(path)?;
        // Dedicated setters own these playlist selections. This also
        // preserves a concurrent reset, where the latest key is absent.
        for key in [
            PIPE_OUTPUT_FOLDER_LOCATION,
            PIPE_OUTPUT_FOLDER_ID,
            CUSTOM_VIGNETTE_ENABLED,
            CUSTOM_VIGNETTE_MAP,
        ] {
            if let Some(value) = previous.as_ref().and_then(|v| v.get(key)) {
                document[key] = value.clone();
            } else {
                document
                    .as_object_mut()
                    .expect("validated playlist")
                    .remove(key);
            }
        }
        let previously_cached: HashSet<&Path> = previous
            .as_ref()
            .and_then(|v| v["entries"].as_array())
            .into_iter()
            .flatten()
            .filter(|e| e["thumbnail_path"].is_string())
            .filter_map(source_path)
            .collect();
        for entry in entries_mut(&mut document) {
            let Some(source) = source_path(entry) else {
                continue;
            };
            if entry.get("thumbnail_path").is_none() && !previously_cached.contains(source) {
                continue;
            }
            let available = available_thumbnail(parent, source);
            let fields = entry.as_object_mut().expect("entry with source_path");
            if let Some(reference) = available {
                fields.insert("thumbnail_path".into(), reference);
            } else {
                fields.remove("thumbnail_path");
            }
        }
        write_document(path, &document)
    })
}

/// Merge only completed references into the latest active playlist. The
/// filesystem check under the Clear lock discards a retired batch's completion.
pub fn update_thumbnail_paths(
    path: &Path,
    completed: &HashMap<PathBuf, PathBuf>,
) -> io::Result<()> {
    if completed.is_empty() {
        return Ok(());
    }
    let parent = directory(path)?;
    with_store_lock(path, || {
        let mut document = read_document(path)?;
        let mut changed = false;
        for entry in entries_mut(&mut document) {
            let Some(source) = source_path(entry) else {
                continue;
            };
            let Some(relative) = completed.get(source) else {
                continue;
            };
            let canonical = crate::thumbnails::relative_path(source).map_err(io::Error::other)?;
            if *relative == canonical && parent.join(&canonical).is_file() {
                let reference = json!(canonical);
                if entry["thumbnail_path"] != reference {
                    entry["thumbnail_path"] = reference;
                    changed = true;
                }
            }
        }
        if changed {
            write_document(path, &document)?;
        }
        Ok(())
    })
}

pub(crate) fn clear_thumbnail_paths_locked(path: &Path) -> io::Result<()> {
    let Some(mut document) = current_document(path)? else {
        return Ok(());
    };
    let mut changed = false;
    for entry in entries_mut(&mut document) {
        if let Some(fields) = entry.as_object_mut() {
            changed |= fields.remove("thumbnail_path").is_some();
        }
    }
    if changed {
        write_document(path, &document)?;
    }
    Ok(())
}

fn portable_name(name: &str) -> bool {
    let base = name
        .split('.')
        .next()
        .unwrap_or_default()
        .trim_end()
        .to_ascii_uppercase();
    let reserved = matches!(
        base.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) || base
        .strip_prefix("COM")
        .or_else(|| base.strip_prefix("LPT"))
        .is_some_and(|n| {
            matches!(
                n,
                "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
            )
        });
    !name.trim().is_empty()
        && !name.ends_with([' ', '.'])
        && !reserved
        && !name.chars().any(|c| {
            c.is_control() || matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*')
        })
        && SNAPSHOT_PREFIX.len() + name.len() + ".json".len() <= 255
}

fn snapshot_path(active: &Path, name: &str) -> io::Result<PathBuf> {
    if !portable_name(name) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Choose a nonempty portable playlist name without path separators or reserved characters.",
        ));
    }
    Ok(directory(active)?.join(format!("{SNAPSHOT_PREFIX}{name}.json")))
}

pub fn snapshot_names(active: &Path) -> io::Result<Vec<String>> {
    let dir = match fs::read_dir(directory(active)?) {
        Ok(dir) => dir,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let mut snapshots = Vec::new();
    for entry in dir {
        let entry = entry?;
        let file = entry.file_name();
        let Some(name) = file
            .to_str()
            .and_then(|s| s.strip_prefix(SNAPSHOT_PREFIX))
            .and_then(|s| s.strip_suffix(".json"))
        else {
            continue;
        };
        if portable_name(name) && entry.file_type()?.is_file() {
            let timestamp = entry
                .metadata()
                .ok()
                .and_then(|metadata| metadata.created().or_else(|_| metadata.modified()).ok());
            snapshots.push((std::cmp::Reverse(timestamp), name.to_owned()));
        }
    }
    snapshots.sort_unstable();
    Ok(snapshots.into_iter().map(|(_, name)| name).collect())
}

/// Unlike the tolerant historical loader, reject an incomplete snapshot entry
/// before it can replace a working playlist.
fn snapshot_document(bytes: &[u8]) -> io::Result<Value> {
    let document = parse(bytes)?;
    for (index, entry) in document["entries"]
        .as_array()
        .expect("validated entries")
        .iter()
        .enumerate()
    {
        if source_path(entry).is_none() {
            return Err(invalid(format!(
                "snapshot entry {} has no source_path",
                index + 1
            )));
        }
    }
    Ok(document)
}

pub fn save_named(active: &Path, name: &str) -> io::Result<()> {
    let dest = snapshot_path(active, name)?;
    with_store_lock(active, || {
        let bytes = fs::read(active)?;
        snapshot_document(&bytes)?;
        write_atomic(&dest, &bytes)
    })
}

fn require_regular_snapshot(path: &Path) -> io::Result<()> {
    if fs::symlink_metadata(path)?.is_file() {
        Ok(())
    } else {
        Err(invalid("saved playlist is not a regular file"))
    }
}

pub fn remove_named(active: &Path, name: &str) -> io::Result<()> {
    let path = snapshot_path(active, name)?;
    with_store_lock(active, || {
        require_regular_snapshot(&path)?;
        fs::remove_file(&path)
    })
}

pub fn restore_named(active: &Path, name: &str) -> io::Result<Value> {
    let src = snapshot_path(active, name)?;
    with_store_lock(active, || {
        require_regular_snapshot(&src)?;
        let bytes = fs::read(src)?;
        let document = snapshot_document(&bytes)?;
        write_atomic(active, &bytes)?;
        Ok(document)
    })
}
