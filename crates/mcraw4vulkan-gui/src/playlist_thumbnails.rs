use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

use egui::{ColorImage, Context, TextureHandle, TextureOptions};
use mcraw4vulkan::thumbnails::{Batch, Cache, Thumbnail};

use crate::playlist::Playlist;

const CLEAR_CHECK_INTERVAL: Duration = Duration::from_millis(750);

type Loaded = (PathBuf, Result<Thumbnail, String>);

/// One sequential reader per enabled pane. The UI owns every texture handle.
pub(crate) struct PlaylistThumbnails {
    batch: Batch,
    reader: Option<ThumbnailReader>,
    textures: HashMap<OsString, (PathBuf, TextureHandle)>,
    failures: HashMap<PathBuf, String>,
    queued_groups: usize,
    check_clear_at: Instant,
}

struct ThumbnailReader {
    stop: Arc<AtomicBool>,
    requests: Sender<Vec<PathBuf>>,
    results: Receiver<Option<Loaded>>,
}

impl ThumbnailReader {
    fn start(
        batch: Batch,
        load: impl Fn(&Batch, &Path) -> Result<Thumbnail, String> + Send + 'static,
    ) -> Result<Self, String> {
        let (requests, work) = mpsc::channel::<Vec<PathBuf>>();
        let (send, results) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let cancel = stop.clone();
        thread::Builder::new()
            .name("playlist-thumbnails".into())
            .spawn(move || {
                let mut loaded = HashSet::new();
                for paths in work {
                    let (hits, misses): (Vec<_>, Vec<_>) = paths
                        .into_iter()
                        .partition(|source| batch.has_cached_file(source));
                    for source in hits.into_iter().chain(misses) {
                        if cancel.load(Ordering::Relaxed) {
                            return;
                        }
                        if source.file_stem().is_some_and(|s| loaded.contains(s)) {
                            continue;
                        }
                        let result = load(&batch, &source);
                        if result.is_ok() {
                            if let Some(stem) = source.file_stem() {
                                loaded.insert(stem.to_owned());
                            }
                        }
                        if send.send(Some((source, result))).is_err() {
                            return;
                        }
                    }
                    if send.send(None).is_err() {
                        return;
                    }
                }
            })
            .map_err(|e| format!("Could not start thumbnail reader: {e}"))?;
        Ok(Self {
            stop,
            requests,
            results,
        })
    }
}

impl PlaylistThumbnails {
    pub fn start(cache: &Cache) -> Result<Self, String> {
        Ok(Self {
            batch: cache.begin().map_err(|e| e.to_string())?,
            reader: None,
            textures: HashMap::new(),
            failures: HashMap::new(),
            queued_groups: 0,
            check_clear_at: Instant::now() + CLEAR_CHECK_INTERVAL,
        })
    }

    pub fn queue(&mut self, paths: impl Iterator<Item = PathBuf>) -> Result<(), String> {
        let paths: Vec<_> = paths.collect();
        if paths.is_empty() {
            return Ok(());
        }
        let reader = match &mut self.reader {
            Some(reader) => reader,
            slot @ None => slot.insert(ThumbnailReader::start(
                self.batch.clone(),
                |batch, path| batch.load_or_create(path).map_err(|e| e.to_string()),
            )?),
        };
        reader
            .requests
            .send(paths)
            .map_err(|_| "Thumbnail reader stopped.".to_owned())?;
        self.queued_groups += 1;
        Ok(())
    }

    /// Keep the enabled pane's cache generation while retiring its work and GPU textures.
    pub fn remove_all(&mut self) {
        self.reader = None;
        self.textures.clear();
        self.failures.clear();
        self.queued_groups = 0;
    }

    pub fn texture(&self, source: &Path) -> Option<&TextureHandle> {
        self.textures
            .get(source.file_stem()?)
            .map(|(_, texture)| texture)
    }

    pub fn error(&self, source: &Path) -> Option<&str> {
        self.failures
            .get(source)
            .filter(|_| self.texture(source).is_none())
            .map(String::as_str)
    }

    pub fn is_current(&self) -> bool {
        self.batch.is_current()
    }

    pub fn cleared(&mut self, now: Instant) -> bool {
        if now < self.check_clear_at {
            return false;
        }
        self.check_clear_at = now + CLEAR_CHECK_INTERVAL;
        !self.batch.is_current()
    }

    pub fn repaint_interval(&self) -> Duration {
        if self.queued_groups > 0 {
            Duration::from_millis(32)
        } else {
            CLEAR_CHECK_INTERVAL
        }
    }

    pub fn receive(
        &mut self,
        ctx: &Context,
        playlist: &mut Playlist,
    ) -> (HashMap<PathBuf, PathBuf>, Option<String>) {
        let mut error = None;
        let mut received = false;
        let mut loaded_stems = HashSet::new();
        let Some(reader) = &self.reader else {
            return (Default::default(), None);
        };
        for result in reader.results.try_iter() {
            let Some((source, result)) = result else {
                self.queued_groups -= 1;
                received = true;
                continue;
            };
            match result {
                Ok(image) => {
                    let Some(stem) = source.file_stem() else {
                        continue;
                    };
                    let texture = ctx.load_texture(
                        image.relative_path.to_string_lossy(),
                        ColorImage::from_rgb([320, 180], &image.rgb),
                        TextureOptions::LINEAR,
                    );
                    self.textures
                        .insert(stem.to_owned(), (image.relative_path, texture));
                    loaded_stems.insert(stem.to_owned());
                    received = true;
                }
                Err(reason) => {
                    let message = format!("Thumbnail for {}: {reason}", source.display());
                    self.failures.insert(source, message.clone());
                    error = Some(message);
                }
            }
        }
        // A newly added duplicate can share an already-loaded texture.
        let mut completed = HashMap::new();
        if received {
            for entry in playlist.entries_mut() {
                let Some(stem) = entry.source_path.file_stem() else {
                    continue;
                };
                let Some((path, _)) = self.textures.get(stem) else {
                    continue;
                };
                // Another store caller can replace the active document even when
                // this row already remembers the right relative path.
                if loaded_stems.contains(stem) || entry.thumbnail_path.as_ref() != Some(path) {
                    entry.thumbnail_path = Some(path.clone());
                    completed.insert(entry.source_path.clone(), path.clone());
                }
            }
        }
        (completed, error)
    }
}

impl Drop for ThumbnailReader {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}
