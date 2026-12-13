//! Shared, per-playlist-directory cache of CPU-generated thumbnails.
use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use image::{ExtendedColorType, ImageFormat, RgbImage, codecs::jpeg::JpegEncoder};

use crate::playlist_store::{self, clear_thumbnail_paths_locked, with_store_lock, write_atomic};
use crate::thumbnail_frame::{HEIGHT, WIDTH};

const DIRECTORY: &str = "mcraw4vulkan_thumbnails";
const GENERATION: &str = ".generation";

/// Use the last stem verbatim, including any earlier dots or extensions.
pub fn relative_path(source: &Path) -> Result<PathBuf> {
    let mut filename = source
        .file_stem()
        .context("recording has no file stem")?
        .to_owned();
    filename.push(".jpg");
    Ok(Path::new(DIRECTORY).join(filename))
}

#[derive(Debug, Clone)]
pub struct Cache {
    playlist: PathBuf,
    directory: PathBuf,
}

#[derive(Debug, Clone)]
pub struct Batch {
    cache: Cache,
    generation: u64,
}

#[derive(Debug)]
pub struct Thumbnail {
    pub rgb: Vec<u8>,
    pub relative_path: PathBuf,
    pub created: bool,
}

impl Cache {
    pub fn beside_playlist(playlist: &Path) -> Result<Self> {
        let parent = playlist
            .parent()
            .context("playlist has no parent directory")?;
        Ok(Self {
            playlist: playlist.to_owned(),
            directory: parent.join(DIRECTORY),
        })
    }

    // Clear may only sweep an actual cache directory, never a linked directory.
    fn check_directory(&self) -> io::Result<bool> {
        match fs::symlink_metadata(&self.directory) {
            Ok(md) if md.is_dir() => Ok(true),
            Ok(_) => Err(io::Error::other("thumbnail cache is not a directory")),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e),
        }
    }

    fn generation(&self) -> io::Result<u64> {
        match fs::read(self.directory.join(GENERATION)) {
            Ok(bytes) => Ok(u64::from_le_bytes(bytes.try_into().map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid thumbnail cache generation",
                )
            })?)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(0),
            Err(e) => Err(e),
        }
    }

    pub fn begin(&self) -> Result<Batch> {
        let generation = with_store_lock(&self.playlist, || {
            if !self.check_directory()? {
                fs::create_dir(&self.directory)?;
            }
            self.generation()
        })?;
        Ok(Batch {
            cache: self.clone(),
            generation,
        })
    }

    pub fn clear(&self) -> Result<()> {
        with_store_lock(&self.playlist, || {
            if self.check_directory()? {
                // A job captures its generation before it starts decoding. Publication and
                // Clear use the same lock, including across CLI and GUI processes.
                let next = self
                    .generation()?
                    .checked_add(1)
                    .ok_or_else(|| io::Error::other("thumbnail generation exhausted"))?;
                write_atomic(&self.directory.join(GENERATION), &next.to_le_bytes())?;
                for entry in fs::read_dir(&self.directory)? {
                    let entry = entry?;
                    let path = entry.path();
                    if entry.file_type()?.is_file()
                        && path
                            .extension()
                            .is_some_and(|ext| ext.eq_ignore_ascii_case("jpg"))
                    {
                        fs::remove_file(path)?;
                    }
                }
            }
            clear_thumbnail_paths_locked(&self.playlist)
        })
        .context("clearing thumbnails")
    }
}

fn cached_rgb(path: &Path) -> io::Result<Option<Vec<u8>>> {
    match fs::symlink_metadata(path) {
        Ok(md) if md.is_file() => {}
        Ok(_) => {
            return Err(io::Error::other(format!(
                "not a thumbnail file: {}",
                path.display()
            )));
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    }
    let bytes = fs::read(path)?;
    let Ok(picture) = image::load_from_memory_with_format(&bytes, ImageFormat::Jpeg) else {
        return Ok(None); // Broken cache entry: regenerate if the source is available.
    };
    if (picture.width(), picture.height()) == (WIDTH, HEIGHT) {
        return Ok(Some(picture.into_rgb8().into_raw()));
    }
    // Older/external stem JPEGs are usable even when the original is offline.
    let scaled = picture.thumbnail(WIDTH, HEIGHT).into_rgb8();
    let mut canvas = RgbImage::new(WIDTH, HEIGHT);
    image::imageops::replace(
        &mut canvas,
        &scaled,
        i64::from((WIDTH - scaled.width()) / 2),
        i64::from((HEIGHT - scaled.height()) / 2),
    );
    Ok(Some(canvas.into_raw()))
}

impl Batch {
    pub fn is_current(&self) -> bool {
        self.cache.generation().is_ok_and(|n| n == self.generation)
    }

    pub fn has_cached_file(&self, source: &Path) -> bool {
        relative_path(source)
            .ok()
            .is_some_and(|rel| self.cache.playlist.with_file_name(rel).is_file())
    }

    pub fn load_or_create(&self, source: &Path) -> Result<Thumbnail> {
        self.load_or_render(source, crate::thumbnail_frame::render_midpoint)
    }

    fn load_or_render(
        &self,
        source: &Path,
        render: impl FnOnce(&Path) -> Result<Vec<u8>>,
    ) -> Result<Thumbnail> {
        if !self.is_current() {
            bail!("thumbnail generation was cleared");
        }
        let relative_path = relative_path(source)?;
        let path = self.cache.playlist.with_file_name(&relative_path);
        if let Some(rgb) = cached_rgb(&path)? {
            return Ok(Thumbnail {
                rgb,
                relative_path,
                created: false,
            });
        }

        let pixels = render(source)?;
        let mut jpeg = Vec::new();
        JpegEncoder::new_with_quality(&mut jpeg, 85).encode(
            &pixels,
            WIDTH,
            HEIGHT,
            ExtendedColorType::Rgb8,
        )?;
        let (rgb, created) = with_store_lock(&self.cache.playlist, || {
            if self.cache.generation()? != self.generation {
                return Err(io::Error::other("thumbnail generation was cleared"));
            }
            if let Some(existing) = cached_rgb(&path)? {
                return Ok((existing, false)); // Another batch published this stem first.
            }
            write_atomic(&path, &jpeg)?;
            let rgb = cached_rgb(&path)?
                .ok_or_else(|| io::Error::other("cannot reopen published JPEG"))?;
            Ok((rgb, true))
        })?;
        Ok(Thumbnail {
            rgb,
            relative_path,
            created,
        })
    }
}

pub(crate) fn run_create(folder: Option<&Path>) -> Result<()> {
    let playlist = playlist_store::default_playlist_path().context("playlist path unavailable")?;
    // Directory enumeration or reading an active playlist can overlap a CLI or GUI Clear.
    let batch = Cache::beside_playlist(&playlist)?.begin()?;
    let sources = match folder {
        Some(folder) => {
            let mut sources = Vec::new();
            for entry in fs::read_dir(folder)
                .with_context(|| format!("cannot read folder {}", folder.display()))?
            {
                let entry = entry?;
                let path = entry.path();
                if crate::movie_export::is_mcraw(&path) {
                    let ty = entry.file_type()?;
                    if ty.is_file() || (ty.is_symlink() && !path.is_dir()) {
                        sources.push(path);
                    }
                }
            }
            sources.sort();
            sources
        }
        None => playlist_store::active_sources(&playlist)
            .with_context(|| format!("cannot read active playlist {}", playlist.display()))?,
    };
    if sources.is_empty() {
        eprintln!("No recordings to process.");
        return Ok(());
    }
    let mut completed = HashMap::new();
    let mut failures = 0;
    for path in &sources {
        match batch.load_or_create(path) {
            Ok(thumb) => {
                let status = if thumb.created { "created" } else { "cached" };
                eprintln!(
                    "{}: {status} {}",
                    path.display(),
                    thumb.relative_path.display()
                );
                if folder.is_none() {
                    completed.insert(path.clone(), thumb.relative_path);
                }
            }
            Err(error) => {
                failures += 1;
                eprintln!("{}: {error:#}", path.display());
            }
        }
    }
    if !completed.is_empty() {
        playlist_store::update_thumbnail_paths(&playlist, &completed)?;
    }
    if failures > 0 {
        bail!("{failures} thumbnail(s) failed");
    }
    Ok(())
}

pub(crate) fn run_clear() -> Result<()> {
    let playlist = playlist_store::default_playlist_path().context("playlist path unavailable")?;
    Cache::beside_playlist(&playlist)?.clear()?;
    eprintln!("Cleared thumbnails.");
    Ok(())
}
