//! File ownership for the macOS exclusive-output fallback. Final paths are never removed here.
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;

use anyhow::{Context, Result, ensure};

pub(super) struct DirectMovieOutput {
    output: CompletedOutput,
    handed_off: bool,
}

/// Keeps a completed file open until both final outputs have been checked.
pub(super) struct CompletedOutput {
    file: File,
    path: PathBuf,
}

impl DirectMovieOutput {
    pub(super) fn create(path: &Path) -> Result<Self> {
        Ok(Self {
            output: CompletedOutput::create(path)?,
            handed_off: false,
        })
    }

    pub(super) fn path(&self) -> &Path {
        &self.output.path
    }

    pub(super) fn ffmpeg_output(&mut self) -> Result<Stdio> {
        ensure!(
            !self.handed_off,
            "movie output was already handed to FFmpeg"
        );
        let file = self.output.file.try_clone()?;
        self.handed_off = true;
        Ok(Stdio::from(file))
    }

    /// Call only after the child has exited successfully and its output handle is closed.
    /// No content access or seek is exposed while FFmpeg owns the shared file position.
    pub(super) fn finish(mut self) -> Result<CompletedOutput> {
        ensure!(self.handed_off, "movie output was not handed to FFmpeg");
        self.output.file.sync_all()?;
        self.output.verify()?;
        check_movie(&mut self.output.file).context("movie was not finalized")?;
        Ok(self.output)
    }
}

impl CompletedOutput {
    fn create(path: &Path) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(path)
            .with_context(|| format!("cannot exclusively create {}", path.display()))?;
        Ok(Self {
            file,
            path: path.to_owned(),
        })
    }

    pub(super) fn verify(&self) -> Result<()> {
        verify_identity(&self.file, &self.path)
    }

    pub(super) fn write_json(path: &Path, bytes: &[u8]) -> Result<Self> {
        crate::validate_pipe_sidecar_v4(&serde_json::from_slice(bytes)?)?;
        let mut output = Self::create(path)?;
        let written = (|| -> Result<()> {
            output.file.write_all(bytes)?;
            output.file.sync_all()?;
            output.file.rewind()?;
            let mut observed = Vec::new();
            (&mut output.file)
                .take(bytes.len() as u64 + 1)
                .read_to_end(&mut observed)?;
            ensure!(
                observed == bytes,
                "completed JSON differs from validated producer JSON"
            );
            output.verify()
        })();
        written.with_context(|| {
            format!("An incomplete JSON sidecar may remain: {}", path.display())
        })?;
        Ok(output)
    }
}

pub(super) fn verify_identity(file: &File, path: &Path) -> Result<()> {
    let held = file.metadata()?;
    let named = fs::symlink_metadata(path)?;
    ensure!(
        held.is_file()
            && named.is_file()
            && held.len() > 0
            && held.len() == named.len()
            && (held.dev(), held.ino()) == (named.dev(), named.ino()),
        "output pathname no longer identifies the completed file: {}",
        path.display()
    );
    Ok(())
}

// Read only atom headers, seeking over payloads even for very large ProRes movies.
// This checks trailer completion, not codec semantics (owned by the existing producer contract).
fn check_movie(file: &mut File) -> Result<()> {
    let len = file.metadata()?.len();
    let mut offset = 0;
    let mut atoms = 0;
    let (mut ftyp, mut mdat, mut moov) = (false, false, false);
    while offset < len {
        ensure!(atoms < 4096 && len - offset >= 8, "invalid MOV atom layout");
        file.seek(SeekFrom::Start(offset))?;
        let mut header = [0; 8];
        file.read_exact(&mut header)?;
        let kind: [u8; 4] = header[4..].try_into()?;
        let mut size = u64::from(u32::from_be_bytes(header[..4].try_into()?));
        let header_size = if size == 1 {
            file.read_exact(&mut header)?;
            size = u64::from_be_bytes(header);
            16
        } else {
            8
        };
        if header_size == 8 && size == 0 {
            size = len - offset;
        }
        ensure!(
            size >= header_size && size <= len - offset,
            "incomplete MOV atom"
        );
        ensure!(&kind != b"moof", "fragmented MOV output is not supported");
        match &kind {
            b"ftyp" => ftyp = size > header_size,
            b"mdat" => mdat = size > header_size,
            b"moov" => moov = size > header_size,
            _ => {}
        }
        // The remaining-length bound above proves this addition cannot overflow.
        offset += size;
        atoms += 1;
    }
    ensure!(
        ftyp && mdat && moov,
        "MOV is missing required completed atoms"
    );
    Ok(())
}
