//! A bounded, shared owner for external PIPE -> FFmpeg movie exports.
//! The producer still owns every pixel, audio sample, source hash and sidecar.
use std::collections::{HashMap, VecDeque};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child as ProcessHandle, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use mcraw4vulkan_vignette::CustomVignetteProfile;

use crate::cli::{ComputeBackendChoice, SettingsSourceChoice};
use crate::pipe_example::{self, CommandTarget, ProresEncoder};
use crate::{PIPE_PRORES_FILE_SUFFIX, PIPE_PRORES_SIDECAR_SUFFIX, PipeExampleFacts};

pub mod gyroflow_project;
use gyroflow_project::{ProjectJob, ProjectSettings};
#[cfg(target_os = "macos")]
mod direct_output;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PublicationMode {
    ExistingNoReplace,
    #[cfg(target_os = "macos")]
    DirectExclusive,
}

#[derive(Debug)]
struct PreparedRoot {
    _marker: Option<fs::File>,
    root: PipeOutputRoot,
    #[cfg(target_os = "macos")]
    publication: PublicationMode,
}

pub const FFMPEG_PRORES_UNAVAILABLE: &str = "FFmpeg ProRes Encoding not found on this system. \"Export Movie\" will not function without FFmpeg Vulkan or VideoToolbox Encoding.";

const LOG_LIMIT: usize = 64 * 1024;
const RECORD_LIMIT: usize = 8 * 1024;
const BATCH_LOG_LIMIT: usize = 1024 * 1024;
const POLL: Duration = Duration::from_millis(50);
static ATTEMPT: AtomicU64 = AtomicU64::new(0);

/// Final movie encoding preset; independent of the selected FFmpeg encoder.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ExportOutputKind {
    #[default]
    ProRes4444,
    ProResProxy,
    ProRes422,
}

impl ExportOutputKind {
    pub(crate) fn uses_422_input(self) -> bool {
        matches!(self, Self::ProResProxy | Self::ProRes422)
    }

    pub(crate) fn encoder_profile(self) -> &'static str {
        match self {
            Self::ProRes4444 => "4",
            Self::ProResProxy => "0",
            Self::ProRes422 => "2",
        }
    }

    pub fn directory_name(self) -> &'static str {
        match self {
            Self::ProRes4444 | Self::ProRes422 => "exported_movies",
            Self::ProResProxy => "exported_proxies",
        }
    }

    fn movie_suffix(self) -> &'static str {
        match self {
            Self::ProRes4444 => PIPE_PRORES_FILE_SUFFIX,
            Self::ProResProxy => "_prores_proxy_bt2020_applelog.mov",
            Self::ProRes422 => "_prores422_bt2020_applelog.mov",
        }
    }

    fn sidecar_suffix(self) -> &'static str {
        match self {
            Self::ProRes4444 => PIPE_PRORES_SIDECAR_SUFFIX,
            Self::ProResProxy => "_prores_proxy_bt2020_applelog.json",
            Self::ProRes422 => "_prores422_bt2020_applelog.json",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExportOptions {
    pub backend: ComputeBackendChoice,
    pub settings: SettingsSourceChoice,
    pub vignette: bool,
}

#[derive(Debug, Clone)]
pub enum ExportInputs {
    Files(Vec<PathBuf>),
    Folder(PathBuf),
}

#[derive(Debug, Clone, Copy)]
pub enum ProducerLocation {
    ThisCli,
    GuiCompanion,
}

#[derive(Debug, Clone)]
pub struct ExportRequest {
    pub custom_vignette: Option<CustomVignetteProfile>,
    pub output_root: PipeOutputRoot,
    pub output_kind: ExportOutputKind,
    pub inputs: ExportInputs,
    pub options: ExportOptions,
    pub producer: ProducerLocation,
    /// A GUI session choice, never a new persistent setting or CLI option.
    pub ffmpeg: Option<PathBuf>,
}

/// Freeze the output root when admitting the request. DNG mounts have their own resolver.
pub fn pipe_output_root(parent: Option<&Path>) -> Result<PathBuf> {
    match parent {
        Some(parent) => {
            ensure!(
                parent.is_absolute(),
                "PIPE output parent must be absolute: {}",
                parent.display()
            );
            Ok(parent.join("mcraw4vulkan"))
        }
        None => Ok(std::path::absolute(
            crate::dng_mount::default_dng_shared_mount_root()?,
        )?),
    }
}

const ROOT_MARKER: &str = ".mcraw4vulkan-output-id";
const ROOT_ID_LEN: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PipeOutputRoot {
    Default(PathBuf),
    Selected { path: PathBuf, id: String },
}

impl PipeOutputRoot {
    pub fn path(&self) -> &Path {
        match self {
            Self::Default(path) | Self::Selected { path, .. } => path,
        }
    }

    fn verify(&self) -> Result<Option<fs::File>> {
        match self {
            Self::Default(path) => {
                require_output_parent(path.parent().context("PIPE output root has no parent")?)?;
                Ok(None)
            }
            Self::Selected { path, id } => {
                let (observed, marker) = open_root_marker(&path.join(ROOT_MARKER))
                    .with_context(|| unavailable_root(path))?;
                ensure!(observed == *id, "{}", unavailable_root(path));
                Ok(Some(marker))
            }
        }
    }

    fn prepare(&self, destination: &Path) -> Result<Option<PreparedRoot>> {
        self.prepare_with(destination, false)
    }

    fn prepare_with(&self, destination: &Path, movie: bool) -> Result<Option<PreparedRoot>> {
        let marker = self.verify()?;
        if let Self::Default(path) = self {
            create_output_directory(path)?;
        }
        let publication = if movie {
            prepare_destination_with(destination, true)?
        } else {
            prepare_destination(destination)?;
            PublicationMode::ExistingNoReplace
        };
        let _ = publication;
        Ok(Some(PreparedRoot {
            _marker: marker,
            root: self.clone(),
            #[cfg(target_os = "macos")]
            publication,
        }))
    }
}

fn unavailable_root(path: &Path) -> String {
    format!(
        "Cannot verify PIPE output folder {}. Reconnect the drive or reselect the folder.",
        path.display()
    )
}

pub fn admitted_output_root(parent: Option<&Path>, id: Option<&str>) -> Result<PipeOutputRoot> {
    let path = pipe_output_root(parent)?;
    if parent.is_none() {
        return Ok(PipeOutputRoot::Default(path));
    }
    let id = id.with_context(|| unavailable_root(&path))?.to_owned();
    let selected = PipeOutputRoot::Selected { path, id };
    selected.verify()?;
    Ok(selected)
}

fn open_root_marker(marker: &Path) -> std::io::Result<(String, fs::File)> {
    use std::io::{Error, ErrorKind};

    if !fs::symlink_metadata(marker)?.is_file() {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "PIPE root marker is not a regular file",
        ));
    }
    let mut file = fs::File::open(marker)?;
    let mut id = String::new();
    (&mut file)
        .take(ROOT_ID_LEN as u64 + 1)
        .read_to_string(&mut id)?;
    if id.len() != ROOT_ID_LEN || !id.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "invalid PIPE root marker",
        ));
    }
    Ok((id, file))
}

/// Explicit selection can adopt an existing export directory. Only selection
/// may create its identity. A concurrent selector adopts the same winning ID.
pub fn validate_output_parent(path: &Path) -> Result<(PathBuf, String)> {
    let parent = std::path::absolute(path)?;
    let root = pipe_output_root(Some(&parent))?;
    let establish = || -> Result<String> {
        require_output_parent(&parent)?;
        create_output_directory(&root)?;
        let publication = publication_probe(&root, true)?;
        let marker = root.join(ROOT_MARKER);
        #[cfg(target_os = "macos")]
        if publication == PublicationMode::DirectExclusive {
            // Preserve the same random token format; only its installation differs.
            let token = tempfile::Builder::new()
                .prefix("")
                .rand_bytes(ROOT_ID_LEN)
                .tempfile_in(&root)?;
            let id = token
                .path()
                .file_name()
                .and_then(OsStr::to_str)
                .context("invalid temporary root marker name")?;
            return create_direct_marker(&marker, id);
        }
        let _ = publication;
        match open_root_marker(&marker) {
            Ok((id, _)) => return Ok(id),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        // Use the randomly generated temporary basename as a volume-portable
        // token. Atomic no-replace also protects pre-existing marker contents.
        let mut staged = tempfile::Builder::new()
            .prefix("")
            .rand_bytes(ROOT_ID_LEN)
            .tempfile_in(&root)?;
        let id = staged
            .path()
            .file_name()
            .and_then(OsStr::to_str)
            .context("invalid temporary root marker name")?
            .to_owned();
        staged.write_all(id.as_bytes())?;
        staged.as_file().sync_all()?;
        match staged.persist_noclobber(&marker) {
            Ok(_) => Ok(id),
            Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => {
                Ok(open_root_marker(&marker)?.0)
            }
            Err(e) => Err(e.error.into()),
        }
    };
    let id = establish().with_context(|| unavailable_root(&root))?;
    Ok((parent, id))
}

#[cfg(target_os = "macos")]
fn create_direct_marker(marker: &Path, id: &str) -> Result<String> {
    match fs::File::create_new(marker) {
        Ok(mut file) => {
            file.write_all(id.as_bytes())?;
            file.sync_all()?;
            direct_output::verify_identity(&file, marker)?;
            let (observed, _) = open_root_marker(marker)?;
            ensure!(observed == id, "PIPE root marker changed during creation");
            Ok(observed)
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            // Another selector may have acquired the name but not completed its token.
            for attempt in 0..20 {
                match open_root_marker(marker) {
                    Ok((id, file)) => {
                        file.sync_all()?;
                        direct_output::verify_identity(&file, marker)?;
                        return Ok(id);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::InvalidData && attempt < 19 => {
                        thread::sleep(POLL);
                    }
                    Err(e) => return Err(e).context("PIPE root marker is incomplete or invalid"),
                }
            }
            unreachable!("bounded marker retry returns on its final attempt")
        }
        Err(e) => Err(e.into()),
    }
}

fn require_output_parent(parent: &Path) -> Result<()> {
    ensure!(
        fs::metadata(parent)
            .with_context(|| format!("cannot access PIPE output parent {}", parent.display()))?
            .is_dir(),
        "PIPE output parent is not a directory: {}",
        parent.display()
    );
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Succeeded,
    Failed,
    Skipped,
    Canceled,
}

#[derive(Debug, Clone)]
pub struct JobResult {
    pub row: usize,
    pub encode_fps: Option<f64>,
    pub source: PathBuf,
    pub outcome: Outcome,
    pub reason: String,
}

impl Outcome {
    pub fn label(self) -> &'static str {
        match self {
            Self::Succeeded => "Succeeded",
            Self::Failed => "Failed",
            Self::Skipped => "Skipped",
            Self::Canceled => "Canceled",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExportRow {
    pub source: PathBuf,
    /// Last valid fps supplied by this video's encoder progress stream only.
    pub encode_fps: Option<f64>,
    pub started: bool,
    pub outcome: Option<Outcome>,
    pub reason: String,
    pub project: Option<gyroflow_project::ProjectFacts>,
    pub duplicate_selections: usize,
}
impl ExportRow {
    pub fn rate_text(&self) -> String {
        self.encode_fps
            .map(|fps| format!("{fps:.1} encode fps"))
            .unwrap_or_else(|| "— encode fps".into())
    }
    pub fn visible(&self) -> bool {
        self.started || self.outcome.is_some()
    }
}

/// Compact presentation facts; independent of slot admission and detailed diagnostics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExportActivity {
    pub encoding: bool,
    pub remuxing: bool,
}
impl ExportActivity {
    pub const VIDEO_LABEL: &'static str = "Video Processing";
    pub const FINALIZER_LABEL: &'static str = "Finalizer";
    pub fn video_word(self) -> &'static str {
        if self.encoding { "encoding" } else { "idle" }
    }
    pub fn finalizer_word(self) -> &'static str {
        if self.remuxing { "remuxing" } else { "idle" }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ExportSnapshot {
    /// Project-only stage transitions; consumers retain their last event index.
    pub project_events: Vec<gyroflow_project::ProjectEvent>,
    pub activity: ExportActivity,
    pub destination: PathBuf,
    pub rows: Vec<ExportRow>,
    pub video: Option<String>,
    pub finalizing: Option<String>,
    pub succeeded: usize,
    pub failed: usize,
    pub skipped: usize,
    pub canceled: usize,
    pub total: usize,
}

impl ExportSnapshot {
    pub fn stages_text(&self) -> String {
        format!(
            "{} [{}]  {} [{}]",
            ExportActivity::VIDEO_LABEL,
            self.activity.video_word(),
            ExportActivity::FINALIZER_LABEL,
            self.activity.finalizer_word()
        )
    }
    pub fn counts_text(&self) -> String {
        format!(
            "Succeeded [{}], failed [{}], skipped [{}], canceled [{}]",
            self.succeeded, self.failed, self.skipped, self.canceled
        )
    }
    pub fn status_text(&self) -> String {
        let mut text = String::new();
        if !self.destination.as_os_str().is_empty() {
            text.push_str(&format!("Exported to {}\n\n", self.destination.display()));
        }
        text.push_str(&format!("{}\n{}", self.stages_text(), self.counts_text()));
        if let Some(row) = self.rows.iter().rev().find(|row| row.started) {
            text.push_str(&format!(
                "\n\n{}  {}",
                row.source.display(),
                row.rate_text()
            ));
        }
        text
    }
    fn update_activity(&mut self, video: Option<&VideoSlot>, finalizer: Option<&FinalizerSlot>) {
        self.activity = ExportActivity {
            encoding: video
                .and_then(|slot| slot.encoder.as_ref())
                .is_some_and(ExportProcess::stage_active),
            remuxing: finalizer
                .and_then(|slot| slot.process.as_ref())
                .is_some_and(ExportProcess::stage_active),
        };
    }
}

#[derive(Debug, Clone, Default)]
pub struct ExportResult {
    pub snapshot: ExportSnapshot,
    pub jobs: Vec<JobResult>,
    pub problem: Option<String>,
    pub needs_ffmpeg: bool,
    pub checked_ffmpeg: Option<PathBuf>,
    pub cancellation_requested: bool,
}

impl ExportResult {
    pub fn cancellation_message(&self) -> Option<&'static str> {
        (self.cancellation_requested
            && self.snapshot.failed == 0
            && self
                .problem
                .as_deref()
                .is_none_or(|problem| problem == "Export canceled."))
        .then_some("Export canceled.")
    }
    pub fn is_success(&self) -> bool {
        self.problem.is_none()
            && !self.cancellation_requested
            && self.snapshot.succeeded > 0
            && self.snapshot.failed == 0
            && self.snapshot.skipped == 0
            && self.snapshot.canceled == 0
    }
    fn add_source(&mut self, source: PathBuf) -> usize {
        let index = self.snapshot.rows.len();
        self.snapshot.rows.push(ExportRow {
            source,
            encode_fps: None,
            started: false,
            outcome: None,
            reason: String::new(),
            project: None,
            duplicate_selections: 0,
        });
        index
    }
    fn report_project_failure(&mut self, row: usize, error: &anyhow::Error) {
        if let Some(project) = &mut self.snapshot.rows[row].project {
            project.reason = error.to_string();
        }
    }
    fn report_teardown_failure(&mut self, row: usize) {
        if let Some(project) = &mut self.snapshot.rows[row].project {
            if !project.reason.is_empty() {
                project.reason.push(' ');
            }
            project
                .reason
                .push_str("Inspect the job directory after teardown failed.");
        }
    }
    fn record(&mut self, row: usize, outcome: Outcome, reason: String) {
        if let Some(project) = &mut self.snapshot.rows[row].project {
            if project.reason.is_empty() && matches!(outcome, Outcome::Failed | Outcome::Skipped) {
                project.reason = "Check the project preparation details.".into();
            }
        }
        let reason = self.record_result(row, outcome, reason);
        if self.snapshot.rows[row].project.is_some() {
            tracing::debug!(source = %self.snapshot.rows[row].source.display(), detail = %reason, "Gyroflow result");
        }
        self.snapshot.rows[row].outcome = Some(outcome);
        self.snapshot.rows[row].reason = reason;
    }
    fn record_result(&mut self, row: usize, outcome: Outcome, reason: String) -> String {
        let prior = &self.snapshot.rows[row];
        let reason = if prior.outcome.is_none() && !prior.reason.is_empty() {
            format!("{}\n{reason}", prior.reason)
        } else {
            reason
        };
        match outcome {
            Outcome::Succeeded => self.snapshot.succeeded += 1,
            Outcome::Failed => self.snapshot.failed += 1,
            Outcome::Skipped => self.snapshot.skipped += 1,
            Outcome::Canceled => self.snapshot.canceled += 1,
        }
        let used: usize = self.jobs.iter().map(|j| j.reason.len()).sum();
        let limit = BATCH_LOG_LIMIT.saturating_sub(used).min(LOG_LIMIT);
        let reason = truncate_text(&reason, limit.max(128));
        let progress = &self.snapshot.rows[row];
        self.jobs.push(JobResult {
            row,
            source: progress.source.clone(),
            encode_fps: progress.encode_fps,
            outcome,
            reason: reason.clone(),
        });
        reason
    }
    fn update_encoder(&mut self, slot: &VideoSlot) {
        let row = &mut self.snapshot.rows[slot.files.job.row];
        row.started = true;
        if let Some(fps) = slot.encode_fps() {
            row.encode_fps = Some(fps);
        }
    }
}

pub struct ExportHandle {
    cancel: Arc<AtomicBool>,
    snapshot: Arc<Mutex<ExportSnapshot>>,
    worker: Option<JoinHandle<ExportResult>>,
}

impl ExportHandle {
    pub fn start(request: ExportRequest, cancel: Arc<AtomicBool>) -> Result<Self> {
        Self::start_worker(cancel, move |token, state| run_batch(request, token, state))
    }
    pub fn start_project(
        mut request: gyroflow_project::ProjectRequest,
        cancel: Arc<AtomicBool>,
    ) -> Result<Self> {
        // Resolve the admitted snapshot before the worker starts. Later CWD or
        // playlist changes cannot redirect sibling-motion or profile lookup.
        let cwd = std::env::current_dir()?;
        request.lens_profile = request.lens_profile.map(|p| absolute(&p, &cwd));
        request.inputs = match request.inputs {
            ExportInputs::Files(paths) => {
                ExportInputs::Files(paths.into_iter().map(|p| absolute(&p, &cwd)).collect())
            }
            ExportInputs::Folder(path) => ExportInputs::Folder(absolute(&path, &cwd)),
        };
        request.ffmpeg = request.ffmpeg.map(|p| absolute(&p, &cwd));
        Self::start_worker(cancel, move |token, state| {
            gyroflow_project::run_batch(request, token, state)
        })
    }
    fn start_worker(
        cancel: Arc<AtomicBool>,
        run: impl FnOnce(Arc<AtomicBool>, Arc<Mutex<ExportSnapshot>>) -> ExportResult + Send + 'static,
    ) -> Result<Self> {
        let snapshot = Arc::new(Mutex::new(ExportSnapshot::default()));
        let state = Arc::clone(&snapshot);
        let token = Arc::clone(&cancel);
        let worker = thread::Builder::new()
            .name("movie-export".into())
            .spawn(move || run(token, state))
            .context("could not start export worker")?;
        Ok(Self {
            cancel,
            snapshot,
            worker: Some(worker),
        })
    }
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
    pub fn snapshot(&self) -> ExportSnapshot {
        lock(&self.snapshot).clone()
    }
    pub fn poll(&mut self) -> Option<ExportResult> {
        if !self.worker.as_ref()?.is_finished() {
            return None;
        }
        Some(match self.worker.take()?.join() {
            Ok(result) => result,
            Err(_) => ExportResult {
                problem: Some("Export worker panicked; inspect owned temporary output.".into()),
                ..Default::default()
            },
        })
    }
}

impl Drop for ExportHandle {
    fn drop(&mut self) {
        // The GUI normally polls the close/cancel acknowledgment. This also owns
        // teardown on exceptional host errors instead of detaching the worker.
        self.cancel();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn lock<T>(value: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    value
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn truncate_text(text: &str, limit: usize) -> String {
    let mut end = text.len().min(limit);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_owned()
}

pub fn is_mcraw(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("mcraw"))
}

fn discover(inputs: ExportInputs, cancel: &AtomicBool) -> Result<Vec<PathBuf>> {
    match inputs {
        ExportInputs::Files(paths) => Ok(paths),
        ExportInputs::Folder(folder) => {
            let mut paths = Vec::new();
            for entry in fs::read_dir(&folder)
                .with_context(|| format!("cannot read folder {}", folder.display()))?
            {
                ensure!(!cancel.load(Ordering::Relaxed), "Export canceled.");
                let entry = entry?;
                // Direct regular entries only: no symlink directory traversal.
                if entry.file_type()?.is_file() && is_mcraw(&entry.path()) {
                    paths.push(entry.path());
                }
            }
            paths.sort();
            Ok(paths)
        }
    }
}

#[derive(Debug)]
enum JobOutput {
    Movie {
        kind: ExportOutputKind,
        movie: PathBuf,
        json: PathBuf,
    },
    Project(Box<ProjectJob>),
}

#[derive(Debug)]
struct Job {
    output: JobOutput,
    geometry_handoff: Option<String>,
    row: usize,
    source: PathBuf,
    facts: PipeExampleFacts,
    frames: u64,
    has_audio: bool,
}

impl Job {
    fn project(&self) -> Option<&ProjectJob> {
        if let JobOutput::Project(project) = &self.output {
            Some(project)
        } else {
            None
        }
    }
    fn movie_paths(&self) -> (&Path, &Path) {
        match &self.output {
            JobOutput::Movie { movie, json, .. } => (movie, json),
            JobOutput::Project(_) => unreachable!("project has a single publication"),
        }
    }
}

fn absolute(path: &Path, cwd: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_owned()
    } else {
        cwd.join(path)
    }
}

fn plan(
    paths: Vec<PathBuf>,
    custom_vignette: Option<&CustomVignetteProfile>,
    cwd: &Path,
    dest: &Path,
    output_kind: ExportOutputKind,
    result: &mut ExportResult,
    cancel: &AtomicBool,
) -> VecDeque<Job> {
    let mut seen = HashMap::<PathBuf, usize>::new();
    let mut candidates = Vec::new();
    let mut names = HashMap::<String, usize>::new();
    for path in paths {
        let source = absolute(&path, cwd);
        let identity = source.canonicalize().unwrap_or_else(|_| source.clone());
        if let Some(&row) = seen.get(&identity) {
            result.snapshot.rows[row].duplicate_selections += 1;
            result.record_result(row, Outcome::Skipped, "Duplicate source selection.".into());
            continue;
        }
        let row = result.add_source(source.clone());
        seen.insert(identity, row);
        if cancel.load(Ordering::Relaxed) {
            result.record(
                row,
                Outcome::Canceled,
                "Not exported; batch canceled.".into(),
            );
            continue;
        }
        let candidate = (|| -> Result<Option<Job>> {
            ensure!(is_mcraw(&source), "expected a .mcraw file");
            ensure!(
                fs::metadata(&source)?.is_file(),
                "source is not a regular file"
            );
            // Keep the requested basename; canonical identity is deduplication only.
            let stem = source
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow!("source filename must have a nonempty UTF-8 stem"))?;
            ensure!(
                source.to_str().is_some(),
                "producer CLI requires a UTF-8 source path"
            );
            let movie = dest.join(format!("{stem}{}", output_kind.movie_suffix()));
            let json = dest.join(format!("{stem}{}", output_kind.sidecar_suffix()));
            let crate::pipe_cli::PreparedPipeExportFacts {
                facts,
                frames,
                has_audio,
                recovery_message,
                geometry_handoff,
            } = crate::pipe_cli::pipe_export_facts_for_input(&source, custom_vignette, || {
                cancel.load(Ordering::Relaxed)
            })?;
            // Retain this one preparation warning in the existing job status/report.
            // Producer stderr remains owned by its normal drain; no second GUI alert.
            result.snapshot.rows[row].reason = recovery_message.unwrap_or_default();
            *names.entry(stem.to_uppercase()).or_default() += 1;
            Ok(Some(Job {
                output: JobOutput::Movie {
                    kind: output_kind,
                    movie,
                    json,
                },
                geometry_handoff,
                row,
                source: source.clone(),
                facts,
                frames,
                has_audio,
            }))
        })();
        match candidate {
            Ok(Some(job)) => candidates.push(job),
            Ok(None) => unreachable!("deduplication precedes facts"),
            Err(error) => result.record(row, Outcome::Failed, format!("{error:#}")),
        }
    }
    candidates
        .into_iter()
        .filter_map(|job| {
            let key = job
                .source
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_uppercase();
            let conflict = if names[&key] > 1 {
                Some("distinct sources have colliding output stems".to_owned())
            } else {
                [job.movie_paths().0, job.movie_paths().1]
                    .iter()
                    .find_map(|path| match fs::symlink_metadata(path) {
                        Ok(_) => Some(format!("output already exists: {}", path.display())),
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                        Err(e) => Some(format!("cannot inspect output {}: {e}", path.display())),
                    })
            };
            if let Some(reason) = conflict {
                result.record(job.row, Outcome::Skipped, reason);
                None
            } else {
                Some(job)
            }
        })
        .collect()
}

fn producer_path(location: ProducerLocation) -> Result<PathBuf> {
    let exe = std::env::current_exe().context("cannot locate running application")?;
    let path = match location {
        ProducerLocation::ThisCli => exe,
        ProducerLocation::GuiCompanion => exe
            .parent()
            .ok_or_else(|| anyhow!("GUI executable has no parent"))?
            .join(if cfg!(windows) {
                "mcraw4vulkan.exe"
            } else {
                "mcraw4vulkan"
            }),
    };
    ensure!(
        path.is_file(),
        "matching package-local CLI producer is missing: {} (install the complete application package)",
        path.display()
    );
    Ok(path)
}

fn discover_ffmpeg(choice: Option<&Path>, cwd: &Path) -> Result<PathBuf> {
    select_ffmpeg(
        choice,
        cwd,
        std::env::var_os("PATH").as_deref(),
        ffmpeg_fallbacks(pipe_example::current_command_target()),
        Path::is_file,
    )
}

fn ffmpeg_fallbacks(target: CommandTarget) -> &'static [&'static str] {
    match target {
        CommandTarget::Macos => &["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"],
        CommandTarget::Linux | CommandTarget::Windows => &[],
    }
}

fn select_ffmpeg(
    choice: Option<&Path>,
    cwd: &Path,
    search_path: Option<&OsStr>,
    fallbacks: &[&str],
    mut is_file: impl FnMut(&Path) -> bool,
) -> Result<PathBuf> {
    if let Some(path) = choice {
        let path = absolute(path, cwd);
        ensure!(
            is_file(&path),
            "FFmpeg executable does not exist: {}",
            path.display()
        );
        return Ok(path);
    }
    let name = if cfg!(windows) {
        "ffmpeg.exe"
    } else {
        "ffmpeg"
    };
    for directory in std::env::split_paths(search_path.unwrap_or_default()) {
        if directory.as_os_str().is_empty() {
            continue;
        }
        let path = absolute(&directory, cwd).join(name);
        if is_file(&path) {
            return Ok(path);
        }
    }
    // A selected file still has to pass the launch and encoder-list query.
    for fallback in fallbacks {
        let path = absolute(Path::new(fallback), cwd);
        if is_file(&path) {
            return Ok(path);
        }
    }
    bail!(
        "FFmpeg was not found in the application's PATH. Install a compatible FFmpeg separately and relaunch; the GUI can locate an existing executable. No software is installed automatically."
    )
}

fn configure_process(command: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    #[cfg(not(windows))]
    let _ = command;
}

fn ffmpeg_command(path: &Path, producer: &Path) -> Command {
    let mut command = Command::new(path);
    configure_process(&mut command);
    // Keep independent FFmpeg out of an app bundle's relocated runtime. Preserve
    // unrelated user/system search entries; never mutate the host environment.
    let directory = producer.parent().unwrap_or(Path::new(""));
    let package = if directory.file_name().is_some_and(|s| s == "bin")
        && directory
            .parent()
            .is_some_and(|p| p.join("vulkan").is_dir())
    {
        directory.parent().unwrap_or(directory)
    } else {
        directory
    };
    for key in [
        "PATH",
        "LD_LIBRARY_PATH",
        "DYLD_LIBRARY_PATH",
        "DYLD_FALLBACK_LIBRARY_PATH",
        "VK_ICD_FILENAMES",
        "VK_DRIVER_FILES",
    ] {
        if let Some(value) = std::env::var_os(key) {
            let paths: Vec<_> = std::env::split_paths(&value)
                .filter(|p| !p.starts_with(package))
                .collect();
            if paths.is_empty() {
                command.env_remove(key);
            } else if let Ok(value) = std::env::join_paths(paths) {
                command.env(key, value);
            }
        }
    }
    command.stdin(Stdio::null());
    command
}

#[derive(Default)]
struct Output {
    tail: VecDeque<u8>,
    bytes: usize,
    error: Option<String>,
    frames: Option<u64>,
    fps: Option<f64>,
}

struct Drain {
    state: Arc<Mutex<Output>>,
    thread: Option<JoinHandle<()>>,
}

impl Drain {
    fn start(mut reader: impl Read + Send + 'static, progress: bool) -> std::io::Result<Self> {
        let state = Arc::new(Mutex::new(Output::default()));
        let shared = Arc::clone(&state);
        let thread = thread::Builder::new()
            .name("export-drain".into())
            .spawn(move || {
                let mut buffer = [0u8; 4096];
                let mut record = Vec::new();
                let mut discard = false;
                loop {
                    match reader.read(&mut buffer) {
                        Ok(0) => {
                            if progress && !discard && !record.is_empty() {
                                parse_progress(&record, &mut lock(&shared));
                            }
                            break;
                        }
                        Ok(n) => {
                            let mut out = lock(&shared);
                            out.bytes = out.bytes.saturating_add(n);
                            for &byte in &buffer[..n] {
                                if out.tail.len() == LOG_LIMIT {
                                    out.tail.pop_front();
                                }
                                out.tail.push_back(byte);
                                if progress {
                                    if byte == b'\n' {
                                        if !discard {
                                            parse_progress(&record, &mut out);
                                        }
                                        record.clear();
                                        discard = false;
                                    } else if record.len() < RECORD_LIMIT && !discard {
                                        record.push(byte);
                                    } else {
                                        record.clear();
                                        discard = true;
                                    }
                                }
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(e) => {
                            lock(&shared).error = Some(e.to_string());
                            break;
                        }
                    }
                }
            })?;
        Ok(Self {
            state,
            thread: Some(thread),
        })
    }
    fn join(&mut self) -> Result<()> {
        if let Some(thread) = self.thread.take() {
            thread.join().map_err(|_| anyhow!("log reader panicked"))?;
        }
        if let Some(error) = &lock(&self.state).error {
            bail!("log reader failed: {error}");
        }
        Ok(())
    }
    fn text(&self) -> String {
        String::from_utf8_lossy(&lock(&self.state).tail.iter().copied().collect::<Vec<_>>())
            .into_owned()
    }
}

fn parse_progress(record: &[u8], out: &mut Output) {
    let Ok(text) = std::str::from_utf8(record) else {
        return;
    };
    let Some((key, value)) = text.trim().split_once('=') else {
        return;
    };
    match key {
        "frame" => {
            if let Ok(n) = value.trim().parse() {
                out.frames = Some(n);
            }
        }
        "fps" => {
            if let Some(fps) = value
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|n| n.is_finite() && *n >= 0.0)
            {
                out.fps = Some(fps);
            }
        }
        _ => {}
    }
}

struct ExportProcess {
    process: ProcessHandle,
    status: Option<ExitStatus>,
    stderr: Drain,
    stdout: Option<Drain>,
    finished: bool,
}

fn stop_uncaptured_process(process: &mut ProcessHandle) -> Result<()> {
    let kill = match process.try_wait() {
        Ok(Some(_)) => Ok(()),
        _ => process.kill(),
    };
    let wait = process.wait();
    kill.context("Could not stop the export process")?;
    wait.context("Could not confirm that the export process has stopped")?;
    Ok(())
}

impl ExportProcess {
    fn stage_active(&self) -> bool {
        // An observed exit can precede the last buffered progress/log records.
        // A completed encoder does not inherit the producer's remaining tail.
        self.status.is_none()
            || self
                .stderr
                .thread
                .as_ref()
                .is_some_and(|reader| !reader.is_finished())
            || self
                .stdout
                .as_ref()
                .and_then(|drain| drain.thread.as_ref())
                .is_some_and(|reader| !reader.is_finished())
    }
    fn capture(mut process: ProcessHandle, capture_stdout: bool, progress: bool) -> Result<Self> {
        let mut stderr = match Drain::start(
            process.stderr.take().expect("spawn configured stderr pipe"),
            progress && !capture_stdout,
        ) {
            Ok(reader) => reader,
            Err(error) => {
                stop_uncaptured_process(&mut process)
                    .context(format!("could not start stderr drain: {error}"))?;
                return Err(error).context("could not start stderr drain");
            }
        };
        let stdout = if capture_stdout {
            match Drain::start(
                process.stdout.take().expect("spawn configured stdout pipe"),
                progress,
            ) {
                Ok(reader) => Some(reader),
                Err(error) => {
                    let stopped = stop_uncaptured_process(&mut process);
                    let drained = stderr.join();
                    stopped.context(format!("could not start stdout drain: {error}"))?;
                    drained.context(format!("could not start stdout drain: {error}"))?;
                    return Err(error).context("could not start stdout drain");
                }
            }
        } else {
            None
        };
        Ok(Self {
            process,
            status: None,
            stderr,
            stdout,
            finished: false,
        })
    }
    fn poll(&mut self) -> Result<Option<ExitStatus>> {
        if let Some(error) = &lock(&self.stderr.state).error {
            bail!("stderr reader failed: {error}");
        }
        if let Some(out) = &self.stdout {
            if let Some(error) = &lock(&out.state).error {
                bail!("stdout reader failed: {error}");
            }
        }
        if self.status.is_none() {
            self.status = self.process.try_wait()?;
        }
        Ok(self.status)
    }
    fn finish(&mut self, terminate: bool) -> Result<()> {
        let mut errors = Vec::new();
        if terminate && self.status.is_none() {
            match self.process.try_wait() {
                Ok(Some(status)) => self.status = Some(status),
                Ok(None) => {
                    if let Err(e) = self.process.kill() {
                        errors.push(format!("Could not stop the export process: {e}"));
                    }
                }
                Err(e) => {
                    errors.push(format!("Could not check the export process status: {e}"));
                    if let Err(e) = self.process.kill() {
                        errors.push(format!("Could not stop the export process: {e}"));
                    }
                }
            }
        }
        match self.process.wait() {
            Ok(status) => self.status = Some(status),
            Err(e) => errors.push(format!(
                "Could not confirm that the export process has stopped: {e}"
            )),
        }
        if let Err(e) = self.stderr.join() {
            errors.push(e.to_string());
        }
        if let Some(out) = &mut self.stdout {
            if let Err(e) = out.join() {
                errors.push(e.to_string());
            }
        }
        self.finished = errors.is_empty();
        ensure!(errors.is_empty(), "{}", errors.join("; "));
        Ok(())
    }
    fn diagnostics(&self) -> String {
        self.stderr.text()
    }
    fn progress(&self) -> &Drain {
        self.stdout.as_ref().unwrap_or(&self.stderr)
    }
}

impl Drop for ExportProcess {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.finish(true);
        }
    }
}

fn probe(path: &Path, producer: &Path, args: &[&str], cancel: &AtomicBool) -> Result<String> {
    let mut command = ffmpeg_command(path, producer);
    command
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let process = command
        .spawn()
        .with_context(|| format!("cannot launch FFmpeg {}", path.display()))?;
    drop(command);
    let mut process = ExportProcess::capture(process, true, false)?;
    let start = Instant::now();
    let status = loop {
        if cancel.load(Ordering::Relaxed) || start.elapsed() > Duration::from_secs(5) {
            process.finish(true)?;
            if cancel.load(Ordering::Relaxed) {
                bail!("Export canceled.");
            }
            bail!("FFmpeg readiness timed out");
        }
        match process.poll() {
            Ok(Some(status)) => break status,
            Ok(None) => {}
            Err(error) => {
                process
                    .finish(true)
                    .context(format!("{error:#}; readiness teardown failed"))?;
                return Err(error);
            }
        }
        thread::sleep(POLL);
    };
    process.finish(false)?;
    ensure!(
        status.success(),
        "FFmpeg readiness query failed: {}",
        process.diagnostics()
    );
    let out = process.stdout.as_ref().expect("probe stdout");
    ensure!(
        lock(&out.state).bytes <= LOG_LIMIT && lock(&process.stderr.state).bytes <= LOG_LIMIT,
        "FFmpeg readiness output exceeded its bound"
    );
    Ok(format!("{}\n{}", out.text(), process.diagnostics()))
}

fn select_prores_encoder(output: &str) -> Result<ProresEncoder> {
    let mut vulkan = false;
    let mut videotoolbox = false;
    for line in output.lines() {
        let mut fields = line.split_whitespace();
        let Some(flags) = fields.next() else {
            continue;
        };
        // Identify an encoder-list entry, without imposing capability flags.
        if flags.len() != 6
            || !flags.starts_with('V')
            || !flags.bytes().all(|b| b == b'.' || b.is_ascii_uppercase())
        {
            continue;
        }
        match fields.next() {
            Some("prores_ks_vulkan") => vulkan = true,
            Some("prores_videotoolbox") => videotoolbox = true,
            _ => {}
        }
    }
    tracing::info!(
        prores_ks_vulkan = vulkan,
        prores_videotoolbox = videotoolbox,
        "FFmpeg ProRes encoder support"
    );
    if videotoolbox {
        Ok(ProresEncoder::VideoToolbox)
    } else if vulkan {
        Ok(ProresEncoder::Vulkan)
    } else {
        bail!("{FFMPEG_PRORES_UNAVAILABLE}")
    }
}

fn check_ffmpeg_with_query(
    mut query: impl FnMut(&[&str]) -> Result<String>,
) -> Result<ProresEncoder> {
    let output = query(&["-hide_banner", "-encoders"])?;
    select_prores_encoder(&output)
}

fn check_ffmpeg(path: &Path, producer: &Path, cancel: &AtomicBool) -> Result<ProresEncoder> {
    tracing::info!(ffmpeg = %path.display(), "Checking FFmpeg ProRes encoder list");
    check_ffmpeg_with_query(|args| probe(path, producer, args, cancel))
}

#[cfg(target_os = "macos")]
fn supports_fd_output(protocols: &str) -> bool {
    protocols
        .lines()
        .skip_while(|line| line.trim() != "Output:")
        .skip(1)
        .any(|line| line.trim() == "fd")
}

fn owned_directory(destination: &Path) -> Result<PathBuf> {
    for _ in 0..100 {
        let sequence = ATTEMPT.fetch_add(1, Ordering::Relaxed);
        let path = destination.join(format!(
            ".mcraw4vulkan-export-{}-{sequence}",
            std::process::id()
        ));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e).with_context(|| {
                    format!(
                        "cannot create owned export directory in {}",
                        destination.display()
                    )
                });
            }
        }
    }
    bail!("could not allocate an exclusive export directory")
}

fn create_output_directory(path: &Path) -> Result<()> {
    match fs::create_dir(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && path.is_dir() => Ok(()),
        Err(e) => Err(e)
            .with_context(|| format!("cannot create PIPE output directory {}", path.display())),
    }
}

fn prepare_destination(destination: &Path) -> Result<()> {
    prepare_destination_with(destination, false).map(|_| ())
}

fn prepare_destination_with(destination: &Path, movie: bool) -> Result<PublicationMode> {
    for record in
        crate::dng_mount_registry::DngMountRegistry::from_default_path()?.all_owned_records()?
    {
        if record.mountpoint_path == destination
            || record
                .mountpoint_path
                .canonicalize()
                .ok()
                .zip(destination.canonicalize().ok())
                .is_some_and(|(a, b)| a == b)
        {
            bail!(
                "export destination is a registered clip mount: {}",
                destination.display()
            );
        }
    }
    if let Ok(meta) = fs::symlink_metadata(destination) {
        ensure!(
            meta.is_dir() && !meta.file_type().is_symlink(),
            "export destination must be an ordinary directory: {}",
            destination.display()
        );
    }
    create_output_directory(destination)?;
    publication_probe(destination, movie)
        .with_context(|| format!("cannot publish in {}", destination.display()))
}

fn publication_probe(destination: &Path, movie: bool) -> Result<PublicationMode> {
    let _ = movie;
    let directory = owned_directory(destination)?;
    let check = (|| -> Result<PublicationMode> {
        let source = directory.join("publication-check-a");
        let second = directory.join("publication-check-b");
        let final_path = directory.join("publication-check-final");
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&source)?
            .write_all(b"export readiness")?;
        let publication = crate::pipe_cli::publish_movie_no_replace(&source, &final_path);
        #[cfg(target_os = "macos")]
        if movie
            && publication.as_ref().is_err_and(|e| {
                e.chain()
                    .filter_map(|e| e.downcast_ref::<std::io::Error>())
                    .any(|e| e.raw_os_error() == Some(45))
            })
        {
            let mut file = fs::File::create_new(&final_path)?;
            file.write_all(b"export readiness")?;
            file.sync_all()?;
            ensure!(
                fs::File::create_new(&final_path)
                    .is_err_and(|e| e.kind() == std::io::ErrorKind::AlreadyExists),
                "destination failed exclusive creation check"
            );
            ensure!(
                fs::read(&final_path)? == b"export readiness",
                "destination failed readback check"
            );
            direct_output::verify_identity(&file, &final_path)?;
            return Ok(PublicationMode::DirectExclusive);
        }
        publication.context("destination does not support required no-replace publication")?;
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&second)?
            .write_all(b"second")?;
        ensure!(
            crate::pipe_cli::publish_movie_no_replace(&second, &final_path).is_err(),
            "destination replaced an existing publication probe"
        );
        ensure!(
            fs::read(&final_path)? == b"export readiness"
                && fs::read(&second)? == b"second"
                && !source.try_exists()?,
            "destination failed no-replace publication check"
        );
        Ok(PublicationMode::ExistingNoReplace)
    })();
    fs::remove_dir_all(&directory).with_context(|| {
        format!(
            "cannot clean readiness directory {}; export stopped",
            directory.display()
        )
    })?;
    check
}

struct JobFiles {
    cleanup_pending: std::cell::Cell<bool>,
    #[cfg(target_os = "macos")]
    publication: PublicationMode,
    #[cfg(target_os = "macos")]
    validated_sidecar: Option<Vec<u8>>,
    #[cfg(target_os = "macos")]
    direct_movie: Option<direct_output::DirectMovieOutput>,
    #[cfg(target_os = "macos")]
    acquired_movie: bool,
    #[cfg(target_os = "macos")]
    movie_completed: bool,
    #[cfg(target_os = "macos")]
    completed_outputs: Option<(
        direct_output::CompletedOutput,
        direct_output::CompletedOutput,
    )>,
    custom_vignette_file: Option<PathBuf>,
    owns_projection_tracks: bool,
    job: Job,
    directory: PathBuf,
    video: PathBuf,
    mux: PathBuf,
    wav: PathBuf,
    sidecar: PathBuf,
    #[cfg(windows)]
    directory_created: Option<std::time::SystemTime>,
    #[cfg(windows)]
    directory_guard: Mutex<Option<fs::File>>,
    #[cfg(unix)]
    directory_node: (u64, u64),
}

impl JobFiles {
    fn create(job: Job, destination: &Path) -> Result<Self> {
        #[cfg(target_os = "macos")]
        let directory =
            Self::allocate_directory(&job, destination, gyroflow_project::owned_job_directory)?;
        #[cfg(not(target_os = "macos"))]
        let directory = owned_directory(destination)?;
        Self::from_directory(job, directory)
    }

    #[cfg(target_os = "macos")]
    fn allocate_directory(
        job: &Job,
        destination: &Path,
        project_directory: impl FnOnce() -> Result<PathBuf>,
    ) -> Result<PathBuf> {
        if job.project().is_some() {
            project_directory()
        } else {
            owned_directory(destination)
        }
    }

    // The caller transfers an exclusively created leaf, never a shared parent.
    fn from_directory(job: Job, directory: PathBuf) -> Result<Self> {
        let metadata = fs::symlink_metadata(&directory).with_context(|| {
            format!(
                "cannot inspect owned export directory; cleanup required at {}",
                directory.display()
            )
        })?;
        ensure!(
            metadata.file_type().is_dir(),
            "owned export directory was replaced: {}",
            directory.display()
        );
        let paths = crate::pipe_cli::pipe_sidecar_paths(&job.source, &directory);
        match paths {
            Ok((wav, sidecar)) => Ok(Self {
                cleanup_pending: std::cell::Cell::new(true),
                #[cfg(target_os = "macos")]
                publication: PublicationMode::ExistingNoReplace,
                #[cfg(target_os = "macos")]
                validated_sidecar: None,
                #[cfg(target_os = "macos")]
                direct_movie: None,
                #[cfg(target_os = "macos")]
                acquired_movie: false,
                #[cfg(target_os = "macos")]
                movie_completed: false,
                #[cfg(target_os = "macos")]
                completed_outputs: None,
                owns_projection_tracks: false,
                custom_vignette_file: None,
                video: if job.project().is_some() {
                    directory
                        .join(job.source.file_name().expect("validated name"))
                        .with_extension("mp4")
                } else {
                    directory.join("video.mov")
                },
                #[cfg(windows)]
                directory_guard: Mutex::new(if job.project().is_some() {
                    Some(gyroflow_project::guard_directory(&directory)?)
                } else {
                    None
                }),
                #[cfg(windows)]
                directory_created: if job.project().is_some() {
                    metadata.created().ok()
                } else {
                    None
                },
                #[cfg(unix)]
                directory_node: {
                    use std::os::unix::fs::MetadataExt;
                    if job.project().is_some() {
                        (metadata.dev(), metadata.ino())
                    } else {
                        (0, 0)
                    }
                },
                mux: directory.join("mux.mov"),
                wav,
                sidecar,
                job,
                directory,
            }),
            Err(e) => {
                let cleanup = (|| -> Result<()> {
                    let current = fs::symlink_metadata(&directory)?;
                    ensure!(current.file_type().is_dir(), "owned directory was replaced");
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::MetadataExt;
                        ensure!(
                            (current.dev(), current.ino()) == (metadata.dev(), metadata.ino()),
                            "owned directory identity changed"
                        );
                    }
                    #[cfg(windows)]
                    ensure!(
                        current.created()? == metadata.created()?,
                        "owned directory identity changed"
                    );
                    // Layout failed before any output was created. Never clear
                    // unexpected entries, even inside this newly allocated leaf.
                    fs::remove_dir(&directory)?;
                    Ok(())
                })();
                if let Err(cleanup) = cleanup {
                    bail!(
                        "{e:#}; cleanup failed; owned directory remains at {}: {cleanup:#}",
                        directory.display()
                    );
                }
                Err(e)
            }
        }
    }
    fn stage_custom_vignette(&mut self, profile: &CustomVignetteProfile) -> Result<()> {
        let path = self.directory.join("custom-vignette.json");
        let mut file = fs::File::create_new(&path).with_context(|| {
            format!(
                "could not stage custom vignette profile at {}",
                path.display()
            )
        })?;
        self.custom_vignette_file = Some(path);
        file.write_all(profile.json_bytes())
            .context("could not write job-owned custom vignette profile")
    }
    fn cleanup(&self) -> Result<()> {
        if self.job.project().is_some() {
            return gyroflow_project::cleanup(self);
        }
        // Consume cleanup ownership before attempting deletion, including on partial failure.
        // A later teardown must not act on a pathname that another process can recreate.
        if !self.cleanup_pending.replace(false) {
            return Ok(());
        }
        fs::remove_dir_all(&self.directory).with_context(|| {
            format!(
                "cleanup failed; owned files remain in {}",
                self.directory.display()
            )
        })
    }
    fn validate(&mut self, encoded_frames: Option<u64>) -> Result<()> {
        #[cfg(target_os = "macos")]
        {
            self.validated_sidecar = None;
        }
        let bytes = fs::read(&self.sidecar).context("producer JSON is missing or unreadable")?;
        let value = serde_json::from_slice(&bytes)?;
        let contract = crate::validate_pipe_sidecar_v4(&value)?;
        ensure!(
            contract.frame_width == self.job.facts.width
                && contract.frame_height == self.job.facts.height
                && contract.cadence == self.job.facts.cadence
                && contract.sample_aspect_ratio == self.job.facts.sample_aspect_ratio
                && contract.display_aspect_ratio == self.job.facts.display_aspect_ratio
                && contract.frame_count == self.job.frames,
            "producer JSON does not match planned video facts/count"
        );
        if let Some(frames) = encoded_frames {
            ensure!(
                frames == self.job.frames,
                "encoder frame count {frames} differs from expected {}",
                self.job.frames
            );
        }
        if self.job.project().is_some() {
            ensure!(
                encoded_frames.is_some(),
                "analysis encoder did not report its completed frame count"
            );
        }
        ensure!(
            contract.audio.present == self.job.has_audio,
            "producer JSON audio presence differs from indexed source"
        );
        if contract.audio.present {
            let audio =
                fs::metadata(&self.wav).context("audio-bearing clip has no finalized WAV")?;
            ensure!(
                audio.is_file() && Some(audio.len()) == contract.audio.byte_len,
                "finalized WAV length contradicts producer JSON"
            );
        } else {
            ensure!(
                fs::symlink_metadata(&self.wav)
                    .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound),
                "silent clip unexpectedly has a WAV sidecar"
            );
        }
        ensure!(
            fs::metadata(self.encoded_path())?.is_file()
                && fs::metadata(self.encoded_path())?.len() > 0,
            "encoder did not produce a video MOV"
        );
        #[cfg(target_os = "macos")]
        if self.publication == PublicationMode::DirectExclusive {
            self.validated_sidecar = Some(bytes);
        }
        Ok(())
    }
    fn encoded_path(&self) -> &Path {
        #[cfg(target_os = "macos")]
        if !self.job.has_audio {
            if let Some(movie) = &self.direct_movie {
                return movie.path();
            }
        }
        &self.video
    }

    fn retained_notice(&self, reason: String) -> String {
        #[cfg(target_os = "macos")]
        if self.acquired_movie && !self.movie_completed {
            return format!(
                "{reason}\nAn incomplete movie may remain: {}",
                self.job.movie_paths().0.display()
            );
        }
        reason
    }

    #[cfg(target_os = "macos")]
    fn acquire_movie(&mut self) -> Result<()> {
        let output = direct_output::DirectMovieOutput::create(self.job.movie_paths().0)?;
        self.acquired_movie = true;
        self.direct_movie = Some(output);
        Ok(())
    }

    fn configure_output(&mut self, command: &mut Command, remux: bool) -> Result<bool> {
        #[cfg(target_os = "macos")]
        if self.publication == PublicationMode::DirectExclusive && (remux || !self.job.has_audio) {
            if self.direct_movie.is_none() {
                self.acquire_movie()?;
            }
            command
                .args([
                    "-progress",
                    "pipe:2",
                    "-nostats",
                    "-f",
                    "mov",
                    "-fd",
                    "1",
                    "fd:",
                ])
                .stdout(
                    self.direct_movie
                        .as_mut()
                        .expect("acquired movie")
                        .ffmpeg_output()?,
                );
            return Ok(false);
        }
        command
            .args(["-progress", "pipe:1", "-nostats"])
            .arg(if remux { &self.mux } else { &self.video })
            .stdout(Stdio::piped());
        Ok(true)
    }

    fn publish(&mut self) -> Result<()> {
        #[cfg(target_os = "macos")]
        if let Some(movie) = self.direct_movie.take() {
            let movie = movie.finish()?;
            self.movie_completed = true;
            let json = (|| {
                let bytes = self
                    .validated_sidecar
                    .take()
                    .context("validated producer JSON is missing")?;
                direct_output::CompletedOutput::write_json(self.job.movie_paths().1, &bytes)
            })()
            .with_context(|| {
                format!(
                    "Movie created, but JSON sidecar failed: {}",
                    self.job.movie_paths().1.display()
                )
            })?;
            movie.verify().with_context(|| {
                format!(
                    "Completed movie verification failed: {}",
                    self.job.movie_paths().0.display()
                )
            })?;
            json.verify().with_context(|| {
                format!(
                    "Completed JSON verification failed: {}",
                    self.job.movie_paths().1.display()
                )
            })?;
            self.completed_outputs = Some((movie, json));
            return Ok(());
        }
        let (final_movie, final_json) = self.job.movie_paths();
        let movie = if self.job.has_audio {
            &self.mux
        } else {
            &self.video
        };
        ensure!(
            fs::metadata(movie)?.is_file() && fs::metadata(movie)?.len() > 0,
            "final movie is missing or empty"
        );
        // Once JSON belongs to this attempt, finish the short publication step
        // even if Cancel arrives. Two links are not an atomic pair. Never remove
        // either final name on failure: a competing writer must not be harmed.
        crate::pipe_cli::publish_movie_no_replace(&self.sidecar, final_json)?;
        crate::pipe_cli::publish_movie_no_replace(movie, final_movie).with_context(|| {
            format!(
                "JSON was published at {}; MOV publication failed, leaving an incomplete pair",
                final_json.display()
            )
        })?;
        Ok(())
    }
}

enum VideoEncoding {
    Prores(ProresEncoder),
    AnalysisHevc,
}

struct RunnerConfig {
    custom_vignette: Option<CustomVignetteProfile>,
    // Keep the verified volume open through job cleanup and final publication.
    _output_marker: Option<PreparedRoot>,
    producer: PathBuf,
    ffmpeg: PathBuf,
    encoder: VideoEncoding,
    project: Option<gyroflow_project::ProjectTools>,
    cancel: Arc<AtomicBool>,
    cwd: PathBuf,
    options: ExportOptions,
    overlap_remux: bool,
}

fn producer_args(
    source: &Path,
    options: ExportOptions,
    custom_vignette: Option<&Path>,
) -> Vec<OsString> {
    let mut args = vec![
        "pipe".into(),
        match options.backend {
            ComputeBackendChoice::Gpu => "--gpu",
            ComputeBackendChoice::Cpu => "--cpu",
        }
        .into(),
        pipe_example::optimizer_profile_flag(options.settings).into(),
        if options.vignette {
            "--with-vig-correction"
        } else {
            "--no-vig-correction"
        }
        .into(),
    ];
    if let Some(profile) = custom_vignette {
        args.push("--custom-vignette-map".into());
        args.push(profile.as_os_str().to_owned());
    }
    // Source is absolute, so even a basename beginning with '-' is literal.
    args.push(source.as_os_str().to_owned());
    args
}

struct VideoSlot {
    files: JobFiles,
    producer: Option<ExportProcess>,
    encoder: Option<ExportProcess>,
    ready: bool,
}

impl VideoSlot {
    fn start(files: JobFiles, config: &RunnerConfig) -> Result<Self> {
        let mut slot = Self {
            files,
            producer: None,
            encoder: None,
            ready: false,
        };
        let started = (|| -> Result<()> {
            if slot.files.job.project().is_none() {
                if let Some(root) = &config._output_marker {
                    root.root.verify()?;
                    #[cfg(target_os = "macos")]
                    {
                        slot.files.publication = root.publication;
                    }
                }
            }
            #[cfg(target_os = "macos")]
            if slot.files.publication == PublicationMode::DirectExclusive
                && !slot.files.job.has_audio
            {
                slot.files.acquire_movie()?;
            }
            // Windows ChildStdout -> Stdio adds a std-owned raw-byte relay.
            // Pass synchronous pipe endpoints directly to the two processes.
            #[cfg(windows)]
            let (reader, writer) = std::io::pipe().context("could not create video pipe")?;
            if let Some(profile) = &config.custom_vignette {
                slot.files.stage_custom_vignette(profile)?;
            }
            let mut command = Command::new(&config.producer);
            configure_process(&mut command);
            command.env_remove("MCRAW4VULKAN_PREPARED_GEOMETRY");
            #[cfg(target_os = "macos")]
            command.env_remove(crate::pipe_cli::MANAGED_SIDECARS_ENV);
            if let Some(evidence) = &slot.files.job.geometry_handoff {
                command.env("MCRAW4VULKAN_PREPARED_GEOMETRY", evidence);
            }
            command
                .args(producer_args(
                    &slot.files.job.source,
                    config.options,
                    slot.files.custom_vignette_file.as_deref(),
                ))
                .current_dir(&slot.files.directory)
                .stdin(Stdio::null())
                .stderr(Stdio::piped());
            #[cfg(target_os = "macos")]
            if slot.files.publication == PublicationMode::DirectExclusive {
                crate::pipe_cli::configure_managed_sidecars(
                    &mut command,
                    &slot.files.job.source,
                    &slot.files.directory,
                )?;
            }
            #[cfg(windows)]
            command.stdout(writer);
            #[cfg(not(windows))]
            command.stdout(Stdio::piped());
            // Resolve existing relative config/home paths before changing only
            // the producer process's CWD. No separate export settings mechanism.
            for key in [
                "HOME",
                "USERPROFILE",
                "XDG_CONFIG_HOME",
                "APPDATA",
                "LOCALAPPDATA",
                "XDG_RUNTIME_DIR",
            ] {
                if let Some(value) = std::env::var_os(key) {
                    command.env(key, absolute(Path::new(&value), &config.cwd));
                }
            }
            let process = command
                .spawn()
                .context("could not start matching PIPE producer")?;
            // Both Commands must release their configured endpoints after spawn:
            // a spare writer prevents EOF; a spare reader conceals a broken pipe.
            drop(command);
            slot.producer = Some(ExportProcess::capture(process, false, false)?);
            #[cfg(not(windows))]
            let reader = slot
                .producer
                .as_mut()
                .expect("captured producer")
                .process
                .stdout
                .take()
                .ok_or_else(|| anyhow!("producer stdout pipe missing"))?;
            let mut command = ffmpeg_command(&config.ffmpeg, &config.producer);
            command
                .args(match (&config.encoder, &slot.files.job.output) {
                    (VideoEncoding::Prores(encoder), JobOutput::Movie { kind, .. }) => {
                        pipe_example::encoder_args_for(&slot.files.job.facts, *encoder, *kind)
                    }
                    (VideoEncoding::AnalysisHevc, JobOutput::Project(_)) => {
                        pipe_example::analysis_hevc_args(
                            &slot.files.job.facts,
                            pipe_example::current_command_target(),
                        )
                    }
                    _ => bail!("export request/encoder mismatch"),
                })
                .stdin(reader)
                .stderr(Stdio::piped());
            let capture_stdout = slot.files.configure_output(&mut command, false)?;
            let process = command.spawn();
            // Command owns its configured stdin handle, including on spawn failure.
            drop(command);
            slot.encoder = Some(ExportProcess::capture(
                process.context("could not start FFmpeg encoder")?,
                capture_stdout,
                true,
            )?);
            Ok(())
        })();
        if let Err(error) = started {
            let notice = slot.files.retained_notice(format!("{error:#}"));
            slot.stop()
                .context(format!("{notice}; partial-start teardown failed"))?;
            slot.files
                .cleanup()
                .context(format!("{notice}; partial-start cleanup failed"))?;
            return Err(error).context(notice);
        }
        Ok(slot)
    }
    fn stop(&mut self) -> Result<()> {
        let mut errors = Vec::new();
        // Kill both before joining readers: encoder and producer can otherwise
        // wait on one another's pipes during partial failure.
        for process in [&mut self.producer, &mut self.encoder]
            .into_iter()
            .flatten()
        {
            if process.status.is_none() {
                match process.process.try_wait() {
                    Ok(Some(s)) => process.status = Some(s),
                    Ok(None) => {
                        if let Err(e) = process.process.kill() {
                            errors.push(e.to_string());
                        }
                    }
                    Err(e) => {
                        errors.push(e.to_string());
                        let _ = process.process.kill();
                    }
                }
            }
        }
        for process in [&mut self.producer, &mut self.encoder]
            .into_iter()
            .flatten()
        {
            if let Err(e) = process.finish(true) {
                errors.push(e.to_string());
            }
        }
        ensure!(
            errors.is_empty(),
            "process teardown failed: {}",
            errors.join("; ")
        );
        Ok(())
    }
    fn poll(&mut self) -> Result<bool> {
        if self.ready {
            return Ok(true);
        }
        let producer = self.producer.as_mut().expect("started producer");
        let encoder = self.encoder.as_mut().expect("started encoder");
        let p = producer.poll()?;
        let e = encoder.poll()?;
        if p.is_some_and(|s| !s.success()) || e.is_some_and(|s| !s.success()) {
            #[cfg(windows)]
            if self.files.job.project().is_some() && p.is_none() && e.is_some_and(|s| !s.success())
            {
                // The exited encoder closed the pipe's only reader. Allow PIPE
                // to unwind on broken pipe and clean its own transaction. The
                // deadline bounds a stuck GPU/hash worker; stop still kills and
                // reaps it. This is exit polling, not a synchronization delay.
                let deadline = Instant::now() + Duration::from_secs(2);
                while Instant::now() < deadline {
                    if producer.poll()?.is_some() {
                        break;
                    }
                    thread::sleep(POLL);
                }
            }
            self.stop()?;
            let detail = anyhow!(
                "video stage failed (producer {p:?}, encoder {e:?})\n{}\n{}",
                self.producer.as_ref().unwrap().diagnostics(),
                self.encoder.as_ref().unwrap().diagnostics()
            );
            if self.files.job.project().is_some() {
                return Err(detail).context(if e.is_some_and(|status| !status.success()) {
                    "The analysis encoder failed."
                } else {
                    "The PIPE video producer failed."
                });
            }
            return Err(detail);
        }
        if p.is_some() && e.is_some() {
            producer.finish(false)?;
            encoder.finish(false)?;
            let frames = lock(&encoder.progress().state).frames;
            self.files.validate(frames)?;
            self.ready = true;
            return Ok(true);
        }
        Ok(false)
    }
    fn encode_fps(&self) -> Option<f64> {
        self.encoder
            .as_ref()
            .and_then(|e| lock(&e.progress().state).fps)
    }
    fn status_text(&self) -> String {
        if self.ready {
            "waiting for finalizer"
        } else {
            "encoding / producer completion"
        }
        .into()
    }
}

struct FinalizerSlot {
    recovery: Option<gyroflow_project::recovery::Recovery>,
    files: JobFiles,
    process: Option<ExportProcess>,
    project: Option<ProjectSettings>,
    started: Instant,
}

impl FinalizerSlot {
    fn start(files: JobFiles, config: &RunnerConfig) -> Result<Self> {
        let settings = files
            .job
            .project()
            .zip(config.project.as_ref())
            .map(|(job, tools)| job.settings(tools));
        let mut slot = Self {
            recovery: None,
            files,
            process: None,
            project: settings,
            started: Instant::now(),
        };
        if let Some(settings) = &slot.project {
            match gyroflow_project::start(&slot.files, settings, config) {
                Ok(process) => slot.process = Some(process),
                Err(error) => {
                    slot.files
                        .cleanup()
                        .context(format!("{error:#}; project startup cleanup failed"))?;
                    return Err(error);
                }
            }
        } else if slot.files.job.has_audio {
            let started = (|| -> Result<ExportProcess> {
                if let Some(root) = &config._output_marker {
                    root.root.verify()?;
                }
                let mut command = ffmpeg_command(&config.ffmpeg, &config.producer);
                command
                    .args(pipe_example::remux_args(
                        &slot.files.job.facts,
                        &slot.files.video,
                        &slot.files.wav,
                    ))
                    .stderr(Stdio::piped());
                let capture_stdout = slot.files.configure_output(&mut command, true)?;
                let process = command.spawn();
                drop(command);
                ExportProcess::capture(
                    process.context("cannot start FFmpeg remux")?,
                    capture_stdout,
                    true,
                )
            })();
            match started {
                Ok(process) => slot.process = Some(process),
                Err(error) => {
                    let notice = slot.files.retained_notice(format!("{error:#}"));
                    slot.files
                        .cleanup()
                        .context(format!("{notice}; remux startup cleanup failed"))?;
                    return Err(error).context(notice);
                }
            }
        }
        Ok(slot)
    }
    fn stop(&mut self) -> Result<()> {
        if let Some(process) = &mut self.process {
            process.finish(true)?;
        }
        Ok(())
    }
    fn poll(&mut self, config: Option<&RunnerConfig>, after_remux: impl FnOnce()) -> Result<bool> {
        if let Some(process) = &mut self.process {
            if self.project.is_some() {
                let duration = self.files.job.frames as f64
                    * self.files.job.facts.cadence.fps_den as f64
                    / self.files.job.facts.cadence.fps_num as f64;
                ensure!(
                    self.started.elapsed().as_secs_f64() <= (duration * 20.0 + 180.0).max(300.0),
                    "Gyroflow preparation watchdog expired"
                );
            }
            let Some(status) = process.poll()? else {
                return Ok(false);
            };
            process.finish(false)?;
            if !status.success() {
                if self.project.is_some() {
                    let diagnostics = gyroflow_project::validation_diagnostics(process);
                    return Err(anyhow!("finalizer failed: {status}\n{diagnostics}"))
                        .context("Gyroflow exited unexpectedly.");
                }
                bail!("finalizer failed: {status}\n{}", process.diagnostics());
            }
        }
        if let Some(settings) = &self.project {
            if let Err(error) =
                gyroflow_project::validate_project(&self.files, settings, self.recovery.as_ref())
            {
                let diagnostics = self
                    .process
                    .as_ref()
                    .map(gyroflow_project::validation_diagnostics)
                    .unwrap_or_default();
                let initial = format!("{error:#}\n{diagnostics}");
                if let Some(config) = config.filter(|_| {
                    self.recovery.is_none()
                        && error.is::<gyroflow_project::NoOffsets>()
                        && diagnostics
                            .lines()
                            .filter(|s| {
                                s.contains("Optical sync: sync point") && s.contains("left out")
                            })
                            .count()
                            >= 3
                }) {
                    match gyroflow_project::recovery::attempt(
                        &mut self.files,
                        settings,
                        config,
                        &initial,
                    ) {
                        Ok((settings, process, recovery)) => {
                            self.project = Some(settings);
                            self.process = Some(process);
                            self.recovery = Some(recovery);
                            return Ok(false);
                        }
                        Err(e) => {
                            let cause = format!("Projection recovery failed — {e}");
                            return Err(e)
                                .context(format!(
                                    "{initial}\n{}",
                                    gyroflow_project::sync_handoff(&self.files)
                                ))
                                .context(cause);
                        }
                    }
                }
                let cause = error.to_string();
                let details = if self.recovery.is_some() {
                    diagnostics
                } else {
                    format!(
                        "{diagnostics}\n{}",
                        gyroflow_project::sync_handoff(&self.files)
                    )
                };
                return Err(error).context(details).context(cause);
            }
            after_remux();
            gyroflow_project::publish(&self.files, || {
                config.is_some_and(|cfg| cfg.cancel.load(Ordering::Relaxed))
            })?;
        } else {
            if let Some(config) = config {
                if let Some(root) = &config._output_marker {
                    root.root.verify()?;
                }
                #[cfg(target_os = "macos")]
                if self.files.publication == PublicationMode::DirectExclusive {
                    ensure!(!config.cancel.load(Ordering::Relaxed), "Export canceled.");
                }
            }
            after_remux();
            self.files.publish()?;
        }
        if self.project.is_none() {
            if let Some(config) = config {
                if let Some(root) = &config._output_marker {
                    root.root.verify()?;
                }
                #[cfg(target_os = "macos")]
                if self.files.publication == PublicationMode::DirectExclusive {
                    ensure!(!config.cancel.load(Ordering::Relaxed), "Export canceled.");
                }
            }
        }
        self.files.cleanup()?;
        #[cfg(target_os = "macos")]
        if let Some((movie, json)) = &self.files.completed_outputs {
            if let Some(config) = config {
                if let Some(root) = &config._output_marker {
                    root.root.verify()?;
                }
                ensure!(!config.cancel.load(Ordering::Relaxed), "Export canceled.");
            }
            movie.verify().with_context(|| {
                format!(
                    "Completed movie verification failed: {}",
                    self.files.job.movie_paths().0.display()
                )
            })?;
            json.verify().with_context(|| {
                format!(
                    "Completed JSON verification failed: {}",
                    self.files.job.movie_paths().1.display()
                )
            })?;
        }
        Ok(true)
    }
}

fn batch_blocker(error: &anyhow::Error) -> bool {
    error
        .chain()
        .filter_map(|e| e.downcast_ref::<std::io::Error>())
        .any(|e| {
            matches!(
                e.kind(),
                std::io::ErrorKind::StorageFull | std::io::ErrorKind::PermissionDenied
            )
        })
        || [
            "cleanup failed",
            "teardown failed",
            "Could not stop",
            "Could not confirm",
            "No space left",
            "not enough space",
            "VK_ERROR_DEVICE_LOST",
            "cannot start FFmpeg",
            "could not start FFmpeg",
            "could not start matching",
        ]
        .iter()
        .any(|s| format!("{error:#}").contains(s))
}

fn creation_outcome(_error: &anyhow::Error, _config: &RunnerConfig, _project: bool) -> Outcome {
    #[cfg(target_os = "macos")]
    if !_project
        && _config
            ._output_marker
            .as_ref()
            .is_some_and(|root| root.publication == PublicationMode::DirectExclusive)
        && _error
            .chain()
            .filter_map(|e| e.downcast_ref::<std::io::Error>())
            .any(|e| e.kind() == std::io::ErrorKind::AlreadyExists)
    {
        return Outcome::Skipped;
    }
    Outcome::Failed
}

fn run_batch(
    request: ExportRequest,
    cancel: Arc<AtomicBool>,
    state: Arc<Mutex<ExportSnapshot>>,
) -> ExportResult {
    let mut result = ExportResult::default();
    let mut pending_rows = Vec::new();
    let setup = (|| -> Result<(RunnerConfig, VecDeque<Job>)> {
        let cwd = std::env::current_dir()?;
        request.output_root.verify()?;
        let destination = request
            .output_root
            .path()
            .join(request.output_kind.directory_name());
        result.snapshot.destination = destination.clone();
        let paths = discover(request.inputs, &cancel)?;
        result.snapshot.total = paths.len();
        ensure!(!paths.is_empty(), "no .mcraw files to export");
        let custom_vignette = request.custom_vignette.filter(|_| request.options.vignette);
        let jobs = plan(
            paths,
            custom_vignette.as_ref(),
            &cwd,
            &destination,
            request.output_kind,
            &mut result,
            &cancel,
        );
        pending_rows = jobs.iter().map(|job| job.row).collect();
        result.snapshot.video = Some("Preparing export and checking FFmpeg".into());
        *lock(&state) = result.snapshot.clone();
        ensure!(!jobs.is_empty(), "no eligible clips to export");
        let producer = producer_path(request.producer)?;
        result.needs_ffmpeg = true;
        let ffmpeg = discover_ffmpeg(request.ffmpeg.as_deref(), &cwd)?;
        let encoder = check_ffmpeg(&ffmpeg, &producer, &cancel)?;
        result.needs_ffmpeg = false;
        result.checked_ffmpeg = Some(ffmpeg.clone());
        ensure!(!cancel.load(Ordering::Relaxed), "Export canceled.");
        let marker = request.output_root.prepare_with(&destination, true)?;
        #[cfg(target_os = "macos")]
        if marker
            .as_ref()
            .is_some_and(|root| root.publication == PublicationMode::DirectExclusive)
        {
            ensure!(
                supports_fd_output(&probe(
                    &ffmpeg,
                    &producer,
                    &["-hide_banner", "-protocols"],
                    &cancel
                )?),
                "This FFmpeg installation cannot export to this drive. Install FFmpeg with file descriptor support."
            );
        }
        Ok((
            RunnerConfig {
                custom_vignette,
                _output_marker: marker,
                producer,
                ffmpeg,
                encoder: VideoEncoding::Prores(encoder),
                project: None,
                cancel: Arc::clone(&cancel),
                cwd,
                options: request.options,
                overlap_remux: true,
            },
            jobs,
        ))
    })();
    let (config, jobs) = match setup {
        Ok(value) => value,
        Err(error) => {
            result.cancellation_requested = cancel.load(Ordering::Relaxed);
            if result.needs_ffmpeg && !result.cancellation_requested {
                tracing::warn!(detail = %truncate_text(&format!("{error:#}"), LOG_LIMIT),
                    "FFmpeg export dependency unavailable");
                result.problem = Some(FFMPEG_PRORES_UNAVAILABLE.into());
            } else {
                result.problem = Some(format!("{error:#}"));
            }
            for row in pending_rows {
                result.record(
                    row,
                    if result.cancellation_requested {
                        Outcome::Canceled
                    } else {
                        Outcome::Skipped
                    },
                    if result.cancellation_requested {
                        "Not exported; batch canceled."
                    } else {
                        "Not exported; preparation did not complete."
                    }
                    .into(),
                );
            }
            result.snapshot.video = None;
            *lock(&state) = result.snapshot.clone();
            return result;
        }
    };
    run_schedule(config, jobs, result, cancel, state)
}

fn run_schedule(
    config: RunnerConfig,
    mut jobs: VecDeque<Job>,
    mut result: ExportResult,
    cancel: Arc<AtomicBool>,
    state: Arc<Mutex<ExportSnapshot>>,
) -> ExportResult {
    let mut video: Option<VideoSlot> = None;
    let mut finalizer: Option<FinalizerSlot> = None;
    loop {
        if cancel.load(Ordering::Relaxed) || result.problem.is_some() {
            break;
        }
        if !result.snapshot.destination.is_dir() {
            result.problem = Some(format!(
                "destination is no longer accessible: {}",
                result.snapshot.destination.display()
            ));
            break;
        }
        if let Some(slot) = &mut finalizer {
            let project_row = slot.files.job.project().map(|_| slot.files.job.row);
            match slot.poll(Some(&config), || {
                // Publication/cleanup still own this slot; the remux stage has ended.
                if let Some(row) = project_row {
                    gyroflow_project::event(
                        &mut result.snapshot,
                        row,
                        gyroflow_project::ProjectStage::Creating,
                    );
                }
                result.snapshot.activity.remuxing = false;
                *lock(&state) = result.snapshot.clone();
            }) {
                Ok(false) => {}
                Ok(true) => {
                    let slot = finalizer.take().unwrap();
                    #[cfg(target_os = "macos")]
                    if slot.files.publication == PublicationMode::DirectExclusive
                        && cancel.load(Ordering::Relaxed)
                    {
                        result.record(
                            slot.files.job.row,
                            Outcome::Canceled,
                            format!(
                                "Export canceled after output completion: {}",
                                slot.files.job.movie_paths().0.display()
                            ),
                        );
                        continue;
                    }
                    let reason = if let Some(project) = slot.files.job.project() {
                        gyroflow_project::event(
                            &mut result.snapshot,
                            slot.files.job.row,
                            gyroflow_project::ProjectStage::Created,
                        );
                        let facts = result.snapshot.rows[slot.files.job.row]
                            .project
                            .as_mut()
                            .expect("admitted project");
                        facts.recovered = slot.recovery.is_some();
                        if let Some(recovery) = &slot.recovery {
                            format!(
                                "{}\n{}\nGyroflow project created: {}",
                                facts.warning(&slot.files.job.source).unwrap(),
                                recovery.description,
                                project.destination.display()
                            )
                        } else {
                            format!(
                                "Gyroflow project created: {}",
                                project.destination.display()
                            )
                        }
                    } else {
                        let (movie, json) = slot.files.job.movie_paths();
                        format!(
                            "MOV and JSON published: {} and {}; temporary files cleaned",
                            movie.display(),
                            json.display()
                        )
                    };
                    result.record(slot.files.job.row, Outcome::Succeeded, reason);
                }
                Err(error) => {
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let mut slot = finalizer.take().unwrap();
                    let teardown = slot.stop().and_then(|()| slot.files.cleanup());
                    result.snapshot.activity.remuxing = slot
                        .process
                        .as_ref()
                        .is_some_and(ExportProcess::stage_active);
                    let mut reason = if let Some(r) = &slot.recovery {
                        format!(
                            "{}\nAutomatic projection recovery failed: {error:#}\n{}",
                            r.initial,
                            gyroflow_project::sync_handoff(&slot.files)
                        )
                    } else {
                        slot.files.retained_notice(format!("{error:#}"))
                    };
                    result.report_project_failure(slot.files.job.row, &error);
                    if let Err(e) = teardown {
                        result.report_teardown_failure(slot.files.job.row);
                        reason.push_str(&format!("; cleanup failed: {e:#}"));
                        result.problem = Some(reason.clone());
                    }
                    if batch_blocker(&error) {
                        result.problem = Some(reason.clone());
                    }
                    result.record(slot.files.job.row, Outcome::Failed, reason);
                }
            }
        }
        if let Some(slot) = &mut video {
            let completion = slot.poll();
            result.update_encoder(slot);
            match completion {
                Ok(_) => {}
                Err(error) => {
                    let mut slot = video.take().unwrap();
                    let teardown = slot.stop().and_then(|()| slot.files.cleanup());
                    result.snapshot.activity.encoding = slot
                        .encoder
                        .as_ref()
                        .is_some_and(ExportProcess::stage_active);
                    result.update_encoder(&slot);
                    let mut reason = slot.files.retained_notice(format!("{error:#}"));
                    result.report_project_failure(slot.files.job.row, &error);
                    if let Err(e) = teardown {
                        result.report_teardown_failure(slot.files.job.row);
                        reason.push_str(&format!("; cleanup failed: {e:#}"));
                        result.problem = Some(reason.clone());
                    }
                    if batch_blocker(&error) {
                        result.problem = Some(reason.clone());
                    }
                    result.record(slot.files.job.row, Outcome::Failed, reason);
                }
            }
        }
        if result.problem.is_some() || cancel.load(Ordering::Relaxed) {
            continue;
        }
        if finalizer.is_none() && video.as_ref().is_some_and(|v| v.ready) {
            let slot = video.take().unwrap();
            let row = slot.files.job.row;
            let project_job = slot.files.job.project().is_some();
            if project_job {
                gyroflow_project::event(
                    &mut result.snapshot,
                    row,
                    gyroflow_project::ProjectStage::Preparing,
                );
                *lock(&state) = result.snapshot.clone();
            }
            match FinalizerSlot::start(slot.files, &config) {
                Ok(slot) => finalizer = Some(slot),
                Err(error) => {
                    let outcome = creation_outcome(&error, &config, project_job);
                    if (!project_job && outcome != Outcome::Skipped) || batch_blocker(&error) {
                        result.problem = Some(format!("{error:#}"));
                    }
                    result.report_project_failure(row, &error);
                    result.record(row, outcome, format!("{error:#}"));
                }
            }
        }
        if video.is_none()
            && result.problem.is_none()
            && (config.overlap_remux || finalizer.is_none())
        {
            if let Some(job) = jobs.pop_front() {
                let row = job.row;
                let project_job = job.project().is_some();
                result.snapshot.rows[row].started = true;
                if job.project().is_some() {
                    gyroflow_project::event(
                        &mut result.snapshot,
                        row,
                        gyroflow_project::ProjectStage::Encoding,
                    );
                    *lock(&state) = result.snapshot.clone();
                }
                match JobFiles::create(job, &result.snapshot.destination)
                    .and_then(|files| VideoSlot::start(files, &config))
                {
                    Ok(slot) => video = Some(slot),
                    Err(error) => {
                        if batch_blocker(&error) {
                            result.problem = Some(format!("{error:#}"));
                        }
                        result.report_project_failure(row, &error);
                        result.record(
                            row,
                            creation_outcome(&error, &config, project_job),
                            format!("{error:#}"),
                        );
                    }
                }
            }
        }
        result
            .snapshot
            .update_activity(video.as_ref(), finalizer.as_ref());
        result.snapshot.video = video.as_ref().map(VideoSlot::status_text);
        result.snapshot.finalizing = finalizer.as_ref().map(|_| "remuxing/finalizing".into());
        *lock(&state) = result.snapshot.clone();
        if video.is_none() && finalizer.is_none() && jobs.is_empty() {
            break;
        }
        thread::sleep(POLL);
    }
    result.cancellation_requested = cancel.load(Ordering::Relaxed);
    if let Some(mut slot) = video {
        let cleanup = slot.stop().and_then(|()| slot.files.cleanup());
        result.snapshot.activity.encoding = slot
            .encoder
            .as_ref()
            .is_some_and(ExportProcess::stage_active);
        result.update_encoder(&slot);
        let outcome = if cleanup.is_ok() {
            Outcome::Canceled
        } else {
            result.report_teardown_failure(slot.files.job.row);
            Outcome::Failed
        };
        let reason = cleanup.err().map(|e| format!("{e:#}")).unwrap_or_else(|| {
            if result.cancellation_requested {
                "Export canceled."
            } else {
                "Export stopped because the batch failed."
            }
            .into()
        });
        result.record(
            slot.files.job.row,
            outcome,
            slot.files.retained_notice(reason),
        );
    }
    if let Some(mut slot) = finalizer {
        let cleanup = slot.stop().and_then(|()| slot.files.cleanup());
        result.snapshot.activity.remuxing = slot
            .process
            .as_ref()
            .is_some_and(ExportProcess::stage_active);
        let outcome = if cleanup.is_ok() {
            Outcome::Canceled
        } else {
            result.report_teardown_failure(slot.files.job.row);
            Outcome::Failed
        };
        let reason = cleanup.err().map(|e| format!("{e:#}")).unwrap_or_else(|| {
            if result.cancellation_requested {
                "Export canceled."
            } else {
                "Export stopped because the batch failed."
            }
            .into()
        });
        result.record(
            slot.files.job.row,
            outcome,
            slot.files.retained_notice(reason),
        );
    }
    for job in jobs {
        result.record(
            job.row,
            Outcome::Canceled,
            if result.cancellation_requested {
                "Not exported; batch canceled."
            } else {
                "Not exported; batch stopped after an error."
            }
            .into(),
        );
    }
    result.snapshot.video = None;
    result.snapshot.finalizing = None;
    *lock(&state) = result.snapshot.clone();
    result
}
