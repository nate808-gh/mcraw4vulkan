use std::ffi::OsString;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child as ProcessHandle, Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use mcraw4vulkan::dng_mount::DngVignetteSnapshot;

use crate::gui_process::configure_gui_process;
use crate::gui_settings::{DecodeMode, OptimizerProfile};

#[cfg(not(target_os = "macos"))]
const EXIT_CLEANUP_TIMEOUT: Duration = Duration::from_secs(3);
const EXIT_CLEANUP_POLL_INTERVAL: Duration = Duration::from_millis(50);
const DNG_PROCESS_OUTPUT_TAIL_LINES: usize = 8;
const DNG_PROCESS_EXIT_DRAIN_TIMEOUT: Duration = Duration::from_millis(50);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DngCliFlags {
    pub decode: DecodeMode,
    pub vignette: bool,
    pub optimizer_profile: OptimizerProfile,
    pub custom_vignette: Option<DngVignetteSnapshot>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DngCommandSpec {
    pub program: PathBuf,
    pub args: Vec<OsString>,
}

impl DngCommandSpec {
    pub fn mount(program: PathBuf, flags: &DngCliFlags, input_path: &Path) -> Self {
        let mut args = Vec::with_capacity(5);
        args.push(OsString::from("dng"));
        args.push(OsString::from(match flags.decode {
            DecodeMode::Gpu => "--gpu",
            DecodeMode::Cpu => "--cpu",
        }));
        args.push(OsString::from(if flags.vignette {
            "--with-vig-correction"
        } else {
            "--no-vig-correction"
        }));
        args.push(OsString::from(flags.optimizer_profile.cli_flag()));
        if let Some(profile) = &flags.custom_vignette {
            args.push(OsString::from("--custom-vignette-map"));
            args.push(profile.path().as_os_str().to_owned());
        }
        args.push(input_path.as_os_str().to_os_string());
        Self { program, args }
    }

    pub fn unmount_file(program: PathBuf, input_path: &Path) -> Self {
        Self {
            program,
            args: vec![
                OsString::from("dng"),
                OsString::from("unmount"),
                input_path.as_os_str().to_os_string(),
            ],
        }
    }

    pub fn unmount_all(program: PathBuf) -> Self {
        Self {
            program,
            args: vec![
                OsString::from("dng"),
                OsString::from("unmount"),
                OsString::from("all"),
            ],
        }
    }

    pub fn spawn_silent(&self) -> Result<ProcessHandle, String> {
        let mut command = Command::new(&self.program);
        configure_gui_process(&mut command);
        command
            .args(&self.args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|error| format!("failed to run {}: {error}", self.program.display()))
    }

    pub fn spawn_capture(&self) -> Result<(ProcessHandle, DngProcessOutputReader), String> {
        let mut command = Command::new(&self.program);
        configure_gui_process(&mut command);
        let mut process = command
            .args(&self.args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| format!("failed to run {}: {error}", self.program.display()))?;
        let stdout = process.stdout.take().ok_or_else(|| {
            format!(
                "failed to capture DNG command stdout from {}",
                self.program.display()
            )
        })?;
        let stderr = process.stderr.take().ok_or_else(|| {
            format!(
                "failed to capture DNG command stderr from {}",
                self.program.display()
            )
        })?;

        Ok((
            process,
            DngProcessOutputReader::from_stdout_stderr(stdout, stderr),
        ))
    }

    pub fn spawn_mount(&self) -> Result<(ProcessHandle, DngProcessOutputReader), String> {
        let mut command = Command::new(&self.program);
        configure_gui_process(&mut command);
        let mut process = command
            .args(&self.args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| format!("failed to run {}: {error}", self.program.display()))?;
        let stderr = process.stderr.take().ok_or_else(|| {
            format!(
                "failed to capture DNG mount output from {}",
                self.program.display()
            )
        })?;

        Ok((process, DngProcessOutputReader::from_stderr(stderr)))
    }
}

pub fn resolve_mcraw4vulkan_binary() -> PathBuf {
    let binary_name = if cfg!(target_os = "windows") {
        "mcraw4vulkan.exe"
    } else {
        "mcraw4vulkan"
    };

    if let Ok(current_exe) = std::env::current_exe() {
        return resolve_mcraw4vulkan_binary_from_current_exe(&current_exe, binary_name);
    }

    PathBuf::from(binary_name)
}

fn resolve_mcraw4vulkan_binary_from_current_exe(current_exe: &Path, binary_name: &str) -> PathBuf {
    if let Some(parent) = current_exe.parent() {
        let sibling = parent.join(binary_name);
        if sibling.is_file() {
            return sibling;
        }
    }

    PathBuf::from(binary_name)
}

// The controller retains mount and transient-action process handles so polling can
// turn process status and captured output into GUI lifecycle events.
#[derive(Debug)]
pub struct DngProcessController {
    mounts: Vec<DngMountProcess>,
    actions: Vec<DngTransientAction>,
}

#[derive(Debug)]
struct DngMountProcess {
    entry_id: u64,
    display_name: String,
    process: ProcessHandle,
    output: DngProcessOutputReader,
    output_tail: Vec<String>,
    pending_custom_vignette: Option<DngVignetteSnapshot>,
    mount_path: Option<PathBuf>,
    active: bool,
    stopping: bool,
}

#[derive(Debug)]
pub struct DngProcessOutputReader {
    lines: mpsc::Receiver<String>,
}

impl DngProcessOutputReader {
    fn from_stderr(stderr: impl Read + Send + 'static) -> Self {
        let (sender, lines) = mpsc::channel();
        spawn_output_reader(stderr, sender);
        Self { lines }
    }

    fn from_stdout_stderr(
        stdout: impl Read + Send + 'static,
        stderr: impl Read + Send + 'static,
    ) -> Self {
        let (sender, lines) = mpsc::channel();
        spawn_output_reader(stdout, sender.clone());
        spawn_output_reader(stderr, sender);
        Self { lines }
    }

    fn drain(&self) -> Vec<String> {
        let mut lines = Vec::new();
        while let Ok(line) = self.lines.try_recv() {
            lines.push(line);
        }
        lines
    }

    fn drain_for(&self, timeout: Duration) -> Vec<String> {
        let deadline = Instant::now() + timeout;
        let mut lines = self.drain();

        loop {
            let now = Instant::now();
            if now >= deadline {
                return lines;
            }
            match self
                .lines
                .recv_timeout(deadline.saturating_duration_since(now))
            {
                Ok(line) => lines.push(line),
                Err(mpsc::RecvTimeoutError::Timeout | mpsc::RecvTimeoutError::Disconnected) => {
                    return lines;
                }
            }
        }
    }
}

fn spawn_output_reader(stream: impl Read + Send + 'static, sender: mpsc::Sender<String>) {
    thread::spawn(move || {
        let reader = BufReader::new(stream);
        for line in reader.lines().map_while(Result::ok) {
            if sender.send(line).is_err() {
                break;
            }
        }
    });
}

#[derive(Debug)]
struct DngTransientAction {
    kind: DngActionKind,
    process: ProcessHandle,
    output: DngProcessOutputReader,
    output_tail: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DngActionKind {
    UnmountFile { entry_id: u64, display_name: String },
    UnmountAll,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DngProcessEvent {
    #[cfg(target_os = "macos")]
    MountFolderRetained { status: String },
    MountCleanupPending {
        entry_id: u64,
        display_name: String,
        status: String,
    },
    MountBecameActive {
        entry_id: u64,
        display_name: String,
        mount_path: Option<PathBuf>,
    },
    MountExited {
        entry_id: u64,
        display_name: String,
        active: bool,
        stopping: bool,
        success: bool,
        status: String,
    },
    ActionExited {
        kind: DngActionKind,
        success: bool,
        status: String,
    },
}

impl Default for DngProcessController {
    fn default() -> Self {
        Self::new()
    }
}

impl DngProcessController {
    pub fn new() -> Self {
        Self {
            mounts: Vec::new(),
            actions: Vec::new(),
        }
    }

    pub fn has_active_work(&self) -> bool {
        !self.mounts.is_empty() || !self.actions.is_empty()
    }

    pub fn has_active_transient_action(&self) -> bool {
        !self.actions.is_empty()
    }

    pub fn has_mount_for_entry(&self, entry_id: u64) -> bool {
        self.mounts.iter().any(|mount| mount.entry_id == entry_id)
    }

    pub fn start_mount(
        &mut self,
        entry_id: u64,
        display_name: String,
        spec: &DngCommandSpec,
        pending_custom_vignette: Option<DngVignetteSnapshot>,
    ) -> Result<(), String> {
        if self.has_mount_for_entry(entry_id) {
            return Err("DNG is already mounted for this row.".to_string());
        }
        let (process, output) = spec.spawn_mount()?;
        self.mounts.push(DngMountProcess {
            entry_id,
            display_name,
            process,
            output,
            output_tail: Vec::new(),
            pending_custom_vignette,
            mount_path: None,
            active: false,
            stopping: false,
        });
        Ok(())
    }

    pub fn start_unmount_file(
        &mut self,
        entry_id: u64,
        display_name: String,
        spec: &DngCommandSpec,
    ) -> Result<(), String> {
        let (process, output) = spec.spawn_capture()?;
        self.actions.push(DngTransientAction {
            kind: DngActionKind::UnmountFile {
                entry_id,
                display_name,
            },
            process,
            output,
            output_tail: Vec::new(),
        });
        self.mark_mount_stopping(entry_id);
        Ok(())
    }

    pub fn start_unmount_all(&mut self, spec: &DngCommandSpec) -> Result<(), String> {
        let (process, output) = spec.spawn_capture()?;
        self.actions.push(DngTransientAction {
            kind: DngActionKind::UnmountAll,
            process,
            output,
            output_tail: Vec::new(),
        });
        for mount in &mut self.mounts {
            mount.stopping = true;
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    pub fn cancel_starting_mounts(&mut self) {
        for mount in self.mounts.iter_mut().filter(|m| !m.active) {
            if mount.process.try_wait().ok().flatten().is_none() {
                // Signal only our retained child. Its CLI cancellation owner
                // stops the entire selection request, including pending fallback.
                let _ = Command::new("/bin/kill")
                    .args(["-INT", &mount.process.id().to_string()])
                    .status();
                mount.stopping = true;
            }
        }
    }

    pub fn mark_mount_stopping(&mut self, entry_id: u64) {
        for mount in &mut self.mounts {
            if mount.entry_id == entry_id {
                mount.stopping = true;
            }
        }
    }

    pub fn poll(&mut self) -> Vec<DngProcessEvent> {
        let mut events = Vec::new();
        #[cfg(target_os = "macos")]
        let mut folder_warnings = Vec::new();

        let mut index = 0;
        while index < self.mounts.len() {
            for line in self.mounts[index].output.drain() {
                if line.starts_with("DNG mount cleanup pending:") {
                    self.mounts[index].stopping = true;
                    events.push(DngProcessEvent::MountCleanupPending {
                        entry_id: self.mounts[index].entry_id,
                        display_name: self.mounts[index].display_name.clone(),
                        status: line.clone(),
                    });
                }
                if let Some(mount_path) = parse_dng_mount_path_from_cli_line(&line) {
                    self.mounts[index].mount_path = Some(mount_path);
                }
                push_output_tail(&mut self.mounts[index].output_tail, line);
            }
            match self.mounts[index].process.try_wait() {
                Ok(None)
                    if !self.mounts[index].active
                        && !self.mounts[index].stopping
                        && self.mounts[index].mount_path.is_some() =>
                {
                    self.mounts[index].active = true;
                    self.mounts[index].pending_custom_vignette = None;
                    events.push(DngProcessEvent::MountBecameActive {
                        entry_id: self.mounts[index].entry_id,
                        display_name: self.mounts[index].display_name.clone(),
                        mount_path: self.mounts[index].mount_path.clone(),
                    });
                    index += 1;
                }
                Ok(None) => {
                    index += 1;
                }
                Ok(Some(status)) => {
                    for line in self.mounts[index]
                        .output
                        .drain_for(DNG_PROCESS_EXIT_DRAIN_TIMEOUT)
                    {
                        push_output_tail(&mut self.mounts[index].output_tail, line);
                    }
                    let mount = self.mounts.remove(index);
                    #[cfg(target_os = "macos")]
                    for line in &mount.output_tail {
                        // Our own completion diagnostic, not a native-error classifier.
                        if line.starts_with("DNG mount folder retained:") {
                            folder_warnings.push(DngProcessEvent::MountFolderRetained {
                                status: line.clone(),
                            });
                        }
                    }
                    let success = status.success();
                    let status = format_process_status(&status.to_string(), &mount.output_tail);
                    events.push(DngProcessEvent::MountExited {
                        entry_id: mount.entry_id,
                        display_name: mount.display_name,
                        active: mount.active,
                        stopping: mount.stopping,
                        success,
                        status,
                    });
                }
                Err(error) => {
                    // A failed observation is not child exit. Keep the owner and
                    // inhibit late readiness/fallback instead of dropping it.
                    if !self.mounts[index].stopping {
                        self.mounts[index].stopping = true;
                        events.push(DngProcessEvent::MountCleanupPending {
                            entry_id: self.mounts[index].entry_id,
                            display_name: self.mounts[index].display_name.clone(),
                            status: error.to_string(),
                        });
                    }
                    index += 1;
                }
            }
        }

        let mut action_index = 0;
        while action_index < self.actions.len() {
            for line in self.actions[action_index].output.drain() {
                push_output_tail(&mut self.actions[action_index].output_tail, line);
            }
            match self.actions[action_index].process.try_wait() {
                Ok(None) => action_index += 1,
                Ok(Some(status)) => {
                    for line in self.actions[action_index]
                        .output
                        .drain_for(DNG_PROCESS_EXIT_DRAIN_TIMEOUT)
                    {
                        push_output_tail(&mut self.actions[action_index].output_tail, line);
                    }
                    let action = self.actions.remove(action_index);
                    let success = status.success();
                    let status = format_process_status(&status.to_string(), &action.output_tail);
                    events.push(DngProcessEvent::ActionExited {
                        kind: action.kind,
                        success,
                        status,
                    });
                }
                Err(error) => {
                    for line in self.actions[action_index]
                        .output
                        .drain_for(DNG_PROCESS_EXIT_DRAIN_TIMEOUT)
                    {
                        push_output_tail(&mut self.actions[action_index].output_tail, line);
                    }
                    let action = self.actions.remove(action_index);
                    let status = format_process_status(&error.to_string(), &action.output_tail);
                    events.push(DngProcessEvent::ActionExited {
                        kind: action.kind,
                        success: false,
                        status,
                    });
                }
            }
        }

        // Folder retention does not make a detached volume mounted/failed.
        // Present warnings after successful unmount summaries from this poll.
        #[cfg(target_os = "macos")]
        events.extend(folder_warnings);
        events
    }

    // Normal macOS Quit drains asynchronously through poll(). Unexpected final
    // teardown must retain its mount owners instead of killing them below live
    // native callbacks. Busy/pending mounts keep the application open for retry.
    pub fn cleanup_on_exit(&mut self, unmount_all: &DngCommandSpec) {
        #[cfg(target_os = "macos")]
        {
            if self.has_active_work() {
                self.cancel_starting_mounts();
                let _ = self.start_unmount_all(unmount_all);
                while self.has_active_work() {
                    let _ = self.poll();
                    thread::sleep(EXIT_CLEANUP_POLL_INTERVAL);
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        self.cleanup_with_process_termination(unmount_all);
    }
    #[cfg(not(target_os = "macos"))]
    fn cleanup_with_process_termination(&mut self, unmount_all: &DngCommandSpec) {
        if let Ok(mut process) = unmount_all.spawn_silent() {
            if !wait_bounded(&mut process, EXIT_CLEANUP_TIMEOUT) {
                let _ = process.kill();
                let _ = process.wait();
            }
        }

        for mount in &mut self.mounts {
            let _ = mount.process.kill();
            let _ = mount.process.wait();
        }
        #[cfg(not(target_os = "macos"))]
        for action in &mut self.actions {
            let _ = action.process.kill();
            let _ = action.process.wait();
        }
        self.mounts.clear();
        self.actions.clear();
    }
}

fn push_output_tail(tail: &mut Vec<String>, line: String) {
    let line = line.trim().to_string();
    if line.is_empty() {
        return;
    }
    tail.push(line);
    if tail.len() > DNG_PROCESS_OUTPUT_TAIL_LINES {
        tail.remove(0);
    }
}

fn format_process_status(status: &str, output_tail: &[String]) -> String {
    if output_tail.is_empty() {
        return status.to_string();
    }

    format!("{status}; CLI output: {}", output_tail.join(" | "))
}

#[cfg(not(target_os = "macos"))]
fn wait_bounded(process: &mut ProcessHandle, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        match process.try_wait() {
            Ok(Some(_)) => return true,
            Ok(None) if Instant::now() >= deadline => return false,
            Ok(None) => thread::sleep(EXIT_CLEANUP_POLL_INTERVAL),
            Err(_) => return true,
        }
    }
}

fn parse_dng_mount_path_from_cli_line(line: &str) -> Option<PathBuf> {
    let (before_suffix, _) = line.split_once("; serving in foreground")?;
    let (_, mount_path) = before_suffix.rsplit_once(" at ")?;
    (!mount_path.is_empty()).then(|| PathBuf::from(mount_path))
}

impl Drop for DngProcessController {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        {
            self.cancel_starting_mounts();
            while self.has_active_work() {
                let _ = self.poll();
                thread::sleep(EXIT_CLEANUP_POLL_INTERVAL);
            }
        }
        #[cfg(not(target_os = "macos"))]
        for mount in &mut self.mounts {
            let _ = mount.process.kill();
            let _ = mount.process.wait();
        }
        #[cfg(not(target_os = "macos"))]
        for action in &mut self.actions {
            let _ = action.process.kill();
            let _ = action.process.wait();
        }
    }
}
