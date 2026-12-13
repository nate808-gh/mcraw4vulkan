use std::io::IsTerminal;
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow, bail};
use mcraw4vulkan_dngwriter::DngSinkVignetteMode;
use mcraw4vulkan_mcrawcontainer::McrawContainer;

use crate::app_policy::{DngAppBackendPolicy, DngAppPolicy, DngMountPolicy};
use crate::app_runner::run_display_cli;
use crate::display_window::{
    DisplayCliBackend, DisplayCliOverlay, DisplayCliRunConfig, DisplayCliSettings, DisplayCliSound,
    DisplayCliVignette, DisplayCliVsync, DisplayVignetteMap,
};
use crate::measurement_cli::{
    InternalMeasurementCommand, InternalMeasurementConfig, InternalMeasurementFlagState,
    consume_internal_measurement_flag, finalize_internal_measurement,
    is_internal_measurement_option,
};
use crate::pipe_cli::{
    PipeCliBackend, PipeCliOutput, PipeCliRunConfig, PipeCliVignette, run_pipe_cli,
    write_pipe_metadata_json_for_config,
};
use crate::pipe_example::{CommandTarget, current_command_target};

pub struct Cli;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mcraw4VulkanCommand {
    Help,
    Version,
    CreateThumbnails(Option<PathBuf>),
    ClearAllThumbnails,
    Display(DisplayCommand),
    Dng(DngCommand),
    Pipe(PipeCommand),
    PipeHelp,
    SetPipeOutputLocation(PathBuf),
    PipeMetadata(PipeMetadataCommand),
    PipeAction(PipeAction, PipeCommand),
    GyroflowProject(GyroflowProjectCommand),
    Optimizer(OptimizerCommand),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DisplayCommand {
    pub custom_vignette_map: Option<PathBuf>,
    pub input: PathBuf,
    pub backend: ComputeBackendChoice,
    pub vignette: VignetteCorrectionChoice,
    pub vsync: VsyncChoice,
    pub settings: SettingsSourceChoice,
    pub overlay: DisplayOverlayChoice,
    pub with_sound: bool,
    pub(crate) internal_measurement: Option<InternalMeasurementConfig>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DngCommand {
    Mount(DngMountCommand),
    UnmountFile(DngUnmountFileCommand),
    UnmountAll,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DngMountCommand {
    pub custom_vignette_map: Option<PathBuf>,
    pub input: PathBuf,
    pub additional_inputs: Vec<PathBuf>,
    pub backend: ComputeBackendChoice,
    pub vignette: VignetteCorrectionChoice,
    pub settings: SettingsSourceChoice,
    #[cfg(target_os = "macos")]
    pub mountpoint: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DngUnmountFileCommand {
    pub input: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipeCommand {
    pub custom_vignette_map: Option<PathBuf>,
    pub input: PathBuf,
    pub backend: ComputeBackendChoice,
    pub vignette: VignetteCorrectionChoice,
    pub settings: SettingsSourceChoice,
    pub output: PipeOutputChoice,
    pub pipe_output_folder_location: Option<PathBuf>,
    pub(crate) internal_measurement: Option<InternalMeasurementConfig>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GyroflowProjectCommand {
    pub custom_vignette_map: Option<PathBuf>,
    pub vignette: VignetteCorrectionChoice,
    pub input: PathBuf,
    pub folder: bool,
    pub pipe_output_folder_location: Option<PathBuf>,
    pub lens_profile: Option<PathBuf>,
    // Validated decimal text preserves Eq for the existing command model.
    pub rolling_shutter_ms: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipeMetadataCommand {
    pub custom_vignette_map: Option<PathBuf>,
    pub input: PathBuf,
    pub backend: ComputeBackendChoice,
    pub vignette: VignetteCorrectionChoice,
    pub settings: SettingsSourceChoice,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipeAction {
    Example,
    Export,
    ExportFolder,
    ExportProxy,
    ExportProxyFolder,
    Export422,
    Export422Folder,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OptimizerCommand {
    Run { input: PathBuf },
    RestoreDefaults,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeBackendChoice {
    Gpu,
    Cpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VignetteCorrectionChoice {
    NoCorrection,
    WithCorrection,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VsyncChoice {
    Vsync,
    NoVsync,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingsSourceChoice {
    Default,
    Optimized,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisplayOverlayChoice {
    WithOverlay,
    NoOverlay,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PipeOutputChoice {
    StdoutIfPiped,
    File(PathBuf),
}

impl Cli {
    pub fn parse_production_env() -> Result<Mcraw4VulkanCommand> {
        let args = std::env::args_os()
            .skip(1)
            .map(|arg| {
                arg.into_string().map_err(|_| {
                    anyhow!("command arguments must be valid UTF-8; unsupported filename")
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Self::parse_command_from(args)
    }

    pub fn parse_command_from<I, S>(args: I) -> Result<Mcraw4VulkanCommand>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let args: Vec<String> = args.into_iter().map(Into::into).collect();
        let Some((command, rest)) = args.split_first() else {
            bail!("missing command\n\n{}", Self::usage());
        };

        match command.as_str() {
            "-h" | "--help" | "help" => Ok(Mcraw4VulkanCommand::Help),
            "-V" | "--version" if rest.is_empty() => Ok(Mcraw4VulkanCommand::Version),
            "-V" | "--version" => bail!("--version takes no arguments"),
            "--create-thumbnails" => match rest {
                [] => Ok(Mcraw4VulkanCommand::CreateThumbnails(None)),
                [folder] if !folder.is_empty() && !folder.starts_with('-') => Ok(
                    Mcraw4VulkanCommand::CreateThumbnails(Some(PathBuf::from(folder))),
                ),
                _ => bail!("usage: mcraw4vulkan --create-thumbnails [FOLDER]"),
            },
            "--clear-all-thumbnails" if rest.is_empty() => {
                Ok(Mcraw4VulkanCommand::ClearAllThumbnails)
            }
            "--clear-all-thumbnails" => bail!("--clear-all-thumbnails takes no arguments"),
            "display" if is_single_help_arg(rest) => Ok(Mcraw4VulkanCommand::Help),
            "display" => parse_display(rest).map(Mcraw4VulkanCommand::Display),
            "dng" if is_single_help_arg(rest) => Ok(Mcraw4VulkanCommand::Help),
            "dng" => parse_dng(rest).map(Mcraw4VulkanCommand::Dng),
            "pipe" => parse_pipe_command(rest),
            "optimizer" if is_single_help_arg(rest) => Ok(Mcraw4VulkanCommand::Help),
            "optimizer" => parse_optimizer(rest).map(Mcraw4VulkanCommand::Optimizer),
            other if other.starts_with('-') => {
                bail!("unknown option {other:?}\n\n{}", Self::usage())
            }
            other => bail!("unknown command {other:?}\n\n{}", Self::usage()),
        }
    }

    pub fn usage() -> &'static str {
        include_str!("../CLI-HELP.txt").trim_end()
    }

    pub fn pipe_usage() -> &'static str {
        "mcraw4vulkan pipe
  Show this help with --help, -h or help.

ProRes 4444
  mcraw4vulkan pipe --export FILE.mcraw
  mcraw4vulkan pipe --export-folder FOLDER

ProRes 422
  mcraw4vulkan pipe --export-422 FILE.mcraw
  mcraw4vulkan pipe --export-422-folder FOLDER

ProRes Proxy
  mcraw4vulkan pipe --export-proxy FILE.mcraw
  mcraw4vulkan pipe --export-proxy-folder FOLDER

Output location
  mcraw4vulkan pipe --output-location FOLDER
  mcraw4vulkan pipe --output-location FOLDER --export FILE.mcraw

  --output-location saves the parent folder for exports.
  Folder exports read recordings directly inside the input folder.

Gyroflow
  mcraw4vulkan pipe --gyroflow-project --lensprofile LENS.json FILE.mcraw
  mcraw4vulkan pipe --gyroflow-project-folder --lensprofile LENS.json FOLDER
  mcraw4vulkan pipe --gyroflow-project --lensprofile LENS.json --rolling-shutter MS FILE.mcraw
  mcraw4vulkan pipe --gyroflow-project --lensprofile LENS.json --output-location FOLDER FILE.mcraw

  Uses embedded gyro data or a matching .gcsv file. Readout defaults to 0 ms.
  macOS always saves projects to $HOME/mcraw4vulkan/gyroflow_projects.

Vignette correction
  mcraw4vulkan pipe --no-vig-correction --export FILE.mcraw
  mcraw4vulkan pipe --custom-vignette-map PROFILE.json --export FILE.mcraw

  Correction is on by default (--with-vig-correction).
  Turning correction off also disables the custom map.

Direct output
  mcraw4vulkan pipe FILE.mcraw
  mcraw4vulkan pipe --output OUTPUT FILE.mcraw
  mcraw4vulkan pipe --metadata FILE.mcraw
  mcraw4vulkan pipe --pipe-example FILE.mcraw

  Redirect or pipe stdout for raw video (yuv444p12le, BT.2020, Apple Log).
  --metadata prints JSON. --pipe-example prints an FFmpeg command.
  Diagnostics go to stderr.

Decode settings
  mcraw4vulkan pipe --cpu --optimized --export FILE.mcraw

  Movies, raw output, metadata and recipes default to --gpu and --default."
    }
}

pub fn run_from_env_args() -> Result<()> {
    run_production_command(Cli::parse_production_env()?)
}

pub fn run_production_command(command: Mcraw4VulkanCommand) -> Result<()> {
    match command {
        Mcraw4VulkanCommand::CreateThumbnails(folder) => {
            crate::thumbnails::run_create(folder.as_deref())
        }
        Mcraw4VulkanCommand::ClearAllThumbnails => crate::thumbnails::run_clear(),
        Mcraw4VulkanCommand::Version => {
            println!("mcraw4vulkan {}", crate::RELEASE_LABEL);
            Ok(())
        }
        Mcraw4VulkanCommand::Help => {
            println!("{}", Cli::usage());
            Ok(())
        }
        Mcraw4VulkanCommand::Display(command) => {
            if command.internal_measurement.is_some() {
                crate::measurement_cli::run_display_internal_measurement(command)
            } else {
                let effective = effective_settings_for_choice(command.settings);
                warn_if_optimized_state_fallback(&effective);
                run_display_cli(command.into_display_run_config_with_settings(&effective))
            }
        }
        Mcraw4VulkanCommand::Dng(DngCommand::Mount(command)) => {
            let effective = effective_settings_for_choice(command.settings);
            warn_if_optimized_state_fallback(&effective);
            crate::dng_mount::run_dng_mount(
                command.into_dng_mount_run_config_with_settings(&effective)?,
            )
        }
        Mcraw4VulkanCommand::Dng(DngCommand::UnmountFile(command)) => {
            crate::app_runner::run_dng_unmount_file(&command.input)
        }
        Mcraw4VulkanCommand::Dng(DngCommand::UnmountAll) => {
            crate::app_runner::run_dng_unmount_all()
        }
        Mcraw4VulkanCommand::Pipe(command) => {
            if command.internal_measurement.is_some() {
                crate::measurement_cli::run_pipe_internal_measurement(command)
            } else {
                let effective = effective_settings_for_choice(command.settings);
                warn_if_optimized_state_fallback(&effective);
                let output = resolve_pipe_output_for_stdout(
                    &command.output,
                    std::io::stdout().is_terminal(),
                )?;
                run_pipe_cli(command.into_pipe_run_config_with_settings(output, &effective))
            }
        }
        Mcraw4VulkanCommand::PipeHelp => {
            println!("{}", Cli::pipe_usage());
            Ok(())
        }
        Mcraw4VulkanCommand::SetPipeOutputLocation(parent) => {
            let root = crate::playlist_store::select_pipe_output_folder(
                &active_playlist_path()?,
                Some(&parent),
            )?;
            println!("Pipe output folder: {}", root.path().display());
            Ok(())
        }
        Mcraw4VulkanCommand::PipeMetadata(command) => {
            let effective = effective_settings_for_choice(command.settings);
            warn_if_optimized_state_fallback(&effective);
            let config = command.into_pipe_run_config_with_settings(&effective);
            let stdout = std::io::stdout();
            let mut writer = stdout.lock();
            write_pipe_metadata_json_for_config(&config, &mut writer)
        }
        Mcraw4VulkanCommand::PipeAction(action, command) => run_pipe_action(action, command),
        Mcraw4VulkanCommand::GyroflowProject(command) => {
            run_gyroflow_project(command, current_command_target())
        }
        Mcraw4VulkanCommand::Optimizer(command) => run_optimizer_command(command),
    }
}

fn active_playlist_path() -> Result<PathBuf> {
    crate::playlist_store::default_playlist_path()
        .ok_or_else(|| anyhow!("active playlist path unavailable"))
}

fn managed_pipe_output_root(
    selected_parent: Option<&Path>,
) -> Result<crate::movie_export::PipeOutputRoot> {
    use crate::playlist_store;

    let playlist = active_playlist_path()?;
    if let Some(parent) = selected_parent {
        playlist_store::admit_inline_output_folder(&playlist, parent)
    } else {
        playlist_store::load_pipe_output_root(&playlist)
    }
}

fn run_gyroflow_project(command: GyroflowProjectCommand, target: CommandTarget) -> Result<()> {
    use crate::movie_export::gyroflow_project::{self, LensIntent, ProjectRequest, ProjectStage};
    use crate::movie_export::{ExportHandle, ExportInputs, ExportSnapshot};
    use std::sync::{Arc, atomic::AtomicBool};
    let fixed_root = gyroflow_project::fixed_output_root(target);
    if fixed_root.is_some() && command.pipe_output_folder_location.is_some() {
        eprintln!("--output-location does not apply to macOS Gyroflow project output.");
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let token = Arc::clone(&cancel);
    ctrlc::try_set_handler(move || token.store(true, std::sync::atomic::Ordering::Relaxed))?;
    let (lens_intent, inputs) = if command.folder {
        (LensIntent::Batch, ExportInputs::Folder(command.input))
    } else {
        (LensIntent::Manual, ExportInputs::Files(vec![command.input]))
    };
    let mut handle = ExportHandle::start_project(
        ProjectRequest {
            lens_intent,
            inputs,
            lens_profile: command.lens_profile,
            rolling_shutter_ms: command.rolling_shutter_ms.parse()?,
            vignette: command.vignette == VignetteCorrectionChoice::WithCorrection,
            custom_vignette: mcraw4vulkan_vignette::CustomVignetteProfile::admit(
                command.vignette == VignetteCorrectionChoice::WithCorrection,
                command.custom_vignette_map.as_deref(),
            )?,
            output_root: fixed_root.unwrap_or_else(|| {
                managed_pipe_output_root(command.pipe_output_folder_location.as_deref())
            })?,
            producer: crate::movie_export::ProducerLocation::ThisCli,
            settings: SettingsSourceChoice::Default,
            ffmpeg: None,
        },
        cancel,
    )?;
    let mut events = 0;
    let mut print = |snapshot: &ExportSnapshot| {
        for event in snapshot.project_events.get(events..).unwrap_or_default() {
            let stage = match event.stage {
                ProjectStage::Checking => "Checking motion",
                ProjectStage::Encoding => "Encoding input file for Gyroflow",
                ProjectStage::Preparing => "Synchronizing and preparing Gyroflow project",
                ProjectStage::Creating => "Creating Gyroflow project",
                ProjectStage::Created => continue,
            };
            eprintln!("[{}/{}] {stage}", event.row + 1, snapshot.total);
        }
        events = snapshot.project_events.len();
    };
    loop {
        if let Some(result) = handle.poll() {
            print(&result.snapshot);
            for row in &result.snapshot.rows {
                if let (Some(project), Some(outcome)) = (&row.project, row.outcome) {
                    eprintln!(
                        "{}\n{}",
                        row.source.file_name().unwrap_or_default().to_string_lossy(),
                        project.summary(outcome)
                    );
                    if let Some(warning) = project.warning(&row.source) {
                        eprintln!("{warning}");
                    }
                }
            }
            eprintln!("{}", result.snapshot.counts_text());
            if let Some(problem) = &result.problem {
                eprintln!("{problem}");
            }
            if !result.is_success() {
                bail!("Gyroflow project command completed with skipped, failed or canceled files");
            }
            return Ok(());
        }
        print(&handle.snapshot());
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

fn run_pipe_action(action: PipeAction, command: PipeCommand) -> Result<()> {
    use crate::movie_export::{
        ExportHandle, ExportInputs, ExportOptions, ExportOutputKind, ExportRequest,
        ProducerLocation,
    };
    let options = ExportOptions {
        backend: command.backend,
        settings: command.settings,
        vignette: command.vignette == VignetteCorrectionChoice::WithCorrection,
    };
    if action == PipeAction::Example {
        let facts = crate::pipe_example_facts_for_input(&command.input)?;
        let example = crate::pipe_example::build_pipe_example_with_profile(
            &command.input,
            facts,
            options.backend,
            options.settings,
            options.vignette,
            crate::pipe_example::current_command_target(),
            command.custom_vignette_map.as_deref(),
        );
        println!("{}", example.command);
        return Ok(());
    }
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let signal = std::sync::Arc::clone(&cancel);
    ctrlc::try_set_handler(move || signal.store(true, std::sync::atomic::Ordering::Relaxed))
        .map_err(|e| anyhow!("could not register export Ctrl-C handler: {e}"))?;
    let inputs = if matches!(
        action,
        PipeAction::ExportFolder | PipeAction::ExportProxyFolder | PipeAction::Export422Folder
    ) {
        ExportInputs::Folder(command.input)
    } else {
        ExportInputs::Files(vec![command.input])
    };
    let mut handle = ExportHandle::start(
        ExportRequest {
            custom_vignette: mcraw4vulkan_vignette::CustomVignetteProfile::admit(
                options.vignette,
                command.custom_vignette_map.as_deref(),
            )?,
            output_root: managed_pipe_output_root(command.pipe_output_folder_location.as_deref())?,
            output_kind: match action {
                PipeAction::ExportProxy | PipeAction::ExportProxyFolder => {
                    ExportOutputKind::ProResProxy
                }
                PipeAction::Export422 | PipeAction::Export422Folder => ExportOutputKind::ProRes422,
                _ => ExportOutputKind::ProRes4444,
            },
            inputs,
            options,
            producer: ProducerLocation::ThisCli,
            ffmpeg: None,
        },
        cancel,
    )?;
    let mut previous = String::new();
    loop {
        if let Some(result) = handle.poll() {
            for job in &result.jobs {
                eprintln!(
                    "{}: {}: {}",
                    job.outcome.label(),
                    job.source.display(),
                    job.reason
                );
            }
            eprintln!("{}", result.snapshot.status_text());
            if let Some(problem) = &result.problem {
                eprintln!("{problem}");
            }
            if result.is_success() {
                return Ok(());
            }
            if let Some(message) = result.cancellation_message() {
                bail!("{message}");
            }
            bail!("export did not complete successfully");
        }
        let status = handle.snapshot().status_text();
        if status != previous {
            eprintln!("{status}");
            previous = status;
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
}

pub fn run_optimizer_command(command: OptimizerCommand) -> Result<()> {
    if let OptimizerCommand::Run { input } = &command {
        let container = McrawContainer::open_for_display(input)
            .map_err(|error| anyhow!("failed to inspect optimizer input: {error}"))?;
        mcraw4vulkan_optimizer::shellout::validate_optimizer_frame_count(container.frame_count())
            .map_err(anyhow::Error::new)?;
    }

    match command {
        OptimizerCommand::Run { .. } => {
            let config = optimizer_run_config_for_command(command)?;
            mcraw4vulkan_optimizer::run_optimizer(config)
                .map(|_| ())
                .map_err(|error| anyhow!("optimizer shell-out runner failed: {error}"))
        }
        OptimizerCommand::RestoreDefaults => run_optimizer_restore_defaults(),
    }
}

pub fn optimizer_run_config_for_command(
    command: OptimizerCommand,
) -> Result<mcraw4vulkan_optimizer::OptimizerRunConfig> {
    let total_ram_bytes = mcraw4vulkan_preflight::collect_system_ram().installed_bytes;
    optimizer_run_config_for_command_with_total_ram(command, total_ram_bytes)
}

fn optimizer_run_config_for_command_with_total_ram(
    command: OptimizerCommand,
    total_ram_bytes: Option<u64>,
) -> Result<mcraw4vulkan_optimizer::OptimizerRunConfig> {
    let OptimizerCommand::Run { input } = command else {
        bail!("optimizer --restore-defaults does not run measurements");
    };
    let exe = std::env::current_exe()
        .map_err(|error| anyhow!("failed to locate current mcraw4vulkan executable: {error}"))?;
    Ok(mcraw4vulkan_optimizer::OptimizerRunConfig::user_facing(
        input,
        exe,
        total_ram_bytes,
    ))
}

pub fn run_optimizer_restore_defaults() -> Result<()> {
    match mcraw4vulkan_optimizer::restore_optimized_state()
        .map_err(|error| anyhow!("failed to restore built-in defaults: {error}"))?
    {
        mcraw4vulkan_optimizer::RestoreOptimizedStateOutcome::Deleted { path } => {
            println!("removed optimized settings file: {}", path.display());
            println!("built-in defaults are active");
        }
        mcraw4vulkan_optimizer::RestoreOptimizedStateOutcome::Missing { path } => {
            println!("no optimized settings file found at {}", path.display());
            println!("built-in defaults are active");
        }
        mcraw4vulkan_optimizer::RestoreOptimizedStateOutcome::PathUnavailable { error } => {
            println!("optimized settings path is unavailable: {error}");
            println!("built-in defaults are active");
        }
    }
    Ok(())
}

// Raw YUV444P12LE may use stdout only as a byte sink. Refusing terminals keeps
// binary output separate from diagnostics and protects interactive consoles.
fn resolve_pipe_output_for_stdout(
    output: &PipeOutputChoice,
    stdout_is_terminal: bool,
) -> Result<PipeCliOutput> {
    match output {
        PipeOutputChoice::File(path) => Ok(PipeCliOutput::File(path.clone())),
        PipeOutputChoice::StdoutIfPiped if stdout_is_terminal => bail!(
            "refusing to write raw yuv444p12le bytes to a terminal; pass --output FILE or pipe stdout to a file"
        ),
        PipeOutputChoice::StdoutIfPiped => Ok(PipeCliOutput::Stdout),
    }
}

impl DisplayCommand {
    fn into_display_run_config_with_settings(
        self,
        effective: &mcraw4vulkan_optimizer::EffectiveOptimizerSettings,
    ) -> DisplayCliRunConfig {
        DisplayCliRunConfig {
            custom_vignette_map: self.custom_vignette_map.map(DisplayVignetteMap::Path),
            input_path: self.input,
            backend: match self.backend {
                ComputeBackendChoice::Gpu => DisplayCliBackend::Gpu,
                ComputeBackendChoice::Cpu => DisplayCliBackend::Cpu,
            },
            vignette: match self.vignette {
                VignetteCorrectionChoice::NoCorrection => DisplayCliVignette::NoCorrection,
                VignetteCorrectionChoice::WithCorrection => DisplayCliVignette::WithCorrection,
            },
            vsync: match self.vsync {
                VsyncChoice::Vsync => DisplayCliVsync::Vsync,
                VsyncChoice::NoVsync => DisplayCliVsync::NoVsync,
            },
            settings: match self.settings {
                SettingsSourceChoice::Default => DisplayCliSettings::Default,
                SettingsSourceChoice::Optimized => DisplayCliSettings::Optimized,
            },
            overlay: match self.overlay {
                DisplayOverlayChoice::WithOverlay => DisplayCliOverlay::WithOverlay,
                DisplayOverlayChoice::NoOverlay => DisplayCliOverlay::NoOverlay,
            },
            sound: if self.with_sound {
                DisplayCliSound::WithSound
            } else {
                DisplayCliSound::Silent
            },
            payload_feeder_options: effective.payload_profile.payload_feeder_options(),
        }
    }
}

impl DngMountCommand {
    fn input_paths(&self) -> Vec<PathBuf> {
        let mut input_paths = Vec::with_capacity(self.additional_inputs.len() + 1);
        input_paths.push(self.input.clone());
        input_paths.extend(self.additional_inputs.iter().cloned());
        input_paths
    }

    fn into_dng_mount_run_config_with_settings(
        self,
        _effective: &mcraw4vulkan_optimizer::EffectiveOptimizerSettings,
    ) -> Result<crate::dng_mount::DngMountRunConfig> {
        let input_paths = self.input_paths();
        let policy = DngAppPolicy {
            backend: match self.backend {
                ComputeBackendChoice::Gpu => DngAppBackendPolicy::Gpu,
                ComputeBackendChoice::Cpu => DngAppBackendPolicy::Cpu,
            },
            vignette: match self.vignette {
                VignetteCorrectionChoice::NoCorrection => DngSinkVignetteMode::None,
                VignetteCorrectionChoice::WithCorrection => DngSinkVignetteMode::LumaPlane0,
            },
            mount: {
                #[cfg(target_os = "macos")]
                if let Some(path) = self.mountpoint {
                    DngMountPolicy::Explicit(path)
                } else {
                    DngMountPolicy::platform_default()
                }
                #[cfg(not(target_os = "macos"))]
                DngMountPolicy::platform_default()
            },
        };
        let mut config =
            crate::dng_mount::DngMountRunConfig::from_app_policy_inputs(&input_paths, &policy)?;
        config.custom_vignette_map = self.custom_vignette_map;
        Ok(config)
    }
}

impl PipeCommand {
    fn into_pipe_run_config_with_settings(
        self,
        output: PipeCliOutput,
        effective: &mcraw4vulkan_optimizer::EffectiveOptimizerSettings,
    ) -> PipeCliRunConfig {
        PipeCliRunConfig {
            custom_vignette_map: self.custom_vignette_map,
            input_path: self.input,
            backend: match self.backend {
                ComputeBackendChoice::Gpu => PipeCliBackend::Gpu,
                ComputeBackendChoice::Cpu => PipeCliBackend::Cpu,
            },
            vignette: match self.vignette {
                VignetteCorrectionChoice::NoCorrection => PipeCliVignette::NoCorrection,
                VignetteCorrectionChoice::WithCorrection => PipeCliVignette::WithCorrection,
            },
            output,
            payload_feeder_options: effective.payload_profile.payload_feeder_options(),
        }
    }
}

impl PipeMetadataCommand {
    fn into_pipe_run_config_with_settings(
        self,
        effective: &mcraw4vulkan_optimizer::EffectiveOptimizerSettings,
    ) -> PipeCliRunConfig {
        PipeCliRunConfig {
            custom_vignette_map: self.custom_vignette_map,
            input_path: self.input,
            backend: match self.backend {
                ComputeBackendChoice::Gpu => PipeCliBackend::Gpu,
                ComputeBackendChoice::Cpu => PipeCliBackend::Cpu,
            },
            vignette: match self.vignette {
                VignetteCorrectionChoice::NoCorrection => PipeCliVignette::NoCorrection,
                VignetteCorrectionChoice::WithCorrection => PipeCliVignette::WithCorrection,
            },
            output: PipeCliOutput::Stdout,
            payload_feeder_options: effective.payload_profile.payload_feeder_options(),
        }
    }
}

fn parse_display(args: &[String]) -> Result<DisplayCommand> {
    let mut custom_vignette_map = None;
    let mut backend = FlagChoice::new(ComputeBackendChoice::Gpu);
    let mut vignette = FlagChoice::new(VignetteCorrectionChoice::NoCorrection);
    let mut vsync = FlagChoice::new(VsyncChoice::Vsync);
    let mut settings = FlagChoice::new(SettingsSourceChoice::Default);
    let mut overlay = FlagChoice::new(DisplayOverlayChoice::WithOverlay);
    let mut internal_measurement = InternalMeasurementFlagState::default();
    let mut with_sound = false;
    let mut input: Option<PathBuf> = None;

    let mut index = 0usize;
    while index < args.len() {
        if is_internal_measurement_option(args[index].as_str()) {
            index = consume_internal_measurement_flag(args, index, &mut internal_measurement)?;
            index += 1;
            continue;
        }
        match args[index].as_str() {
            "--gpu" => backend.set("--gpu", ComputeBackendChoice::Gpu)?,
            "--cpu" => backend.set("--cpu", ComputeBackendChoice::Cpu)?,
            "--no-vig-correction" => vignette.set(
                "--no-vig-correction",
                VignetteCorrectionChoice::NoCorrection,
            )?,
            "--with-vig-correction" => vignette.set(
                "--with-vig-correction",
                VignetteCorrectionChoice::WithCorrection,
            )?,
            "--custom-vignette-map" => {
                consume_custom_vignette_map(args, &mut index, &mut custom_vignette_map)?;
            }
            "--vsync" => vsync.set("--vsync", VsyncChoice::Vsync)?,
            "--no-vsync" => vsync.set("--no-vsync", VsyncChoice::NoVsync)?,
            "--with-sound" => {
                if with_sound {
                    bail!("--with-sound was supplied more than once");
                }
                with_sound = true;
            }
            "--default" => settings.set("--default", SettingsSourceChoice::Default)?,
            "--optimized" => settings.set("--optimized", SettingsSourceChoice::Optimized)?,
            "--with-overlay" => overlay.set("--with-overlay", DisplayOverlayChoice::WithOverlay)?,
            "--no-overlay" => overlay.set("--no-overlay", DisplayOverlayChoice::NoOverlay)?,
            "--output" => bail!("--output is only valid with pipe"),
            value if value.starts_with("--output=") => {
                let _ = value;
                bail!("--output is only valid with pipe")
            }
            value if value.starts_with('-') => {
                bail!("unknown display option {value:?}")
            }
            value => set_input(&mut input, value, "display")?,
        }
        index += 1;
    }
    let internal_measurement =
        finalize_internal_measurement(InternalMeasurementCommand::Display, internal_measurement)?;
    if internal_measurement.is_some()
        && vignette.value == VignetteCorrectionChoice::WithCorrection
        && custom_vignette_map.is_some()
    {
        bail!("display --internal-measure uses automatic correction when enabled");
    }
    if internal_measurement.is_some() && overlay.flag.is_some() {
        bail!(
            "display --internal-measure uses a no-window runner; overlay flags are not applicable"
        );
    }
    if internal_measurement.is_some() && with_sound {
        bail!("display --with-sound is not supported with --internal-measure");
    }
    if with_sound && vsync.value == VsyncChoice::NoVsync {
        bail!("--with-sound requires Vsync display and cannot be used with --no-vsync");
    }

    Ok(DisplayCommand {
        custom_vignette_map,
        input: required_input(input, "display")?,
        backend: backend.value,
        vignette: vignette.value,
        vsync: vsync.value,
        settings: settings.value,
        overlay: overlay.value,
        with_sound,
        internal_measurement,
    })
}

fn is_single_help_arg(args: &[String]) -> bool {
    matches!(args, [arg] if matches!(arg.as_str(), "-h" | "--help" | "help"))
}

fn parse_dng(args: &[String]) -> Result<DngCommand> {
    if args.first().is_some_and(|value| value == "unmount") {
        return parse_dng_unmount(&args[1..]);
    }

    let mut custom_vignette_map = None;
    let mut backend = FlagChoice::new(ComputeBackendChoice::Gpu);
    let mut vignette = FlagChoice::new(VignetteCorrectionChoice::WithCorrection);
    let mut settings = FlagChoice::new(SettingsSourceChoice::Default);
    let mut input_paths = Vec::<PathBuf>::new();
    #[cfg(target_os = "macos")]
    let mut mountpoint: Option<PathBuf> = None;

    let mut index = 0usize;
    while index < args.len() {
        match args[index].as_str() {
            #[cfg(target_os = "macos")]
            "--mountpoint" => {
                index += 1;
                let path = args
                    .get(index)
                    .ok_or_else(|| anyhow!("--mountpoint requires an absolute path"))?;
                if mountpoint.is_some() || !std::path::Path::new(path).is_absolute() {
                    bail!("--mountpoint requires one absolute path")
                }
                mountpoint = Some(PathBuf::from(path));
            }
            "--custom-vignette-map" => {
                consume_custom_vignette_map(args, &mut index, &mut custom_vignette_map)?
            }
            "export" | "mount" => {
                bail!("dng has no export or mount subcommand; use: mcraw4vulkan dng FILE.mcraw")
            }
            "--gpu" => backend.set("--gpu", ComputeBackendChoice::Gpu)?,
            "--cpu" => backend.set("--cpu", ComputeBackendChoice::Cpu)?,
            "--no-vig-correction" => vignette.set(
                "--no-vig-correction",
                VignetteCorrectionChoice::NoCorrection,
            )?,
            "--with-vig-correction" => vignette.set(
                "--with-vig-correction",
                VignetteCorrectionChoice::WithCorrection,
            )?,
            "--default" => settings.set("--default", SettingsSourceChoice::Default)?,
            "--optimized" => settings.set("--optimized", SettingsSourceChoice::Optimized)?,
            "--vsync" | "--no-vsync" | "--with-sound" => {
                bail!("{} is only valid with display", args[index])
            }
            "--with-overlay" | "--no-overlay" => {
                bail!("{} is only valid with display", args[index])
            }
            "--output" => bail!("--output is only valid with pipe"),
            value if value.starts_with("--output=") => {
                let _ = value;
                bail!("--output is only valid with pipe")
            }
            value if value.starts_with('-') => {
                bail!("unknown dng option {value:?}")
            }
            value => input_paths.push(PathBuf::from(value)),
        }
        index += 1;
    }
    if input_paths.is_empty() {
        bail!("dng requires FILE.mcraw")
    }
    if input_paths.len() > 1 {
        bail!("dng currently accepts one FILE per mount process; start one process per file");
    }
    let input = input_paths.remove(0);

    Ok(DngCommand::Mount(DngMountCommand {
        custom_vignette_map,
        input,
        additional_inputs: input_paths,
        #[cfg(target_os = "macos")]
        mountpoint,
        backend: backend.value,
        vignette: vignette.value,
        settings: settings.value,
    }))
}

fn parse_dng_unmount(args: &[String]) -> Result<DngCommand> {
    for value in args {
        if value.starts_with('-') {
            bail!(
                "dng unmount does not accept mount flags; use: mcraw4vulkan dng unmount FILE.mcraw"
            );
        }
    }

    let [target] = args else {
        if args.is_empty() {
            bail!("dng unmount requires FILE.mcraw or all");
        }
        bail!("dng unmount accepts exactly one target: FILE.mcraw or all");
    };

    if target == "all" {
        Ok(DngCommand::UnmountAll)
    } else {
        Ok(DngCommand::UnmountFile(DngUnmountFileCommand {
            input: PathBuf::from(target),
        }))
    }
}

fn parse_pipe_command(args: &[String]) -> Result<Mcraw4VulkanCommand> {
    if args.len() == 1 && matches!(args[0].as_str(), "-h" | "--help" | "help") {
        return Ok(Mcraw4VulkanCommand::PipeHelp);
    }

    if args.first().is_some_and(|flag| flag == "--output-location") && args.len() <= 2 {
        let parent = pipe_output_location_value(args, 1, None)?;
        return Ok(Mcraw4VulkanCommand::SetPipeOutputLocation(parent));
    }

    if args.iter().take_while(|a| a.as_str() != "--").any(|a| {
        matches!(
            a.as_str(),
            "--gyroflow-project" | "--gyroflow-project-folder"
        )
    }) {
        return parse_gyroflow_project(args).map(Mcraw4VulkanCommand::GyroflowProject);
    }

    let options = args.iter().take_while(|arg| arg.as_str() != "--");
    let actions: Vec<_> = options
        .clone()
        .enumerate()
        .filter_map(|(index, arg)| match arg.as_str() {
            "--pipe-example" => Some((index, PipeAction::Example)),
            "--export" => Some((index, PipeAction::Export)),
            "--export-folder" => Some((index, PipeAction::ExportFolder)),
            "--export-proxy" => Some((index, PipeAction::ExportProxy)),
            "--export-proxy-folder" => Some((index, PipeAction::ExportProxyFolder)),
            "--export-422" => Some((index, PipeAction::Export422)),
            "--export-422-folder" => Some((index, PipeAction::Export422Folder)),
            _ => None,
        })
        .collect();
    if !actions.is_empty() {
        if actions.len() != 1 {
            bail!("PIPE action selectors are mutually exclusive and may appear only once");
        }
        if options.clone().any(|arg| {
            arg == "--metadata"
                || arg == "--output"
                || arg.starts_with("--output=")
                || is_internal_measurement_option(arg)
        }) {
            bail!(
                "PIPE example/export cannot be combined with metadata, raw output, or internal measurements"
            );
        }
        let (index, action) = actions[0];
        let parsed = parse_pipe(args, Some((index, action)))?;
        return Ok(Mcraw4VulkanCommand::PipeAction(action, parsed));
    }
    if options.clone().any(|arg| arg == "--metadata") {
        return parse_pipe_metadata(args).map(Mcraw4VulkanCommand::PipeMetadata);
    }

    parse_pipe(args, None).map(Mcraw4VulkanCommand::Pipe)
}

fn pipe_output_location_value(
    args: &[String],
    index: usize,
    previous: Option<&Path>,
) -> Result<PathBuf> {
    if previous.is_some() {
        bail!("--output-location was supplied more than once");
    }
    let path = next_value(args, index, "--output-location")?;
    if path.is_empty() {
        bail!("--output-location requires a folder");
    }
    Ok(path.into())
}

fn parse_gyroflow_project(args: &[String]) -> Result<GyroflowProjectCommand> {
    let mut pipe_output_folder_location = None;
    let mut vignette = FlagChoice::new(VignetteCorrectionChoice::WithCorrection);
    let mut folder = None;
    let mut profile = None;
    let mut readout = None;
    let mut input = None;
    let mut custom_vignette_map = None;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--custom-vignette-map" => {
                consume_custom_vignette_map(args, &mut index, &mut custom_vignette_map)?;
            }
            "--gyroflow-project" | "--gyroflow-project-folder" => {
                if folder.is_some() {
                    bail!("PIPE action selectors are mutually exclusive and may appear only once");
                }
                folder = Some(args[index] == "--gyroflow-project-folder");
            }
            "--output-location" => {
                index += 1;
                pipe_output_folder_location = Some(pipe_output_location_value(
                    args,
                    index,
                    pipe_output_folder_location.as_deref(),
                )?);
            }
            "--no-vig-correction" => vignette.set(
                "--no-vig-correction",
                VignetteCorrectionChoice::NoCorrection,
            )?,
            "--with-vig-correction" => vignette.set(
                "--with-vig-correction",
                VignetteCorrectionChoice::WithCorrection,
            )?,
            "--lensprofile" => {
                if profile.is_some() {
                    bail!("--lensprofile was supplied more than once");
                }
                index += 1;
                profile = Some(PathBuf::from(next_value(args, index, "--lensprofile")?));
            }
            "--rolling-shutter" => {
                if readout.is_some() {
                    bail!("--rolling-shutter was supplied more than once");
                }
                index += 1;
                let text = next_value(args, index, "--rolling-shutter")?;
                let value: f64 = text.parse().map_err(|_| {
                    anyhow!(
                        "--rolling-shutter requires milliseconds as a finite nonnegative decimal"
                    )
                })?;
                crate::movie_export::gyroflow_project::validate_readout(value)?;
                readout = Some(text.to_owned());
            }
            "--" => {
                for value in &args[index + 1..] {
                    set_input(&mut input, value, "pipe project")?;
                }
                break;
            }
            value if value.starts_with('-') => bail!(
                "unknown Gyroflow project option {value:?}; motion is discovered from the original or its exact sibling .gcsv"
            ),
            value => set_input(&mut input, value, "pipe project")?,
        }
        index += 1;
    }
    Ok(GyroflowProjectCommand {
        input: input.ok_or_else(|| anyhow!("project command requires a source file or folder"))?,
        folder: folder.unwrap_or(false),
        pipe_output_folder_location,
        custom_vignette_map,
        vignette: vignette.value,
        lens_profile: profile,
        rolling_shutter_ms: readout.unwrap_or_else(|| "0".into()),
    })
}

fn parse_pipe_metadata(args: &[String]) -> Result<PipeMetadataCommand> {
    let mut metadata_seen = false;
    let mut backend = FlagChoice::new(ComputeBackendChoice::Gpu);
    let mut vignette = FlagChoice::new(VignetteCorrectionChoice::WithCorrection);
    let mut settings = FlagChoice::new(SettingsSourceChoice::Default);
    let mut input: Option<PathBuf> = None;
    let mut custom_vignette_map = None;
    let mut index = 0usize;
    while index < args.len() {
        if args[index] == "--" {
            for value in &args[index + 1..] {
                set_input(&mut input, value, "pipe --metadata")?;
            }
            break;
        }
        match args[index].as_str() {
            "--custom-vignette-map" => {
                consume_custom_vignette_map(args, &mut index, &mut custom_vignette_map)?;
            }
            "--metadata" => {
                if metadata_seen {
                    bail!("--metadata was supplied more than once");
                }
                metadata_seen = true;
                index += 1;
                if args.get(index).is_some_and(|s| s == "--") {
                    for value in &args[index + 1..] {
                        set_input(&mut input, value, "pipe --metadata")?;
                    }
                    break;
                }
                let path = next_value(args, index, "--metadata")?;
                set_input(&mut input, path, "pipe --metadata")?;
            }
            "-h" | "--help" | "help" => {
                bail!("pipe --help accepts no other arguments")
            }
            "--gpu" => backend.set("--gpu", ComputeBackendChoice::Gpu)?,
            "--cpu" => backend.set("--cpu", ComputeBackendChoice::Cpu)?,
            "--no-vig-correction" => vignette.set(
                "--no-vig-correction",
                VignetteCorrectionChoice::NoCorrection,
            )?,
            "--with-vig-correction" => vignette.set(
                "--with-vig-correction",
                VignetteCorrectionChoice::WithCorrection,
            )?,
            "--default" => settings.set("--default", SettingsSourceChoice::Default)?,
            "--optimized" => settings.set("--optimized", SettingsSourceChoice::Optimized)?,
            "--output" | "--vsync" | "--no-vsync" | "--with-sound" | "--with-overlay"
            | "--no-overlay" => {
                bail!("{} cannot be combined with pipe --metadata", args[index])
            }
            value if value.starts_with("--output=") => {
                let _ = value;
                bail!("--output cannot be combined with pipe --metadata")
            }
            value if value.starts_with('-') => {
                bail!("unknown pipe metadata option {value:?}")
            }
            value => set_input(&mut input, value, "pipe --metadata")?,
        }
        index += 1;
    }

    if !metadata_seen {
        bail!("pipe metadata mode requires --metadata FILE.mcraw");
    }

    Ok(PipeMetadataCommand {
        input: required_input(input, "pipe --metadata")?,
        backend: backend.value,
        custom_vignette_map,
        vignette: vignette.value,
        settings: settings.value,
    })
}

fn parse_pipe(args: &[String], action: Option<(usize, PipeAction)>) -> Result<PipeCommand> {
    let mut pipe_output_folder_location = None;
    let mut backend = FlagChoice::new(ComputeBackendChoice::Gpu);
    let mut vignette = FlagChoice::new(VignetteCorrectionChoice::WithCorrection);
    let mut settings = FlagChoice::new(SettingsSourceChoice::Default);
    let mut output = PipeOutputChoice::StdoutIfPiped;
    let mut output_flag_seen = false;
    let mut internal_measurement = InternalMeasurementFlagState::default();
    let mut input: Option<PathBuf> = None;

    let mut custom_vignette_map = None;
    let mut index = 0usize;
    while index < args.len() {
        if action.is_some_and(|(selector, _)| index == selector) {
            index += 1;
            continue;
        }
        if args[index] == "--" {
            for value in &args[index + 1..] {
                set_input(&mut input, value, "pipe")?;
            }
            break;
        }
        if is_internal_measurement_option(args[index].as_str()) {
            index = consume_internal_measurement_flag(args, index, &mut internal_measurement)?;
            index += 1;
            continue;
        }
        match args[index].as_str() {
            "--custom-vignette-map" => {
                consume_custom_vignette_map(args, &mut index, &mut custom_vignette_map)?;
            }
            "--gpu" => backend.set("--gpu", ComputeBackendChoice::Gpu)?,
            "--cpu" => backend.set("--cpu", ComputeBackendChoice::Cpu)?,
            "--no-vig-correction" => vignette.set(
                "--no-vig-correction",
                VignetteCorrectionChoice::NoCorrection,
            )?,
            "--with-vig-correction" => vignette.set(
                "--with-vig-correction",
                VignetteCorrectionChoice::WithCorrection,
            )?,
            "--default" => settings.set("--default", SettingsSourceChoice::Default)?,
            "--optimized" => settings.set("--optimized", SettingsSourceChoice::Optimized)?,
            "--vsync" | "--no-vsync" | "--with-sound" => {
                bail!("{} is only valid with display", args[index])
            }
            "--with-overlay" | "--no-overlay" => {
                bail!("{} is only valid with display", args[index])
            }
            "--output-location" => {
                if action.is_none_or(|(_, action)| action == PipeAction::Example) {
                    bail!(
                        "--output-location requires a folder on its own or with a managed export"
                    );
                }
                index += 1;
                pipe_output_folder_location = Some(pipe_output_location_value(
                    args,
                    index,
                    pipe_output_folder_location.as_deref(),
                )?);
            }
            "--output" => {
                if output_flag_seen {
                    bail!("--output was supplied more than once");
                }
                output_flag_seen = true;
                index += 1;
                let path = next_value(args, index, "--output")?;
                output = PipeOutputChoice::File(PathBuf::from(path));
            }
            value if value.starts_with("--output=") => {
                if output_flag_seen {
                    bail!("--output was supplied more than once");
                }
                output_flag_seen = true;
                let path = value.trim_start_matches("--output=");
                if path.is_empty() {
                    bail!("--output requires a path");
                }
                output = PipeOutputChoice::File(PathBuf::from(path));
            }
            value if value.starts_with('-') => {
                bail!("unknown pipe option {value:?}")
            }
            value => set_input(&mut input, value, "pipe")?,
        }
        index += 1;
    }
    let internal_measurement =
        finalize_internal_measurement(InternalMeasurementCommand::Pipe, internal_measurement)?;
    if internal_measurement.is_some()
        && vignette.value == VignetteCorrectionChoice::WithCorrection
        && custom_vignette_map.is_some()
    {
        bail!("pipe --internal-measure uses automatic correction when enabled");
    }
    if internal_measurement.is_some() && output_flag_seen {
        bail!(
            "pipe --internal-measure uses internal discard/count output and does not accept --output"
        );
    }

    let input = required_input(input, "pipe")?;
    if let PipeOutputChoice::File(path) = &output {
        if path == &input {
            bail!("pipe --output path must not equal the input path");
        }
    }

    Ok(PipeCommand {
        input,
        backend: backend.value,
        custom_vignette_map,
        vignette: vignette.value,
        settings: settings.value,
        output,
        pipe_output_folder_location,
        internal_measurement,
    })
}

fn parse_optimizer(args: &[String]) -> Result<OptimizerCommand> {
    if args
        .first()
        .is_some_and(|value| value == "--restore-defaults")
    {
        if args.len() == 1 {
            return Ok(OptimizerCommand::RestoreDefaults);
        }
        bail!("optimizer --restore-defaults accepts no FILE.mcraw or extra options");
    }

    let mut input: Option<PathBuf> = None;

    for arg in args {
        match arg.as_str() {
            "--with-overlay" | "--no-overlay" | "--with-sound" => {
                bail!("{arg} is only valid with display")
            }
            value if value.starts_with('-') => {
                bail!("optimizer accepts only FILE.mcraw; unknown option {value:?}")
            }
            value => set_input(&mut input, value, "optimizer")?,
        }
    }

    Ok(OptimizerCommand::Run {
        input: required_input(input, "optimizer")?,
    })
}

#[derive(Debug, Clone, Copy)]
struct FlagChoice<T> {
    value: T,
    flag: Option<&'static str>,
}

impl<T> FlagChoice<T>
where
    T: Copy + PartialEq,
{
    fn new(default: T) -> Self {
        Self {
            value: default,
            flag: None,
        }
    }

    fn set(&mut self, flag: &'static str, value: T) -> Result<()> {
        if let Some(existing) = self.flag {
            if self.value == value {
                bail!("{flag} was supplied more than once");
            }
            bail!("{flag} conflicts with {existing}");
        }

        self.value = value;
        self.flag = Some(flag);
        Ok(())
    }
}

fn set_input(target: &mut Option<PathBuf>, value: &str, command: &str) -> Result<()> {
    if target.is_some() {
        bail!("{command} accepts exactly one input file; extra positional argument {value:?}");
    }
    *target = Some(PathBuf::from(value));
    Ok(())
}

fn required_input(input: Option<PathBuf>, command: &str) -> Result<PathBuf> {
    input.ok_or_else(|| anyhow!("{command} requires FILE.mcraw"))
}

fn consume_custom_vignette_map(
    args: &[String],
    index: &mut usize,
    selected: &mut Option<PathBuf>,
) -> Result<()> {
    if selected.is_some() {
        bail!("--custom-vignette-map was supplied more than once");
    }
    *index += 1;
    *selected = Some(PathBuf::from(next_value(
        args,
        *index,
        "--custom-vignette-map",
    )?));
    Ok(())
}

fn next_value<'a>(args: &'a [String], index: usize, flag: &str) -> Result<&'a str> {
    let Some(value) = args.get(index) else {
        bail!("{flag} requires a path")
    };
    if value.starts_with('-') {
        bail!("{flag} requires a path, got option {value:?}")
    }
    Ok(value)
}

fn effective_settings_for_choice(
    settings: SettingsSourceChoice,
) -> mcraw4vulkan_optimizer::EffectiveOptimizerSettings {
    match settings {
        SettingsSourceChoice::Default => mcraw4vulkan_optimizer::resolve_effective_settings(
            mcraw4vulkan_optimizer::SettingsSourceSelection::Default,
        ),
        SettingsSourceChoice::Optimized => mcraw4vulkan_optimizer::resolve_effective_settings(
            mcraw4vulkan_optimizer::SettingsSourceSelection::Optimized,
        ),
    }
}

fn warn_if_optimized_state_fallback(
    effective: &mcraw4vulkan_optimizer::EffectiveOptimizerSettings,
) {
    if let Some(warning) = effective.warning() {
        eprintln!("warning: {warning}");
    }
}
