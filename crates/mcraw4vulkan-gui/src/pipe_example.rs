use crate::gui_settings::{DecodeMode, OptimizerProfile};
pub use mcraw4vulkan::pipe_example::*;
use std::path::Path;

pub fn export_options(
    mode: DecodeMode,
    profile: OptimizerProfile,
    vignette: bool,
) -> mcraw4vulkan::movie_export::ExportOptions {
    mcraw4vulkan::movie_export::ExportOptions {
        backend: match mode {
            DecodeMode::Gpu => mcraw4vulkan::cli::ComputeBackendChoice::Gpu,
            DecodeMode::Cpu => mcraw4vulkan::cli::ComputeBackendChoice::Cpu,
        },
        settings: export_settings(profile),
        vignette,
    }
}

pub fn export_settings(profile: OptimizerProfile) -> mcraw4vulkan::cli::SettingsSourceChoice {
    match profile {
        OptimizerProfile::Default => mcraw4vulkan::cli::SettingsSourceChoice::Default,
        OptimizerProfile::Optimized => mcraw4vulkan::cli::SettingsSourceChoice::Optimized,
    }
}

// The existing example-facts preparation owns its bounded header scan off the UI thread.
pub struct PendingPipeExample {
    pub source: std::path::PathBuf,
    receiver: std::sync::mpsc::Receiver<PipeExamplePanel>,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl PendingPipeExample {
    pub fn start(
        source: std::path::PathBuf,
        mode: DecodeMode,
        profile: OptimizerProfile,
        vignette: bool,
        custom_map: Option<std::path::PathBuf>,
    ) -> Self {
        let (sender, receiver) = std::sync::mpsc::channel();
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let token = cancel.clone();
        let path = source.clone();
        let options = export_options(mode, profile, vignette);
        std::thread::spawn(move || {
            let facts = mcraw4vulkan::pipe_example_facts_for_input_with_cancel(&path, || {
                token.load(std::sync::atomic::Ordering::Relaxed)
            });
            let panel = example_panel(&path, options, custom_map.as_deref(), facts);
            let _ = sender.send(panel);
        });
        Self {
            source,
            receiver,
            cancel,
        }
    }

    pub fn poll(&self) -> Option<PipeExamplePanel> {
        match self.receiver.try_recv() {
            Ok(panel) => Some(panel),
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => Some(PipeExamplePanel::Error(
                "PIPE example preparation stopped.".into(),
            )),
        }
    }
}
impl Drop for PendingPipeExample {
    fn drop(&mut self) {
        self.cancel
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

pub(crate) fn example_panel(
    input: &Path,
    options: mcraw4vulkan::movie_export::ExportOptions,
    custom_map: Option<&Path>,
    facts: Result<mcraw4vulkan::PipeExampleFacts, impl std::fmt::Display>,
) -> PipeExamplePanel {
    match facts {
        Ok(facts) => PipeExamplePanel::Example(build_pipe_example_with_profile(
            input,
            facts,
            options.backend,
            options.settings,
            options.vignette,
            current_command_target(),
            custom_map,
        )),
        Err(error) => {
            PipeExamplePanel::Error(format!("Could not read PIPE example facts: {error}"))
        }
    }
}
