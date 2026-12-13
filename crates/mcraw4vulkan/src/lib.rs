pub const RELEASE_LABEL: &str = concat!(env!("CARGO_PKG_VERSION"), " Beta");

pub mod app_policy;
pub mod app_runner;
pub mod cli;
pub(crate) mod direct_yuv12_pipeline;
pub mod display_window;
pub mod dng_mount;
pub mod dng_mount_registry;
pub(crate) mod measurement;
mod measurement_cli;
mod measurement_report;
pub mod movie_export;
mod pipe_cli;
mod pipe_contract;
pub mod pipe_example;
pub mod playlist_store;
pub(crate) mod strict_motioncam_color;
mod thumbnail_frame;
pub mod thumbnails;

pub use app_policy::{DngAppBackendPolicy, DngAppPolicy, DngMountPolicy};
pub use app_runner::{run_display_cli, run_dng_unmount_all, run_dng_unmount_file};
pub use cli::run_from_env_args;
pub use display_window::{
    DisplayCliBackend, DisplayCliRunConfig, DisplayCliSettings, DisplayCliSound,
    DisplayCliVignette, DisplayCliVsync,
};
pub use dng_mount::{DngMountRunConfig, DngUnmountSummary};
pub use mcraw4vulkan_vignette::CustomVignetteProfile;
pub use pipe_cli::{pipe_example_facts_for_input, pipe_example_facts_for_input_with_cancel};
pub use pipe_contract::{
    PIPE_AUDIO_FILE_SUFFIX, PIPE_METADATA_FILE_SUFFIX, PIPE_OUTPUT_STEM_SUFFIX,
    PIPE_PRORES_FILE_SUFFIX, PIPE_PRORES_SIDECAR_SUFFIX, PipeAspectRatio, PipeAudioContractV4,
    PipeContractError, PipeExampleFacts, PipeMovCadence, PipeSidecarV4, validate_pipe_sidecar_v4,
};
