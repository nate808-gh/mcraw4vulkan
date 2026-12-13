use crate::{HardwareSummary, MountBackendKind, PlatformSummary, PreflightRequirementStatus};

#[cfg(target_os = "linux")]
pub(crate) mod linux;
#[cfg(target_os = "macos")]
pub(crate) mod macos;
#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
pub(crate) mod unsupported;
#[cfg(target_os = "windows")]
pub(crate) mod windows;

#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(crate) mod unix_paths;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlatformKind {
    Linux,
    Macos,
    Windows,
    Unsupported,
}

pub(crate) fn collect_platform_summary() -> (PlatformSummary, HardwareSummary) {
    #[cfg(target_os = "linux")]
    {
        linux::collect()
    }
    #[cfg(target_os = "macos")]
    {
        macos::collect()
    }
    #[cfg(target_os = "windows")]
    {
        windows::collect()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        unsupported::collect()
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn path_value() -> Option<String> {
    std::env::var_os("PATH").map(|value| value.to_string_lossy().into_owned())
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) fn availability_detail(
    available: bool,
    available_detail: &str,
    missing_detail: &str,
) -> (PreflightRequirementStatus, String) {
    if available {
        (
            PreflightRequirementStatus::Available,
            available_detail.to_string(),
        )
    } else {
        (
            PreflightRequirementStatus::Missing,
            missing_detail.to_string(),
        )
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
pub(crate) fn unknown_hardware() -> HardwareSummary {
    HardwareSummary {
        cpu_model: None,
        gpu_model: None,
    }
}

pub(crate) fn platform_summary(
    kind: PlatformKind,
    os_summary: String,
    mount_backend: MountBackendKind,
    mount_backend_status: PreflightRequirementStatus,
    mount_backend_detail: String,
) -> PlatformSummary {
    PlatformSummary {
        kind,
        os_summary,
        mount_backend,
        mount_backend_status,
        mount_backend_detail,
    }
}
