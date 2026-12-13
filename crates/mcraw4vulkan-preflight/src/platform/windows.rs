use crate::{PreflightRequirementStatus, SystemRamSnapshot, VulkanSummary};
#[cfg(target_os = "windows")]
use std::env;
use std::ffi::OsStr;
#[cfg(target_os = "windows")]
use std::path::Path;
use std::path::PathBuf;

#[cfg(target_os = "windows")]
use crate::platform::{PlatformKind, availability_detail, platform_summary};
#[cfg(target_os = "windows")]
use crate::{HardwareSummary, MountBackendKind, PlatformSummary};

#[cfg(target_os = "windows")]
pub(crate) fn collect() -> (PlatformSummary, HardwareSummary) {
    let os_summary = windows_os_summary(env::var("OS").ok().as_deref());
    let cpu_model = parse_processor_identifier(env::var("PROCESSOR_IDENTIFIER").ok().as_deref());
    // Presence of the client library is the preflight availability fact; this
    // probe does not start a projection or take ownership of a mount root.
    let projfs_dll = projected_fs_library_path();
    let (mount_backend_status, mount_backend_detail) = availability_detail(
        projfs_dll.as_deref().is_some_and(Path::exists),
        "ProjectedFSLib.dll is present",
        "ProjectedFSLib.dll was not found",
    );

    (
        platform_summary(
            PlatformKind::Windows,
            os_summary,
            MountBackendKind::WindowsProjFs,
            mount_backend_status,
            mount_backend_detail,
        ),
        HardwareSummary {
            cpu_model,
            gpu_model: None,
        },
    )
}

#[cfg(target_os = "windows")]
pub(crate) fn windows_os_summary(os_env: Option<&str>) -> String {
    match os_env.map(str::trim).filter(|value| !value.is_empty()) {
        Some(value) => format!("Windows {value}"),
        None => "Windows unknown".to_string(),
    }
}

pub(crate) fn parse_processor_identifier(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

#[cfg(target_os = "windows")]
fn projected_fs_library_path() -> Option<PathBuf> {
    let system_root = env::var_os("SystemRoot")?;
    Some(
        PathBuf::from(system_root)
            .join("System32")
            .join("ProjectedFSLib.dll"),
    )
}

pub(crate) fn parse_windows_powershell_memory(input: &str) -> Option<SystemRamSnapshot> {
    let mut lines = input.lines().map(str::trim).filter(|line| !line.is_empty());
    let installed_kib = lines.next()?.parse::<u64>().ok()?;
    let available_kib = lines.next()?.parse::<u64>().ok()?;
    // Win32 reports these values in KiB even though the shared snapshot is bytes.
    Some(SystemRamSnapshot {
        installed_bytes: installed_kib.checked_mul(1024),
        available_bytes: available_kib.checked_mul(1024),
    })
}

pub(crate) fn parse_windows_wmic_memory(input: &str) -> Option<SystemRamSnapshot> {
    let mut installed_bytes = None;
    let mut available_bytes = None;

    for line in input.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        match key.trim() {
            "TotalVisibleMemorySize" => {
                installed_bytes = value.trim().parse::<u64>().ok()?.checked_mul(1024)
            }
            "FreePhysicalMemory" => {
                available_bytes = value.trim().parse::<u64>().ok()?.checked_mul(1024)
            }
            _ => {}
        }
    }

    (installed_bytes.is_some() || available_bytes.is_some()).then_some(SystemRamSnapshot {
        installed_bytes,
        available_bytes,
    })
}

pub(crate) fn probe_windows_vulkan(system_root: Option<&OsStr>) -> VulkanSummary {
    let vulkan_dll = system_root
        .map(|value| PathBuf::from(value.to_os_string()))
        .unwrap_or_else(default_windows_system_root)
        .join("System32")
        .join("vulkan-1.dll");

    if vulkan_dll.exists() {
        VulkanSummary {
            status: PreflightRequirementStatus::Available,
            adapter_name: None,
            detail: format!("{} is present", vulkan_dll.display()),
        }
    } else {
        VulkanSummary {
            status: PreflightRequirementStatus::Missing,
            adapter_name: None,
            detail: format!("{} was not found", vulkan_dll.display()),
        }
    }
}

fn default_windows_system_root() -> PathBuf {
    PathBuf::from(["C:", "Windows"].join("\\"))
}
