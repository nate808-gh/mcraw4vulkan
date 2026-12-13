use super::unix_paths::{absolute_path, candidate_paths};
use crate::{PreflightRequirementStatus, SystemRamSnapshot, VulkanSummary};
use std::env;
use std::ffi::OsStr;
#[cfg(target_os = "linux")]
use std::fs;
use std::path::{Path, PathBuf};

#[cfg(target_os = "linux")]
use crate::platform::{PlatformKind, availability_detail, path_value, platform_summary};
#[cfg(target_os = "linux")]
use crate::{HardwareSummary, MountBackendKind, PlatformSummary};

#[cfg(target_os = "linux")]
pub(crate) fn collect() -> (PlatformSummary, HardwareSummary) {
    let os_release = fs::read_to_string(absolute_path(&["etc", "os-release"])).ok();
    let kernel_release =
        fs::read_to_string(absolute_path(&["proc", "sys", "kernel", "osrelease"])).ok();
    let cpuinfo = fs::read_to_string(absolute_path(&["proc", "cpuinfo"])).ok();
    let device_tree_model =
        fs::read_to_string(absolute_path(&["proc", "device-tree", "model"])).ok();
    let filesystems = fs::read_to_string(absolute_path(&["proc", "filesystems"])).ok();

    let os_summary = linux_os_summary(os_release.as_deref(), kernel_release.as_deref());
    let cpu_model = parse_cpuinfo_model(cpuinfo.as_deref().unwrap_or(""))
        .or_else(|| parse_device_tree_model(device_tree_model.as_deref().unwrap_or("")));
    let (mount_backend_status, mount_backend_detail) = linux_fuse3_status(
        absolute_path(&["dev", "fuse"]).as_path(),
        filesystems.as_deref(),
        path_value().as_deref(),
    );

    (
        platform_summary(
            PlatformKind::Linux,
            os_summary,
            MountBackendKind::LinuxFuse3,
            mount_backend_status,
            mount_backend_detail,
        ),
        HardwareSummary {
            cpu_model,
            gpu_model: None,
        },
    )
}

#[cfg(target_os = "linux")]
pub(crate) fn linux_os_summary(os_release: Option<&str>, kernel_release: Option<&str>) -> String {
    let pretty_name = os_release
        .and_then(parse_os_release_pretty_name)
        .unwrap_or_else(|| "Linux".to_string());
    match kernel_release
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        Some(kernel) => format!("{pretty_name} kernel {kernel}"),
        None => pretty_name,
    }
}

pub(crate) fn parse_os_release_pretty_name(input: &str) -> Option<String> {
    for line in input.lines() {
        let Some(value) = line.strip_prefix("PRETTY_NAME=") else {
            continue;
        };
        return parse_os_release_value(value);
    }
    None
}

pub(crate) fn parse_cpuinfo_model(input: &str) -> Option<String> {
    for key in ["model name", "Hardware", "Processor", "Model"] {
        for line in input.lines() {
            let Some((line_key, value)) = line.split_once(':') else {
                continue;
            };
            if line_key.trim() == key {
                let value = value.trim();
                if !value.is_empty() {
                    return Some(value.to_string());
                }
            }
        }
    }
    None
}

#[cfg(target_os = "linux")]
pub(crate) fn parse_device_tree_model(input: &str) -> Option<String> {
    let value = input.trim_matches(char::from(0)).trim();
    (!value.is_empty()).then(|| value.to_string())
}

pub(crate) fn parse_proc_filesystems_has_fuse(input: &str) -> bool {
    input.lines().any(|line| {
        let name = line.split_whitespace().last().unwrap_or("");
        matches!(name, "fuse" | "fuseblk")
    })
}

#[cfg(target_os = "linux")]
fn linux_fuse3_status(
    dev_fuse: &Path,
    filesystems: Option<&str>,
    path_value: Option<&str>,
) -> (PreflightRequirementStatus, String) {
    let dev_fuse_exists = dev_fuse.exists();
    // Failure to read the kernel filesystem list is not proof that support is
    // absent, but the FUSE device and an executable fusermount3 remain required.
    let proc_lists_fuse = filesystems.is_none_or(parse_proc_filesystems_has_fuse);
    let common_paths = [
        absolute_path(&["bin", "fusermount3"]),
        absolute_path(&["usr", "bin", "fusermount3"]),
        absolute_path(&["usr", "local", "bin", "fusermount3"]),
    ];
    let common_path_refs = common_paths
        .iter()
        .map(PathBuf::as_path)
        .collect::<Vec<_>>();
    let fusermount3 = find_executable_in_path_list("fusermount3", path_value, &common_path_refs);
    let available = dev_fuse_exists && proc_lists_fuse && fusermount3.is_some();

    availability_detail(
        available,
        "Linux FUSE3 appears available through the FUSE device and fusermount3",
        "Linux FUSE3 requires the FUSE device, kernel FUSE support, and fusermount3",
    )
}

fn parse_os_release_value(value: &str) -> Option<String> {
    let value = value.trim();
    if value.is_empty() {
        return None;
    }
    let value = if value.starts_with('"') && value.ends_with('"') && value.len() >= 2 {
        &value[1..value.len() - 1]
    } else {
        value
    };
    let value = value.to_string();
    (!value.trim().is_empty()).then_some(value)
}

fn find_executable_in_path_list(
    program: &str,
    path_value: Option<&str>,
    extra_paths: &[&Path],
) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(path_value) = path_value {
        candidates.extend(env::split_paths(path_value).map(|dir| dir.join(program)));
    }
    candidates.extend(extra_paths.iter().map(|path| path.to_path_buf()));

    candidates
        .into_iter()
        .find(|candidate| is_executable_file(candidate))
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(metadata) = path.metadata() else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    executable_metadata(&metadata)
}

#[cfg(unix)]
fn executable_metadata(metadata: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::PermissionsExt;

    metadata.permissions().mode() & 0o111 != 0
}

pub(crate) fn parse_linux_meminfo(input: &str) -> SystemRamSnapshot {
    let mut installed_bytes = None;
    let mut available_bytes = None;
    let mut free_bytes = None;

    for line in input.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        match key.trim() {
            "MemTotal" => installed_bytes = parse_meminfo_value_bytes(value),
            "MemAvailable" => available_bytes = parse_meminfo_value_bytes(value),
            "MemFree" => free_bytes = parse_meminfo_value_bytes(value),
            _ => {}
        }
    }

    SystemRamSnapshot {
        installed_bytes,
        available_bytes: available_bytes.or(free_bytes),
    }
}

fn parse_meminfo_value_bytes(value: &str) -> Option<u64> {
    let mut parts = value.split_whitespace();
    let amount = parts.next()?.parse::<u64>().ok()?;
    match parts.next().unwrap_or("kB") {
        "kB" | "KB" | "kb" | "KiB" => amount.checked_mul(1024),
        "B" | "bytes" => Some(amount),
        _ => None,
    }
}

pub(crate) fn probe_linux_vulkan(
    vulkan_sdk: Option<&OsStr>,
    ld_library_path: Option<&OsStr>,
) -> VulkanSummary {
    let sdk_paths = vulkan_sdk
        .map(|value| PathBuf::from(value.to_os_string()))
        .into_iter()
        .flat_map(|root| {
            [
                root.join("lib/libvulkan.so.1"),
                root.join("lib64/libvulkan.so.1"),
            ]
        })
        .collect::<Vec<_>>();
    let candidates = candidate_paths(
        &[
            absolute_path(&["usr", "lib", "libvulkan.so.1"]),
            absolute_path(&["usr", "lib64", "libvulkan.so.1"]),
            absolute_path(&["usr", "lib", "x86_64-linux-gnu", "libvulkan.so.1"]),
            absolute_path(&["usr", "local", "lib", "libvulkan.so.1"]),
        ],
        ld_library_path,
        &["libvulkan.so.1"],
    );
    let available = candidates.iter().any(|path| path.exists())
        || sdk_paths.iter().any(|path| path.exists())
        || ldconfig_lists_library("libvulkan.so.1");

    if available {
        VulkanSummary {
            status: PreflightRequirementStatus::Available,
            adapter_name: None,
            detail: "Vulkan loader library is discoverable without creating a window".to_string(),
        }
    } else {
        VulkanSummary {
            status: PreflightRequirementStatus::Missing,
            adapter_name: None,
            detail: "libvulkan.so.1 was not found".to_string(),
        }
    }
}

fn ldconfig_lists_library(library_name: &str) -> bool {
    std::process::Command::new("ldconfig")
        .arg("-p")
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| {
            String::from_utf8_lossy(&output.stdout)
                .lines()
                .any(|line| line.contains(library_name))
        })
        .unwrap_or(false)
}
