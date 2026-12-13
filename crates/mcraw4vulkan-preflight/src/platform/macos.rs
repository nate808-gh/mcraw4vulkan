use crate::{PreflightRequirementStatus, VulkanSummary};
use std::env;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
#[cfg(target_os = "macos")]
use std::process::Command;

#[cfg(target_os = "macos")]
use crate::platform::{PlatformKind, platform_summary};
#[cfg(target_os = "macos")]
use crate::{HardwareSummary, MountBackendKind, PlatformSummary};

#[cfg(target_os = "macos")]
pub(crate) fn collect() -> (PlatformSummary, HardwareSummary) {
    let os_version = command_stdout("sw_vers", &["-productVersion"])
        .and_then(|output| parse_sw_vers_product_version(&output));
    let cpu_model = command_stdout("sysctl", &["-n", "machdep.cpu.brand_string"])
        .and_then(|output| parse_sysctl_value(&output))
        .or_else(|| {
            command_stdout("sysctl", &["-n", "hw.model"])
                .and_then(|output| parse_sysctl_value(&output))
        });
    // Share the mount-side location policy without loading the native library.
    let (mount_backend_status, mount_backend_detail) =
        match mcraw4vulkan_core::macfuse_location::discover() {
            Ok(_) => (
                crate::PreflightRequirementStatus::Available,
                "Verified macFUSE components are present; FSKit activation and mounting are checked only on request"
                    .to_string(),
            ),
            Err(error) => (
                crate::PreflightRequirementStatus::Missing,
                error.to_string(),
            ),
        };

    (
        platform_summary(
            PlatformKind::Macos,
            macos_os_summary(os_version.as_deref()),
            MountBackendKind::MacosMacFuse,
            mount_backend_status,
            mount_backend_detail,
        ),
        HardwareSummary {
            cpu_model,
            gpu_model: None,
        },
    )
}

#[cfg(target_os = "macos")]
pub(crate) fn macos_os_summary(version: Option<&str>) -> String {
    match version.map(str::trim).filter(|value| !value.is_empty()) {
        Some(version) => format!("macOS {version}"),
        None => "macOS unknown".to_string(),
    }
}

pub(crate) fn parse_sw_vers_product_version(input: &str) -> Option<String> {
    parse_first_non_empty_line(input)
}

pub(crate) fn parse_sysctl_value(input: &str) -> Option<String> {
    parse_first_non_empty_line(input)
}

#[cfg(target_os = "macos")]
fn command_stdout(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

fn parse_first_non_empty_line(input: &str) -> Option<String> {
    input
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(str::to_string)
}

pub(crate) fn parse_macos_hw_memsize(input: &str) -> Option<u64> {
    input.trim().parse().ok()
}

pub(crate) fn parse_macos_vm_stat_available(input: &str) -> Option<u64> {
    let page_size = parse_macos_vm_stat_page_size(input)?;
    let mut free_pages = None;
    let mut inactive_pages = None;
    let mut speculative_pages = None;

    for line in input.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        match key.trim() {
            "Pages free" => free_pages = parse_count(value),
            "Pages inactive" => inactive_pages = parse_count(value),
            "Pages speculative" => speculative_pages = parse_count(value),
            _ => {}
        }
    }

    // macOS exposes page classes rather than one available-byte value; the
    // shared fact counts free, inactive, and speculative pages with checked math.
    let pages = free_pages?
        .checked_add(inactive_pages.unwrap_or(0))?
        .checked_add(speculative_pages.unwrap_or(0))?;
    pages.checked_mul(page_size)
}

fn parse_macos_vm_stat_page_size(input: &str) -> Option<u64> {
    let marker = "page size of ";
    let (_, rest) = input.split_once(marker)?;
    parse_count(rest)
}

fn parse_count(value: &str) -> Option<u64> {
    value
        .split_whitespace()
        .next()?
        .trim_end_matches('.')
        .parse()
        .ok()
}

pub(crate) fn probe_macos_package_vulkan(
    package_root: &Path,
    vk_icd_filenames: Option<&OsStr>,
) -> VulkanSummary {
    let required = macos_package_vulkan_paths(package_root);
    let missing = missing_paths(&required);
    let expected_icd = package_root.join("vulkan/icd.d/MoltenVK_icd.json");
    let icd_env_ok =
        vk_icd_filenames.is_some_and(|value| env_path_list_contains_existing(value, &expected_icd));

    if missing.is_empty() && icd_env_ok {
        VulkanSummary {
            status: PreflightRequirementStatus::Available,
            adapter_name: None,
            detail: format!(
                "Package-local Vulkan/MoltenVK files are present under {}",
                package_root.display()
            ),
        }
    } else {
        let mut details = Vec::new();
        if !missing.is_empty() {
            details.push(format!(
                "missing package-local files: {}",
                missing.join(", ")
            ));
        }
        if !icd_env_ok {
            details.push(format!(
                "VK_ICD_FILENAMES does not point to {}",
                expected_icd.display()
            ));
        }
        VulkanSummary {
            status: PreflightRequirementStatus::Missing,
            adapter_name: None,
            detail: details.join("; "),
        }
    }
}

pub(crate) fn package_root_from_exe_path(exe: &Path) -> Option<PathBuf> {
    let bin_dir = exe.parent()?;
    if bin_dir.file_name()? != "bin" {
        return None;
    }
    let root = bin_dir.parent()?;
    (root.join("lib").is_dir() || root.join("vulkan").is_dir()).then(|| root.to_path_buf())
}

pub(crate) fn macos_package_vulkan_paths(package_root: &Path) -> [PathBuf; 4] {
    [
        package_root.join("lib/libvulkan.1.dylib"),
        package_root.join("lib/libvulkan.dylib"),
        package_root.join("lib/libMoltenVK.dylib"),
        package_root.join("vulkan/icd.d/MoltenVK_icd.json"),
    ]
}

fn env_path_list_contains_existing(value: &OsStr, expected: &Path) -> bool {
    env::split_paths(value).any(|path| {
        if path == expected {
            return path.exists();
        }

        let Ok(path_canonical) = path.canonicalize() else {
            return false;
        };
        let Ok(expected_canonical) = expected.canonicalize() else {
            return false;
        };
        path_canonical == expected_canonical
    })
}

fn missing_paths(paths: &[PathBuf]) -> Vec<String> {
    paths
        .iter()
        .filter(|path| !path.exists())
        .map(|path| path.display().to_string())
        .collect()
}
