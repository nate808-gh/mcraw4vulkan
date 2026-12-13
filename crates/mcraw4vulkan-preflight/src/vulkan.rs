#[cfg(target_os = "linux")]
use crate::platform::linux::probe_linux_vulkan;
#[cfg(target_os = "macos")]
use crate::platform::macos::{package_root_from_exe_path, probe_macos_package_vulkan};
#[cfg(target_os = "macos")]
use crate::platform::unix_paths::{absolute_path, candidate_paths};
#[cfg(target_os = "windows")]
use crate::platform::windows::probe_windows_vulkan;
use std::env;
#[cfg(target_os = "macos")]
use std::{ffi::OsStr, path::PathBuf};

use crate::{PreflightRequirementStatus, VulkanSummary};

pub(crate) fn probe_vulkan(enabled: bool) -> VulkanSummary {
    if !enabled {
        // Disabled is Unknown rather than Missing because no availability fact
        // was collected.
        return VulkanSummary {
            status: PreflightRequirementStatus::Unknown,
            adapter_name: None,
            detail: "Vulkan probe disabled".to_string(),
        };
    }

    // Platform probes establish loader/runtime discoverability without creating a
    // window or a graphics device.
    probe_platform_vulkan()
}

#[cfg(target_os = "macos")]
fn probe_platform_vulkan() -> VulkanSummary {
    if let Some(package_root) = env::current_exe()
        .ok()
        .and_then(|exe| package_root_from_exe_path(&exe))
    {
        return probe_macos_package_vulkan(
            &package_root,
            env::var_os("VK_ICD_FILENAMES").as_deref(),
        );
    }

    probe_macos_developer_vulkan(
        env::var_os("VK_ICD_FILENAMES").as_deref(),
        env::var_os("VULKAN_SDK").as_deref(),
        env::var_os("DYLD_LIBRARY_PATH").as_deref(),
    )
}

#[cfg(target_os = "linux")]
fn probe_platform_vulkan() -> VulkanSummary {
    probe_linux_vulkan(
        env::var_os("VULKAN_SDK").as_deref(),
        env::var_os("LD_LIBRARY_PATH").as_deref(),
    )
}

#[cfg(target_os = "windows")]
fn probe_platform_vulkan() -> VulkanSummary {
    probe_windows_vulkan(env::var_os("SystemRoot").as_deref())
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
fn probe_platform_vulkan() -> VulkanSummary {
    VulkanSummary {
        status: PreflightRequirementStatus::Missing,
        adapter_name: None,
        detail: "No headless Vulkan library check is implemented for this platform".to_string(),
    }
}

#[cfg(target_os = "macos")]
fn probe_macos_developer_vulkan(
    vk_icd_filenames: Option<&OsStr>,
    vulkan_sdk: Option<&OsStr>,
    dyld_library_path: Option<&OsStr>,
) -> VulkanSummary {
    let loader_paths = candidate_paths(
        &[
            absolute_path(&["usr", "local", "lib", "libvulkan.1.dylib"]),
            absolute_path(&["usr", "local", "lib", "libvulkan.dylib"]),
            absolute_path(&["opt", "homebrew", "lib", "libvulkan.1.dylib"]),
            absolute_path(&["opt", "homebrew", "lib", "libvulkan.dylib"]),
        ],
        dyld_library_path,
        &["libvulkan.1.dylib", "libvulkan.dylib"],
    );
    let molten_paths = candidate_paths(
        &[
            absolute_path(&["usr", "local", "lib", "libMoltenVK.dylib"]),
            absolute_path(&["opt", "homebrew", "lib", "libMoltenVK.dylib"]),
        ],
        dyld_library_path,
        &["libMoltenVK.dylib"],
    );
    let sdk_paths = vulkan_sdk
        .map(|value| PathBuf::from(value.to_os_string()))
        .into_iter()
        .flat_map(|root| {
            [
                root.join("lib/libvulkan.1.dylib"),
                root.join("macOS/lib/libvulkan.1.dylib"),
                root.join("lib/libvulkan.dylib"),
                root.join("macOS/lib/libvulkan.dylib"),
                root.join("lib/libMoltenVK.dylib"),
                root.join("macOS/lib/libMoltenVK.dylib"),
                root.join("share/vulkan/icd.d/MoltenVK_icd.json"),
                root.join("macOS/share/vulkan/icd.d/MoltenVK_icd.json"),
            ]
        })
        .collect::<Vec<_>>();
    let icd_exists = vk_icd_filenames.is_some_and(env_path_list_has_existing);
    let sdk_available = sdk_paths.iter().any(|path| path.exists());
    let loader_available = loader_paths.iter().any(|path| path.exists()) || sdk_available;
    let molten_available =
        molten_paths.iter().any(|path| path.exists()) || icd_exists || sdk_available;

    if loader_available && molten_available {
        VulkanSummary {
            status: PreflightRequirementStatus::Available,
            adapter_name: None,
            detail: "Vulkan/MoltenVK runtime files are discoverable without creating a window"
                .to_string(),
        }
    } else {
        VulkanSummary {
            status: PreflightRequirementStatus::Missing,
            adapter_name: None,
            detail: "Vulkan/MoltenVK runtime files were not found in package, environment, VULKAN_SDK, or standard developer locations".to_string(),
        }
    }
}

#[cfg(target_os = "macos")]
fn env_path_list_has_existing(value: &OsStr) -> bool {
    env::split_paths(value).any(|path| path.exists())
}
