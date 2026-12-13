#[cfg(target_os = "linux")]
use crate::platform::linux::parse_linux_meminfo;
#[cfg(target_os = "macos")]
use crate::platform::macos::{parse_macos_hw_memsize, parse_macos_vm_stat_available};
#[cfg(target_os = "windows")]
use crate::platform::windows::{parse_windows_powershell_memory, parse_windows_wmic_memory};
#[cfg(any(target_os = "macos", target_os = "windows"))]
use crate::process_control::configure_preflight_process;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SystemRamSnapshot {
    // Both facts use bytes. None preserves probe unavailability and is never
    // collapsed into a zero-capacity measurement.
    pub installed_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
}

impl SystemRamSnapshot {
    pub fn unknown() -> Self {
        Self {
            installed_bytes: None,
            available_bytes: None,
        }
    }
}

pub fn collect_system_ram() -> SystemRamSnapshot {
    collect_system_ram_platform()
}

pub fn format_system_ram_line(snapshot: &SystemRamSnapshot) -> String {
    format!(
        "Installed RAM {} | Available RAM {}",
        format_ram_value(snapshot.installed_bytes),
        format_ram_value(snapshot.available_bytes)
    )
}

fn format_ram_value(bytes: Option<u64>) -> String {
    match bytes {
        Some(bytes) => format!("{} GB", bytes_to_rounded_gb(bytes)),
        None => "unknown".to_string(),
    }
}

fn bytes_to_rounded_gb(bytes: u64) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    bytes.saturating_add(GIB / 2) / GIB
}

#[cfg(target_os = "linux")]
fn collect_system_ram_platform() -> SystemRamSnapshot {
    std::fs::read_to_string(crate::platform::unix_paths::absolute_path(&[
        "proc", "meminfo",
    ]))
    .ok()
    .map(|input| parse_linux_meminfo(&input))
    .unwrap_or_else(SystemRamSnapshot::unknown)
}

#[cfg(target_os = "macos")]
fn collect_system_ram_platform() -> SystemRamSnapshot {
    let installed_bytes = command_stdout("sysctl", &["-n", "hw.memsize"])
        .and_then(|output| parse_macos_hw_memsize(&output));
    let available_bytes =
        command_stdout("vm_stat", &[]).and_then(|output| parse_macos_vm_stat_available(&output));

    SystemRamSnapshot {
        installed_bytes,
        available_bytes,
    }
}

#[cfg(target_os = "windows")]
fn collect_system_ram_platform() -> SystemRamSnapshot {
    collect_windows_powershell_ram()
        .or_else(collect_windows_wmic_ram)
        .unwrap_or_else(SystemRamSnapshot::unknown)
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
fn collect_system_ram_platform() -> SystemRamSnapshot {
    SystemRamSnapshot::unknown()
}

#[cfg(any(target_os = "macos", target_os = "windows"))]
fn command_stdout(program: &str, args: &[&str]) -> Option<String> {
    let mut command = std::process::Command::new(program);
    configure_preflight_process(&mut command);
    let output = command.args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

#[cfg(target_os = "windows")]
fn collect_windows_powershell_ram() -> Option<SystemRamSnapshot> {
    command_stdout(
        "powershell.exe",
        &[
            "-NoProfile",
            "-Command",
            "$os=Get-CimInstance Win32_OperatingSystem; Write-Output $os.TotalVisibleMemorySize; Write-Output $os.FreePhysicalMemory",
        ],
    )
    .and_then(|output| parse_windows_powershell_memory(&output))
}

#[cfg(target_os = "windows")]
fn collect_windows_wmic_ram() -> Option<SystemRamSnapshot> {
    let value_arg = format!("{}Value", char::from(47));
    command_stdout(
        "wmic",
        &[
            "OS",
            "get",
            "TotalVisibleMemorySize,FreePhysicalMemory",
            value_arg.as_str(),
        ],
    )
    .and_then(|output| parse_windows_wmic_memory(&output))
}
