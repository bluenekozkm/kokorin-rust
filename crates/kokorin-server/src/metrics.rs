//! Best-effort Linux telemetry for `GET /api/metrics`.
//!
//! Reads amdgpu sysfs/procfs counters directly — no external metric daemon,
//! no GPU dispatch, pure file reads:
//! - `gpu_busy_percent` + `mem_info_vram_used` from
//!   `<sys>/class/drm/card*/device/` (the card exposing BOTH is preferred,
//!   i.e. the amdgpu; render-only nodes carry no vram file).
//! - `temp1_input` (milli-°C) and `power1_average` (µW) from the hwmon
//!   directory whose `device` link resolves to the same device as the
//!   chosen GPU card.
//! - `ram_used_bytes` from `/proc/meminfo` (`MemTotal - MemAvailable`).
//!
//! Every field is `Option`: a missing sensor or an unreadable counter yields
//! `None`. This is TELEMETRY, not configuration — `None` ("sensor absent")
//! is the correct answer here, not a silent fallback of config values.
//!
//! Testability: both roots are injectable — production uses
//! [`read_system_metrics_default`] (`/sys` + `/proc/meminfo`); tests pass
//! fixture directories.

use std::path::Path;

use crate::models::MetricsResponse;

/// Default sysfs root (Linux).
pub const DEFAULT_SYSFS_ROOT: &str = "/sys";
/// Default procfs meminfo path (Linux).
pub const DEFAULT_MEMINFO_PATH: &str = "/proc/meminfo";

/// Reads all metrics from the default Linux locations.
pub fn read_system_metrics_default() -> MetricsResponse {
    read_system_metrics(
        Path::new(DEFAULT_SYSFS_ROOT),
        Path::new(DEFAULT_MEMINFO_PATH),
    )
}

/// Reads metrics with injectable sysfs/meminfo roots.
///
/// Never panics and never returns an error: individual counters that cannot
/// be read are simply `None` in the response.
pub fn read_system_metrics(sysfs_root: &Path, meminfo_path: &Path) -> MetricsResponse {
    let gpu = read_gpu_metrics(sysfs_root);
    MetricsResponse {
        gpu_busy_percent: gpu.as_ref().and_then(|g| g.busy_percent),
        vram_used_bytes: gpu.as_ref().and_then(|g| g.vram_used_bytes),
        ram_used_bytes: read_ram_used_bytes(meminfo_path),
        temperature_c: gpu.as_ref().and_then(|g| g.temperature_c),
        power_w: gpu.as_ref().and_then(|g| g.power_w),
    }
}

/// GPU counters gathered from one card plus its matching hwmon.
#[derive(Debug, Default, Clone, Copy)]
struct GpuMetrics {
    busy_percent: Option<u32>,
    vram_used_bytes: Option<u64>,
    temperature_c: Option<f32>,
    power_w: Option<f32>,
}

/// Picks the amdgpu card and reads its counters.
///
/// Card selection: prefer the card exposing BOTH `gpu_busy_percent` and
/// `mem_info_vram_used` (that is the amdgpu); fall back to the first card
/// with a busy counter when no card has both. `read_dir` order is
/// unspecified, so the preference must not depend on it.
fn read_gpu_metrics(sysfs_root: &Path) -> Option<GpuMetrics> {
    let drm_root = sysfs_root.join("class").join("drm");
    let mut best: Option<(usize, GpuMetrics)> = None; // (score, metrics)
    for entry in std::fs::read_dir(&drm_root).ok()?.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        // Real nodes are `cardN`; connector nodes look like `card0-eDP-1`
        // (rejected by the all-digits check below); everything else
        // (`renderD128`, `version`, ...) is skipped.
        let Some(suffix) = name.strip_prefix("card") else {
            continue;
        };
        if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let device = entry.path().join("device");
        let busy_percent = read_u32_trimmed(&device.join("gpu_busy_percent"));
        let vram_used_bytes = read_u64_trimmed(&device.join("mem_info_vram_used"));
        if busy_percent.is_none() && vram_used_bytes.is_none() {
            continue;
        }
        let score = usize::from(busy_percent.is_some()) + usize::from(vram_used_bytes.is_some());
        if best
            .as_ref()
            .is_none_or(|(best_score, _)| score > *best_score)
        {
            let mut metrics = GpuMetrics {
                busy_percent,
                vram_used_bytes,
                temperature_c: None,
                power_w: None,
            };
            let (temperature_c, power_w) = read_matching_hwmon(sysfs_root, &device);
            metrics.temperature_c = temperature_c;
            metrics.power_w = power_w;
            best = Some((score, metrics));
            if score == 2 {
                break; // amdgpu found — no better candidate exists.
            }
        }
    }
    best.map(|(_, metrics)| metrics)
}

/// Reads `temp1_input` and `power1_average` from the hwmon directory whose
/// `device` symlink resolves to the same device directory as `card_device`.
fn read_matching_hwmon(sysfs_root: &Path, card_device: &Path) -> (Option<f32>, Option<f32>) {
    let card_target = std::fs::canonicalize(card_device).ok();
    let hwmon_root = sysfs_root.join("class").join("hwmon");
    let Some(card_target) = card_target else {
        return (None, None);
    };
    let Ok(entries) = std::fs::read_dir(&hwmon_root) else {
        return (None, None);
    };
    for entry in entries.flatten() {
        let dir = entry.path();
        let matches = std::fs::canonicalize(dir.join("device"))
            .ok()
            .is_some_and(|target| target == card_target);
        if !matches {
            continue;
        }
        // Milli-°C → °C, µW → W; the unit scale is part of the hwmon ABI.
        let temperature_c =
            read_u64_trimmed(&dir.join("temp1_input")).map(|milli| milli as f32 / 1000.0);
        let power_w =
            read_u64_trimmed(&dir.join("power1_average")).map(|micro| micro as f32 / 1_000_000.0);
        return (temperature_c, power_w);
    }
    (None, None)
}

/// `(MemTotal - MemAvailable) * 1024` from a `/proc/meminfo`-format file
/// (values are in kB).
fn read_ram_used_bytes(meminfo_path: &Path) -> Option<u64> {
    let contents = std::fs::read_to_string(meminfo_path).ok()?;
    let field = |name: &str| -> Option<u64> {
        contents.lines().find_map(|line| {
            let mut parts = line.split_whitespace();
            match parts.next() {
                Some(field) if field == format!("{name}:") => parts.next()?.parse().ok(),
                _ => None,
            }
        })
    };
    let total_kb = field("MemTotal")?;
    let available_kb = field("MemAvailable")?;
    Some(total_kb.saturating_sub(available_kb) * 1024)
}

/// Reads a whole small sysfs counter file and parses it as `u32`.
fn read_u32_trimmed(path: &Path) -> Option<u32> {
    let text = std::fs::read_to_string(path).ok()?;
    text.trim().parse().ok()
}

/// Reads a whole small sysfs counter file and parses it as `u64`.
fn read_u64_trimmed(path: &Path) -> Option<u64> {
    let text = std::fs::read_to_string(path).ok()?;
    text.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// Builds a fixture sysfs tree:
    /// `card0` = amdgpu-like (busy + vram + matching hwmon),
    /// `card1` = busy-only node (must lose against card0 regardless of
    /// directory iteration order).
    fn fixture_sysfs(root: &Path) {
        let card0 = root.join("class/drm/card0/device");
        std::fs::create_dir_all(&card0).unwrap();
        std::fs::write(card0.join("gpu_busy_percent"), "37\n").unwrap();
        std::fs::write(card0.join("mem_info_vram_used"), "123456789\n").unwrap();

        let card1 = root.join("class/drm/card1/device");
        std::fs::create_dir_all(&card1).unwrap();
        std::fs::write(card1.join("gpu_busy_percent"), "99\n").unwrap();

        let hwmon0 = root.join("class/hwmon/hwmon0");
        std::fs::create_dir_all(&hwmon0).unwrap();
        std::fs::write(hwmon0.join("temp1_input"), "42500\n").unwrap();
        std::fs::write(hwmon0.join("power1_average"), "150000000\n").unwrap();
        std::os::unix::fs::symlink(&card0, hwmon0.join("device")).unwrap();

        // An hwmon that belongs to nobody must be ignored.
        let hwmon1 = root.join("class/hwmon/hwmon1");
        std::fs::create_dir_all(&hwmon1).unwrap();
        std::fs::write(hwmon1.join("temp1_input"), "99000\n").unwrap();
    }

    fn fixture_meminfo(root: &Path, total_kb: u64, available_kb: u64) -> PathBuf {
        let path = root.join("meminfo");
        std::fs::write(
            &path,
            format!(
                "MemTotal:       {total_kb} kB\n\
                 MemFree:         123456 kB\n\
                 MemAvailable:   {available_kb} kB\n\
                 Buffers:          12345 kB\n"
            ),
        )
        .unwrap();
        path
    }

    #[test]
    fn full_fixture_reads_all_counters() {
        let sysfs = tempfile::tempdir().unwrap();
        fixture_sysfs(sysfs.path());

        let metrics = read_system_metrics(sysfs.path(), Path::new("/nonexistent/meminfo"));
        // card0 (busy AND vram) wins over card1 (busy only).
        assert_eq!(metrics.gpu_busy_percent, Some(37));
        assert_eq!(metrics.vram_used_bytes, Some(123456789));
        // Matching hwmon: 42500 m°C and 150000000 µW; hwmon1 is ignored.
        assert_eq!(metrics.temperature_c, Some(42.5));
        assert_eq!(metrics.power_w, Some(150.0));
        // Meminfo missing → None, everything else still populated.
        assert_eq!(metrics.ram_used_bytes, None);
    }

    #[test]
    fn ram_used_is_total_minus_available_times_1024() {
        let dir = tempfile::tempdir().unwrap();
        let meminfo = fixture_meminfo(dir.path(), 16_000_000, 4_000_000);
        let metrics = read_system_metrics(Path::new("/nonexistent"), &meminfo);
        assert_eq!(
            metrics.ram_used_bytes,
            Some((16_000_000 - 4_000_000) * 1024)
        );
        assert_eq!(metrics.gpu_busy_percent, None);
        assert_eq!(metrics.vram_used_bytes, None);
    }

    #[test]
    fn missing_sensors_yield_none() {
        let empty = tempfile::tempdir().unwrap();
        let metrics = read_system_metrics(empty.path(), empty.path().join("nope").as_path());
        assert_eq!(metrics.gpu_busy_percent, None);
        assert_eq!(metrics.vram_used_bytes, None);
        assert_eq!(metrics.ram_used_bytes, None);
        assert_eq!(metrics.temperature_c, None);
        assert_eq!(metrics.power_w, None);
    }

    #[test]
    fn garbage_counter_values_yield_none() {
        let root = tempfile::tempdir().unwrap();
        let device = root.path().join("class/drm/card7/device");
        std::fs::create_dir_all(&device).unwrap();
        std::fs::write(device.join("gpu_busy_percent"), "not-a-number").unwrap();
        std::fs::write(device.join("mem_info_vram_used"), "").unwrap();

        let metrics = read_system_metrics(root.path(), Path::new("/nonexistent"));
        assert_eq!(metrics.gpu_busy_percent, None);
        assert_eq!(metrics.vram_used_bytes, None);
    }

    #[test]
    fn busy_only_card_is_used_when_no_amdgpu_exists() {
        let root = tempfile::tempdir().unwrap();
        let device = root.path().join("class/drm/card2/device");
        std::fs::create_dir_all(&device).unwrap();
        std::fs::write(device.join("gpu_busy_percent"), "12\n").unwrap();

        let metrics = read_system_metrics(root.path(), Path::new("/nonexistent"));
        assert_eq!(metrics.gpu_busy_percent, Some(12));
        assert_eq!(metrics.vram_used_bytes, None);
    }
}
