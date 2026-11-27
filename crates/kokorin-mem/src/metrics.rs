//! Host-RAM and GPU memory readers with injectable roots so tests run on
//! fixture directories instead of the live host.
//!
//! `MemAvailable` from `/proc/meminfo` is the only signal the RAM gates
//! trust — RSS and pool sizes are explicitly not used.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Default root for [`read_meminfo`].
pub const MEMINFO_PATH: &str = "/proc/meminfo";
/// Default root for [`find_amdgpu_card`].
pub const DRM_CLASS_PATH: &str = "/sys/class/drm";
/// AMD vendor id, as spelled in sysfs `device/vendor`.
pub const AMD_VENDOR_ID: &str = "0x1002";

const KIB: f64 = 1024.0;
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemInfo {
    pub total_gib: f64,
    pub available_gib: f64,
    pub cached_gib: f64,
}

/// Parse `/proc/meminfo`-style content (values in kB). Missing keys
/// default to 0.0.
pub fn read_meminfo(path: &Path) -> io::Result<MemInfo> {
    let text = fs::read_to_string(path)?;
    let mut total = 0.0;
    let mut available = 0.0;
    let mut cached = 0.0;
    for line in text.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let Some(first) = rest.split_whitespace().next() else {
            continue;
        };
        let Ok(kib) = first.parse::<f64>() else {
            continue;
        };
        let gib = kib * KIB / GIB;
        match key {
            "MemTotal" => total = gib,
            "MemAvailable" => available = gib,
            "Cached" => cached = gib,
            _ => {}
        }
    }
    Ok(MemInfo {
        total_gib: total,
        available_gib: available,
        cached_gib: cached,
    })
}

/// First AMD render card under a `/sys/class/drm`-style root: entries
/// named `card<digit>…` whose `device/vendor` is AMD and that expose
/// `device/gpu_busy_percent` (mirrors `metrics.find_amdgpu_card`).
pub fn find_amdgpu_card(drm_class: &Path) -> Option<PathBuf> {
    let mut cards: Vec<PathBuf> = fs::read_dir(drm_class)
        .ok()?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| {
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                return false;
            };
            let digits = name.strip_prefix("card").unwrap_or("");
            !digits.is_empty() && digits.chars().next().is_some_and(|c| c.is_ascii_digit())
        })
        .collect();
    cards.sort();
    cards.into_iter().find(|card| is_amd_render_card(card))
}

fn is_amd_render_card(card: &Path) -> bool {
    let device = card.join("device");
    let Ok(vendor) = fs::read_to_string(device.join("vendor")) else {
        return false;
    };
    if vendor.trim().to_ascii_lowercase() != AMD_VENDOR_ID {
        return false;
    }
    device.join("gpu_busy_percent").is_file()
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CardMetrics {
    pub vram_used_gib: f64,
    pub vram_total_gib: f64,
    pub vram_pct: f64,
    pub gpu_busy_pct: u32,
    pub temp_c: Option<f64>,
    pub power_w: Option<f64>,
}

/// Read one AMD card's metrics relative to its `card*` sysfs directory
/// (mirrors `metrics.read_card`): `device/mem_info_vram_*` (bytes),
/// `device/gpu_busy_percent`, and the first hwmon `temp1_input` /
/// `power1_average`-or-`power1_input` (milli-units).
pub fn read_card(card: &Path) -> io::Result<CardMetrics> {
    let device = card.join("device");
    let vram_used = read_number(&device.join("mem_info_vram_used"))?;
    let vram_total = read_number(&device.join("mem_info_vram_total"))?;
    let gpu_busy = read_number(&device.join("gpu_busy_percent"))?;

    let vram_used_gib = vram_used as f64 / GIB;
    let vram_total_gib = vram_total as f64 / GIB;
    Ok(CardMetrics {
        vram_used_gib,
        vram_total_gib,
        vram_pct: if vram_total > 0 {
            100.0 * vram_used_gib / vram_total_gib
        } else {
            0.0
        },
        gpu_busy_pct: gpu_busy as u32,
        temp_c: read_first_hwmon(&device, "temp1_input").map(|milli| milli as f64 / 1000.0),
        power_w: read_first_hwmon(&device, "power1_average")
            .or_else(|| read_first_hwmon(&device, "power1_input"))
            .map(|micro| micro as f64 / 1_000_000.0),
    })
}

fn read_number(path: &Path) -> io::Result<u64> {
    let text = fs::read_to_string(path)?;
    let value = text.trim();
    value
        .parse::<u64>()
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, format!("{path:?}: {err}")))
}

fn read_first_hwmon(device: &Path, name: &str) -> Option<u64> {
    let hwmon = device.join("hwmon");
    let mut dirs: Vec<PathBuf> = fs::read_dir(&hwmon)
        .ok()?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .collect();
    dirs.sort();
    dirs.into_iter()
        .find_map(|dir| read_number(&dir.join(name)).ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn parses_meminfo_fixture() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("meminfo");
        fs::write(
            &path,
            "MemTotal:       32768000 kB\n\
             MemFree:         1048576 kB\n\
             MemAvailable:   25165824 kB\n\
             Cached:          8388608 kB\n\
             SwapTotal:             0 kB\n",
        )
        .unwrap();
        let info = read_meminfo(&path).unwrap();
        assert_eq!(info.total_gib, 32768000.0 / 2.0f64.powi(20));
        assert_eq!(info.available_gib, 25165824.0 / 2.0f64.powi(20));
        assert_eq!(info.cached_gib, 8388608.0 / 2.0f64.powi(20));
    }

    #[test]
    fn meminfo_missing_keys_default_to_zero() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("meminfo");
        fs::write(&path, "MemTotal: 100 kB\n").unwrap();
        let info = read_meminfo(&path).unwrap();
        assert_eq!(info.available_gib, 0.0);
        assert_eq!(info.cached_gib, 0.0);
    }

    #[test]
    fn finds_first_amd_card_and_skips_others() {
        let dir = tempfile::tempdir().unwrap();
        let drm = dir.path().join("drm");
        // card0: non-AMD vendor → skipped.
        make_file(&drm, "card0/device/vendor", "0x10de\n");
        make_file(&drm, "card0/device/gpu_busy_percent", "1\n");
        // card1: AMD with busy counter → the pick.
        make_file(&drm, "card1/device/vendor", "0x1002\n");
        make_file(&drm, "card1/device/gpu_busy_percent", "1\n");
        // card2-eDP-1: AMD vendor but no busy counter → skipped.
        make_file(&drm, "card2-eDP-1/device/vendor", "0x1002\n");
        // connector-style entries without a device dir → skipped.
        make_file(&drm, "card1-eDP-1/status", "connected\n");

        let card = find_amdgpu_card(&drm).unwrap();
        assert_eq!(card, drm.join("card1"));
    }

    #[test]
    fn no_amd_card_yields_none() {
        let dir = tempfile::tempdir().unwrap();
        assert!(find_amdgpu_card(dir.path()).is_none());
    }

    #[test]
    fn reads_card_metrics_with_hwmon() {
        let dir = tempfile::tempdir().unwrap();
        let card = dir.path().join("card0");
        make_file(dir.path(), "card0/device/mem_info_vram_used", "8589934592");
        make_file(
            dir.path(),
            "card0/device/mem_info_vram_total",
            "17179869184",
        );
        make_file(dir.path(), "card0/device/gpu_busy_percent", "42");
        // hwmon1 lacks power1_average; hwmon2 has both inputs.
        make_file(dir.path(), "card0/device/hwmon/hwmon1/temp1_input", "44000");
        make_file(dir.path(), "card0/device/hwmon/hwmon2/temp1_input", "55000");
        make_file(
            dir.path(),
            "card0/device/hwmon/hwmon2/power1_average",
            "250000000",
        );

        let m = read_card(&card).unwrap();
        assert_eq!(m.vram_used_gib, 8.0);
        assert_eq!(m.vram_total_gib, 16.0);
        assert!((m.vram_pct - 50.0).abs() < 1e-9);
        assert_eq!(m.gpu_busy_pct, 42);
        assert_eq!(m.temp_c, Some(44.0));
        assert_eq!(m.power_w, Some(250.0));
    }

    #[test]
    fn card_power_falls_back_to_power1_input() {
        let dir = tempfile::tempdir().unwrap();
        let card = dir.path().join("card0");
        make_file(dir.path(), "card0/device/mem_info_vram_used", "0");
        make_file(dir.path(), "card0/device/mem_info_vram_total", "100");
        make_file(dir.path(), "card0/device/gpu_busy_percent", "0");
        make_file(
            dir.path(),
            "card0/device/hwmon/hwmon0/power1_input",
            "30000000",
        );
        let m = read_card(&card).unwrap();
        assert_eq!(m.temp_c, None);
        assert_eq!(m.power_w, Some(30.0));
    }

    #[test]
    fn live_proc_meminfo_parses() {
        // Read-only smoke check on the real host (Linux always has it).
        let info = read_meminfo(Path::new(MEMINFO_PATH)).unwrap();
        assert!(info.total_gib > 0.0);
        assert!(info.available_gib > 0.0);
    }

    fn make_file(root: &Path, relative: &str, contents: &str) {
        let path = root.join(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, contents).unwrap();
    }
}
