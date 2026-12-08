//! Diagnostic event helpers shared by the job stages.

use kokorin_backend::ffi::{check_hip_status, kokorin_hip_device_synchronize};

use crate::events::{JobEvent, JobHooks};

/// Truthy parse for the `KOKORIN_*` diagnostic env knobs (`KOKORIN_TIMING`,
/// `KOKORIN_TAIL_TRACE`, `KOKORIN_GAP_TRACK`, ...): set to `1`, `true`,
/// `yes` or `on` (case-sensitive). Unset or any other value reads as off —
/// the knobs are inert unless explicitly enabled.
pub(crate) fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| matches!(v.as_str(), "1" | "true" | "yes" | "on"))
}

/// One-line VRAM watermark. On a 16 GB card the resident DiT blocks plus the
/// per-step scratch can exceed physical VRAM, and the driver then backs pages
/// by host — which shows up as step time, not as an allocation error. Printing
/// the watermark makes that visible in the job log.
pub(crate) fn emit_vram_watermark(hooks: &JobHooks, label: &str) {
    match kokorin_backend::query_device_memory() {
        Ok(info) => hooks.emit(JobEvent::Log(format!(
            "[VRAM] {label}: used {:.2} GiB / total {:.2} GiB (free {:.2} GiB)",
            info.used_gib(),
            info.total_gib(),
            info.free_gib()
        ))),
        Err(e) => hooks.emit(JobEvent::Log(format!("[VRAM] {label}: query failed: {e}"))),
    }
}

/// Best-effort device synchronize that is never silent: a failed HIP sync is
/// reported as a warning line. The error status of a teardown/phase-switch
/// flush does not fail a job whose real work already succeeded, but it must
/// not vanish into `let _ =`.
pub(crate) fn sync_device_logged(hooks: &JobHooks, label: &str) {
    // Safety: `kokorin_hip_device_synchronize` takes no pointers and only
    // blocks on the active HIP device's work queue.
    let status = unsafe { kokorin_hip_device_synchronize() };
    if let Err(e) = check_hip_status(status, "kokorin_hip_device_synchronize") {
        hooks.emit(JobEvent::Log(format!(
            "[Sync] Warning: device synchronize failed after {label}: {e}"
        )));
    }
}
