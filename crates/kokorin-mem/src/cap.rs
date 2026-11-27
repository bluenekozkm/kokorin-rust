//! Hard host-RAM cap and MemAvailable headroom gate, with three legs:
//!
//! - budget leg: `committed + need > ram_cache_gib` → refuse;
//! - cap leg: `committed + need > max_ram_gib` → refuse (hard abort);
//! - headroom leg: `MemAvailable − need < headroom + gate_margin` → refuse,
//!   where `gate_margin` defaults to the measured 1.0 GiB constant
//!   (`GATE_MARGIN_GIB`) and `MemAvailable` is the *only* signal — never
//!   RSS.
//!
//! When MemAvailable cannot be read, the headroom leg is disabled rather
//! than failed (the `-1.0` sentinel convention for unavailable readings);
//! the cap and budget legs still apply.

use crate::error::MemError;
use crate::metrics;
use kokorin_config::MemoryConfig;
use std::io;
use std::path::PathBuf;

/// Injectable MemAvailable source returning GiB.
pub type MemAvailableFn = Box<dyn Fn() -> io::Result<f64> + Send + Sync>;

pub struct MemoryGate {
    max_ram_gib: f64,
    ram_cache_gib: f64,
    headroom_gib: f64,
    gate_margin_gib: f64,
    mem_available: MemAvailableFn,
}

impl std::fmt::Debug for MemoryGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryGate")
            .field("max_ram_gib", &self.max_ram_gib)
            .field("ram_cache_gib", &self.ram_cache_gib)
            .field("headroom_gib", &self.headroom_gib)
            .field("gate_margin_gib", &self.gate_margin_gib)
            .field("mem_available", &"<injectable fn>")
            .finish()
    }
}

impl MemoryGate {
    pub fn new(config: &MemoryConfig, mem_available: MemAvailableFn) -> Self {
        Self {
            max_ram_gib: config.max_ram_gib,
            ram_cache_gib: config.ram_cache_gib,
            headroom_gib: config.headroom_gib,
            gate_margin_gib: config.gate_margin_gib,
            mem_available,
        }
    }

    /// Production gate reading the live `/proc/meminfo`.
    pub fn from_config(config: &MemoryConfig) -> Self {
        let path = PathBuf::from(metrics::MEMINFO_PATH);
        Self::new(
            config,
            Box::new(move || Ok(metrics::read_meminfo(&path)?.available_gib)),
        )
    }

    pub fn max_ram_gib(&self) -> f64 {
        self.max_ram_gib
    }

    /// Current MemAvailable in GiB, or the read error.
    pub fn mem_available_gib(&self) -> io::Result<f64> {
        (self.mem_available)()
    }

    /// Check whether `need_gib` more may be committed on top of
    /// `committed_gib`. See the module docs for the three legs.
    pub fn check(&self, committed_gib: f64, need_gib: f64) -> Result<(), MemError> {
        let combined = committed_gib + need_gib;
        if combined > self.max_ram_gib {
            return Err(MemError::CapExceeded {
                committed_gib,
                need_gib,
                max_ram_gib: self.max_ram_gib,
            });
        }
        if combined > self.ram_cache_gib {
            return Err(MemError::CacheBudgetExceeded {
                committed_gib,
                need_gib,
                ram_cache_gib: self.ram_cache_gib,
            });
        }
        if let Ok(available) = self.mem_available_gib() {
            if available - need_gib < self.headroom_gib + self.gate_margin_gib {
                return Err(MemError::HeadroomExceeded {
                    available_gib: available,
                    need_gib,
                    headroom_gib: self.headroom_gib,
                    gate_margin_gib: self.gate_margin_gib,
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(max_ram: f64, ram_cache: f64, headroom: f64, margin: f64) -> MemoryConfig {
        MemoryConfig {
            max_ram_gib: max_ram,
            ram_cache_gib: ram_cache,
            headroom_gib: headroom,
            gate_margin_gib: margin,
            fill_chunk_rows: 16384,
            prefetch: kokorin_config::Prefetch::Auto,
            ..Default::default()
        }
    }

    fn gate_with(
        max_ram: f64,
        ram_cache: f64,
        headroom: f64,
        margin: f64,
        available: f64,
    ) -> MemoryGate {
        MemoryGate::new(
            &config(max_ram, ram_cache, headroom, margin),
            Box::new(move || Ok(available)),
        )
    }

    #[test]
    fn hard_cap_leg_refuses() {
        // Small thresholds only — the machine is never near its ceiling.
        let gate = gate_with(10.0, 20.0, 4.0, 1.0, 100.0);
        assert!(matches!(
            gate.check(8.0, 3.0),
            Err(MemError::CapExceeded { .. })
        ));
        assert!(gate.check(6.5, 3.0).is_ok());
    }

    #[test]
    fn cache_budget_leg_refuses() {
        let gate = gate_with(30.0, 10.0, 4.0, 1.0, 100.0);
        assert!(matches!(
            gate.check(8.0, 3.0),
            Err(MemError::CacheBudgetExceeded { .. })
        ));
    }

    #[test]
    fn headroom_leg_uses_memavailable_only() {
        // available − need (6.5 − 3) < headroom + margin (4 + 1) → refuse.
        let gate = gate_with(30.0, 30.0, 4.0, 1.0, 6.5);
        assert!(matches!(
            gate.check(0.0, 3.0),
            Err(MemError::HeadroomExceeded { .. })
        ));
        // 8.0 − 3.0 ≥ 5.0 → allowed.
        assert!(gate_with(30.0, 30.0, 4.0, 1.0, 8.0).check(0.0, 3.0).is_ok());
    }

    #[test]
    fn unreadable_memavailable_disables_headroom_leg_only() {
        let gate = MemoryGate::new(
            &config(10.0, 20.0, 4.0, 1.0),
            Box::new(|| Err(io::Error::new(io::ErrorKind::NotFound, "no meminfo"))),
        );
        assert!(gate.check(0.0, 3.0).is_ok());
        // The cap leg still refuses.
        assert!(matches!(
            gate.check(8.0, 3.0),
            Err(MemError::CapExceeded { .. })
        ));
    }

    #[test]
    fn from_config_reads_live_meminfo() {
        let gate = MemoryGate::from_config(&config(26.0, 26.0, 4.0, 1.0));
        let available = gate.mem_available_gib().unwrap();
        assert!(available > 0.0);
    }
}
