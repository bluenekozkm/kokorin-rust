//! PhaseChain — the job-phase ledger and its VRAM boundary guards.
//!
//! Job phases chain: `[mmproj+LM]` → (edit only: `[VAE encode refs]`) →
//! `[DiT]` → `[VAE decode]`. While phase N computes, phase N+1's weights
//! stream to VRAM in the background ([`crate::engine`]); the ledger walks
//! the declared plan and the guards check one VRAM boundary per transition:
//!
//! - [`PhaseChain::preflight`] BEFORE loading this phase's weights: free
//!   VRAM must cover `needs_gib` plus [`PREFLIGHT_MARGIN_GIB`] (0.5 GiB,
//!   the same constant as `encoder/resident.rs`).
//! - [`PhaseChain::verify_loaded`] AFTER loading: tracked device bytes must
//!   be within `needs_gib + 0.25 GiB` — everything resident belongs to this
//!   phase, which catches leaks.
//! - [`PhaseChain::verify_release`] AFTER the orchestrator dropped the
//!   phase's models: tracked bytes must be within `next_prefetch_gib +
//!   0.25 GiB`. Delta-based: the next phase may
//!   legitimately already be resident (prefetched), but the old phase must
//!   be gone.
//!
//! The chain performs no GPU work of its own. Both queries — free VRAM and
//! tracked device bytes — are injectable so CPU-only tests drive every
//! boundary; production wiring reads
//! `kokorin_backend::memory`.

use crate::error::MemError;
use kokorin_backend::memory;

const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Free device VRAM in GiB. Injectable so CPU-only tests can drive the
/// preflight; production wiring reads
/// `kokorin_backend::memory::get_device_memory`.
pub type FreeVramGibFn = Box<dyn Fn() -> Result<f64, MemError> + Send + Sync>;

/// Device bytes this process allocated (tracked by the backend allocator)
/// in GiB. Injectable for the same reason; production wiring reads
/// `kokorin_backend::memory::tracked_device_bytes`.
pub type TrackedDeviceGibFn = Box<dyn Fn() -> Result<f64, MemError> + Send + Sync>;

/// VRAM preflight margin in GiB: free VRAM must cover the phase need plus
/// this much. Matches `PREFLIGHT_MARGIN_BYTES` (512 MiB) in
/// `encoder/resident.rs`.
pub const PREFLIGHT_MARGIN_GIB: f64 = 0.5;

/// Boundary-guard slack in GiB: the phase-exclusivity constant, applied
/// delta-based — the next phase may legitimately
/// be resident already (prefetched), so the guard compares measured bytes
/// against the phase's expected remainder instead of an absolute cap.
pub const GUARD_SLACK_GIB: f64 = 0.25;

/// One entry of the declared phase plan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhaseSpec {
    /// "embed" | "ref-encode" | "denoise" | "decode".
    pub name: &'static str,
    /// Total VRAM footprint of this phase including scratch + margin.
    pub needs_gib: f64,
    /// Manifest footprint of the NEXT phase's weights (0.0 = none). The
    /// release guard allows this much to already be resident.
    pub next_prefetch_gib: f64,
}

/// Ledger + guard over the declared phase plan. See the module docs for the
/// three boundaries. Misusing the cursor (`current`/`advance` past the end)
/// is a construction bug and fails loud.
pub struct PhaseChain {
    phases: Vec<PhaseSpec>,
    cursor: usize,
    free_vram_gib: FreeVramGibFn,
    tracked_device_gib: TrackedDeviceGibFn,
}

impl std::fmt::Debug for PhaseChain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PhaseChain")
            .field(
                "phases",
                &self.phases.iter().map(|p| p.name).collect::<Vec<_>>(),
            )
            .field("cursor", &self.cursor)
            .field("free_vram_gib", &"<injectable fn>")
            .field("tracked_device_gib", &"<injectable fn>")
            .finish()
    }
}

impl PhaseChain {
    /// Production wiring: VRAM queries read the backend (`hipMemGetInfo`
    /// free bytes, backend-tracked device bytes).
    pub fn new(phases: Vec<PhaseSpec>) -> Self {
        Self::with_queries(
            phases,
            Box::new(|| {
                let (free_bytes, _total_bytes) = memory::get_device_memory()?;
                Ok(free_bytes as f64 / BYTES_PER_GIB)
            }),
            Box::new(|| Ok(memory::tracked_device_bytes() as f64 / BYTES_PER_GIB)),
        )
    }

    /// Test/alternate wiring: both queries injected. CPU-only tests use this
    /// to drive every boundary without touching the GPU.
    pub fn with_queries(
        phases: Vec<PhaseSpec>,
        free_vram_gib: FreeVramGibFn,
        tracked_device_gib: TrackedDeviceGibFn,
    ) -> Self {
        assert!(
            !phases.is_empty(),
            "PhaseChain needs at least one phase — an empty plan is a construction bug"
        );
        Self {
            phases,
            cursor: 0,
            free_vram_gib,
            tracked_device_gib,
        }
    }

    /// The phase the orchestrator is currently in. Fails loud (panic) past
    /// the end — callers check [`PhaseChain::at_end`] first.
    pub fn current(&self) -> &PhaseSpec {
        self.phases.get(self.cursor).unwrap_or_else(|| {
            panic!(
                "PhaseChain::current called past the last phase (cursor {}, at_end() == true) — orchestrator bug",
                self.cursor
            )
        })
    }

    /// True once every phase was advanced through.
    pub fn at_end(&self) -> bool {
        self.cursor >= self.phases.len()
    }

    /// Number of phases from the cursor to the end of the plan (including
    /// the current one). `remaining() == 1` marks the last phase: the
    /// orchestrator finishes instead of crossing another boundary.
    pub fn remaining(&self) -> usize {
        self.phases.len() - self.cursor.min(self.phases.len())
    }

    /// Declares extra VRAM need for a named phase that is only computable
    /// once the job's geometry is known (prefix KV cache: the fit depends on
    /// the actual text + reference token count, known after the embed phase
    /// resolved). Adds `extra_gib` to the phase's `needs_gib`, so its
    /// preflight and load guard carry the true footprint. Unknown names are
    /// a construction bug and fail loud.
    pub fn add_to_phase_needs(&mut self, name: &str, extra_gib: f64) {
        let Some(spec) = self.phases.iter_mut().find(|p| p.name == name) else {
            panic!("PhaseChain::add_to_phase_needs: phase {name:?} is not in the declared plan");
        };
        spec.needs_gib += extra_gib;
    }

    /// Move to the next phase. Fails loud (panic) past the end.
    pub fn advance(&mut self) {
        if self.at_end() {
            panic!(
                "PhaseChain::advance called past the last phase (cursor {}) — orchestrator bug",
                self.cursor
            );
        }
        self.cursor += 1;
    }

    /// BEFORE loading this phase's weights: fail loud if free VRAM is below
    /// `needs_gib + 0.5 GiB` ([`PREFLIGHT_MARGIN_GIB`]).
    pub fn preflight(&self) -> Result<(), MemError> {
        let spec = self.current();
        let free_gib = (self.free_vram_gib)()?;
        if free_gib < spec.needs_gib + PREFLIGHT_MARGIN_GIB {
            return Err(MemError::PreflightFailed {
                name: spec.name.to_owned(),
                need_gib: spec.needs_gib,
                free_gib,
            });
        }
        Ok(())
    }

    /// [`PhaseChain::preflight`] for a phase entered through a boundary whose
    /// prefetch may already be resident: the PREVIOUS phase's
    /// `next_prefetch_gib` allowance licensed exactly that many bytes to be
    /// placed ahead of the boundary, and `hipMemGetInfo` free VRAM is
    /// reduced by them — counting them against this check would double-book
    /// the same bytes and abort a healthy job. Fails loud only when
    /// `free + min(tracked, licensed) < needs + margin`; the error names the
    /// effective (credited) free side. Tracked bytes beyond the licensed
    /// allowance are a leak that [`PhaseChain::verify_release`] already
    /// caught one step earlier.
    pub fn preflight_credited(&self) -> Result<(), MemError> {
        let spec = self.current();
        let free_gib = (self.free_vram_gib)()?;
        let tracked_gib = (self.tracked_device_gib)()?;
        let licensed_gib = if self.cursor == 0 {
            0.0
        } else {
            self.phases[self.cursor - 1].next_prefetch_gib
        };
        let credit_gib = tracked_gib.min(licensed_gib);
        let effective_free_gib = free_gib + credit_gib;
        if effective_free_gib < spec.needs_gib + PREFLIGHT_MARGIN_GIB {
            return Err(MemError::PreflightFailed {
                name: spec.name.to_owned(),
                need_gib: spec.needs_gib,
                free_gib: effective_free_gib,
            });
        }
        Ok(())
    }

    /// AFTER loading: tracked device bytes must be within
    /// `needs_gib + 0.25 GiB` ([`GUARD_SLACK_GIB`]) — everything resident
    /// belongs to this phase, so a surplus is a leak.
    pub fn verify_loaded(&self) -> Result<(), MemError> {
        let spec = self.current();
        let limit_gib = spec.needs_gib + GUARD_SLACK_GIB;
        let used_gib = (self.tracked_device_gib)()?;
        if used_gib > limit_gib {
            return Err(MemError::PhaseExclusivityViolated {
                used_gib,
                max_allowed_gib: limit_gib,
            });
        }
        Ok(())
    }

    /// AFTER the orchestrator dropped this phase's models: tracked bytes
    /// must be within `next_prefetch_gib + 0.25 GiB` ([`GUARD_SLACK_GIB`]).
    /// The next phase may already be resident (prefetched), but the released
    /// phase must be gone — this is the delta-based phase-exclusivity guard.
    pub fn verify_release(&self) -> Result<(), MemError> {
        let spec = self.current();
        let limit_gib = spec.next_prefetch_gib + GUARD_SLACK_GIB;
        let used_gib = (self.tracked_device_gib)()?;
        if used_gib > limit_gib {
            return Err(MemError::PhaseExclusivityViolated {
                used_gib,
                max_allowed_gib: limit_gib,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Chain with both queries pinned to constants.
    fn chain_with(tracked_gib: f64, free_gib: f64, phases: Vec<PhaseSpec>) -> PhaseChain {
        PhaseChain::with_queries(
            phases,
            Box::new(move || Ok(free_gib)),
            Box::new(move || Ok(tracked_gib)),
        )
    }

    /// The production-shaped plan: embed → ref-encode → denoise → decode.
    fn plan() -> Vec<PhaseSpec> {
        vec![
            PhaseSpec {
                name: "embed",
                needs_gib: 3.0,
                next_prefetch_gib: 0.0,
            },
            PhaseSpec {
                name: "ref-encode",
                needs_gib: 1.5,
                next_prefetch_gib: 6.6,
            },
            PhaseSpec {
                name: "denoise",
                needs_gib: 6.6,
                next_prefetch_gib: 0.0,
            },
            PhaseSpec {
                name: "decode",
                needs_gib: 0.5,
                next_prefetch_gib: 0.0,
            },
        ]
    }

    #[test]
    fn declare_extra_need_updates_the_named_phase_only() {
        // The prefix KV-cache bytes are only computable once the job's text
        // + reference geometry is known — the route declares them onto the
        // denoise phase before its preflight runs.
        let mut chain = chain_with(0.0, 100.0, plan());
        chain.add_to_phase_needs("denoise", 4.03);
        let denoise = chain
            .phases
            .iter()
            .find(|p| p.name == "denoise")
            .expect("denoise in plan");
        assert!((denoise.needs_gib - (6.6 + 4.03)).abs() < 1e-9);
        // Every other phase keeps its declared need.
        assert!((chain.phases[0].needs_gib - 3.0).abs() < 1e-9);
        assert!((chain.phases[1].needs_gib - 1.5).abs() < 1e-9);
        assert!((chain.phases[3].needs_gib - 0.5).abs() < 1e-9);
        // The next preflight carries the declared need: free 11.0 covers
        // 6.6 + 4.03 + 0.5, free 11.0 does not cover +margin... use 10.9 to
        // exercise the refusal with the UPDATED need.
        let mut chain = chain_with(0.0, 10.9, plan());
        chain.add_to_phase_needs("denoise", 4.03);
        chain.advance(); // cursor on denoise
        chain.advance();
        let err = chain.preflight_credited().unwrap_err();
        let MemError::PreflightFailed {
            name,
            need_gib,
            free_gib,
        } = err
        else {
            panic!("expected PreflightFailed, got {err:?}");
        };
        assert_eq!(name, "denoise");
        assert!((need_gib - (6.6 + 4.03)).abs() < 1e-9, "{need_gib}");
        assert!((free_gib - 10.9).abs() < 1e-9, "{free_gib}");
    }

    #[test]
    #[should_panic(expected = "not in the declared plan")]
    fn declare_extra_need_panics_on_unknown_phase() {
        let mut chain = chain_with(0.0, 100.0, plan());
        chain.add_to_phase_needs("nope", 1.0);
    }

    #[test]
    fn preflight_fails_loud_naming_both_sides() {
        let chain = chain_with(
            0.0,
            3.1,
            vec![PhaseSpec {
                name: "denoise",
                needs_gib: 6.6,
                next_prefetch_gib: 0.0,
            }],
        );
        match chain.preflight().unwrap_err() {
            MemError::PreflightFailed {
                name,
                need_gib,
                free_gib,
            } => {
                assert_eq!(name, "denoise");
                assert!((need_gib - 6.6).abs() < 1e-9, "{need_gib}");
                assert!((free_gib - 3.1).abs() < 1e-9, "{free_gib}");
            }
            other => panic!("expected PreflightFailed, got {other:?}"),
        }
    }

    #[test]
    fn preflight_margin_is_half_a_gib() {
        // 6.0 + 0.5 = 6.5 GiB must be free; the comparison is strict, so
        // exactly 6.5 free passes and anything below fails.
        let spec = vec![PhaseSpec {
            name: "denoise",
            needs_gib: 6.0,
            next_prefetch_gib: 0.0,
        }];
        assert!(chain_with(0.0, 6.5, spec.clone()).preflight().is_ok());
        assert!(chain_with(0.0, 6.4, spec).preflight().is_err());
    }

    #[test]
    fn verify_loaded_passes_at_the_quarter_gib_boundary() {
        // needs 6.0 + 0.25 slack = 6.25 limit; exactly 6.25 tracked is fine
        // (the guard refuses only a strict surplus).
        let chain = chain_with(
            6.25,
            100.0,
            vec![PhaseSpec {
                name: "denoise",
                needs_gib: 6.0,
                next_prefetch_gib: 0.0,
            }],
        );
        assert!(chain.verify_loaded().is_ok());
    }

    #[test]
    fn verify_loaded_fails_when_the_phase_leaks() {
        let chain = chain_with(
            6.3,
            100.0,
            vec![PhaseSpec {
                name: "denoise",
                needs_gib: 6.0,
                next_prefetch_gib: 0.0,
            }],
        );
        match chain.verify_loaded().unwrap_err() {
            MemError::PhaseExclusivityViolated {
                used_gib,
                max_allowed_gib,
            } => {
                assert!((used_gib - 6.3).abs() < 1e-9, "{used_gib}");
                assert!((max_allowed_gib - 6.25).abs() < 1e-9, "{max_allowed_gib}");
            }
            other => panic!("expected PhaseExclusivityViolated, got {other:?}"),
        }
    }

    #[test]
    fn verify_release_allows_prefetched_next_phase() {
        // 6.6 GiB next-phase allowance + 0.25 slack = 6.85 GiB limit: the
        // prefetched next phase may sit in VRAM while this one releases.
        let spec = vec![PhaseSpec {
            name: "embed",
            needs_gib: 3.0,
            next_prefetch_gib: 6.6,
        }];
        assert!(chain_with(6.8, 100.0, spec.clone())
            .verify_release()
            .is_ok());
        assert!(chain_with(6.9, 100.0, spec).verify_release().is_err());
    }

    #[test]
    fn verify_release_without_prefetch_allowance() {
        // next_prefetch_gib = 0.0 → the old phase must be fully gone
        // (0.25 GiB slack only).
        let spec = vec![PhaseSpec {
            name: "embed",
            needs_gib: 3.0,
            next_prefetch_gib: 0.0,
        }];
        assert!(chain_with(0.2, 100.0, spec.clone())
            .verify_release()
            .is_ok());
        assert!(chain_with(0.3, 100.0, spec).verify_release().is_err());
    }

    #[test]
    fn remaining_counts_phases_from_the_cursor() {
        let mut chain = chain_with(0.0, 100.0, plan());
        assert_eq!(chain.remaining(), 4);
        assert!(chain.remaining() > 1);
        chain.advance();
        assert_eq!(chain.remaining(), 3);
        chain.advance();
        chain.advance();
        assert_eq!(chain.remaining(), 1);
        assert!(chain.remaining() == 1, "last phase: finish, no boundary");
        chain.advance();
        assert_eq!(chain.remaining(), 0);
        assert!(chain.at_end());
    }

    #[test]
    fn advance_and_at_end_walk_the_plan() {
        let mut chain = chain_with(0.0, 100.0, plan());
        assert_eq!(chain.current().name, "embed");
        assert!(!chain.at_end());
        chain.advance();
        assert_eq!(chain.current().name, "ref-encode");
        chain.advance();
        chain.advance();
        assert_eq!(chain.current().name, "decode");
        assert!(!chain.at_end());
        chain.advance();
        assert!(chain.at_end());
    }

    #[test]
    fn credited_preflight_passes_when_the_prefetch_is_resident() {
        // edit+gpu-banded shape: embed licensed the DiT (7.3) to prefetch;
        // after the boundary the DiT (7.0 tracked) sits in VRAM and free is
        // reduced by exactly those bytes. The raw preflight would double-book
        // them (8.2 < 8.885) and abort a healthy job; the credited check
        // passes.
        let mut chain = chain_with(
            7.0, /* tracked GiB */
            8.2, /* free GiB */
            vec![
                PhaseSpec {
                    name: "ref-encode",
                    needs_gib: 0.7,
                    next_prefetch_gib: 7.3,
                },
                PhaseSpec {
                    name: "denoise",
                    needs_gib: 8.385,
                    next_prefetch_gib: 1.6,
                },
            ],
        );
        chain.advance();
        assert!(
            chain.preflight().is_err(),
            "raw preflight double-books the prefetch"
        );
        assert!(chain.preflight_credited().is_ok());
    }

    #[test]
    fn credited_preflight_still_fails_loud_without_a_prefetch() {
        // Same small free, but nothing was prefetched (tracked 0): the
        // boundary must still refuse the denoise phase.
        let mut chain = chain_with(
            0.0,
            8.2,
            vec![
                PhaseSpec {
                    name: "ref-encode",
                    needs_gib: 0.7,
                    next_prefetch_gib: 0.0,
                },
                PhaseSpec {
                    name: "denoise",
                    needs_gib: 8.385,
                    next_prefetch_gib: 1.6,
                },
            ],
        );
        chain.advance();
        match chain.preflight_credited().unwrap_err() {
            MemError::PreflightFailed {
                name,
                need_gib,
                free_gib,
            } => {
                assert_eq!(name, "denoise");
                assert!((need_gib - 8.385).abs() < 1e-9, "{need_gib}");
                assert!((free_gib - 8.2).abs() < 1e-9, "{free_gib}");
            }
            other => panic!("expected PreflightFailed, got {other:?}"),
        }
    }

    #[test]
    fn credited_preflight_caps_the_credit_at_the_licensed_allowance() {
        // Tracked bytes beyond the previous phase's allowance are a leak
        // (verify_release already failed); the credit must not grow past the
        // license, and the FIRST phase has no license at all.
        let mut chain = chain_with(
            99.0,
            1.0,
            vec![
                PhaseSpec {
                    name: "denoise",
                    needs_gib: 8.385,
                    next_prefetch_gib: 1.6,
                },
                PhaseSpec {
                    name: "decode",
                    needs_gib: 3.0,
                    next_prefetch_gib: 0.0,
                },
            ],
        );
        // Cursor 0: no license, credit 0 → refuses even with huge tracked.
        assert!(chain.preflight_credited().is_err());
        // Advance: the license is denoise's 1.6, tracked is capped there.
        chain.advance();
        match chain.preflight_credited().unwrap_err() {
            MemError::PreflightFailed { free_gib, .. } => {
                // 1.0 free + min(99, 1.6) = 2.6 effective — named honestly.
                assert!((free_gib - 2.6).abs() < 1e-9, "{free_gib}");
            }
            other => panic!("expected PreflightFailed, got {other:?}"),
        }
    }

    #[test]
    fn preflight_and_guards_report_the_current_phase() {
        // Same queries, different cursor: preflight must check ref-encode
        // (1.5 + 0.5) once denoise was advanced past — i.e. the guard
        // follows the ledger, not phase 0.
        let mut chain = chain_with(0.0, 2.1, plan());
        chain.advance();
        assert!(chain.preflight().is_ok()); // 2.1 >= 1.5 + 0.5 (boundary)
        chain.advance(); // denoise needs 7.1 free
        assert!(chain.preflight().is_err());
    }

    #[test]
    #[should_panic(expected = "past the last phase")]
    fn current_past_end_is_a_loud_bug() {
        let mut chain = chain_with(
            0.0,
            100.0,
            vec![PhaseSpec {
                name: "embed",
                needs_gib: 1.0,
                next_prefetch_gib: 0.0,
            }],
        );
        chain.advance();
        let _ = chain.current();
    }

    #[test]
    #[should_panic(expected = "past the last phase")]
    fn advance_past_end_is_a_loud_bug() {
        let mut chain = chain_with(
            0.0,
            100.0,
            vec![PhaseSpec {
                name: "embed",
                needs_gib: 1.0,
                next_prefetch_gib: 0.0,
            }],
        );
        chain.advance();
        chain.advance();
    }

    #[test]
    #[should_panic(expected = "at least one phase")]
    fn empty_plan_is_a_loud_bug() {
        let _ = PhaseChain::with_queries(Vec::new(), Box::new(|| Ok(0.0)), Box::new(|| Ok(0.0)));
    }

    #[test]
    fn query_errors_propagate_loud() {
        let chain = PhaseChain::with_queries(
            vec![PhaseSpec {
                name: "embed",
                needs_gib: 1.0,
                next_prefetch_gib: 0.0,
            }],
            Box::new(|| Ok(100.0)),
            Box::new(|| Err(MemError::Cancelled)),
        );
        assert!(matches!(chain.verify_loaded(), Err(MemError::Cancelled)));
        assert!(matches!(chain.verify_release(), Err(MemError::Cancelled)));
    }
}
