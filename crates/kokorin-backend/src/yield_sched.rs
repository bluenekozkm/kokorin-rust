/// Default yield cadence: one yield (synchronize) every 4 dispatches.
pub const DEFAULT_YIELD_EVERY: u32 = 4;

/// Dispatch-cadence scheduler that synchronizes the GPU every `yield_every`
/// dispatch units (or once per denoise step).
///
/// A fired yield is a pure stream/device synchronize — there is deliberately
/// **no sleep**. The barrier keeps host and device in step and lets a
/// cancellation check land between batches, but it never deliberately starves
/// the GPU, so a measured run shows raw GPU duty cycles.
#[derive(Debug, Clone, PartialEq)]
pub struct YieldScheduler {
    /// Number of steps between yield triggers (0 disables yielding).
    pub yield_every: u32,
    /// Counter tracking steps since the last yield.
    pub counter: u32,
    /// Total number of yield triggers so far.
    pub yield_count: u64,
}

impl Default for YieldScheduler {
    fn default() -> Self {
        Self::new(DEFAULT_YIELD_EVERY)
    }
}

impl YieldScheduler {
    /// Creates a new `YieldScheduler` with the specified cadence.
    pub fn new(yield_every: u32) -> Self {
        Self {
            yield_every,
            counter: 0,
            yield_count: 0,
        }
    }

    /// Advances the step counter by 1.
    ///
    /// Returns `true` when the counter reaches `yield_every` (and resets the counter to 0),
    /// indicating that a yield (device synchronize + sleep) should occur.
    /// Returns `false` otherwise.
    pub fn step(&mut self) -> bool {
        if self.yield_every == 0 {
            return false;
        }

        self.counter += 1;
        if self.counter >= self.yield_every {
            self.counter = 0;
            self.yield_count += 1;
            true
        } else {
            false
        }
    }

    /// Resets the cadence counter to zero without resetting total `yield_count`.
    pub fn reset(&mut self) {
        self.counter = 0;
    }

    /// Advances the step counter and, if a yield is triggered, synchronizes the
    /// device (or provided stream). Pure barrier — no sleep, so the GPU is
    /// never deliberately paused between dispatch batches.
    ///
    /// Returns `Ok(true)` if a yield occurred, `Ok(false)` otherwise.
    pub fn step_and_yield_hip(
        &mut self,
        stream: Option<&crate::stream::HipStream>,
    ) -> Result<bool, crate::error::BackendError> {
        if !self.step() {
            return Ok(false);
        }
        if let Some(s) = stream {
            s.synchronize()?;
        } else {
            let status = unsafe { crate::ffi::kokorin_hip_device_synchronize() };
            crate::ffi::check_hip_status(status, "kokorin_hip_device_synchronize")?;
        }
        Ok(true)
    }
}
