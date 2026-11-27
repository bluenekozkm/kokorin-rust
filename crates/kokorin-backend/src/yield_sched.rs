/// Default yield cadence: one yield (synchronize + sleep) every 4 dispatches.
pub const DEFAULT_YIELD_EVERY: u32 = 4;

/// Default sleep duration in milliseconds when yielding (10 ms).
pub const DEFAULT_YIELD_SLEEP_MS: u64 = 10;

/// Cooperative GPU scheduler to prevent desktop session freezes and GPU watchdog resets.
///
/// Yields execution every `yield_every` dispatch units (or once per denoise step)
/// allowing the desktop compositor to receive GPU time slices.
///
/// When `min_interval_ms > 0`, an actual yield (synchronize + sleep) is additionally
/// gated on wall-clock time: trigger events that arrive sooner than `min_interval_ms`
/// after the last real yield are skipped. This keeps the compositor fairness of the
/// cadence while letting long runs of small, fast dispatches proceed without paying
/// the sync + sleep cost on every trigger.
#[derive(Debug, Clone, PartialEq)]
pub struct YieldScheduler {
    /// Number of steps between yield triggers (0 disables yielding).
    pub yield_every: u32,
    /// Counter tracking steps since the last yield.
    pub counter: u32,
    /// Total number of yield triggers so far (gated-out triggers included).
    pub yield_count: u64,
    /// Minimum wall-clock interval in ms between actual yields (0 = yield on every trigger).
    pub min_interval_ms: u64,
    /// Time of the last actual yield (synchronize + sleep performed).
    pub last_yield: Option<std::time::Instant>,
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
            min_interval_ms: 0,
            last_yield: None,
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

    /// Advances the step counter and, if a yield is triggered, synchronizes the device
    /// (or provided stream) and sleeps for `DEFAULT_YIELD_SLEEP_MS` (10 ms).
    ///
    /// When `min_interval_ms > 0`, a trigger that arrives sooner than that interval
    /// after the previous actual yield is skipped (no synchronize, no sleep).
    ///
    /// Returns `Ok(true)` if a yield occurred, `Ok(false)` otherwise.
    pub fn step_and_yield_hip(
        &mut self,
        stream: Option<&crate::stream::HipStream>,
    ) -> Result<bool, crate::error::BackendError> {
        if !self.step() || !self.gate_open() {
            return Ok(false);
        }
        if let Some(s) = stream {
            s.synchronize()?;
        } else {
            let status = unsafe { crate::ffi::kokorin_hip_device_synchronize() };
            crate::ffi::check_hip_status(status, "kokorin_hip_device_synchronize")?;
        }
        std::thread::sleep(std::time::Duration::from_millis(DEFAULT_YIELD_SLEEP_MS));
        self.last_yield = Some(std::time::Instant::now());
        Ok(true)
    }

    /// Whether the time gate permits an actual yield right now: `true` when
    /// the gate is disabled (`min_interval_ms == 0`) or no yield has happened
    /// yet, or `min_interval_ms` has elapsed since the last real yield.
    pub fn gate_open(&self) -> bool {
        match self.last_yield {
            None => true,
            Some(t) => {
                self.min_interval_ms == 0
                    || t.elapsed() >= std::time::Duration::from_millis(self.min_interval_ms)
            }
        }
    }
}
