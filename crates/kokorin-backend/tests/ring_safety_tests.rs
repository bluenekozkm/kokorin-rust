use kokorin_backend::{
    BackendError, DispatchGuard, TileSpec, YieldScheduler, BAND_MIN_RESOLUTION,
    MAX_ELEMS_PER_DISPATCH,
};

#[test]
fn test_full_frame_ge_128_is_strictly_rejected() {
    assert_eq!(BAND_MIN_RESOLUTION, 128);
    let test_heights = [128, 512, 832, 1216];
    let width = 1024;
    let channels = 4;

    for &h in &test_heights {
        let res = TileSpec::full_frame(h, width, channels);
        assert!(
            res.is_err(),
            "TileSpec::full_frame({h}, {width}, {channels}) should have been rejected"
        );
        match res.unwrap_err() {
            BackendError::UnboundedFullFrame { height, width: w } => {
                assert_eq!(height, h);
                assert_eq!(w, width);
            }
            other => panic!("Expected UnboundedFullFrame, got: {other:?}"),
        }
    }
}

#[test]
fn test_full_frame_lt_128_is_allowed() {
    let allowed_heights = [1, 16, 32, 64, 127];
    let width = 64;
    let channels = 4;

    for &h in &allowed_heights {
        let res = TileSpec::full_frame(h, width, channels);
        assert!(
            res.is_ok(),
            "TileSpec::full_frame({h}, {width}, {channels}) should be allowed"
        );
        let spec = res.unwrap();
        assert_eq!(spec.rows, h);
        assert_eq!(spec.height, h);
        assert_eq!(spec.cols, width);
        assert_eq!(spec.width, width);
        assert_eq!(spec.channels, channels);
        assert!(!spec.is_band_or_tiled);
        assert_eq!(spec.start_row, 0);
        assert_eq!(spec.start_col, 0);
        assert!(spec.validate().is_ok());
    }
}

#[test]
fn test_banded_tiles_are_always_accepted() {
    let total_height = 1216;
    let width = 1216;
    let channels = 4;

    // Test bands with height 32
    for start_row in (0..total_height).step_by(32) {
        let num_rows = std::cmp::min(32, total_height - start_row);
        let res = TileSpec::banded(start_row, num_rows, width, channels);
        assert!(
            res.is_ok(),
            "Band at start_row={start_row}, num_rows={num_rows} should be accepted"
        );
        let spec = res.unwrap();
        assert_eq!(spec.rows, num_rows);
        assert_eq!(spec.cols, width);
        assert_eq!(spec.start_row, start_row);
        assert!(spec.is_band_or_tiled);
        assert!(spec.validate().is_ok());
    }

    // Test bands with height 64
    for start_row in (0..total_height).step_by(64) {
        let num_rows = std::cmp::min(64, total_height - start_row);
        let res = TileSpec::banded(start_row, num_rows, width, channels);
        assert!(
            res.is_ok(),
            "Band at start_row={start_row}, num_rows={num_rows} should be accepted"
        );
        let spec = res.unwrap();
        assert_eq!(spec.rows, num_rows);
        assert_eq!(spec.cols, width);
        assert_eq!(spec.start_row, start_row);
        assert!(spec.is_band_or_tiled);
        assert!(spec.validate().is_ok());
    }
}

#[test]
fn test_dispatch_guard_intercepts_unbounded() {
    let mut guard = DispatchGuard::new();
    assert_eq!(guard.dispatch_count(), 0);

    // Attempt an unbounded full frame launch (832x1216, height >= 128)
    // Manually created or unvalidated spec
    let unbounded_spec = TileSpec {
        rows: 832,
        cols: 1216,
        channels: 4,
        height: 832,
        width: 1216,
        is_band_or_tiled: false,
        start_row: 0,
        start_col: 0,
    };

    let executed = std::sync::atomic::AtomicBool::new(false);
    let res = guard.launch(&unbounded_spec, || {
        executed.store(true, std::sync::atomic::Ordering::SeqCst);
        "payload"
    });

    assert!(res.is_err(), "Guard must reject unbounded dispatch");
    assert!(
        !executed.load(std::sync::atomic::Ordering::SeqCst),
        "Closure must NOT be executed on rejected dispatch"
    );
    assert_eq!(
        guard.dispatch_count(),
        0,
        "Dispatch counter must not increment on failure"
    );

    match res.unwrap_err() {
        BackendError::UnboundedFullFrame { height, width } => {
            assert_eq!(height, 832);
            assert_eq!(width, 1216);
        }
        other => panic!("Expected UnboundedFullFrame, got: {other:?}"),
    }

    // Now launch a valid bounded band dispatch
    let valid_spec = TileSpec::banded(0, 32, 1216, 4).expect("Valid band spec");
    let res = guard.launch(&valid_spec, || 42);
    assert_eq!(res.expect("Launch should succeed"), 42);
    assert_eq!(
        guard.dispatch_count(),
        1,
        "Dispatch count should increment to 1"
    );

    // Another valid dispatch
    let valid_spec_2 = TileSpec::banded(32, 32, 1216, 4).expect("Valid band spec 2");
    let res_2 = guard.launch(&valid_spec_2, || 99);
    assert_eq!(res_2.expect("Launch should succeed"), 99);
    assert_eq!(
        guard.dispatch_count(),
        2,
        "Dispatch count should increment to 2"
    );
}

#[test]
fn test_yield_scheduler_cadence() {
    let mut sched = YieldScheduler::new(4);
    assert_eq!(sched.counter, 0);
    assert_eq!(sched.yield_count, 0);

    // Step 1: counter 1 -> false
    assert!(!sched.step());
    assert_eq!(sched.counter, 1);
    assert_eq!(sched.yield_count, 0);

    // Step 2: counter 2 -> false
    assert!(!sched.step());
    assert_eq!(sched.counter, 2);
    assert_eq!(sched.yield_count, 0);

    // Step 3: counter 3 -> false
    assert!(!sched.step());
    assert_eq!(sched.counter, 3);
    assert_eq!(sched.yield_count, 0);

    // Step 4: counter reached 4 -> true, resets counter, increments yield_count
    assert!(sched.step());
    assert_eq!(sched.counter, 0);
    assert_eq!(sched.yield_count, 1);

    // Cycle repeats: 5, 6, 7 false, 8 true
    assert!(!sched.step());
    assert_eq!(sched.counter, 1);
    assert!(!sched.step());
    assert_eq!(sched.counter, 2);
    assert!(!sched.step());
    assert_eq!(sched.counter, 3);
    assert!(sched.step());
    assert_eq!(sched.counter, 0);
    assert_eq!(sched.yield_count, 2);
}

#[test]
fn test_zero_dimensions_rejected() {
    assert!(TileSpec::full_frame(0, 64, 4).is_err());
    assert!(TileSpec::full_frame(64, 0, 4).is_err());
    assert!(TileSpec::full_frame(64, 64, 0).is_err());
    assert!(TileSpec::banded(0, 0, 64, 4).is_err());
    assert!(TileSpec::banded(0, 32, 0, 4).is_err());
}

#[test]
fn test_yield_scheduler_reset() {
    let mut sched = YieldScheduler::new(4);
    sched.step();
    sched.step();
    assert_eq!(sched.counter, 2);
    sched.reset();
    assert_eq!(sched.counter, 0);
    assert_eq!(sched.yield_count, 0);

    // Yield every 0 disables yielding
    let mut disabled_sched = YieldScheduler::new(0);
    for _ in 0..10 {
        assert!(!disabled_sched.step());
    }
}

#[test]
fn test_max_elems_per_dispatch_enforced() {
    // Attempting a tile that exceeds MAX_ELEMS_PER_DISPATCH
    let spec = TileSpec {
        rows: 100,
        cols: 100_000,
        channels: 100, // 100 * 100,000 * 100 = 1,000,000,000 > MAX_ELEMS_PER_DISPATCH
        height: 100,
        width: 100_000,
        is_band_or_tiled: true,
        start_row: 0,
        start_col: 0,
    };
    assert!(spec.num_elements() > MAX_ELEMS_PER_DISPATCH);
    assert!(matches!(
        spec.validate().unwrap_err(),
        BackendError::DispatchRejected(_)
    ));
}
