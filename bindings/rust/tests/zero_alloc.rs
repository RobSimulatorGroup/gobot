//! Rust-side zero-allocation verification with positive control.
//!
//! Uses a custom `#[global_allocator]` wrapping `std::alloc::System` to verify
//! that hot-loop `gobot` calls (`solve_spd_3x3`, `fma_probe`, `SpdWorkspace::solve`,
//! `verify_handshake`) perform strictly 0 Rust heap allocations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;

use gobot::{ControlSdk, HandshakeRequirements, SpdWorkspace, MAX_SPD_DIM};

struct CountingAllocator;

static COUNT_ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_ACTIVE.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNT_ACTIVE.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_ACTIVE.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

#[test]
fn hot_loop_zero_rust_allocations_with_positive_control() {
    // 1. Positive control: confirm allocator hook catches real heap allocation.
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNT_ACTIVE.store(true, Ordering::SeqCst);
    let mut probe = Vec::<u64>::with_capacity(32);
    probe.push(black_box(42));
    black_box(&probe);
    COUNT_ACTIVE.store(false, Ordering::SeqCst);
    drop(probe);
    assert!(
        ALLOC_COUNT.load(Ordering::SeqCst) >= 1,
        "positive control must observe >= 1 Rust heap allocation"
    );

    // 2. Cold-path setup: connect + allocate workspace + problem buffers.
    let sdk = ControlSdk::connect().expect("connect");
    let mut ws: SpdWorkspace = sdk.create_spd_workspace(MAX_SPD_DIM).expect("workspace");

    let dim = 15usize;
    let mut a15 = [0.0_f64; 15 * 15];
    let mut x_true = [0.0_f64; 15];
    let mut b15 = [0.0_f64; 15];
    let mut x_out = [0.0_f64; 15];
    for i in 0..dim {
        x_true[i] = 0.25 * (i as f64) - 1.5;
        a15[i * dim + i] = 8.0 + 0.1 * (i as f64);
        if i + 1 < dim {
            a15[(i + 1) * dim + i] = -0.5;
            a15[i * dim + (i + 1)] = -0.5;
        }
    }
    for r in 0..dim {
        let mut s = 0.0;
        for c in 0..dim {
            s += a15[c * dim + r] * x_true[c];
        }
        b15[r] = s;
    }

    let a3 = [4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0];
    let b3 = [4.0, -3.75, -0.5];
    let req = HandshakeRequirements::control_profile();

    // 3. Hot-loop zero-allocation gate.
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNT_ACTIVE.store(true, Ordering::SeqCst);

    let _info = gobot::verify_handshake(&req).expect("handshake");
    gobot::verify_fp_environment().expect("fp_env");
    let _fma = sdk
        .fma_probe(1.0 + 2f64.powi(-27), 1.0 - 2f64.powi(-27), -1.0)
        .expect("fma");
    let _x3 = sdk.solve_spd_3x3(&a3, &b3).expect("3x3");

    for _ in 0..500 {
        let metrics = ws.solve(dim, &a15, &b15, &mut x_out).expect("15x15 solve");
        black_box(metrics);
    }

    COUNT_ACTIVE.store(false, Ordering::SeqCst);
    let observed = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        observed, 0,
        "expected 0 Rust heap allocations in hot loop, observed {observed}"
    );

    for (got, expected) in x_out.iter().zip(x_true.iter()) {
        assert!((got - expected).abs() < 1e-12);
    }

    // 4. Cross-thread worker hot-loop zero-allocation gate (Host-created SDK & workspace).
    let worker_observed = thread::spawn(move || {
        let mut x_worker = [0.0_f64; 15];
        ALLOC_COUNT.store(0, Ordering::SeqCst);
        COUNT_ACTIVE.store(true, Ordering::SeqCst);

        sdk.verify_fp_environment().expect("worker fp_env");
        for _ in 0..500 {
            let x3 = sdk.solve_spd_3x3(&a3, &b3).expect("worker 3x3");
            black_box(x3);
            let metrics = ws
                .solve(dim, &a15, &b15, &mut x_worker)
                .expect("worker 15x15 solve");
            black_box(metrics);
        }

        COUNT_ACTIVE.store(false, Ordering::SeqCst);
        let count = ALLOC_COUNT.load(Ordering::SeqCst);
        for (got, expected) in x_worker.iter().zip(x_true.iter()) {
            assert!((got - expected).abs() < 1e-12);
        }
        count
    })
    .join()
    .expect("zero-alloc worker thread must not panic");

    assert_eq!(
        worker_observed, 0,
        "expected 0 Rust heap allocations in cross-thread worker hot loop, observed {worker_observed}"
    );
}
