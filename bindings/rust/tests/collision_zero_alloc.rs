//! Four-layer zero-allocation proof for Gobot M1.4 real-time Coal collision
//! queries and authoritative batch geometric helpers.
//!
//! Layers verified (with live positive controls for every active layer):
//! 1. Rust `#[global_allocator]` wrapping `System`.
//! 2. Linux/glibc `dlsym(RTLD_NEXT, ...)` interposition of `malloc`, `calloc`,
//!    `realloc`, `posix_memalign`, `aligned_alloc`, `memalign`, and `free`.
//! 3. Under `--features alloc-check`: C++ `operator new/delete` counters.
//! 4. Under `--features alloc-check`: Eigen `EIGEN_NO_MALLOC` (`-UNDEBUG`)
//!    propagated into BOTH `gobot_core` AND `gobot_vendored_coal`!
//!
//! Specifically exercises:
//! - **First-ever penetrating EPA query** on a brand-new unwarmed `CollisionSolver`
//!   (proving upfront `epa.reset()` eliminates lazy `sv_store`/`fc_store` allocs).
//! - 128-vertex convex hull with `swept_sphere_radius` (`neighbors == nullptr`).
//! - Collinear-simplex retry fallback recovery.
//! - Batch `transform_aabbs`, `broad_phase_batch`, `distance_batch`,
//!   `prepare_witness_context`, and `witness_slopes_batch`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::Mutex;
use std::thread;

use gobot::{
    alloc_check_is_enabled, broad_phase_batch, broad_phase_lower_bound, global_alloc_counts,
    probe_trigger_cpp_new_alloc, probe_trigger_eigen_alloc, reset_global_alloc_counts,
    reset_thread_alloc_counts, set_global_alloc_counting, thread_alloc_counts, transform_aabbs,
    AabbSlot, BroadPhaseResult, CollisionBatchQuery, CollisionDistanceOutcome,
    CollisionDistanceSlot, CollisionPairIndex, CollisionShapeRef, CollisionSolver, ControlSdk,
    Transform3, ALLOC_CHECK_ENABLED,
};

struct CountingAllocator;

thread_local! {
    static COUNTING_RUST_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static RUST_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING_RUST_ALLOCS.with(|active| {
            if active.get() {
                RUST_ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNTING_RUST_ALLOCS.with(|active| {
            if active.get() {
                RUST_ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

static TEST_SERIAL_LOCK: Mutex<()> = Mutex::new(());

struct GlobalAllocGuard;

impl GlobalAllocGuard {
    fn start() -> Self {
        if ALLOC_CHECK_ENABLED {
            reset_global_alloc_counts().expect("reset global");
            set_global_alloc_counting(true).expect("enable global");
        }
        Self
    }
}

impl Drop for GlobalAllocGuard {
    fn drop(&mut self) {
        if ALLOC_CHECK_ENABLED {
            let _ = set_global_alloc_counting(false);
        }
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod libc_alloc_hook {
    use core::ffi::{c_char, c_void};
    use core::ptr::{null_mut, write_bytes};
    use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};

    const RTLD_NEXT: *mut c_void = -1isize as *mut c_void;
    const BOOTSTRAP_SIZE: usize = 64 * 1024;

    #[repr(align(16))]
    #[allow(dead_code)]
    struct BootstrapBuf([u8; BOOTSTRAP_SIZE]);
    static mut BOOTSTRAP: BootstrapBuf = BootstrapBuf([0; BOOTSTRAP_SIZE]);
    static BOOTSTRAP_POS: AtomicUsize = AtomicUsize::new(0);

    static ACTIVE_THREAD: AtomicU64 = AtomicU64::new(0);
    static LIBC_ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);

    static REAL_MALLOC: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    static REAL_CALLOC: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    static REAL_REALLOC: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    static REAL_POSIX_MEMALIGN: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    static REAL_ALIGNED_ALLOC: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    static REAL_MEMALIGN: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    static REAL_FREE: AtomicPtr<c_void> = AtomicPtr::new(null_mut());

    #[link(name = "dl")]
    extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    extern "C" {
        fn pthread_self() -> u64;
    }

    #[inline]
    fn is_bootstrap_ptr(ptr: *mut c_void) -> bool {
        let addr = ptr as usize;
        let base = core::ptr::addr_of!(BOOTSTRAP) as usize;
        addr >= base && (addr - base) < BOOTSTRAP_SIZE
    }

    unsafe fn bootstrap_alloc(size: usize, align: usize) -> *mut c_void {
        let a = align.max(16);
        if !a.is_power_of_two() {
            return null_mut();
        }
        let header = core::mem::size_of::<usize>();
        let payload = size.max(1);
        let base_ptr = core::ptr::addr_of_mut!(BOOTSTRAP) as *mut u8;
        let base = base_ptr as usize;
        loop {
            let cur = BOOTSTRAP_POS.load(Ordering::Relaxed);
            let Some(min_offset) = cur.checked_add(header) else {
                return null_mut();
            };
            let Some(min_addr) = base.checked_add(min_offset) else {
                return null_mut();
            };
            let Some(aligned_sum) = min_addr.checked_add(a - 1) else {
                return null_mut();
            };
            let aligned_addr = aligned_sum & !(a - 1);
            let ptr_offset = aligned_addr - base;
            let Some(next) = ptr_offset.checked_add(payload) else {
                return null_mut();
            };
            if next > BOOTSTRAP_SIZE {
                return null_mut();
            }
            if BOOTSTRAP_POS
                .compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::Relaxed)
                .is_ok()
            {
                let ptr = base_ptr.add(ptr_offset);
                *(ptr as *mut usize).sub(1) = size;
                write_bytes(ptr, 0, size);
                return ptr as *mut c_void;
            }
        }
    }

    #[inline]
    unsafe fn resolve(slot: &AtomicPtr<c_void>, sym: &'static [u8]) -> *mut c_void {
        let p = slot.load(Ordering::Acquire);
        if !p.is_null() {
            return p;
        }
        let resolved = dlsym(RTLD_NEXT, sym.as_ptr() as *const c_char);
        if !resolved.is_null() {
            slot.store(resolved, Ordering::Release);
        }
        resolved
    }

    #[inline]
    unsafe fn record_if_active() {
        let target = ACTIVE_THREAD.load(Ordering::Relaxed);
        if target != 0 && pthread_self() == target {
            LIBC_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn start_counting() {
        unsafe {
            let _ = resolve(&REAL_MALLOC, b"malloc\0");
            let _ = resolve(&REAL_CALLOC, b"calloc\0");
            let _ = resolve(&REAL_REALLOC, b"realloc\0");
            let _ = resolve(&REAL_POSIX_MEMALIGN, b"posix_memalign\0");
            let _ = resolve(&REAL_ALIGNED_ALLOC, b"aligned_alloc\0");
            let _ = resolve(&REAL_MEMALIGN, b"memalign\0");
            let _ = resolve(&REAL_FREE, b"free\0");
            LIBC_ALLOC_COUNT.store(0, Ordering::SeqCst);
            ACTIVE_THREAD.store(pthread_self(), Ordering::SeqCst);
        }
    }

    pub fn stop_counting() -> u64 {
        ACTIVE_THREAD.store(0, Ordering::SeqCst);
        LIBC_ALLOC_COUNT.load(Ordering::SeqCst)
    }

    #[no_mangle]
    pub unsafe extern "C" fn malloc(size: usize) -> *mut c_void {
        let f = resolve(&REAL_MALLOC, b"malloc\0");
        if f.is_null() {
            return bootstrap_alloc(size, 16);
        }
        record_if_active();
        let func: unsafe extern "C" fn(usize) -> *mut c_void = core::mem::transmute(f);
        func(size)
    }

    #[no_mangle]
    pub unsafe extern "C" fn calloc(nmemb: usize, size: usize) -> *mut c_void {
        let p = REAL_CALLOC.load(Ordering::Acquire);
        if p.is_null() {
            let Some(total) = nmemb.checked_mul(size) else {
                return null_mut();
            };
            return bootstrap_alloc(total, 16);
        }
        record_if_active();
        let func: unsafe extern "C" fn(usize, usize) -> *mut c_void = core::mem::transmute(p);
        func(nmemb, size)
    }

    #[no_mangle]
    pub unsafe extern "C" fn realloc(ptr: *mut c_void, size: usize) -> *mut c_void {
        if is_bootstrap_ptr(ptr) {
            if size == 0 {
                return null_mut();
            }
            let old_size = *(ptr as *const usize).sub(1);
            let new_ptr = bootstrap_alloc(size, 16);
            if !new_ptr.is_null() {
                core::ptr::copy_nonoverlapping(
                    ptr as *const u8,
                    new_ptr as *mut u8,
                    old_size.min(size),
                );
            }
            return new_ptr;
        }
        let f = resolve(&REAL_REALLOC, b"realloc\0");
        if f.is_null() {
            return null_mut();
        }
        record_if_active();
        let func: unsafe extern "C" fn(*mut c_void, usize) -> *mut c_void = core::mem::transmute(f);
        func(ptr, size)
    }

    #[no_mangle]
    pub unsafe extern "C" fn posix_memalign(
        memptr: *mut *mut c_void,
        align: usize,
        size: usize,
    ) -> i32 {
        let f = resolve(&REAL_POSIX_MEMALIGN, b"posix_memalign\0");
        if f.is_null() {
            *memptr = bootstrap_alloc(size, align);
            return if (*memptr).is_null() { 12 } else { 0 };
        }
        record_if_active();
        let func: unsafe extern "C" fn(*mut *mut c_void, usize, usize) -> i32 =
            core::mem::transmute(f);
        func(memptr, align, size)
    }

    #[no_mangle]
    pub unsafe extern "C" fn aligned_alloc(align: usize, size: usize) -> *mut c_void {
        let f = resolve(&REAL_ALIGNED_ALLOC, b"aligned_alloc\0");
        if f.is_null() {
            return bootstrap_alloc(size, align);
        }
        record_if_active();
        let func: unsafe extern "C" fn(usize, usize) -> *mut c_void = core::mem::transmute(f);
        func(align, size)
    }

    #[no_mangle]
    pub unsafe extern "C" fn memalign(align: usize, size: usize) -> *mut c_void {
        let f = resolve(&REAL_MEMALIGN, b"memalign\0");
        if f.is_null() {
            return bootstrap_alloc(size, align);
        }
        record_if_active();
        let func: unsafe extern "C" fn(usize, usize) -> *mut c_void = core::mem::transmute(f);
        func(align, size)
    }

    #[no_mangle]
    pub unsafe extern "C" fn free(ptr: *mut c_void) {
        if ptr.is_null() || is_bootstrap_ptr(ptr) {
            return;
        }
        let f = resolve(&REAL_FREE, b"free\0");
        if !f.is_null() {
            let func: unsafe extern "C" fn(*mut c_void) = core::mem::transmute(f);
            func(ptr);
        }
    }
}

fn rot_xyz(rx: f64, ry: f64, rz: f64) -> [f64; 9] {
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();
    [
        cz * cy,
        cz * sy * sx - sz * cx,
        cz * sy * cx + sz * sx,
        sz * cy,
        sz * sy * sx + cz * cx,
        sz * sy * cx - cz * sx,
        -sy,
        cy * sx,
        cy * cx,
    ]
}

fn fibonacci_sphere_vertices(count: usize, radius: f64) -> Vec<[f64; 3]> {
    let golden = core::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    (0..count)
        .map(|i| {
            let y = 1.0 - (2.0 * i as f64 + 1.0) / count as f64;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let th = golden * i as f64;
            [radius * th.cos() * r, radius * y, radius * th.sin() * r]
        })
        .collect()
}

#[test]
fn positive_controls_prove_all_enabled_allocation_layers_fire() {
    let _serial = TEST_SERIAL_LOCK.lock().unwrap();
    let _sdk = ControlSdk::connect().expect("connect");
    assert_eq!(alloc_check_is_enabled(), ALLOC_CHECK_ENABLED);

    // Layer 1 + Layer 2 positive control: Rust Box -> libc malloc.
    RUST_ALLOC_COUNT.with(|c| c.set(0));
    COUNTING_RUST_ALLOCS.with(|a| a.set(true));
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    libc_alloc_hook::start_counting();

    let boxed = black_box(Box::new([42_u64; 32]));
    assert_eq!(black_box(boxed[0]), 42);
    drop(boxed);

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    let libc_count = libc_alloc_hook::stop_counting();
    COUNTING_RUST_ALLOCS.with(|a| a.set(false));
    let rust_count = RUST_ALLOC_COUNT.with(Cell::get);
    assert!(rust_count >= 1, "Layer 1 Rust allocator detector must fire");
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    assert!(libc_count >= 1, "Layer 2 libc malloc interposer must fire");

    if ALLOC_CHECK_ENABLED {
        reset_thread_alloc_counts().unwrap();
        let _ = probe_trigger_cpp_new_alloc().unwrap();
        let _ = probe_trigger_eigen_alloc().unwrap();
        let c = thread_alloc_counts().unwrap();
        assert!(c.cpp_new_count >= 2 && c.cpp_delete_count >= 2);
        assert!(c.eigen_malloc_count >= 1);
    }
}

#[test]
fn collision_hot_loop_including_first_penetration_epa_and_batches_is_zero_alloc() {
    let _serial = TEST_SERIAL_LOCK.lock().unwrap();
    let sdk = ControlSdk::connect().expect("connect");

    let cloud128 = fibonacci_sphere_vertices(128, 0.07);
    let shapes_owned = [
        sdk.create_sphere(0.06).unwrap(),
        sdk.create_capsule(0.03, 0.35).unwrap(),
        sdk.create_box([0.12, 0.07, 0.05]).unwrap(),
        sdk.create_cylinder(0.028, 0.05).unwrap(),
        sdk.create_ellipsoid([0.08, 0.05, 0.09]).unwrap(),
        sdk.create_halfspace([0.0, 0.0, 1.0], 0.0).unwrap(),
        sdk.create_convex_points(&cloud128, 0.005).unwrap(),
    ];
    let shape_refs: [CollisionShapeRef<'_>; 7] =
        core::array::from_fn(|i| shapes_owned[i].as_shape_ref());

    // Brand-new unwarmed solver: FIRST query will be a deep penetrating EPA query!
    let mut fresh_solver = sdk.create_collision_solver().unwrap();

    let tf_box_a = Transform3::from_pos_rot_row_major([0.0, 0.0, 0.40], rot_xyz(0.2, -0.3, 0.4));
    let tf_cvx_pen =
        Transform3::from_pos_rot_row_major([0.06, 0.01, 0.41], rot_xyz(-0.3, 0.2, 0.5));
    let tf_cap_col = Transform3::from_pos_rot_row_major(
        [0.3, 0.0, 0.37999999999999995],
        [
            1.0,
            0.0,
            0.0,
            0.0,
            2.220446049250313e-16,
            -1.0,
            0.0,
            1.0,
            2.220446049250313e-16,
        ],
    );
    let tf_cyl_col = Transform3::from_pos_rot_row_major(
        [0.13835336888480798, 0.32712991810177683, 0.5604302522034967],
        [
            0.699931298882971,
            0.17763673550142559,
            -0.6917668444240399,
            -0.4101056101141519,
            0.892943233412283,
            -0.18564959050888447,
            0.5847303356222393,
            0.4136394228112376,
            0.6978487389825175,
        ],
    );
    let tfs = [
        Transform3::from_pos_rot_row_major([0.45, -0.25, 0.50], rot_xyz(0.1, 0.2, 0.3)),
        tf_cap_col,
        tf_box_a,
        tf_cyl_col,
        Transform3::from_pos_rot_row_major([-0.30, 0.35, 0.45], rot_xyz(-0.4, 0.6, -0.2)),
        Transform3::IDENTITY,
        tf_cvx_pen,
    ];

    let pairs = [
        CollisionPairIndex::new(2, 6),
        CollisionPairIndex::new(1, 3),
        CollisionPairIndex::new(0, 4),
        CollisionPairIndex::new(2, 5),
        CollisionPairIndex::new(6, 5),
    ];
    let queries = [
        CollisionBatchQuery::new(2, 6),
        CollisionBatchQuery::new(1, 3),
        CollisionBatchQuery::new(0, 4).with_upper_bound(0.15),
        CollisionBatchQuery::new(2, 5),
        CollisionBatchQuery::new(6, 5),
    ];
    let mut bp_ws = sdk.create_broad_phase_workspace(320).unwrap();
    let mut aabb_slots = [AabbSlot::default(); 7];
    let mut bp_slots = [BroadPhaseResult::default(); 5];
    let mut bp_ws_slots = [BroadPhaseResult::default(); 5];
    let mut dist_slots = [CollisionDistanceSlot::default(); 5];
    let tangents: [[f64; 3]; 15] = core::array::from_fn(|j| {
        [
            (0.25 * j as f64).cos(),
            (0.4 * j as f64).sin(),
            0.1 * (j as f64 % 3.0),
        ]
    });
    let caps = [0.20_f64; 15];
    let mut slopes_pos = [0.0_f64; 15];
    let mut slopes_neg = [0.0_f64; 15];

    let _global_guard = GlobalAllocGuard::start();
    if ALLOC_CHECK_ENABLED {
        reset_thread_alloc_counts().unwrap();
    }
    RUST_ALLOC_COUNT.with(|c| c.set(0));
    COUNTING_RUST_ALLOCS.with(|a| a.set(true));
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    libc_alloc_hook::start_counting();

    // 1. FIRST-EVER query on fresh_solver is a penetrating Box vs 128-vertex Convex (EPA!).
    let first_pen = fresh_solver
        .distance(&shapes_owned[2], &tf_box_a, &shapes_owned[6], &tf_cvx_pen)
        .unwrap();
    match first_pen {
        CollisionDistanceOutcome::Certified(c) => {
            assert!(c.penetrating && c.distance_m < 0.0);
        }
        other => panic!("expected Certified penetrating EPA result, got {other:?}"),
    }

    // 2. Sustained hot loop across all single & batch collision/geometry APIs.
    for _ in 0..80 {
        transform_aabbs(&shape_refs, &tfs, &mut aabb_slots).unwrap();
        broad_phase_batch(&shape_refs, &tfs, &pairs, &mut bp_slots).unwrap();
        bp_ws
            .broad_phase_batch(&shape_refs, &tfs, &pairs, &mut bp_ws_slots)
            .unwrap();
        let _ = broad_phase_lower_bound(&shapes_owned[2], &tf_box_a, &shapes_owned[5], &tfs[5])
            .unwrap();
        fresh_solver
            .distance_batch(&shape_refs, &tfs, &queries, &mut dist_slots)
            .unwrap();

        if let CollisionDistanceOutcome::Certified(c) = dist_slots[4].outcome() {
            let ctx = shapes_owned[6]
                .prepare_witness_context(&tf_cvx_pen, c.normal_a_to_b, c.point_a)
                .unwrap();
            shapes_owned[6]
                .witness_slopes_batch(
                    &ctx,
                    &tf_cvx_pen,
                    &tangents,
                    &caps,
                    &mut slopes_pos,
                    &mut slopes_neg,
                )
                .unwrap();
        }
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    let libc_hot = libc_alloc_hook::stop_counting();
    COUNTING_RUST_ALLOCS.with(|a| a.set(false));
    let rust_hot = RUST_ALLOC_COUNT.with(Cell::get);

    assert_eq!(rust_hot, 0, "Layer 1 Rust heap allocations must be 0");
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    assert_eq!(libc_hot, 0, "Layer 2 libc heap allocations must be 0");

    if ALLOC_CHECK_ENABLED {
        let tc = thread_alloc_counts().unwrap();
        let gc = global_alloc_counts().unwrap();
        assert_eq!(
            (tc.cpp_new_count, tc.cpp_delete_count, tc.eigen_malloc_count),
            (0, 0, 0),
            "Layers 3+4 thread C++/Eigen allocs must be 0: {tc:?}"
        );
        assert_eq!(
            (gc.cpp_new_count, gc.cpp_delete_count, gc.eigen_malloc_count),
            (0, 0, 0),
            "Layers 3+4 global C++/Eigen allocs must be 0: {gc:?}"
        );
    }
}

#[test]
fn cross_thread_worker_handoff_zero_alloc() {
    let _serial = TEST_SERIAL_LOCK.lock().unwrap();
    let sdk = ControlSdk::connect().expect("connect");
    let box_s = sdk.create_box([0.1, 0.1, 0.1]).unwrap();
    let cyl_s = sdk.create_cylinder(0.05, 0.12).unwrap();
    let mut solver = CollisionSolver::new().unwrap();

    thread::spawn(move || {
        let tf_a = Transform3::IDENTITY;
        let tf_b = Transform3::from_pos_rot_row_major([0.11, 0.0, 0.0], rot_xyz(0.1, -0.2, 0.3));
        if ALLOC_CHECK_ENABLED {
            reset_thread_alloc_counts().unwrap();
        }
        RUST_ALLOC_COUNT.with(|c| c.set(0));
        COUNTING_RUST_ALLOCS.with(|a| a.set(true));
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        libc_alloc_hook::start_counting();

        for _ in 0..50 {
            let out = solver.distance(&box_s, &tf_a, &cyl_s, &tf_b).unwrap();
            assert!(matches!(out, CollisionDistanceOutcome::Certified(_)));
        }

        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        let libc_hot = libc_alloc_hook::stop_counting();
        COUNTING_RUST_ALLOCS.with(|a| a.set(false));
        assert_eq!(RUST_ALLOC_COUNT.with(Cell::get), 0);
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        assert_eq!(libc_hot, 0);
        if ALLOC_CHECK_ENABLED {
            let tc = thread_alloc_counts().unwrap();
            assert_eq!(
                (tc.cpp_new_count, tc.cpp_delete_count, tc.eigen_malloc_count),
                (0, 0, 0)
            );
        }
    })
    .join()
    .expect("worker thread joined");
}
