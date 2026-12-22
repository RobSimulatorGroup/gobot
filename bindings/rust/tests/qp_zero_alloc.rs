//! Four-layer zero-allocation proof for Gobot M1.3 `ProxQpSolver::solve`.
//!
//! Combines four independent allocation detectors:
//! 1. Thread-local Rust `#[global_allocator]` wrapping `System` (Rust heap allocs).
//! 2. On Linux/glibc: direct interposition of `malloc`, `calloc`, `realloc`,
//!    `posix_memalign`, `aligned_alloc`, `memalign`, and `free` via
//!    `dlsym(RTLD_NEXT, ...)` catching every C / C++ / Eigen / `veg` / Rust
//!    allocation on the active thread.
//! 3. Under `--features alloc-check`: C++ `operator new` / `operator delete`
//!    (scalar, array, aligned, nothrow) via Gobot's single-owner allocator.
//! 4. Under `--features alloc-check`: compile-time Eigen `EIGEN_NO_MALLOC` with
//!    `-UNDEBUG` routed to thread-local & atomic global counters.
//!
//! Every enabled layer is proved live by positive controls (`> 0` on deliberate
//! allocations), while disabled builds fail closed with `Status::Unsupported`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::Mutex;
use std::thread;

use gobot::{
    alloc_check_is_enabled, evaluate_kkt, probe_trigger_cpp_new_aligned_alloc,
    probe_trigger_cpp_new_alloc, probe_trigger_cpp_new_nothrow_alloc, probe_trigger_eigen_alloc,
    reset_global_alloc_counts, reset_thread_alloc_counts, set_global_alloc_counting,
    thread_alloc_counts, validate_qp, verify_primal_infeasibility_certificate, ControlSdk,
    QpProblemView, QpSettings, QpSolution, QpStatus, Status, ALLOC_CHECK_ENABLED, MAX_QP_EQ,
    MAX_QP_INEQ,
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

    unsafe fn bootstrap_calloc(nmemb: usize, size: usize) -> *mut c_void {
        let Some(total) = nmemb.checked_mul(size) else {
            return null_mut();
        };
        bootstrap_alloc(total, 16)
    }

    pub unsafe fn bootstrap_realloc_preserves_data_probe() {
        assert!(bootstrap_alloc(usize::MAX, 16).is_null());
        assert!(bootstrap_alloc(16, 24).is_null());
        assert!(bootstrap_calloc((usize::MAX / 2) + 1, 2).is_null());

        let old_ptr = bootstrap_alloc(16, 16) as *mut u8;
        assert!(!old_ptr.is_null());
        for i in 0..16 {
            *old_ptr.add(i) = 37u8.wrapping_add(i as u8);
        }
        let p64 = bootstrap_alloc(32, 64) as *mut u8;
        assert!(!p64.is_null());
        assert_eq!((p64 as usize) % 64, 0);

        let new_ptr = realloc(old_ptr as *mut c_void, 32) as *mut u8;
        assert!(!new_ptr.is_null());
        for i in 0..16 {
            assert_eq!(*new_ptr.add(i), 37u8.wrapping_add(i as u8));
        }
        free(new_ptr as *mut c_void);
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
            return bootstrap_calloc(nmemb, size);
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

    pub unsafe fn deliberate_malloc_probe() {
        let p = core::hint::black_box(malloc(128));
        assert!(!p.is_null());
        core::ptr::write_volatile(p as *mut u8, 7);
        free(core::hint::black_box(p));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FourLayerCounts {
    rust: usize,
    libc_malloc: u64,
    cpp_new: u64,
    cpp_delete: u64,
    eigen: u64,
}

impl FourLayerCounts {
    fn is_zero(self) -> bool {
        self.rust == 0
            && self.libc_malloc == 0
            && self.cpp_new == 0
            && self.cpp_delete == 0
            && self.eigen == 0
    }
}

fn measure_four_layers<R>(f: impl FnOnce() -> R) -> (R, FourLayerCounts) {
    RUST_ALLOC_COUNT.with(|c| c.set(0));
    if ALLOC_CHECK_ENABLED {
        reset_thread_alloc_counts().expect("reset_thread_alloc_counts");
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    libc_alloc_hook::start_counting();

    COUNTING_RUST_ALLOCS.with(|a| a.set(true));
    let result = f();
    COUNTING_RUST_ALLOCS.with(|a| a.set(false));

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    let libc_malloc = libc_alloc_hook::stop_counting();
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    let libc_malloc = 0;

    let rust = RUST_ALLOC_COUNT.with(Cell::get);
    let (cpp_new, cpp_delete, eigen) = if ALLOC_CHECK_ENABLED {
        let c = thread_alloc_counts().expect("thread_alloc_counts");
        (c.cpp_new_count, c.cpp_delete_count, c.eigen_malloc_count)
    } else {
        (0, 0, 0)
    };

    (
        result,
        FourLayerCounts {
            rust,
            libc_malloc,
            cpp_new,
            cpp_delete,
            eigen,
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn fill_synthetic_wbc_frame(
    frame: usize,
    n: usize,
    m_eq: usize,
    m_ineq: usize,
    h: &mut [f64],
    g: &mut [f64],
    a_eq: &mut [f64],
    b_eq: &mut [f64],
    a_ineq: &mut [f64],
    u_ineq: &mut [f64],
    lb: &mut [f64],
    ub: &mut [f64],
) {
    h[..n * n].fill(0.0);
    for i in 0..n {
        h[i * n + i] = 4.5 + 0.1 * (i as f64);
        if i + 1 < n {
            h[i * n + (i + 1)] = 0.2;
            h[(i + 1) * n + i] = 0.2;
        }
        g[i] = ((frame + i + 1) as f64 * 0.19).sin() * 1.4;
        lb[i] = -1.5;
        ub[i] = 1.5;
    }
    a_eq[..m_eq * n].fill(0.0);
    for r in 0..m_eq {
        a_eq[r * n + r] = 1.0;
        a_eq[r * n + ((r + 6) % n)] = 0.3;
        b_eq[r] = 0.12 * ((frame + r) as f64 * 0.13).cos();
    }
    a_ineq[..m_ineq * n].fill(0.0);
    for r in 0..m_ineq {
        let c0 = r % n;
        let c1 = (r * 5 + 3) % n;
        let sgn = if r % 2 == 0 { 1.0 } else { -1.0 };
        a_ineq[r * n + c0] = sgn * 0.85;
        if c1 != c0 {
            a_ineq[r * n + c1] = -0.25 * sgn;
        }
        u_ineq[r] = 0.95 + 0.015 * (r as f64);
    }
}

#[test]
fn positive_controls_fire_across_all_active_layers() {
    let _serial = TEST_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(alloc_check_is_enabled(), ALLOC_CHECK_ENABLED);

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc_alloc_hook::bootstrap_realloc_preserves_data_probe();
    }

    // 1) Rust Box allocation triggers Rust allocator + libc malloc.
    let (boxed, rust_c) = measure_four_layers(|| {
        let mut b = black_box(Box::new([0_u64; 32]));
        b[0] = 42;
        black_box(b)
    });
    assert_eq!(boxed[0], 42);
    assert!(rust_c.rust > 0, "Rust allocator failed to fire: {rust_c:?}");
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    assert!(
        rust_c.libc_malloc > 0,
        "libc hook failed to see Rust alloc: {rust_c:?}"
    );

    // 2) Direct libc malloc probe.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        let (_, libc_c) = measure_four_layers(|| unsafe {
            libc_alloc_hook::deliberate_malloc_probe();
        });
        assert!(
            libc_c.libc_malloc > 0,
            "libc hook failed on direct malloc: {libc_c:?}"
        );
    }

    // 3) & 4) C++ operator new/delete (all forms) + Eigen EIGEN_NO_MALLOC.
    if ALLOC_CHECK_ENABLED {
        let (sum, eigen_c) = measure_four_layers(|| probe_trigger_eigen_alloc().expect("eigen"));
        assert!((sum - 80.0).abs() < 1e-12);
        assert!(
            eigen_c.eigen > 0,
            "Eigen EIGEN_NO_MALLOC failed to fire: {eigen_c:?}"
        );
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        assert!(
            eigen_c.libc_malloc > 0,
            "libc hook failed to see Eigen alloc: {eigen_c:?}"
        );

        let (v, new_c) = measure_four_layers(|| probe_trigger_cpp_new_alloc().expect("cpp new"));
        assert!((v - 3.5).abs() < 1e-12);
        assert!(
            new_c.cpp_new >= 2 && new_c.cpp_delete >= 2,
            "C++ scalar/array new/delete failed to fire: {new_c:?}"
        );
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        assert!(
            new_c.libc_malloc > 0,
            "libc hook failed to see C++ new: {new_c:?}"
        );

        let (va, al_c) =
            measure_four_layers(|| probe_trigger_cpp_new_aligned_alloc(64).expect("aligned"));
        assert!((va - 4.5).abs() < 1e-12);
        assert!(
            al_c.cpp_new >= 1 && al_c.cpp_delete >= 1,
            "C++ aligned new/delete failed to fire: {al_c:?}"
        );

        let (vn, nt_c) =
            measure_four_layers(|| probe_trigger_cpp_new_nothrow_alloc().expect("nothrow"));
        assert!((vn - 5.25).abs() < 1e-12);
        assert!(
            nt_c.cpp_new >= 1 && nt_c.cpp_delete >= 1,
            "C++ nothrow new/delete failed to fire: {nt_c:?}"
        );
    } else {
        assert_eq!(
            probe_trigger_eigen_alloc().unwrap_err().status(),
            Status::Unsupported
        );
        assert_eq!(
            probe_trigger_cpp_new_alloc().unwrap_err().status(),
            Status::Unsupported
        );
        assert_eq!(
            probe_trigger_cpp_new_aligned_alloc(64)
                .unwrap_err()
                .status(),
            Status::Unsupported
        );
        assert_eq!(
            probe_trigger_cpp_new_nothrow_alloc().unwrap_err().status(),
            Status::Unsupported
        );
    }
}

#[test]
fn hot_loop_15dof_and_19dof_proxqp_four_layer_zero_alloc() {
    let _serial = TEST_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let sdk = ControlSdk::connect().expect("connect");
    let settings = QpSettings::default();

    for &(n, max_ineq) in &[(15usize, 64usize), (19usize, MAX_QP_INEQ)] {
        let mut solver = sdk
            .create_proxqp_solver(n, MAX_QP_EQ, max_ineq)
            .expect("create solver");

        let mut h = [0.0_f64; 24 * 24];
        let mut g = [0.0_f64; 24];
        let mut a_eq = [0.0_f64; MAX_QP_EQ * 24];
        let mut b_eq = [0.0_f64; MAX_QP_EQ];
        let mut a_ineq = [0.0_f64; MAX_QP_INEQ * 24];
        let mut u_ineq = [0.0_f64; MAX_QP_INEQ];
        let mut lb = [0.0_f64; 24];
        let mut ub = [0.0_f64; 24];
        let mut sol = QpSolution::default();

        let counts = {
            let _global_guard = GlobalAllocGuard::start();
            let (_, counts) = measure_four_layers(|| {
                for frame in 0..80usize {
                    let m_eq = if frame % 7 == 0 { 0 } else { 6 };
                    let m_ineq = match frame % 4 {
                        0 => 0,
                        1 => 16,
                        2 => 32.min(max_ineq),
                        _ => max_ineq,
                    };
                    fill_synthetic_wbc_frame(
                        frame,
                        n,
                        m_eq,
                        m_ineq,
                        &mut h,
                        &mut g,
                        &mut a_eq,
                        &mut b_eq,
                        &mut a_ineq,
                        &mut u_ineq,
                        &mut lb,
                        &mut ub,
                    );
                    if frame == 30 {
                        // Contradictory box bounds -> Infeasible + automatic reset.
                        lb[0] = 2.0;
                        ub[0] = -2.0;
                    }
                    let prob = QpProblemView {
                        n,
                        h: &h[..n * n],
                        g: &g[..n],
                        a_eq: &a_eq[..m_eq * n],
                        b_eq: &b_eq[..m_eq],
                        a_ineq: &a_ineq[..m_ineq * n],
                        u_ineq: &u_ineq[..m_ineq],
                        lb: Some(&lb[..n]),
                        ub: Some(&ub[..n]),
                    };
                    let s = if frame == 50 {
                        QpSettings {
                            max_iter: 1,
                            ..settings
                        }
                    } else {
                        settings
                    };

                    let _ = black_box(validate_qp(&prob, &s).expect("validate"));
                    solver.solve_into(&prob, &s, &mut sol).expect("solve_into");
                    if frame == 30 {
                        assert_eq!(sol.status, QpStatus::Infeasible);
                    } else if frame != 50 {
                        assert_eq!(sol.status, QpStatus::Optimal);
                        let kkt = evaluate_kkt(
                            &prob,
                            sol.primal(),
                            sol.dual_eq(),
                            sol.dual_ineq(),
                            sol.dual_lb(),
                            sol.dual_ub(),
                        )
                        .expect("kkt");
                        assert!(kkt.satisfies_optimal(&prob, sol.primal(), &s).expect("sat"));
                    }
                    let _ = black_box(
                        verify_primal_infeasibility_certificate(
                            &prob,
                            sol.dual_eq(),
                            sol.dual_ineq(),
                            sol.dual_lb(),
                            sol.dual_ub(),
                        )
                        .expect("farkas"),
                    );
                }
            });
            counts
        };

        if ALLOC_CHECK_ENABLED {
            let gc = gobot::global_alloc_counts().expect("global counts");
            assert!(
                gc.is_zero(),
                "n={n} global C++/Eigen allocs/frees must be 0, got {gc:?}"
            );
        }

        assert!(
            counts.is_zero(),
            "n={n} max_ineq={max_ineq} four-layer hot loop MUST have 0 allocations, got {counts:?}"
        );
    }
}

#[test]
fn cross_thread_worker_handoff_four_layer_zero_alloc() {
    let _serial = TEST_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let sdk = ControlSdk::connect().expect("host connect");
    let mut solver = sdk.create_proxqp_solver(15, 6, 32).expect("host solver");

    let counts = thread::spawn(move || {
        let settings = QpSettings::default();
        let mut h = [0.0_f64; 15 * 15];
        let mut g = [0.0_f64; 15];
        let mut a_eq = [0.0_f64; 6 * 15];
        let mut b_eq = [0.0_f64; 6];
        let mut a_ineq = [0.0_f64; 32 * 15];
        let mut u_ineq = [0.0_f64; 32];
        let mut lb = [0.0_f64; 15];
        let mut ub = [0.0_f64; 15];
        let mut sol = QpSolution::default();

        let c = {
            let _global_guard = GlobalAllocGuard::start();
            let (_, c) = measure_four_layers(|| {
                sdk.verify_fp_environment().expect("worker fp_env");
                for frame in 0..100usize {
                    fill_synthetic_wbc_frame(
                        frame,
                        15,
                        6,
                        32,
                        &mut h,
                        &mut g,
                        &mut a_eq,
                        &mut b_eq,
                        &mut a_ineq,
                        &mut u_ineq,
                        &mut lb,
                        &mut ub,
                    );
                    let prob = QpProblemView {
                        n: 15,
                        h: &h,
                        g: &g,
                        a_eq: &a_eq,
                        b_eq: &b_eq,
                        a_ineq: &a_ineq,
                        u_ineq: &u_ineq,
                        lb: Some(&lb),
                        ub: Some(&ub),
                    };
                    solver
                        .solve_into(&prob, &settings, &mut sol)
                        .expect("solve");
                    assert_eq!(sol.status, QpStatus::Optimal);
                }
            });
            c
        };
        if ALLOC_CHECK_ENABLED {
            let gc = gobot::global_alloc_counts().expect("worker global counts");
            assert!(
                gc.is_zero(),
                "cross-thread worker global C++/Eigen allocs/frees must be 0, got {gc:?}"
            );
        }
        c
    })
    .join()
    .expect("worker thread");

    assert!(
        counts.is_zero(),
        "cross-thread worker hot loop MUST have 0 allocations across all 4 layers, got {counts:?}"
    );
}
