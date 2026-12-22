use core::ffi::c_int;
use std::hint::black_box;
use std::thread;

use gobot::{
    abi_version, build_features, build_info, fma_probe, verify_fp_environment, verify_handshake,
    version_string, ControlSdk, Features, HandshakeRequirements, LinkMode, SpdWorkspace, Status,
    ABI_MAJOR, ABI_MINOR, LINK_MODE, MAX_SPD_DIM,
};

fn build_tridiagonal_spd(dim: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut a = vec![0.0_f64; dim * dim];
    let mut x_true = vec![0.0_f64; dim];
    let mut b = vec![0.0_f64; dim];
    for i in 0..dim {
        x_true[i] = 0.15 * (i as f64) - 1.1;
        a[i * dim + i] = 7.0 + 0.1 * (i as f64);
        if i + 1 < dim {
            a[(i + 1) * dim + i] = -0.6;
            a[i * dim + (i + 1)] = -0.6;
        }
    }
    for r in 0..dim {
        let mut sum = 0.0;
        for c in 0..dim {
            sum += a[c * dim + r] * x_true[c];
        }
        b[r] = sum;
    }
    (a, b, x_true)
}

#[test]
fn handshake_and_build_info_contract() {
    assert_eq!(abi_version(), (ABI_MAJOR, ABI_MINOR));
    assert!(!version_string().is_empty());
    assert_eq!(Status::Ok.as_str(), "OK");
    assert_eq!(Status::AbiMismatch.as_str(), "ABI_MISMATCH");
    assert_eq!(Status::FeatureMismatch.as_str(), "FEATURE_MISMATCH");
    assert_eq!(Status::FpEnvError.as_str(), "FP_ENV_ERROR");
    assert_eq!(Status::Unknown(9999).as_str(), "UNKNOWN");

    let mask = build_features();
    assert!(mask.contains(Features::CONTROL_F64));
    assert!(!mask.intersects(
        Features::MUJOCO
            | Features::RENDERING
            | Features::PYTHON
            | Features::CUDA
            | Features::EDITOR
    ));
    assert_eq!(
        mask.contains(Features::ALLOC_CHECK),
        gobot::ALLOC_CHECK_ENABLED
    );
    assert_eq!(gobot::alloc_check_is_enabled(), gobot::ALLOC_CHECK_ENABLED);
    match LINK_MODE {
        LinkMode::Shared => assert!(mask.contains(Features::SHARED_LIB)),
        LinkMode::Static => assert!(!mask.contains(Features::SHARED_LIB)),
    }

    let info = build_info().expect("build_info must succeed");
    assert_eq!(info.abi_major, ABI_MAJOR);
    assert_eq!(info.abi_minor, ABI_MINOR);
    assert_eq!(info.eigen_version, (3, 4, 0));
    assert_eq!(info.features, mask);

    let sdk = ControlSdk::connect().expect("ControlSdk::connect must succeed");
    sdk.verify_fp_environment()
        .expect("ControlSdk::verify_fp_environment must succeed");
    assert_eq!(sdk.build_info(), info);
    assert_eq!(sdk.link_mode(), LINK_MODE);
    assert_eq!(sdk.version_string(), version_string());

    // Negative handshake tests.
    let bad_major = HandshakeRequirements::control_profile().with_abi_version(ABI_MAJOR + 1, 0);
    let err = verify_handshake(&bad_major).expect_err("wrong ABI major must fail");
    assert_eq!(err.status(), Status::AbiMismatch);

    let bad_minor = HandshakeRequirements::control_profile().with_abi_version(ABI_MAJOR, 99);
    let err = verify_handshake(&bad_minor).expect_err("unsatisfied ABI minor must fail");
    assert_eq!(err.status(), Status::AbiMismatch);

    let require_mujoco = HandshakeRequirements::control_profile()
        .with_required_features(Features::CONTROL_F64 | Features::MUJOCO)
        .with_forbidden_features(Features::PYTHON);
    let err = verify_handshake(&require_mujoco).expect_err("missing required feature must fail");
    assert_eq!(err.status(), Status::FeatureMismatch);

    let forbid_control = HandshakeRequirements::control_profile()
        .with_required_features(Features::empty())
        .with_forbidden_features(Features::CONTROL_F64);
    let err = verify_handshake(&forbid_control).expect_err("present forbidden feature must fail");
    assert_eq!(err.status(), Status::FeatureMismatch);

    let overlap = HandshakeRequirements::control_profile()
        .with_required_features(Features::CONTROL_F64)
        .with_forbidden_features(Features::CONTROL_F64);
    let err = verify_handshake(&overlap).expect_err("overlapping features must fail");
    assert_eq!(err.status(), Status::InvalidArgument);

    // ControlSdk::connect_with enforces tighter custom requirements while preserving
    // the compile-time floor.
    let tighter_ok = ControlSdk::connect_with(&HandshakeRequirements::control_profile())
        .expect("connect_with matching control profile must succeed");
    assert_eq!(tighter_ok.build_info(), info);
    assert_eq!(
        ControlSdk::connect_with(&bad_major)
            .expect_err("connect_with must enforce tighter ABI major")
            .status(),
        Status::AbiMismatch
    );
    assert_eq!(
        ControlSdk::connect_with(&bad_minor)
            .expect_err("connect_with must enforce tighter ABI minor")
            .status(),
        Status::AbiMismatch
    );
    assert_eq!(
        ControlSdk::connect_with(&forbid_control)
            .expect_err("connect_with must enforce tighter forbidden features")
            .status(),
        Status::FeatureMismatch
    );
    assert_eq!(
        ControlSdk::connect_with(&overlap)
            .expect_err("connect_with must reject overlapping requirements")
            .status(),
        Status::InvalidArgument
    );
}

#[test]
fn ieee754_fma_and_subnormal_environment() {
    verify_fp_environment().expect("IEEE-754 FP environment must be clean");

    let eps = f64::from_bits(0x3E40_0000_0000_0000); // 2^-27
    let expected_fma = -f64::from_bits(0x3C90_0000_0000_0000); // -2^-54
    let probe = fma_probe(1.0 + eps, 1.0 - eps, -1.0).expect("fma_probe must succeed");
    assert_eq!(probe.fma, expected_fma);
    assert_eq!(probe.separated, 0.0);

    let sub = black_box(f64::MIN_POSITIVE) * black_box(0.5_f64);
    assert!(sub > 0.0 && sub.is_subnormal());

    let err = fma_probe(f64::NAN, 1.0, 0.0).expect_err("NaN must return NonFinite");
    assert_eq!(err.status(), Status::NonFinite);
}

#[test]
fn solve_spd_3x3_positive_and_negative() {
    let sdk = ControlSdk::connect().expect("connect");
    let a = [
        4.0, 1.0, 0.0, // col 0
        1.0, 3.0, 1.0, // col 1
        0.0, 1.0, 2.0, // col 2
    ];
    let b = [4.0, -3.75, -0.5];
    let x = sdk.solve_spd_3x3(&a, &b).expect("3x3 SPD solve");
    assert!((x[0] - 1.5).abs() < 1e-13);
    assert!((x[1] - (-2.0)).abs() < 1e-13);
    assert!((x[2] - 0.75).abs() < 1e-13);

    let mut asym = a;
    asym[1] = 2.0;
    assert_eq!(
        sdk.solve_spd_3x3(&asym, &b).unwrap_err().status(),
        Status::InvalidArgument
    );

    let indef = [1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0];
    assert_eq!(
        sdk.solve_spd_3x3(&indef, &b).unwrap_err().status(),
        Status::NumericalError
    );

    let b_inf = [f64::INFINITY, 0.0, 0.0];
    assert_eq!(
        sdk.solve_spd_3x3(&a, &b_inf).unwrap_err().status(),
        Status::NonFinite
    );
}

#[test]
fn caller_owned_spd_workspace_all_dims_and_errors() {
    assert_eq!(
        SpdWorkspace::new(0).err().unwrap().status(),
        Status::InvalidArgument
    );
    assert_eq!(
        SpdWorkspace::new(MAX_SPD_DIM + 1).err().unwrap().status(),
        Status::CapacityExceeded
    );

    let mut ws = SpdWorkspace::new(MAX_SPD_DIM).expect("allocate max workspace");
    assert_eq!(ws.capacity(), MAX_SPD_DIM);
    assert_eq!(ws.verified_capacity().expect("verified cap"), MAX_SPD_DIM);
    assert_eq!(ws.buffer_align_bytes(), 64);
    assert!(ws.buffer_len_bytes() >= 64);

    for dim in [1usize, 2, 3, 7, 15, 16, 32, 64] {
        let (a, b, x_true) = build_tridiagonal_spd(dim);
        let mut x_out = vec![f64::NAN; dim];
        let metrics = ws
            .solve(dim, &a, &b, &mut x_out)
            .unwrap_or_else(|e| panic!("dim={dim} solve failed: {e}"));
        assert!(metrics.min_pivot > 0.0);
        assert!(metrics.max_abs_residual < 1e-12);
        for (got, expected) in x_out.iter().zip(x_true.iter()) {
            assert!(
                (got - expected).abs() < 1e-12,
                "dim={dim}: got={got}, expected={expected}"
            );
        }
    }

    // Small workspace capacity & dimension error checks.
    let mut small_ws = SpdWorkspace::new(4).expect("cap 4");
    let (a5, b5, _) = build_tridiagonal_spd(5);
    let mut x5 = vec![77.0; 5];
    assert_eq!(
        small_ws.solve(5, &a5, &b5, &mut x5).unwrap_err().status(),
        Status::CapacityExceeded
    );
    assert_eq!(x5, vec![77.0; 5]);

    let (a4, b4, _) = build_tridiagonal_spd(4);
    let mut x4_short = vec![0.0; 3];
    assert_eq!(
        small_ws
            .solve(4, &a4, &b4, &mut x4_short)
            .unwrap_err()
            .status(),
        Status::DimensionMismatch
    );

    // Indefinite failure must preserve caller's output slice untouched.
    let indef4 = [
        1.0, 0.0, 0.0, 0.0, 0.0, -3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let mut x4_guard = [12.5; 4];
    assert_eq!(
        small_ws
            .solve(4, &indef4, &b4, &mut x4_guard)
            .unwrap_err()
            .status(),
        Status::NumericalError
    );
    assert_eq!(x4_guard, [12.5; 4]);
}

extern "C" {
    fn fesetround(round: c_int) -> c_int;
    fn fegetround() -> c_int;
}

#[cfg(target_arch = "x86_64")]
const FE_TONEAREST: c_int = 0x0000;
#[cfg(target_arch = "x86_64")]
const FE_DOWNWARD: c_int = 0x0400;
#[cfg(target_arch = "x86_64")]
const FE_UPWARD: c_int = 0x0800;
#[cfg(target_arch = "x86_64")]
const FE_TOWARDZERO: c_int = 0x0C00;

#[cfg(target_arch = "aarch64")]
const FE_TONEAREST: c_int = 0x0000_0000;
#[cfg(target_arch = "aarch64")]
const FE_UPWARD: c_int = 0x0040_0000;
#[cfg(target_arch = "aarch64")]
const FE_DOWNWARD: c_int = 0x0080_0000;
#[cfg(target_arch = "aarch64")]
const FE_TOWARDZERO: c_int = 0x00C0_0000;

#[cfg(target_arch = "x86_64")]
unsafe fn get_mxcsr() -> u32 {
    let mut val: u32 = 0;
    core::arch::asm!("stmxcsr [{}]", in(reg) &mut val, options(nostack, preserves_flags));
    val
}

#[cfg(target_arch = "x86_64")]
unsafe fn set_mxcsr(val: u32) {
    core::arch::asm!("ldmxcsr [{}]", in(reg) &val, options(nostack, preserves_flags));
}

#[cfg(target_arch = "x86_64")]
unsafe fn get_x87_cw() -> u16 {
    let mut val: u16 = 0;
    core::arch::asm!("fnstcw [{}]", in(reg) &mut val, options(nostack, preserves_flags));
    val
}

#[cfg(target_arch = "x86_64")]
unsafe fn set_x87_cw(val: u16) {
    core::arch::asm!("fldcw [{}]", in(reg) &val, options(nostack, preserves_flags));
}

#[cfg(target_arch = "aarch64")]
unsafe fn get_fpcr() -> u64 {
    let val: u64;
    core::arch::asm!("mrs {}, fpcr", out(reg) val, options(nomem, nostack, preserves_flags));
    val
}

#[cfg(target_arch = "aarch64")]
unsafe fn set_fpcr(val: u64) {
    core::arch::asm!("msr fpcr, {}", in(reg) val, options(nomem, nostack, preserves_flags));
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn assert_all_fp_entries_rejected(sdk: &ControlSdk, ws: &mut SpdWorkspace, label: &str) {
    let a1 = [4.0_f64];
    let b1 = [f64::from_bits(0x0008_0000_0000_0000)]; // 2^-1023 (subnormal)
    let a3 = [4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0];
    let b3 = [4.0, -3.75, -0.5];

    let Err(err) = ControlSdk::connect() else {
        panic!("{label}: worker connect must fail");
    };
    assert_eq!(err.status(), Status::FpEnvError);

    let Err(err) = verify_fp_environment() else {
        panic!("{label}: verify_fp_environment must fail");
    };
    assert_eq!(err.status(), Status::FpEnvError);

    let Err(err) = sdk.verify_fp_environment() else {
        panic!("{label}: sdk.verify_fp_environment must fail");
    };
    assert_eq!(err.status(), Status::FpEnvError);

    let Err(err) = sdk.create_spd_workspace(4) else {
        panic!("{label}: host-created sdk.create_spd_workspace must fail");
    };
    assert_eq!(err.status(), Status::FpEnvError);

    let mut x1_guard = [-123.5_f64];
    let Err(err) = ws.solve(1, &a1, &b1, &mut x1_guard) else {
        panic!("{label}: host-created ws.solve must fail");
    };
    assert_eq!(err.status(), Status::FpEnvError);
    assert_eq!(
        x1_guard,
        [-123.5_f64],
        "{label}: failed solve must not overwrite x_out"
    );

    let Err(err) = sdk.solve_spd_3x3(&a3, &b3) else {
        panic!("{label}: host-created sdk.solve_spd_3x3 must fail");
    };
    assert_eq!(err.status(), Status::FpEnvError);
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn assert_clean_fp_recovery(sdk: &ControlSdk, ws: &mut SpdWorkspace, label: &str) {
    let a1 = [4.0_f64];
    let b1 = [f64::from_bits(0x0008_0000_0000_0000)]; // 2^-1023 (subnormal)
    let expected_x1_bits: u64 = 0x0002_0000_0000_0000; // 2^-1025 (subnormal)
    let a3 = [4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0];
    let b3 = [4.0, -3.75, -0.5];

    verify_fp_environment().unwrap_or_else(|e| panic!("{label}: clean verify failed: {e}"));
    let mut x1_out = [0.0_f64];
    let m = ws
        .solve(1, &a1, &b1, &mut x1_out)
        .unwrap_or_else(|e| panic!("{label}: clean 1x1 subnormal solve failed: {e}"));
    assert_eq!(
        x1_out[0].to_bits(),
        expected_x1_bits,
        "{label}: expected exact 2^-1025, got {:e}",
        x1_out[0]
    );
    assert_eq!(
        m.max_abs_residual, 0.0,
        "{label}: expected exact 0 residual"
    );
    let x3 = sdk
        .solve_spd_3x3(&a3, &b3)
        .unwrap_or_else(|e| panic!("{label}: clean 3x3 solve failed: {e}"));
    assert!((x3[0] - 1.5).abs() < 1e-13);
    assert!((x3[1] - (-2.0)).abs() < 1e-13);
    assert!((x3[2] - 0.75).abs() < 1e-13);
    let _w = sdk
        .create_spd_workspace(4)
        .unwrap_or_else(|e| panic!("{label}: clean create_spd_workspace failed: {e}"));
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn cross_thread_ftz_daz_and_rounding_mode_guards() {
    // Host thread initializes SDK and pre-allocated workspace (ABLE 500 Hz -> 250 Hz model).
    let sdk = ControlSdk::connect().expect("host connect must succeed");
    let mut host_ws = sdk
        .create_spd_workspace(15)
        .expect("host workspace creation must succeed");

    // Worker 1: starts clean, verifies happy-path cross-thread execution, then injects
    // mid-flight rounding and FTZ/DAZ corruptions (proving no stale TLS cache).
    let worker1 = thread::spawn(move || {
        assert_clean_fp_recovery(&sdk, &mut host_ws, "initial-clean-worker");

        // Standard non-default IEEE-754 rounding modes via fesetround.
        let orig_round = unsafe { fegetround() };
        assert_eq!(orig_round, FE_TONEAREST);
        for (name, mode) in [
            ("FE_UPWARD", FE_UPWARD),
            ("FE_DOWNWARD", FE_DOWNWARD),
            ("FE_TOWARDZERO", FE_TOWARDZERO),
        ] {
            assert_eq!(unsafe { fesetround(mode) }, 0);
            assert_all_fp_entries_rejected(&sdk, &mut host_ws, name);
            assert_eq!(unsafe { fesetround(orig_round) }, 0);
            assert_clean_fp_recovery(&sdk, &mut host_ws, name);
        }

        // x86_64: FTZ+DAZ, FTZ-only, DAZ-only, MXCSR-only RC, and x87-only RC.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let orig_mxcsr = get_mxcsr();
            for (name, bits) in [
                ("MXCSR_FTZ_DAZ", 0x8040_u32),
                ("MXCSR_FTZ_ONLY", 0x8000_u32),
                ("MXCSR_DAZ_ONLY", 0x0040_u32),
                ("MXCSR_RC_DOWNWARD", 0x2000_u32),
                ("MXCSR_RC_UPWARD", 0x4000_u32),
                ("MXCSR_RC_TOWARDZERO", 0x6000_u32),
            ] {
                set_mxcsr((orig_mxcsr & !0xE040_u32) | bits);
                assert_all_fp_entries_rejected(&sdk, &mut host_ws, name);
                set_mxcsr(orig_mxcsr);
                assert_clean_fp_recovery(&sdk, &mut host_ws, name);
            }

            let orig_x87 = get_x87_cw();
            for (name, rc_bits) in [
                ("X87_RC_DOWNWARD", 0x0400_u16),
                ("X87_RC_UPWARD", 0x0800_u16),
                ("X87_RC_TOWARDZERO", 0x0C00_u16),
            ] {
                set_x87_cw((orig_x87 & !0x0C00_u16) | rc_bits);
                assert_all_fp_entries_rejected(&sdk, &mut host_ws, name);
                set_x87_cw(orig_x87);
                assert_clean_fp_recovery(&sdk, &mut host_ws, name);
            }
        }

        #[cfg(target_arch = "aarch64")]
        unsafe {
            const FPCR_FIZ: u64 = 1_u64 << 0;
            const FPCR_AH: u64 = 1_u64 << 1;
            const FPCR_RMODE_MASK: u64 = 3_u64 << 22;
            const FPCR_FZ: u64 = 1_u64 << 24;
            const FPCR_FORBIDDEN_MASK: u64 = FPCR_RMODE_MASK | FPCR_FZ | FPCR_AH | FPCR_FIZ;

            let orig_fpcr = get_fpcr();
            for (name, bits) in [
                ("FPCR_FZ", FPCR_FZ),
                ("FPCR_RMODE_UP", 1_u64 << 22),
                ("FPCR_RMODE_DOWN", 2_u64 << 22),
                ("FPCR_RMODE_ZERO", 3_u64 << 22),
            ] {
                set_fpcr((orig_fpcr & !FPCR_FORBIDDEN_MASK) | bits);
                assert_all_fp_entries_rejected(&sdk, &mut host_ws, name);
                set_fpcr(orig_fpcr);
                assert_clean_fp_recovery(&sdk, &mut host_ws, name);
            }

            // FEAT_AFP bits (FIZ = bit 0, AH = bit 1) are RES0 on pre-v8.7 cores;
            // verify independent rejection whenever hardware latches the bit.
            for (name, bit) in [("FPCR_FIZ", FPCR_FIZ), ("FPCR_AH", FPCR_AH)] {
                set_fpcr((orig_fpcr & !FPCR_FORBIDDEN_MASK) | bit);
                let latched = (get_fpcr() & bit) != 0;
                if latched {
                    assert_all_fp_entries_rejected(&sdk, &mut host_ws, name);
                }
                set_fpcr(orig_fpcr);
                if latched {
                    assert_clean_fp_recovery(&sdk, &mut host_ws, name);
                }
            }
        }
    });
    worker1.join().expect("worker1 must not panic");

    // Worker 2: fresh thread corrupted BEFORE any Gobot call ever runs on it.
    let mut host_ws2 = sdk
        .create_spd_workspace(4)
        .expect("host workspace2 must succeed");
    let worker2 = thread::spawn(move || {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let orig_mxcsr = get_mxcsr();
            set_mxcsr(orig_mxcsr | 0x8040_u32); // FTZ + DAZ before first Gobot call
            assert_all_fp_entries_rejected(&sdk, &mut host_ws2, "fresh-worker-ftz-daz");
            set_mxcsr(orig_mxcsr);
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let orig_fpcr = get_fpcr();
            set_fpcr(orig_fpcr | (1_u64 << 24));
            assert_all_fp_entries_rejected(&sdk, &mut host_ws2, "fresh-worker-fz");
            set_fpcr(orig_fpcr);
        }
    });
    worker2.join().expect("worker2 must not panic");
}
