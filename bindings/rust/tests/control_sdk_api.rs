use std::hint::black_box;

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
    assert_eq!(Status::Unknown(9999).as_str(), "UNKNOWN");

    let mask = build_features();
    assert!(mask.contains(Features::CONTROL_F64));
    assert!(!mask.intersects(
        Features::MUJOCO
            | Features::RENDERING
            | Features::PYTHON
            | Features::CUDA
            | Features::EDITOR
            | Features::ALLOC_CHECK
    ));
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
