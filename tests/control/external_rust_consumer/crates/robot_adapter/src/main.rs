use std::env;
use std::hint::black_box;
use std::process::ExitCode;
use std::thread;

use gobot::{
    abi_version, broad_phase_batch, build_features, build_info, evaluate_kkt, fma_probe,
    global_alloc_counts, probe_trigger_cpp_new_aligned_alloc, probe_trigger_cpp_new_alloc,
    probe_trigger_cpp_new_nothrow_alloc, probe_trigger_eigen_alloc, reset_global_alloc_counts,
    reset_thread_alloc_counts, set_global_alloc_counting, set_thread_alloc_counting,
    thread_alloc_counts, transform_aabbs, validate_qp, verify_primal_infeasibility_certificate,
    version_string, CollisionDistanceOutcome, CollisionShape, CollisionSolver, ControlSdk,
    Features, HandshakeRequirements, LinkMode, ProxQpSolver, QpKktMetrics, QpProblemView,
    QpSettings, SpdWorkspace, Status, Transform3, ABI_MAJOR, ABI_MINOR, ALLOC_CHECK_ENABLED,
};
use pure_core::build_diagonal_dominant_spd;

fn expect_err_status<T>(
    label: &str,
    res: gobot::Result<T>,
    expected: Status,
) -> Result<(), ExitCode> {
    match res {
        Ok(_) => {
            eprintln!("FAIL: {label} bypassed mandatory guard (expected {expected})");
            Err(ExitCode::from(10))
        }
        Err(err) if err.status() == expected => Ok(()),
        Err(err) => {
            eprintln!("FAIL: {label} expected {expected}, got {err}");
            Err(ExitCode::from(11))
        }
    }
}

fn verify_all_entry_points_blocked(expected_err: Status) -> ExitCode {
    // Low-level diagnostic getters remain usable on mismatched libraries.
    let _ = abi_version();
    let _ = build_features();
    let _ = version_string();
    let _ = build_info();

    // Maximally relaxed custom requirements MUST NOT bypass ControlSdk::connect_with().
    let relaxed = HandshakeRequirements::control_profile()
        .with_abi_version(abi_version().0, 0)
        .with_required_features(Features::empty())
        .with_forbidden_features(Features::empty());

    let prob = QpProblemView {
        n: 1,
        h: &[1.0],
        g: &[-1.0],
        a_eq: &[],
        b_eq: &[],
        a_ineq: &[1.0],
        u_ineq: &[1.0],
        lb: None,
        ub: None,
    };
    let settings = QpSettings::default();
    let x = [0.0_f64];
    let z = [0.0_f64];

    if let Err(code) = expect_err_status("ControlSdk::connect", ControlSdk::connect(), expected_err)
    {
        return code;
    }
    if let Err(code) = expect_err_status(
        "ControlSdk::connect_with(relaxed)",
        ControlSdk::connect_with(&relaxed),
        expected_err,
    ) {
        return code;
    }
    if let Err(code) = expect_err_status("SpdWorkspace::new", SpdWorkspace::new(3), expected_err) {
        return code;
    }
    if let Err(code) = expect_err_status(
        "ProxQpSolver::new",
        ProxQpSolver::new(1, 0, 1),
        expected_err,
    ) {
        return code;
    }
    if let Err(code) = expect_err_status("validate_qp", validate_qp(&prob, &settings), expected_err)
    {
        return code;
    }
    if let Err(code) = expect_err_status(
        "evaluate_kkt",
        evaluate_kkt(&prob, &x, &[], &z, &z, &z),
        expected_err,
    ) {
        return code;
    }
    if let Err(code) = expect_err_status(
        "QpKktMetrics::satisfies_optimal",
        QpKktMetrics::default().satisfies_optimal(&prob, &x, &settings),
        expected_err,
    ) {
        return code;
    }
    if let Err(code) = expect_err_status(
        "verify_primal_infeasibility_certificate",
        verify_primal_infeasibility_certificate(&prob, &[], &z, &z, &z),
        expected_err,
    ) {
        return code;
    }
    if let Err(code) = expect_err_status("fma_probe", fma_probe(1.0, 2.0, 3.0), expected_err) {
        return code;
    }
    if let Err(code) = expect_err_status(
        "CollisionShape::sphere",
        CollisionShape::sphere(0.1),
        expected_err,
    ) {
        return code;
    }
    if let Err(code) =
        expect_err_status("CollisionSolver::new", CollisionSolver::new(), expected_err)
    {
        return code;
    }
    if let Err(code) = expect_err_status(
        "transform_aabbs(empty)",
        transform_aabbs(&[], &[], &mut []),
        expected_err,
    ) {
        return code;
    }
    if let Err(code) = expect_err_status(
        "broad_phase_batch(empty)",
        broad_phase_batch(&[], &[], &[], &mut []),
        expected_err,
    ) {
        return code;
    }

    // Alloc-check counter and probe entry points:
    // - When `alloc-check` feature is OFF: MUST fail closed with `Status::Unsupported`.
    // - When `alloc-check` feature is ON: MUST fail closed with `expected_err` (handshake floor).
    let expected_alloc_err = if ALLOC_CHECK_ENABLED {
        expected_err
    } else {
        Status::Unsupported
    };
    if let Err(code) = expect_err_status(
        "set_thread_alloc_counting",
        set_thread_alloc_counting(true),
        expected_alloc_err,
    ) {
        return code;
    }
    if let Err(code) = expect_err_status(
        "reset_thread_alloc_counts",
        reset_thread_alloc_counts(),
        expected_alloc_err,
    ) {
        return code;
    }
    if let Err(code) = expect_err_status(
        "thread_alloc_counts",
        thread_alloc_counts(),
        expected_alloc_err,
    ) {
        return code;
    }
    if let Err(code) = expect_err_status(
        "set_global_alloc_counting",
        set_global_alloc_counting(true),
        expected_alloc_err,
    ) {
        return code;
    }
    if let Err(code) = expect_err_status(
        "reset_global_alloc_counts",
        reset_global_alloc_counts(),
        expected_alloc_err,
    ) {
        return code;
    }
    if let Err(code) = expect_err_status(
        "global_alloc_counts",
        global_alloc_counts(),
        expected_alloc_err,
    ) {
        return code;
    }
    if let Err(code) = expect_err_status(
        "probe_trigger_eigen_alloc",
        probe_trigger_eigen_alloc(),
        expected_alloc_err,
    ) {
        return code;
    }
    if let Err(code) = expect_err_status(
        "probe_trigger_cpp_new_alloc",
        probe_trigger_cpp_new_alloc(),
        expected_alloc_err,
    ) {
        return code;
    }
    if let Err(code) = expect_err_status(
        "probe_trigger_cpp_new_aligned_alloc",
        probe_trigger_cpp_new_aligned_alloc(64),
        expected_alloc_err,
    ) {
        return code;
    }
    if let Err(code) = expect_err_status(
        "probe_trigger_cpp_new_nothrow_alloc",
        probe_trigger_cpp_new_nothrow_alloc(),
        expected_alloc_err,
    ) {
        return code;
    }

    println!(
        "gobot external Rust consumer negative handshake OK: all entry points blocked (compute={expected_err}, alloc_check={expected_alloc_err})"
    );
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let mut expect_mode: Option<LinkMode> = None;
    let mut expect_handshake_fail: Option<Status> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--expect-static" => expect_mode = Some(LinkMode::Static),
            "--expect-shared" => expect_mode = Some(LinkMode::Shared),
            "--expect-handshake-fail" => {
                i += 1;
                let kind = args.get(i).map(String::as_str).unwrap_or("");
                expect_handshake_fail = match kind {
                    "abi" => Some(Status::AbiMismatch),
                    "feature" => Some(Status::FeatureMismatch),
                    other => {
                        eprintln!("Unknown --expect-handshake-fail value: {other}");
                        return ExitCode::from(2);
                    }
                };
            }
            other => {
                eprintln!("Unknown argument: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    if let Some(expected_err) = expect_handshake_fail {
        return verify_all_entry_points_blocked(expected_err);
    }

    let sdk = match ControlSdk::connect() {
        Ok(sdk) => sdk,
        Err(err) => {
            eprintln!("FAIL: ControlSdk::connect failed: {err}");
            return ExitCode::from(12);
        }
    };

    if let Some(mode) = expect_mode {
        if sdk.link_mode() != mode {
            eprintln!(
                "FAIL: expected link mode {mode:?}, got {:?}",
                sdk.link_mode()
            );
            return ExitCode::from(13);
        }
    }

    let info = sdk.build_info();
    if info.abi_major != ABI_MAJOR || info.abi_minor != ABI_MINOR {
        eprintln!("FAIL: unexpected ABI {}.{}", info.abi_major, info.abi_minor);
        return ExitCode::from(14);
    }
    if info.eigen_version != (3, 4, 0) {
        eprintln!("FAIL: unexpected Eigen {:?}", info.eigen_version);
        return ExitCode::from(15);
    }
    if info.features.contains(Features::ALLOC_CHECK) {
        eprintln!("FAIL: default control build must not advertise ALLOC_CHECK");
        return ExitCode::from(16);
    }

    // Verify host subnormals remain intact after loading libgobot.
    let sub = black_box(f64::MIN_POSITIVE) * black_box(0.5_f64);
    if !sub.is_subnormal() || sub.is_sign_negative() {
        eprintln!("FAIL: subnormal arithmetic flushed to zero");
        return ExitCode::from(17);
    }

    // Exercise caller-owned SpdWorkspace with 15-DOF problem (Bot dimension)
    // handed off from the host thread to a dedicated worker thread.
    let mut ws = match sdk.create_spd_workspace(15) {
        Ok(ws) => ws,
        Err(err) => {
            eprintln!("FAIL: create_spd_workspace failed: {err}");
            return ExitCode::from(18);
        }
    };
    let (a, b, x_true) = build_diagonal_dominant_spd(15);
    let worker_res = thread::spawn(move || {
        sdk.verify_fp_environment()?;
        let mut x_out = [0.0_f64; 15];
        let metrics = ws.solve(15, &a, &b, &mut x_out)?;
        Ok::<_, gobot::Error>((x_out, metrics))
    })
    .join();
    let (x_out, metrics) = match worker_res {
        Ok(Ok(pair)) => pair,
        Ok(Err(err)) => {
            eprintln!("FAIL: worker SpdWorkspace::solve failed: {err}");
            return ExitCode::from(19);
        }
        Err(_) => {
            eprintln!("FAIL: worker thread panicked");
            return ExitCode::from(19);
        }
    };
    for (idx, (got, expected)) in x_out.iter().zip(x_true.iter()).enumerate() {
        if (got - expected).abs() > 1e-12 {
            eprintln!("FAIL: solution mismatch at {idx}: got={got}, expected={expected}");
            return ExitCode::from(20);
        }
    }
    if !metrics.min_pivot.is_finite()
        || metrics.min_pivot <= 0.0
        || !metrics.max_abs_residual.is_finite()
        || metrics.max_abs_residual > 1e-12
    {
        eprintln!("FAIL: unexpected solve metrics: {metrics:?}");
        return ExitCode::from(21);
    }

    // Smoke-test M1.4 real-time Coal collision through the external Rust consumer.
    let sph = match sdk.create_sphere(0.05) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("FAIL: create_sphere failed: {err}");
            return ExitCode::from(22);
        }
    };
    let box_s = match sdk.create_box([0.1, 0.1, 0.1]) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("FAIL: create_box failed: {err}");
            return ExitCode::from(23);
        }
    };
    let mut csolver = match sdk.create_collision_solver() {
        Ok(s) => s,
        Err(err) => {
            eprintln!("FAIL: create_collision_solver failed: {err}");
            return ExitCode::from(24);
        }
    };
    let tf_b = Transform3::from_pos_rot_row_major(
        [0.25, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    );
    match csolver.distance(&sph, &Transform3::IDENTITY, &box_s, &tf_b) {
        Ok(CollisionDistanceOutcome::Certified(c)) if (c.distance_m - 0.10).abs() < 1e-12 => {}
        other => {
            eprintln!("FAIL: unexpected external collision distance outcome: {other:?}");
            return ExitCode::from(25);
        }
    }

    println!(
        "gobot external Rust consumer OK: version={} abi={}.{} eigen={}.{}.{} mode={:?} residual={:.3e}",
        sdk.version_string(),
        info.abi_major,
        info.abi_minor,
        info.eigen_version.0,
        info.eigen_version.1,
        info.eigen_version.2,
        sdk.link_mode(),
        metrics.max_abs_residual,
    );
    ExitCode::SUCCESS
}
