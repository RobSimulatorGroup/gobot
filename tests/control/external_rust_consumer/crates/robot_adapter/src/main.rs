use std::env;
use std::hint::black_box;
use std::process::ExitCode;
use std::thread;

use gobot::{ControlSdk, Features, LinkMode, Status, ABI_MAJOR, ABI_MINOR};
use pure_core::build_diagonal_dominant_spd;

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
        match ControlSdk::connect() {
            Ok(sdk) => {
                eprintln!(
                    "FAIL: expected handshake failure {expected_err}, but connected: {:?}",
                    sdk.build_info()
                );
                return ExitCode::from(10);
            }
            Err(err) if err.status() == expected_err => {
                println!("gobot external Rust consumer negative handshake OK: {err}");
                return ExitCode::SUCCESS;
            }
            Err(err) => {
                eprintln!("FAIL: expected handshake failure {expected_err}, got {err}");
                return ExitCode::from(11);
            }
        }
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
