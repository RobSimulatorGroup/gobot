//! Comprehensive Rust API verification for Gobot M1.3 dense QP solver,
//! independent unscaled KKT evaluator, and exact Shewchuk Farkas certifier.

use core::ffi::c_int;
use std::thread;

use gobot::{
    evaluate_kkt, validate_qp, verify_primal_infeasibility_certificate, ControlSdk, ProxQpSolver,
    QpBackendStatus, QpProblemView, QpSettings, QpSolution, QpStatus, Status, MAX_QP_EQ,
    MAX_QP_INEQ, MAX_QP_VARS,
};

fn assert_send<T: Send>() {}

#[test]
fn proxqp_solver_is_send() {
    assert_send::<ProxQpSolver>();
}

#[test]
fn rectangular_row_major_layout_and_closed_form_kkt() {
    let sdk = ControlSdk::connect().expect("connect");

    // Rectangular A_eq (2x4) and A_ineq (5x4) with strongly asymmetric entries.
    let h = [
        2.0, 0.2, 0.0, 0.0, //
        0.2, 3.0, 0.1, 0.0, //
        0.0, 0.1, 4.0, 0.3, //
        0.0, 0.0, 0.3, 2.5,
    ];
    let g = [-1.0, 0.5, -6.0, -2.0];
    let a_eq = [
        1.0, 2.0, 3.0, 4.0, //
        5.0, -1.0, 0.0, 2.0,
    ];
    let b_eq = [10.0, 3.0];
    let a_ineq = [
        0.0, 0.0, 1.0, 0.0, //
        1.0, 0.0, 0.0, 0.0, //
        -1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, -2.0, 1.0, //
        0.0, 0.0, 0.0, 1.0,
    ];
    let u_ineq = [0.5, 2.0, 2.0, 5.0, 3.0];
    let lb = [-5.0; 4];
    let ub = [5.0; 4];

    let prob = QpProblemView {
        n: 4,
        h: &h,
        g: &g,
        a_eq: &a_eq,
        b_eq: &b_eq,
        a_ineq: &a_ineq,
        u_ineq: &u_ineq,
        lb: Some(&lb),
        ub: Some(&ub),
    };
    let settings = QpSettings::default();
    assert_eq!(validate_qp(&prob, &settings).expect("validate"), Ok(()));

    let mut solver = sdk.create_proxqp_solver(4, 4, 8).expect("create solver");
    assert_eq!(solver.capacity(), (4, 4, 8));
    assert_eq!(solver.verified_capacity().expect("cap"), (4, 4, 8, true));
    assert!(solver.warm_start_enabled());

    let sol = solver.solve(&prob, &settings).expect("solve");
    assert_eq!(sol.status, QpStatus::Optimal);
    assert_eq!(sol.backend_status, QpBackendStatus::Solved);
    assert_eq!(solver.last_backend_status(), QpBackendStatus::Solved);

    let x = sol.primal();
    let eq0 = 1.0 * x[0] + 2.0 * x[1] + 3.0 * x[2] + 4.0 * x[3];
    let eq1 = 5.0 * x[0] - 1.0 * x[1] + 0.0 * x[2] + 2.0 * x[3];
    assert!((eq0 - 10.0).abs() < 1e-6, "eq0={eq0}");
    assert!((eq1 - 3.0).abs() < 1e-6, "eq1={eq1}");
    assert!(x[2] <= 0.5 + 1e-6, "x2={}", x[2]);
    assert!(sol
        .kkt
        .satisfies_optimal(&prob, x, &settings)
        .expect("satisfies_optimal"));

    // Closed-form analytical KKT check.
    let h2 = [1.0, 0.0, 0.0, 1.0];
    let g2 = [-2.0, -2.0];
    let a_eq2 = [1.0, 1.0];
    let b_eq2 = [1.0];
    let a_in2 = [1.0, 0.0];
    let u_in2 = [0.25];
    let lb2 = [0.0, 0.0];
    let p2 = QpProblemView {
        n: 2,
        h: &h2,
        g: &g2,
        a_eq: &a_eq2,
        b_eq: &b_eq2,
        a_ineq: &a_in2,
        u_ineq: &u_in2,
        lb: Some(&lb2),
        ub: None,
    };
    let kkt = evaluate_kkt(
        &p2,
        &[0.25, 0.75],
        &[1.25],
        &[0.5],
        &[0.0, 0.0],
        &[0.0, 0.0],
    )
    .expect("evaluate_kkt");
    assert!(kkt.primal_eq_residual < 1e-15);
    assert!(kkt.primal_ineq_violation < 1e-15);
    assert!(kkt.dual_stationarity_residual < 1e-15);
    assert!(kkt.dual_sign_violation < 1e-15);
    assert!(kkt.complementarity_residual < 1e-15);
    assert!((kkt.objective_value - (0.5 * (0.0625 + 0.5625) - 2.0)).abs() < 1e-15);
    assert!(kkt
        .satisfies_optimal(&p2, &[0.25, 0.75], &settings)
        .expect("satisfies"));
}

#[test]
fn kkt_rejects_nan_forged_bounds_wrong_lengths_tiny_and_subnormal_rows() {
    let settings = QpSettings::default();
    let h = [1.0];
    let g = [-1.0];
    let a_ineq = [1.0];
    let u_ineq = [2.0];
    let prob = QpProblemView {
        n: 1,
        h: &h,
        g: &g,
        a_eq: &[],
        b_eq: &[],
        a_ineq: &a_ineq,
        u_ineq: &u_ineq,
        lb: None,
        ub: None,
    };

    // 1) NaN multiplier.
    let kkt_nan = evaluate_kkt(&prob, &[0.0], &[], &[f64::NAN], &[0.0], &[0.0]).expect("eval");
    assert!(!kkt_nan
        .satisfies_optimal(&prob, &[0.0], &settings)
        .expect("sat"));

    // 2) Forged dual_ub on missing ub (None) and +INFINITY ub.
    let kkt_no_ub = evaluate_kkt(&prob, &[0.0], &[], &[0.0], &[0.0], &[1.0]).expect("eval");
    assert!(!kkt_no_ub
        .satisfies_optimal(&prob, &[0.0], &settings)
        .expect("sat"));
    let prob_inf_ub = QpProblemView {
        ub: Some(&[f64::INFINITY]),
        ..prob
    };
    let kkt_inf_ub = evaluate_kkt(&prob_inf_ub, &[0.0], &[], &[0.0], &[0.0], &[1.0]).expect("eval");
    assert!(!kkt_inf_ub
        .satisfies_optimal(&prob_inf_ub, &[0.0], &settings)
        .expect("sat"));

    // 3) Forged dual_lb on missing lb.
    let kkt_no_lb = evaluate_kkt(&prob, &[0.0], &[], &[0.0], &[1.0], &[0.0]).expect("eval");
    assert!(!kkt_no_lb
        .satisfies_optimal(&prob, &[0.0], &settings)
        .expect("sat"));

    // 4) Wrong dual slice length returns DimensionMismatch.
    let err = evaluate_kkt(&prob, &[1.0], &[], &[], &[0.0], &[0.0]).unwrap_err();
    assert_eq!(err.status(), Status::DimensionMismatch);

    // 5) Tiny scaled row `1e-14 * x <= 0`.
    let a_tiny = [1e-14];
    let u_zero = [0.0];
    let prob_tiny = QpProblemView {
        a_ineq: &a_tiny,
        u_ineq: &u_zero,
        ..prob
    };
    let kkt_bad = evaluate_kkt(&prob_tiny, &[1.0], &[], &[0.0], &[0.0], &[0.0]).expect("eval");
    assert!(kkt_bad.primal_ineq_violation >= 0.99);
    assert!(!kkt_bad
        .satisfies_optimal(&prob_tiny, &[1.0], &settings)
        .expect("sat"));
    let kkt_ok = evaluate_kkt(&prob_tiny, &[0.0], &[], &[1e14], &[0.0], &[0.0]).expect("eval");
    assert!(kkt_ok
        .satisfies_optimal(&prob_tiny, &[0.0], &settings)
        .expect("sat"));

    // 6) Subnormal and MIN_POSITIVE coefficients pre-normalized before multiplication.
    for &coeff in &[f64::from_bits(1), f64::MIN_POSITIVE] {
        let a_sub = [coeff];
        let prob_sub = QpProblemView {
            a_ineq: &a_sub,
            u_ineq: &u_zero,
            ..prob
        };
        let kkt_sub = evaluate_kkt(&prob_sub, &[0.4], &[], &[0.0], &[0.0], &[0.0]).expect("eval");
        assert!(
            (kkt_sub.primal_ineq_violation - 0.4).abs() < 1e-12,
            "coeff={coeff:e} violation={}",
            kkt_sub.primal_ineq_violation
        );
        assert!(!kkt_sub
            .satisfies_optimal(&prob_sub, &[0.4], &settings)
            .expect("sat"));
    }
}

#[test]
fn exact_shewchuk_farkas_adversarial_suite() {
    let h = [1.0, 0.0, 0.0, 1.0];
    let g = [0.0, 0.0];
    let a_eq = [1.0, 0.0, 1.0, 1e-4];
    let lb = [-2.0, -2.0];
    let ub = [2.0, 2.0];

    let prob_feas = QpProblemView {
        n: 2,
        h: &h,
        g: &g,
        a_eq: &a_eq,
        b_eq: &[0.0, 1.5e-4],
        a_ineq: &[],
        u_ineq: &[],
        lb: Some(&lb),
        ub: Some(&ub),
    };
    assert!(!verify_primal_infeasibility_certificate(
        &prob_feas,
        &[1.0, -1.0],
        &[],
        &[0.0, 0.0],
        &[0.0, 0.0],
    )
    .expect("farkas"));

    let prob_infeas = QpProblemView {
        b_eq: &[0.0, 3.0e-4],
        ..prob_feas
    };
    assert!(verify_primal_infeasibility_certificate(
        &prob_infeas,
        &[5e4, -5e4],
        &[],
        &[0.0, 0.0],
        &[0.0, 5.0],
    )
    .expect("farkas"));

    // Missing box bound with nonzero box dual rejected.
    let prob_no_ub = QpProblemView {
        ub: None,
        ..prob_infeas
    };
    assert!(!verify_primal_infeasibility_certificate(
        &prob_no_ub,
        &[5e4, -5e4],
        &[],
        &[0.0, 0.0],
        &[0.0, 5.0],
    )
    .expect("farkas"));

    // Unbounded 2^-46 and 2^-52 (1 ULP) feasible perturbations rejected; bounded siblings certified.
    for &eps in &[2.0_f64.powi(-46), 2.0_f64.powi(-52)] {
        let a_pert = [1.0, 1.0, 1.0, 1.0 + eps];
        let p_unb = QpProblemView {
            n: 2,
            h: &h,
            g: &g,
            a_eq: &a_pert,
            b_eq: &[0.0, 1.0],
            a_ineq: &[],
            u_ineq: &[],
            lb: None,
            ub: None,
        };
        assert!(!verify_primal_infeasibility_certificate(
            &p_unb,
            &[1.0, -1.0],
            &[],
            &[0.0, 0.0],
            &[0.0, 0.0],
        )
        .expect("farkas"));
        assert!(!verify_primal_infeasibility_certificate(
            &p_unb,
            &[1.0 + eps, -1.0],
            &[],
            &[0.0, 0.0],
            &[0.0, 0.0],
        )
        .expect("farkas"));
        let p_bnd = QpProblemView {
            lb: Some(&lb),
            ub: Some(&ub),
            ..p_unb
        };
        assert!(verify_primal_infeasibility_certificate(
            &p_bnd,
            &[1.0, -1.0],
            &[],
            &[0.0, 0.0],
            &[0.0, 0.0],
        )
        .expect("farkas"));
    }

    // True unbounded contradiction exact cancellation passes; 1-ULP shifted dual fails.
    let p_contra = QpProblemView {
        n: 2,
        h: &h,
        g: &g,
        a_eq: &[1.0, 1.0, 1.0, 1.0],
        b_eq: &[0.0, 1.0],
        a_ineq: &[],
        u_ineq: &[],
        lb: None,
        ub: None,
    };
    assert!(verify_primal_infeasibility_certificate(
        &p_contra,
        &[1.0, -1.0],
        &[],
        &[0.0, 0.0],
        &[0.0, 0.0],
    )
    .expect("farkas"));
    assert!(!verify_primal_infeasibility_certificate(
        &p_contra,
        &[1.0 + f64::EPSILON, -1.0],
        &[],
        &[0.0, 0.0],
        &[0.0, 0.0],
    )
    .expect("farkas"));

    // Floating-point absorption attack `1e16 + 1.0 - 1e16`.
    let p_abs = QpProblemView {
        n: 1,
        h: &[1.0],
        g: &[0.0],
        a_eq: &[1e16, 1.0, -1e16],
        b_eq: &[0.0, -1.0, 0.0],
        a_ineq: &[],
        u_ineq: &[],
        lb: None,
        ub: None,
    };
    assert!(!verify_primal_infeasibility_certificate(
        &p_abs,
        &[1.0, 1.0, 1.0],
        &[],
        &[0.0],
        &[0.0],
    )
    .expect("farkas"));

    // Half-bounded feasible case: lb = [-inf, 0.0], ub = None.
    let a_half = [1.0, 1.0, 1.0, 1.0 + 2.0_f64.powi(-46)];
    let lb_half = [f64::NEG_INFINITY, 0.0];
    let p_half = QpProblemView {
        n: 2,
        h: &h,
        g: &g,
        a_eq: &a_half,
        b_eq: &[0.0, 1.0],
        a_ineq: &[],
        u_ineq: &[],
        lb: Some(&lb_half),
        ub: None,
    };
    assert!(!verify_primal_infeasibility_certificate(
        &p_half,
        &[1.0, -1.0],
        &[],
        &[0.0, 0.0],
        &[0.0, 0.0],
    )
    .expect("farkas"));
}

#[test]
fn adversarial_rank_deficient_degenerate_tiny_rows_and_zero_contamination() {
    let settings = QpSettings::default();

    // 1) Duplicate/redundant/near-dependent equalities.
    let mut s3 = ProxQpSolver::new(3, 6, 8).expect("create");
    let h3 = [4.0, 0.5, 0.0, 0.5, 3.0, 0.2, 0.0, 0.2, 2.0];
    let g3 = [-1.0, 2.0, -3.0];
    let a_eq_dup = [
        1.0, 1.0, 0.0, //
        1.0, 1.0, 0.0, // exact duplicate
        0.0, 1.0, 1.0,
    ];
    let b_eq_dup = [0.5, 0.5, -0.25];
    let lb3 = [-2.0; 3];
    let ub3 = [2.0; 3];
    let p_dup = QpProblemView {
        n: 3,
        h: &h3,
        g: &g3,
        a_eq: &a_eq_dup,
        b_eq: &b_eq_dup,
        a_ineq: &[],
        u_ineq: &[],
        lb: Some(&lb3),
        ub: Some(&ub3),
    };
    let sol_dup = s3.solve(&p_dup, &settings).expect("solve dup");
    assert_eq!(sol_dup.status, QpStatus::Optimal);
    assert!(sol_dup
        .kkt
        .satisfies_optimal(&p_dup, sol_dup.primal(), &settings)
        .expect("sat"));

    // 2) Tiny scaled inequality `1e-14 * x0 <= 0` with small Hessian `1e-6 * I`.
    let mut s1 = ProxQpSolver::new(1, 0, 1).expect("create 1D");
    let p_tiny = QpProblemView {
        n: 1,
        h: &[1e-6],
        g: &[-1e-6],
        a_eq: &[],
        b_eq: &[],
        a_ineq: &[1e-14],
        u_ineq: &[0.0],
        lb: Some(&[-2.0]),
        ub: Some(&[2.0]),
    };
    let sol_tiny = s1.solve(&p_tiny, &settings).expect("solve tiny");
    assert_eq!(sol_tiny.status, QpStatus::Optimal);
    assert!(
        sol_tiny.primal()[0].abs() < 1e-6,
        "x={:?}",
        sol_tiny.primal()
    );

    // 3) Status discrimination & zero post-failure contamination + solve_into hygiene.
    let mut reused = QpSolution::default();
    s3.solve_into(&p_dup, &settings, &mut reused)
        .expect("solve_into ok");
    assert_eq!(reused.status, QpStatus::Optimal);
    let saved_x = reused.x;

    // ABI capacity error leaves `reused` untouched.
    let bad_cap = QpProblemView {
        n: 4,
        h: &[0.0; 16],
        g: &[0.0; 4],
        a_eq: &[],
        b_eq: &[],
        a_ineq: &[],
        u_ineq: &[],
        lb: None,
        ub: None,
    };
    assert_eq!(
        s3.solve_into(&bad_cap, &settings, &mut reused)
            .unwrap_err()
            .status(),
        Status::CapacityExceeded
    );
    assert_eq!(reused.status, QpStatus::Optimal);
    assert_eq!(reused.x, saved_x);

    // Contradictory inequalities -> Infeasible, wipes previous optimal `x`, retains certified Farkas duals.
    let p_infeas = QpProblemView {
        n: 3,
        h: &h3,
        g: &g3,
        a_eq: &[],
        b_eq: &[],
        a_ineq: &[1.0, 0.0, 0.0, -1.0, 0.0, 0.0],
        u_ineq: &[-1.0, -1.0],
        lb: Some(&lb3),
        ub: Some(&ub3),
    };
    s3.solve_into(&p_infeas, &settings, &mut reused)
        .expect("infeas ABI ok");
    assert_eq!(reused.status, QpStatus::Infeasible);
    assert_eq!(
        reused.primal(),
        &[0.0, 0.0, 0.0],
        "certified Infeasible must zero primal x"
    );
    assert!(verify_primal_infeasibility_certificate(
        &p_infeas,
        reused.dual_eq(),
        reused.dual_ineq(),
        reused.dual_lb(),
        reused.dual_ub(),
    )
    .expect("verify cert"));

    // MaxIter with max_iter = 0.
    let s_zero = QpSettings {
        max_iter: 0,
        ..settings
    };
    let sol_mi = s3.solve(&p_dup, &s_zero).expect("max_iter ABI ok");
    assert_eq!(sol_mi.status, QpStatus::MaxIter);
    assert_eq!(sol_mi.primal(), &[0.0, 0.0, 0.0]);
    assert!(sol_mi.dual_eq().iter().all(|&v| v == 0.0));
    assert!(sol_mi.dual_ineq().iter().all(|&v| v == 0.0));
    assert!(sol_mi.dual_lb().iter().all(|&v| v == 0.0));
    assert!(sol_mi.dual_ub().iter().all(|&v| v == 0.0));

    // Non-SPD NumericalError wipes `reused`.
    let h_bad = [1.0, 2.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let p_bad = QpProblemView { h: &h_bad, ..p_dup };
    s3.solve_into(&p_bad, &settings, &mut reused)
        .expect("non-SPD ABI ok");
    assert_eq!(reused.status, QpStatus::NumericalError);
    assert_eq!(&reused.x[..3], &[0.0, 0.0, 0.0]);

    // Recovery matches fresh cold-started solver tightly.
    let sol_recover = s3.solve(&p_dup, &settings).expect("recover");
    assert_eq!(sol_recover.status, QpStatus::Optimal);
    let mut s3_fresh = ProxQpSolver::with_warm_start(3, 6, 8, false).expect("fresh");
    let sol_fresh = s3_fresh.solve(&p_dup, &settings).expect("fresh solve");
    assert_eq!(sol_fresh.status, QpStatus::Optimal);
    for (a, b) in sol_recover.primal().iter().zip(sol_fresh.primal().iter()) {
        assert!(
            (a - b).abs() < 1e-6,
            "post-failure contamination: {a} vs {b}"
        );
    }
}

#[test]
fn synthetic_15dof_64ineq_uncertified_farkas_fails_closed_and_recovers() {
    const N: usize = 15;
    const M_EQ: usize = 2;
    const M: usize = 64;
    let mut h = [0.0_f64; N * N];
    let mut g = [0.0_f64; N];
    for i in 0..N {
        h[i * N + i] = 1.0 + 0.05 * (i as f64);
        g[i] = 0.25 * (i as f64) - 1.5;
    }
    let eps = 2.0_f64.powi(-52);
    let mut a_eq = [0.0_f64; M_EQ * N];
    a_eq[0] = 1.0;
    a_eq[1] = 1.0;
    a_eq[N] = 1.0;
    a_eq[N + 1] = 1.0 + eps;
    let b_eq = [0.0, 1.0];

    let mut a_ineq = [0.0_f64; M * N];
    let mut u_ineq = [0.0_f64; M];
    for r in 0..M {
        let c1 = 2 + (r % (N - 2));
        let c2 = 2 + ((r * 3 + 1) % (N - 2));
        let sgn = if r % 2 == 0 { 1.0 } else { -1.0 };
        a_ineq[r * N + c1] = sgn * (0.6 + 0.01 * (r as f64));
        if c2 != c1 {
            a_ineq[r * N + c2] = -0.35 * sgn;
        }
        u_ineq[r] = 2.0 + 0.05 * (r as f64);
    }
    let mut lb = [-1.0_f64; N];
    let mut ub = [1.0_f64; N];
    lb[0] = f64::NEG_INFINITY;
    ub[0] = f64::INFINITY;
    lb[1] = f64::NEG_INFINITY;
    ub[1] = f64::INFINITY;

    let edge = QpProblemView {
        n: N,
        h: &h,
        g: &g,
        a_eq: &a_eq,
        b_eq: &b_eq,
        a_ineq: &a_ineq,
        u_ineq: &u_ineq,
        lb: Some(&lb),
        ub: Some(&ub),
    };
    let settings = QpSettings::default();
    let mut solver = ProxQpSolver::new(N, MAX_QP_EQ, MAX_QP_INEQ).expect("create 15-DOF");

    // Warm-start the 15-DOF solver with an Optimal solve first so prior iterates live
    // inside `qp.results` immediately before hitting the uncertified Farkas edge.
    let lb_bnd = [-1.0_f64; N];
    let ub_bnd = [1.0_f64; N];
    let healthy = QpProblemView {
        a_eq: &[],
        b_eq: &[],
        lb: Some(&lb_bnd),
        ub: Some(&ub_bnd),
        ..edge
    };
    let warm = solver.solve(&healthy, &settings).expect("warmup 15-DOF");
    assert_eq!(warm.status, QpStatus::Optimal);
    assert!(warm.primal().iter().any(|&v| v.abs() > 1e-2));

    let sol = solver.solve(&edge, &settings).expect("edge ABI ok");
    assert_eq!(sol.status, QpStatus::NumericalError);
    assert_eq!(sol.backend_status, QpBackendStatus::PrimalInfeasible);
    assert!(
        sol.primal().iter().all(|&v| v == 0.0),
        "uncertified Farkas NumericalError must zero primal x: {:?}",
        sol.primal()
    );
    assert!(
        sol.dual_eq().iter().all(|&v| v == 0.0)
            && sol.dual_ineq().iter().all(|&v| v == 0.0)
            && sol.dual_lb().iter().all(|&v| v == 0.0)
            && sol.dual_ub().iter().all(|&v| v == 0.0),
        "uncertified Farkas NumericalError must zero all duals"
    );

    // Bounding x0, x1 to [-1, 1] makes the exact same system provably infeasible.
    let bounded = QpProblemView {
        lb: Some(&lb_bnd),
        ub: Some(&ub_bnd),
        ..edge
    };
    let bnd_sol = solver.solve(&bounded, &settings).expect("bounded");
    assert_eq!(bnd_sol.status, QpStatus::Infeasible);
    assert!(
        bnd_sol.primal().iter().all(|&v| v == 0.0),
        "certified Infeasible must zero primal x"
    );
    assert!(verify_primal_infeasibility_certificate(
        &bounded,
        bnd_sol.dual_eq(),
        bnd_sol.dual_ineq(),
        bnd_sol.dual_lb(),
        bnd_sol.dual_ub(),
    )
    .expect("farkas cert retained"));

    // Subsequent healthy 15-DOF solve must recover cleanly.
    let rec = solver.solve(&healthy, &settings).expect("recovery");
    assert_eq!(rec.status, QpStatus::Optimal);
}

#[test]
fn warm_start_consecutive_failures_scrub_primal_and_dual_outputs() {
    let sdk = ControlSdk::connect().expect("connect");
    let mut solver = sdk.create_proxqp_solver(1, 0, 2).expect("1D warm solver");
    let settings = QpSettings::default();

    // 1) Direct consecutive Optimal -> MaxIter(0) -> Optimal on warm-started 1D QP.
    //    Call 1: min 0.5 x^2 - 2x s.t. x <= 1  -> Optimal (x = 1, dual_ineq = 1).
    //    Call 2: min 0.5 x^2 + 3x s.t. x <= 1, max_iter = 0 -> MaxIter, MUST zero x & duals.
    //    Call 3: min 0.5 x^2 + 3x s.t. x <= 1, max_iter = 100 -> Optimal (x = -3, dual = 0).
    let p1 = QpProblemView {
        n: 1,
        h: &[1.0],
        g: &[-2.0],
        a_eq: &[],
        b_eq: &[],
        a_ineq: &[1.0],
        u_ineq: &[1.0],
        lb: None,
        ub: None,
    };
    let p2 = QpProblemView { g: &[3.0], ..p1 };

    let mut sol = QpSolution::default();
    solver.solve_into(&p1, &settings, &mut sol).expect("call 1");
    assert_eq!(sol.status, QpStatus::Optimal);
    assert!((sol.primal()[0] - 1.0).abs() < 1e-7);
    assert!((sol.dual_ineq()[0] - 1.0).abs() < 1e-6);

    let s_zero = QpSettings {
        max_iter: 0,
        ..settings
    };
    solver
        .solve_into(&p2, &s_zero, &mut sol)
        .expect("call 2 ABI ok");
    assert_eq!(sol.status, QpStatus::MaxIter);
    assert_eq!(sol.backend_status, QpBackendStatus::MaxIterReached);
    assert_eq!(sol.primal(), &[0.0], "MaxIter(0) must not leak Call 1 x");
    assert_eq!(
        sol.dual_ineq(),
        &[0.0],
        "MaxIter(0) must not leak Call 1 dual_ineq"
    );
    assert_eq!(sol.dual_lb(), &[0.0]);
    assert_eq!(sol.dual_ub(), &[0.0]);

    solver.solve_into(&p2, &settings, &mut sol).expect("call 3");
    assert_eq!(sol.status, QpStatus::Optimal);
    assert!((sol.primal()[0] - (-3.0)).abs() < 1e-7);
    assert!(sol.dual_ineq()[0].abs() < 1e-6);

    // 2) Direct consecutive Optimal -> KKT-rejected NumericalError -> Optimal on warm start.
    solver.solve_into(&p1, &settings, &mut sol).expect("rewarm");
    assert_eq!(sol.status, QpStatus::Optimal);
    let s_kkt_reject = QpSettings {
        eps_abs: 1e-1,
        dual_tol: 1e-15,
        ineq_tol: 1e-15,
        ..settings
    };
    solver
        .solve_into(&p2, &s_kkt_reject, &mut sol)
        .expect("kkt reject ABI ok");
    assert_eq!(sol.status, QpStatus::NumericalError);
    assert_eq!(sol.primal(), &[0.0]);
    assert_eq!(sol.dual_ineq(), &[0.0]);
    assert_eq!(sol.dual_lb(), &[0.0]);
    assert_eq!(sol.dual_ub(), &[0.0]);
    assert!(sol.kkt.dual_stationarity_residual.is_finite());

    solver
        .solve_into(&p2, &settings, &mut sol)
        .expect("recover after KKT reject");
    assert_eq!(sol.status, QpStatus::Optimal);
    assert!((sol.primal()[0] - (-3.0)).abs() < 1e-7);

    // 3) Direct consecutive Optimal -> certified Infeasible -> Optimal on warm start.
    solver
        .solve_into(&p1, &settings, &mut sol)
        .expect("rewarm before infeas");
    assert_eq!(sol.status, QpStatus::Optimal);
    let p_infeas = QpProblemView {
        a_ineq: &[1.0, -1.0],
        u_ineq: &[-1.0, -1.0],
        lb: Some(&[-10.0]),
        ub: Some(&[10.0]),
        ..p1
    };
    solver
        .solve_into(&p_infeas, &settings, &mut sol)
        .expect("infeas ABI ok");
    assert_eq!(sol.status, QpStatus::Infeasible);
    assert_eq!(sol.primal(), &[0.0], "Infeasible must zero primal x");
    assert!(sdk
        .verify_primal_infeasibility_certificate(
            &p_infeas,
            sol.dual_eq(),
            sol.dual_ineq(),
            sol.dual_lb(),
            sol.dual_ub(),
        )
        .expect("farkas cert"));

    solver
        .solve_into(&p2, &settings, &mut sol)
        .expect("recover after infeas");
    assert_eq!(sol.status, QpStatus::Optimal);
    assert!((sol.primal()[0] - (-3.0)).abs() < 1e-7);
}

#[test]
fn capacity_bounds_and_invalid_creation_rejected() {
    assert_eq!(
        ProxQpSolver::new(0, 0, 0).err().unwrap().status(),
        Status::InvalidArgument
    );
    assert_eq!(
        ProxQpSolver::new(MAX_QP_VARS + 1, 0, 0)
            .err()
            .unwrap()
            .status(),
        Status::CapacityExceeded
    );
    assert_eq!(
        ProxQpSolver::new(4, MAX_QP_EQ + 1, 0)
            .err()
            .unwrap()
            .status(),
        Status::CapacityExceeded
    );
    assert_eq!(
        ProxQpSolver::new(4, 0, MAX_QP_INEQ + 1)
            .err()
            .unwrap()
            .status(),
        Status::CapacityExceeded
    );
}

extern "C" {
    fn fesetround(round: c_int) -> c_int;
    fn fegetround() -> c_int;
}

#[cfg(target_arch = "x86_64")]
const FE_UPWARD: c_int = 0x0800;
#[cfg(target_arch = "aarch64")]
const FE_UPWARD: c_int = 0x0040_0000;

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

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn cross_thread_proxqp_rejects_worker_fp_env_corruption() {
    let sdk = ControlSdk::connect().expect("host connect");
    let mut solver = sdk.create_proxqp_solver(2, 0, 1).expect("host solver");

    thread::spawn(move || {
        let h = [2.0, 0.0, 0.0, 2.0];
        let g = [-2.0, -4.0];
        let a_in = [1.0, 1.0];
        let u_in = [2.0];
        let prob = QpProblemView {
            n: 2,
            h: &h,
            g: &g,
            a_eq: &[],
            b_eq: &[],
            a_ineq: &a_in,
            u_ineq: &u_in,
            lb: None,
            ub: None,
        };
        let settings = QpSettings::default();
        let mut sol = solver.solve(&prob, &settings).expect("clean worker solve");
        assert_eq!(sol.status, QpStatus::Optimal);
        let saved_x = sol.x;

        let orig = unsafe { fegetround() };
        assert_eq!(unsafe { fesetround(FE_UPWARD) }, 0);
        assert_eq!(
            solver
                .solve_into(&prob, &settings, &mut sol)
                .unwrap_err()
                .status(),
            Status::FpEnvError
        );
        assert_eq!(sol.x, saved_x, "FpEnvError must leave sol untouched");
        assert_eq!(
            validate_qp(&prob, &settings).unwrap_err().status(),
            Status::FpEnvError
        );
        assert_eq!(
            evaluate_kkt(&prob, &[1.0, 1.0], &[], &[0.0], &[0.0, 0.0], &[0.0, 0.0])
                .unwrap_err()
                .status(),
            Status::FpEnvError
        );
        assert_eq!(
            verify_primal_infeasibility_certificate(&prob, &[], &[0.0], &[0.0, 0.0], &[0.0, 0.0])
                .unwrap_err()
                .status(),
            Status::FpEnvError
        );
        assert_eq!(
            sdk.create_proxqp_solver(2, 0, 1).err().unwrap().status(),
            Status::FpEnvError
        );
        assert_eq!(unsafe { fesetround(orig) }, 0);

        #[cfg(target_arch = "x86_64")]
        unsafe {
            let orig_mxcsr = get_mxcsr();
            for bit in [1u32 << 15, 1u32 << 6] {
                set_mxcsr(orig_mxcsr | bit);
                assert_eq!(
                    solver.solve(&prob, &settings).unwrap_err().status(),
                    Status::FpEnvError
                );
                assert_eq!(
                    verify_primal_infeasibility_certificate(
                        &prob,
                        &[],
                        &[0.0],
                        &[0.0, 0.0],
                        &[0.0, 0.0],
                    )
                    .unwrap_err()
                    .status(),
                    Status::FpEnvError
                );
                set_mxcsr(orig_mxcsr);
            }
        }

        let recovered = solver.solve(&prob, &settings).expect("recovered solve");
        assert_eq!(recovered.status, QpStatus::Optimal);
    })
    .join()
    .expect("worker thread");
}
