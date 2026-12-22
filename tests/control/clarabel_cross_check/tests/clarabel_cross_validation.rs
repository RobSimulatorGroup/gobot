//! Independent Clarabel 0.11.1 cross-validation and Release benchmark suite
//! for Gobot's C++ dense ProxQP backend & KKT/Shewchuk Farkas certifier (M1.3).
//!
//! Kept in an isolated test-only crate under `tests/control/clarabel_cross_check/`
//! so the production `gobot` Rust crate (`bindings/rust/`) retains strictly zero
//! external crates.io dependencies.

use std::time::Instant;

use clarabel::algebra::CscMatrix;
use clarabel::solver::{
    DefaultSettings, DefaultSolver, IPSolver, NonnegativeConeT, SolverStatus, ZeroConeT,
};
use gobot::{
    evaluate_kkt, verify_primal_infeasibility_certificate, ControlSdk, QpProblemView, QpSettings,
    QpStatus, MAX_QP_EQ, MAX_QP_INEQ,
};

#[derive(Clone)]
struct OwnedQp {
    n: usize,
    h: Vec<f64>,
    g: Vec<f64>,
    a_eq: Vec<f64>,
    b_eq: Vec<f64>,
    a_ineq: Vec<f64>,
    u_ineq: Vec<f64>,
    lb: Option<Vec<f64>>,
    ub: Option<Vec<f64>>,
}

impl OwnedQp {
    fn view(&self) -> QpProblemView<'_> {
        QpProblemView {
            n: self.n,
            h: &self.h,
            g: &self.g,
            a_eq: &self.a_eq,
            b_eq: &self.b_eq,
            a_ineq: &self.a_ineq,
            u_ineq: &self.u_ineq,
            lb: self.lb.as_deref(),
            ub: self.ub.as_deref(),
        }
    }
}

struct ClarabelResult {
    status: SolverStatus,
    x: Vec<f64>,
    objective: f64,
}

fn solve_with_clarabel(prob: &QpProblemView<'_>) -> ClarabelResult {
    let n = prob.n;
    let m_eq = prob.b_eq.len();
    let m_ineq = prob.u_ineq.len();

    // Clarabel expects upper-triangular CSC P for 0.5 x^T P x + q^T x.
    let mut p_colptr = Vec::with_capacity(n + 1);
    let mut p_rowval = Vec::new();
    let mut p_nzval = Vec::new();
    p_colptr.push(0);
    for col in 0..n {
        for row in 0..=col {
            let v = 0.5 * (prob.h[row * n + col] + prob.h[col * n + row]);
            if v != 0.0 || row == col {
                p_rowval.push(row);
                p_nzval.push(v);
            }
        }
        p_colptr.push(p_rowval.len());
    }
    let p_mat = CscMatrix::new(n, n, p_colptr, p_rowval, p_nzval);

    // Collect finite box bounds into nonnegative cone rows.
    let mut lb_rows: Vec<(usize, f64)> = Vec::new();
    let mut ub_rows: Vec<(usize, f64)> = Vec::new();
    if let Some(lb) = prob.lb {
        for (j, &v) in lb.iter().enumerate() {
            if v.is_finite() {
                lb_rows.push((j, v));
            }
        }
    }
    if let Some(ub) = prob.ub {
        for (j, &v) in ub.iter().enumerate() {
            if v.is_finite() {
                ub_rows.push((j, v));
            }
        }
    }
    let total_ineq = m_ineq + lb_rows.len() + ub_rows.len();
    let total_rows = m_eq + total_ineq;

    let mut b_vec = Vec::with_capacity(total_rows);
    for &b in prob.b_eq {
        b_vec.push(b);
    }
    for &u in prob.u_ineq {
        b_vec.push(u);
    }
    for &(_, l) in &lb_rows {
        b_vec.push(-l);
    }
    for &(_, u) in &ub_rows {
        b_vec.push(u);
    }

    let mut a_colptr = Vec::with_capacity(n + 1);
    let mut a_rowval = Vec::new();
    let mut a_nzval = Vec::new();
    a_colptr.push(0);
    for col in 0..n {
        for row in 0..m_eq {
            let v = prob.a_eq[row * n + col];
            if v != 0.0 {
                a_rowval.push(row);
                a_nzval.push(v);
            }
        }
        for row in 0..m_ineq {
            let v = prob.a_ineq[row * n + col];
            if v != 0.0 {
                a_rowval.push(m_eq + row);
                a_nzval.push(v);
            }
        }
        for (idx, &(j, _)) in lb_rows.iter().enumerate() {
            if j == col {
                a_rowval.push(m_eq + m_ineq + idx);
                a_nzval.push(-1.0);
            }
        }
        for (idx, &(j, _)) in ub_rows.iter().enumerate() {
            if j == col {
                a_rowval.push(m_eq + m_ineq + lb_rows.len() + idx);
                a_nzval.push(1.0);
            }
        }
        a_colptr.push(a_rowval.len());
    }
    let a_mat = CscMatrix::new(total_rows, n, a_colptr, a_rowval, a_nzval);

    let mut cones = Vec::new();
    if m_eq > 0 {
        cones.push(ZeroConeT(m_eq));
    }
    if total_ineq > 0 {
        cones.push(NonnegativeConeT(total_ineq));
    }

    let settings = DefaultSettings::<f64> {
        verbose: false,
        tol_gap_abs: 1e-11,
        tol_gap_rel: 1e-11,
        tol_feas: 1e-11,
        max_iter: 200,
        ..DefaultSettings::default()
    };
    let mut solver = DefaultSolver::new(&p_mat, prob.g, &a_mat, &b_vec, &cones, settings)
        .expect("clarabel solver init");
    solver.solve();

    let x = solver.solution.x.clone();
    let mut quad = 0.0;
    let mut lin = 0.0;
    for (i, &xi) in x.iter().enumerate().take(n) {
        let row = &prob.h[i * n..(i + 1) * n];
        let hx: f64 = row.iter().zip(x.iter()).map(|(&hij, &xj)| hij * xj).sum();
        quad += xi * hx;
        lin += prob.g[i] * xi;
    }
    ClarabelResult {
        status: solver.solution.status,
        x,
        objective: 0.5 * quad + lin,
    }
}

fn generate_coupled_frame(
    seed: usize,
    n: usize,
    m_eq: usize,
    m_ineq: usize,
    active_collision_bias: f64,
) -> OwnedQp {
    let mut h = vec![0.0_f64; n * n];
    let mut g = vec![0.0_f64; n];
    let mut lb = vec![-1.5_f64; n];
    let mut ub = vec![1.5_f64; n];

    // Dense coupled SPD Hessian (mimicking J^T W J + lambda I).
    for i in 0..n {
        h[i * n + i] = 3.0 + 0.15 * (i as f64);
        g[i] = ((seed as f64 * 0.23 + i as f64 * 0.71).sin()) * 2.4;
        if i % 5 == 0 {
            lb[i] = -0.9;
            ub[i] = 0.9;
        }
    }
    for k in 0..6 {
        let mut row = vec![0.0_f64; n];
        for (j, slot) in row.iter_mut().enumerate() {
            *slot = ((seed as f64 * 0.11 + (k + 1) as f64 * 0.37 + j as f64 * 0.53).cos()) * 0.7;
        }
        for i in 0..n {
            for j in 0..n {
                h[i * n + j] += row[i] * row[j];
            }
        }
    }

    // Rectangular full-rank equality block.
    let mut a_eq = vec![0.0_f64; m_eq * n];
    let mut b_eq = vec![0.0_f64; m_eq];
    for r in 0..m_eq {
        a_eq[r * n + r] = 1.0;
        a_eq[r * n + ((r + 6) % n)] = 0.4 * ((seed + r) as f64 * 0.17).sin();
        a_eq[r * n + ((r + 11) % n)] = -0.25 * ((seed + r) as f64 * 0.29).cos();
        b_eq[r] = 0.15 * ((seed as f64 * 0.19 + r as f64 * 0.61).sin());
    }

    // Dense asymmetric inequalities.
    let mut a_ineq = vec![0.0_f64; m_ineq * n];
    let mut u_ineq = vec![0.0_f64; m_ineq];
    for r in 0..m_ineq {
        let c0 = r % n;
        let c1 = (r * 3 + 2) % n;
        let c2 = (r * 7 + 5) % n;
        let sgn = if (r + seed) % 2 == 0 { 1.0 } else { -1.0 };
        a_ineq[r * n + c0] = sgn * (0.75 + 0.01 * (r as f64));
        if c1 != c0 {
            a_ineq[r * n + c1] = -0.3 * sgn;
        }
        if c2 != c0 && c2 != c1 {
            a_ineq[r * n + c2] = 0.2 * ((seed + r) as f64 * 0.31).cos();
        }
        u_ineq[r] = active_collision_bias + 0.03 * (r as f64);
    }

    OwnedQp {
        n,
        h,
        g,
        a_eq,
        b_eq,
        a_ineq,
        u_ineq,
        lb: Some(lb),
        ub: Some(ub),
    }
}

fn assert_matches_clarabel(
    label: &str,
    prob: &QpProblemView<'_>,
    gobot_sol: &gobot::QpSolution,
    clarabel_res: &ClarabelResult,
    settings: &QpSettings,
) {
    assert_eq!(
        gobot_sol.status,
        QpStatus::Optimal,
        "{label}: Gobot returned {:?} (backend {:?})",
        gobot_sol.status,
        gobot_sol.backend_status
    );
    assert!(
        matches!(
            clarabel_res.status,
            SolverStatus::Solved | SolverStatus::AlmostSolved
        ),
        "{label}: Clarabel returned {:?}",
        clarabel_res.status
    );

    let kkt = evaluate_kkt(
        prob,
        gobot_sol.primal(),
        gobot_sol.dual_eq(),
        gobot_sol.dual_ineq(),
        gobot_sol.dual_lb(),
        gobot_sol.dual_ub(),
    )
    .expect("kkt");
    assert!(
        kkt.satisfies_optimal(prob, gobot_sol.primal(), settings)
            .expect("sat"),
        "{label}: Gobot KKT failed: {kkt:?}"
    );

    let max_x_diff = gobot_sol
        .primal()
        .iter()
        .zip(clarabel_res.x.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let obj_diff = (kkt.objective_value - clarabel_res.objective).abs();
    let obj_scale = clarabel_res.objective.abs().max(1.0);

    assert!(
        max_x_diff < 1e-4,
        "{label}: primal diff vs Clarabel too large: {max_x_diff:.3e}"
    );
    assert!(
        obj_diff <= 1e-4 * obj_scale,
        "{label}: objective diff vs Clarabel too large: {obj_diff:.3e} (scale {obj_scale:.3e})"
    );
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[test]
fn gobot_proxqp_matches_clarabel_on_15dof_19dof_and_adversarial_suites() {
    let sdk = ControlSdk::connect().expect("connect");
    let settings = QpSettings::default();

    // 1) 15-DOF coupled multi-frame trajectory (warm-started vs Clarabel).
    let mut s15 = sdk
        .create_proxqp_solver(15, MAX_QP_EQ, MAX_QP_INEQ)
        .expect("s15");
    for frame in 0..40 {
        let m_ineq = if frame % 2 == 0 { 32 } else { 64 };
        let qp = generate_coupled_frame(frame, 15, 6, m_ineq, 0.55);
        let view = qp.view();
        let g_sol = s15.solve(&view, &settings).expect("g15");
        let c_res = solve_with_clarabel(&view);
        assert_matches_clarabel(
            &format!("15dof_frame_{frame}"),
            &view,
            &g_sol,
            &c_res,
            &settings,
        );
    }

    // 2) 19-DOF coupled multi-frame trajectory (up to 96 inequalities).
    let mut s19 = sdk
        .create_proxqp_solver(19, MAX_QP_EQ, MAX_QP_INEQ)
        .expect("s19");
    for frame in 0..30 {
        let m_ineq = if frame % 2 == 0 { 64 } else { 96 };
        let qp = generate_coupled_frame(frame + 100, 19, 6, m_ineq, 0.65);
        let view = qp.view();
        let g_sol = s19.solve(&view, &settings).expect("g19");
        let c_res = solve_with_clarabel(&view);
        assert_matches_clarabel(
            &format!("19dof_frame_{frame}"),
            &view,
            &g_sol,
            &c_res,
            &settings,
        );
    }

    // 3) Near-dependent equalities, duplicate/redundant inequalities, tiny feasible vertex.
    let mut s4 = sdk.create_proxqp_solver(4, 6, 12).expect("s4");
    let h4 = [
        3.0, 0.3, 0.0, 0.0, //
        0.3, 2.5, 0.2, 0.0, //
        0.0, 0.2, 4.0, 0.1, //
        0.0, 0.0, 0.1, 2.0,
    ];
    let g4 = [-2.0, 1.5, -3.5, 0.75];
    let a_eq4 = [
        1.0, 2.0, -1.0, 0.5, //
        1.0, 2.0, -1.0, 0.5, // exact duplicate
        0.0, 1.0, 3.0, -2.0,
    ];
    let b_eq4 = [1.0, 1.0, -0.5];
    let a_in4 = [
        1.0, 0.0, 0.0, 0.0, //
        1.0, 0.0, 0.0, 0.0, // duplicate
        -1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 1.0, 0.0, //
        0.0, -1.0, -1.0, 0.0,
    ];
    let u_in4 = [0.6, 0.8, 0.5, 1.2, 1.2];
    let p_adv = QpProblemView {
        n: 4,
        h: &h4,
        g: &g4,
        a_eq: &a_eq4,
        b_eq: &b_eq4,
        a_ineq: &a_in4,
        u_ineq: &u_in4,
        lb: Some(&[-2.0; 4]),
        ub: Some(&[2.0; 4]),
    };
    let g_adv = s4.solve(&p_adv, &settings).expect("adv");
    let c_adv = solve_with_clarabel(&p_adv);
    assert_matches_clarabel("adversarial_dup_rect", &p_adv, &g_adv, &c_adv, &settings);

    // 4) True infeasible contradiction: BOTH Gobot (certified Farkas) and Clarabel agree Infeasible.
    let p_infeas = QpProblemView {
        a_ineq: &[1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0],
        u_ineq: &[-0.5, -0.5],
        ..p_adv
    };
    let g_inf = s4.solve(&p_infeas, &settings).expect("infeas");
    let c_inf = solve_with_clarabel(&p_infeas);
    assert_eq!(g_inf.status, QpStatus::Infeasible);
    assert_eq!(c_inf.status, SolverStatus::PrimalInfeasible);
    assert!(verify_primal_infeasibility_certificate(
        &p_infeas,
        g_inf.dual_eq(),
        g_inf.dual_ineq(),
        g_inf.dual_lb(),
        g_inf.dual_ub(),
    )
    .expect("farkas"));

    // 5) Cold-start vs warm-start recovery parity after infeasibility.
    let g_after_warm = s4.solve(&p_adv, &settings).expect("after_warm");
    let mut s4_cold = sdk
        .create_proxqp_solver_with_warm_start(4, 6, 12, false)
        .expect("cold");
    let g_after_cold = s4_cold.solve(&p_adv, &settings).expect("after_cold");
    assert_matches_clarabel("post_infeas_warm", &p_adv, &g_after_warm, &c_adv, &settings);
    assert_matches_clarabel("post_infeas_cold", &p_adv, &g_after_cold, &c_adv, &settings);
    for (a, b) in g_after_warm
        .primal()
        .iter()
        .zip(g_after_cold.primal().iter())
    {
        assert!((a - b).abs() < 1e-6, "warm vs cold mismatch: {a} vs {b}");
    }

    // 6) Direct consecutive Optimal -> MaxIter(0) -> Optimal on warm-started solver:
    //    MaxIter(0) must zero primal/duals (never leaking the prior Optimal iterate),
    //    and recovery must still match Clarabel.
    let s_zero = QpSettings {
        max_iter: 0,
        ..settings
    };
    let g_mi = s4.solve(&p_adv, &s_zero).expect("max_iter ABI ok");
    assert_eq!(g_mi.status, QpStatus::MaxIter);
    assert!(g_mi.primal().iter().all(|&v| v == 0.0));
    assert!(g_mi.dual_eq().iter().all(|&v| v == 0.0));
    assert!(g_mi.dual_ineq().iter().all(|&v| v == 0.0));
    assert!(g_mi.dual_lb().iter().all(|&v| v == 0.0));
    assert!(g_mi.dual_ub().iter().all(|&v| v == 0.0));

    let g_after_mi = s4.solve(&p_adv, &settings).expect("post_max_iter");
    assert_matches_clarabel("post_max_iter", &p_adv, &g_after_mi, &c_adv, &settings);
}

#[test]
fn gobot_vs_clarabel_latency_comparison_report() {
    let sdk = ControlSdk::connect().expect("connect");
    let settings = QpSettings::default();

    for &(label, n, m_eq, m_ineq, frames) in &[
        ("15dof_6eq_32ineq", 15usize, 6usize, 32usize, 200usize),
        ("15dof_6eq_64ineq", 15usize, 6usize, 64usize, 200usize),
        ("19dof_6eq_64ineq", 19usize, 6usize, 64usize, 150usize),
        ("19dof_6eq_96ineq", 19usize, 6usize, 96usize, 150usize),
    ] {
        let qps: Vec<OwnedQp> = (0..frames)
            .map(|f| generate_coupled_frame(f, n, m_eq, m_ineq, 0.6))
            .collect();

        let mut solver = sdk
            .create_proxqp_solver(n, MAX_QP_EQ, MAX_QP_INEQ)
            .expect("solver");
        // Warmup
        let _ = solver.solve(&qps[0].view(), &settings).expect("warmup");

        let mut g_us = Vec::with_capacity(frames);
        let mut c_us = Vec::with_capacity(frames);
        for qp in &qps {
            let v = qp.view();
            let t0 = Instant::now();
            let gs = solver.solve(&v, &settings).expect("gobot solve");
            g_us.push(t0.elapsed().as_secs_f64() * 1e6);

            let t1 = Instant::now();
            let cr = solve_with_clarabel(&v);
            c_us.push(t1.elapsed().as_secs_f64() * 1e6);

            assert_matches_clarabel(label, &v, &gs, &cr, &settings);
        }

        g_us.sort_by(|a, b| a.total_cmp(b));
        c_us.sort_by(|a, b| a.total_cmp(b));
        println!(
            "[{label}] Gobot C++ ProxQP us: P50={:.1} P95={:.1} P99={:.1} Max={:.1} | Clarabel us: P50={:.1} P95={:.1} P99={:.1} Max={:.1}",
            percentile(&g_us, 0.50),
            percentile(&g_us, 0.95),
            percentile(&g_us, 0.99),
            *g_us.last().unwrap(),
            percentile(&c_us, 0.50),
            percentile(&c_us, 0.95),
            percentile(&c_us, 0.99),
            *c_us.last().unwrap(),
        );
    }
}
