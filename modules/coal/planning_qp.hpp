#pragma once

#include <Eigen/Core>

#include <cstddef>

namespace gobot::planning {

struct L1BoxQPResult {
    Eigen::VectorXd x;
    bool solved = false;
    int outer_iters = 0;
    int newton_iters = 0;
    double prim_res = 0.0;
    double dual_res = 0.0;
};

// Reusable workspace for solving the exact TrajOpt L1-hinge box-constrained QP:
//   min_{l <= x <= u}  0.5 * x^T H x + g^T x + penalty * sum_i max(0, v_i + a_i^T x)
// Eliminates all m slack variables analytically via Proximal Augmented Lagrangian +
// Semismooth Newton (ProxAL-SSN), solving only n_free x n_free SPD Cholesky systems.
class L1BoxQPSolver {
public:
    void setup(const Eigen::MatrixXd& H,
               const Eigen::VectorXd& g,
               const Eigen::MatrixXd& A,
               const Eigen::VectorXd& v,
               double penalty);

    L1BoxQPResult solve(const Eigen::VectorXd& lower,
                        const Eigen::VectorXd& upper,
                        double eps_abs = 1e-5,
                        double eps_rel = 1e-5,
                        int max_outer = 28,
                        int max_newton = 25);

private:
    int n_full_ = 0;
    int m_full_ = 0;
    Eigen::MatrixXd H_full_;
    Eigen::VectorXd g_full_;
    Eigen::MatrixXd A_full_;
    Eigen::VectorXd v_full_;
    double penalty_ = 10.0;

    bool has_warm_ = false;
    Eigen::VectorXd warm_x_;
    Eigen::VectorXd warm_lambda_;
    Eigen::VectorXd warm_nu_;
};

L1BoxQPResult solve_l1_box_qp(const Eigen::MatrixXd& H,
                              const Eigen::VectorXd& g,
                              const Eigen::MatrixXd& A,
                              const Eigen::VectorXd& v,
                              const Eigen::VectorXd& lower,
                              const Eigen::VectorXd& upper,
                              double penalty,
                              double eps_abs = 1e-5,
                              double eps_rel = 1e-5);

std::size_t gobot_planning_l1_box_qp_result_size() noexcept;
std::size_t gobot_planning_l1_box_qp_result_align() noexcept;

}  // namespace gobot::planning
