# Vendored ProxSuite Headers

- Upstream repository: https://github.com/Simple-Robotics/proxsuite
- Release tag: `v0.8.4`
- Commit SHA: `644f0b79b162ba2d0067e025c4be0351be2cf08a`
- License: BSD-2-Clause (see `LICENSE` in this directory)
- Contents: `include/proxsuite/` header-only C++17 library and `LICENSE`.
- Local patches (3 files, 4 sites):
  1. `include/proxsuite/proxqp/dense/utils.hpp` (`global_primal_residual_infeasibility`):
     - Fixed upstream Farkas sign bug where `helpers::negative_part(dz)` (which
       returns `min(dz, 0) <= 0`) was subtracted instead of added against
       `l_scaled` and `l_box_scaled`, causing false `PROXQP_PRIMAL_INFEASIBLE`
       on feasible one-sided (`l = -1e20`) problems and missed infeasibility on
       positive lower-bound contradictions.
       *(Note: upstream `include/proxsuite/proxqp/sparse/utils.hpp:499-500` has
       the same sign bug; left untouched because Gobot's control SDK only uses
       the dense backend.)*
     - Unscaled `lower_bound_1` by `ruiz.c`, added box-bounded Farkas
       lower-bound evaluation (`min_rx = inf_{x in [l_box, u_box]} r^T x`),
       required strictly positive finite `dual_norm`, `upper_bound`, and `gap`
       (preventing subnormal dual steps such as `~1e-323` from underflowing
       `eps_primal_inf * dual_norm` and `gap` to `0.0` and falsely triggering
       `0.0 >= 0.0` on feasible box-constrained QPs), and
       screened unbounded coordinate residuals (`<= 64 * eps * col_abs`) as a
       fast float-precision early exit while leaving authoritative zero-tolerance
       `Infeasible` certification to Gobot's C++ exact Shewchuk expansion
       verifier (`gobot_qp_verify_farkas`, downgrading uncertified exits to
       `GOBOT_QP_STATUS_NUMERICAL_ERROR`).
  2. `include/proxsuite/proxqp/dense/helpers.hpp` (`dense::update` and `dense::warm_start`):
     - Removed `.eval()` temporary vector allocations on same-size `VecRef`
       assignments (`model.g/b/u/l` in `dense::update`, `results.x/y/z` in
       `dense::warm_start`) so hot-loop updates perform zero Eigen heap
       allocations.
  3. `include/proxsuite/linalg/dense/core.hpp` (`noalias_mul_add_impl`):
     - Replaced `dst.noalias() += factor * (lhs * rhs)` with direct column AXPY
       so Eigen 3.4's `gemv_dense_selector` / `gemm` cannot allocate temporary
       `VectorXd` buffers during LDLT active-set `insert_block_at` updates.
- Header dependency: vendored Eigen `3.4.0` under `../eigen/` (`EIGEN_MPL2_ONLY`;
  see `../eigen/PROVENANCE.md`).
