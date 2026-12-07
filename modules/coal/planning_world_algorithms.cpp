#include "planning_world.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gobot::planning {

std::vector<IKResultNative> WorldSnapshot::solve_ik_batch(const std::vector<IKProblem>& problems,
                                           const std::vector<uint8_t>& active_mask,
                                           double margin, double world_margin,
                                           int iterations, bool verify_original,
                                           const std::atomic<bool>* cancel_flag) const {
    const int B_prob = static_cast<int>(problems.size());
    std::vector<IKResultNative> results(static_cast<size_t>(B_prob));
    if (B_prob == 0) return results;
    auto is_cancelled = [&]() -> bool {
        return cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed);
    };
    if (is_cancelled()) {
        for (auto& r : results) {
            r.success = false;
            r.reason = "planning cancelled";
        }
        return results;
    }

    const int J = kin.num_joints();
    const int B_links = kin.num_bodies();
    const int N_shapes = static_cast<int>(shapes.size());
    const int P = static_cast<int>(pairs.size());
    const bool use_esdf = has_esdf();
    const int NS_esdf = use_esdf ? static_cast<int>(esdf_spheres.size()) : 0;
    const int total_col = P + NS_esdf;
    const Eigen::VectorXd margins = pair_margins(margin, world_margin);
    const Eigen::VectorXd& lo = kin.lower();
    const Eigen::VectorXd& hi = kin.upper();
    const double esdf_req = std::max(0.0, world_margin - 1e-6);
    const auto& anc = kin.body_ancestor();
    const auto& pris = kin.joint_prismatic();

    auto solve_one = [&](int idx) {
        const auto& prob = problems[static_cast<size_t>(idx)];
        auto& out = results[static_cast<size_t>(idx)];
        if (is_cancelled()) {
            out.success = false;
            out.reason = "planning cancelled";
            return;
        }
        if (prob.targets.empty()) {
            out.reason = "provide at least one pose constraint";
            return;
        }
        Eigen::VectorXd q = prob.seed.size() == J ? prob.seed : kin.initial_q();
        for (int j = 0; j < J; ++j) q(j) = std::clamp(q(j), lo(j), hi(j));
        const Eigen::VectorXd q0 = q;

        std::vector<Vec3> bpos(static_cast<size_t>(B_links)), jorig(static_cast<size_t>(J)), jaxis(static_cast<size_t>(J));
        std::vector<Mat3> brot(static_cast<size_t>(B_links));
        std::vector<double> frame(static_cast<size_t>(N_shapes * 12));
        std::vector<int64_t> cand_rows, cand_pairs;
        std::vector<double> dist_data;
        std::vector<double> col_grad;

        auto eval_fk_frames = [&](const Eigen::VectorXd& qc, bool need_j) {
            kin.fk_single(qc.data(), bpos.data(), brot.data(),
                          need_j ? jorig.data() : nullptr, need_j ? jaxis.data() : nullptr);
            for (int i = 0; i < N_shapes; ++i) {
                const auto& ws = shapes[static_cast<size_t>(i)];
                Eigen::Map<Frame> dst(frame.data() + i * 12);
                if (ws.body_id >= 0) {
                    dst.leftCols<3>().noalias() = brot[static_cast<size_t>(ws.body_id)] * ws.local_frame.leftCols<3>();
                    dst.col(3).noalias() = brot[static_cast<size_t>(ws.body_id)] * ws.local_frame.col(3) + bpos[static_cast<size_t>(ws.body_id)];
                } else {
                    dst = ws.local_frame;
                }
            }
        };

        auto check_pose_and_collision = [&](const Eigen::VectorXd& qc, std::string& fail_reason) -> bool {
            eval_fk_frames(qc, false);
            Eigen::VectorXd r_tmp;
            for (const auto& t : prob.targets) {
                if (!kin.eval_pose_constraint(t, bpos.data(), brot.data(), nullptr, nullptr, r_tmp, nullptr)) {
                    fail_reason = "IK pose tolerance not satisfied";
                    return false;
                }
            }
            if (P > 0) {
                screen_aabbs(frame.data(), 1, margins.data(), false, 1, cand_rows, cand_pairs);
                if (!cand_rows.empty()) {
                    auto hit = first_violation_indexed(frame.data(), 1, cand_rows.data(), cand_pairs.data(),
                                                       static_cast<int64_t>(cand_rows.size()), margins.data(), false);
                    if (hit.has_value()) {
                        fail_reason = "IK collision clearance failed for " + pair_display_name(hit->second);
                        return false;
                    }
                }
                if (verify_original && has_mesh) {
                    screen_aabbs(frame.data(), 1, margins.data(), true, 1, cand_rows, cand_pairs);
                    if (!cand_rows.empty()) {
                        auto hit = first_violation_indexed(frame.data(), 1, cand_rows.data(), cand_pairs.data(),
                                                           static_cast<int64_t>(cand_rows.size()), margins.data(), true);
                        if (hit.has_value()) {
                            fail_reason = "IK original mesh clearance failed for " + pair_display_name(hit->second);
                            return false;
                        }
                    }
                }
            }
            if (use_esdf) {
                for (int si = 0; si < NS_esdf; ++si) {
                    const auto& sp = esdf_spheres[static_cast<size_t>(si)];
                    const Vec3 pw = brot[static_cast<size_t>(sp.body_id)] * sp.local_center +
                                    bpos[static_cast<size_t>(sp.body_id)];
                    const double d = esdf->collision_distance(pw) - sp.radius;
                    if (!std::isfinite(d) || d < esdf_req) {
                        fail_reason = "IK ESDF clearance failed for " + pair_display_name(-static_cast<int64_t>(si + 1));
                        return false;
                    }
                }
            }
            return true;
        };

        std::string last_reason;
        if (check_pose_and_collision(q, last_reason)) {
            out.q = q;
            out.success = true;
            return;
        }

        Eigen::VectorXd dual = Eigen::VectorXd::Zero(total_col);
        double penalty = 10.0;
        const int outer_rounds = (total_col > 0) ? 5 : 1;
        std::vector<double> thr(static_cast<size_t>(P));
        Eigen::VectorXd best_q = q;
        double best_obj = std::numeric_limits<double>::infinity();

        auto eval_merit = [&](const Eigen::VectorXd& qc, Eigen::MatrixXd* H_out, Eigen::VectorXd* g_out,
                              Eigen::VectorXd* ineq_out = nullptr) -> double {
            const bool need_jac = (H_out != nullptr);
            eval_fk_frames(qc, need_jac);
            if (need_jac) {
                H_out->setZero(J, J);
                g_out->setZero(J);
            }
            double cost = 0.0;
            const double w_reg = 1e-3;
            for (int j = 0; j < J; ++j) {
                if (!active_mask[static_cast<size_t>(j)]) continue;
                const double r = w_reg * (qc(j) - q0(j));
                cost += r * r;
                if (need_jac) {
                    (*H_out)(j, j) += w_reg * w_reg;
                    (*g_out)(j) += w_reg * r;
                }
            }
            Eigen::VectorXd r_t;
            Eigen::MatrixXd J_t;
            for (const auto& t : prob.targets) {
                kin.eval_pose_constraint(t, bpos.data(), brot.data(),
                                         need_jac ? jorig.data() : nullptr,
                                         need_jac ? jaxis.data() : nullptr,
                                         r_t, need_jac ? &J_t : nullptr);
                const double wp = 10.0 * t.weight;
                const double wr = 1.0 * t.weight;
                int pos_rows = 0;
                if (t.has_position) {
                    for (int a = 0; a < 3; ++a) if (std::isfinite(t.pos_tol(a))) ++pos_rows;
                }
                for (int row = 0; row < r_t.size(); ++row) {
                    const double w = (row < pos_rows) ? wp : wr;
                    r_t(row) *= w;
                    if (need_jac) J_t.row(row) *= w;
                }
                cost += r_t.squaredNorm();
                if (need_jac) {
                    H_out->noalias() += J_t.transpose() * J_t;
                    g_out->noalias() += J_t.transpose() * r_t;
                }
            }
            if (ineq_out && total_col > 0) ineq_out->setConstant(total_col, -1.0);
            if (P > 0) {
                for (int p = 0; p < P; ++p) thr[static_cast<size_t>(p)] = margins(p) + dual(p) / penalty + 0.01;
                screen_aabbs(frame.data(), 1, thr.data(), false, 1, cand_rows, cand_pairs);
                const int64_t C = static_cast<int64_t>(cand_rows.size());
                if (C > 0) {
                    dist_data.resize(static_cast<size_t>(C * 10));
                    for (int64_t k = 0; k < C; ++k) {
                        const auto& pr = pairs[static_cast<size_t>(cand_pairs[static_cast<size_t>(k)])];
                        eval_coal_distance(*shapes[static_cast<size_t>(pr.shape_a)].shape,
                                           *shapes[static_cast<size_t>(pr.shape_b)].shape,
                                           frame.data() + pr.shape_a * 12, frame.data() + pr.shape_b * 12,
                                           false, std::numeric_limits<double>::infinity(),
                                           dist_data.data() + k * 10);
                    }
                    std::vector<int64_t> act_rows, act_pairs;
                    std::vector<double> act_data, act_res;
                    const double sqrt_pen = std::sqrt(penalty);
                    for (int64_t k = 0; k < C; ++k) {
                        const int64_t pid = cand_pairs[static_cast<size_t>(k)];
                        const double viol = margins(pid) - dist_data[static_cast<size_t>(k * 10)];
                        if (ineq_out) (*ineq_out)(pid) = viol;
                        const double aug = viol + dual(pid) / penalty;
                        if (aug > 0.0) {
                            const double sr = sqrt_pen * aug;
                            cost += sr * sr;
                            if (need_jac) {
                                act_rows.push_back(0);
                                act_pairs.push_back(pid);
                                act_res.push_back(sr);
                                act_data.insert(act_data.end(), dist_data.data() + k * 10, dist_data.data() + (k + 1) * 10);
                            }
                        }
                    }
                    if (need_jac && !act_rows.empty()) {
                        const int64_t K = static_cast<int64_t>(act_rows.size());
                        col_grad.resize(static_cast<size_t>(K * J));
                        compute_analytic_gradients(frame.data(),
                                                   reinterpret_cast<const double*>(jorig.data()),
                                                   reinterpret_cast<const double*>(jaxis.data()),
                                                   act_rows.data(), act_pairs.data(), act_data.data(),
                                                   K, col_grad.data());
                        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> Jc(col_grad.data(), K, J);
                        Eigen::Map<Eigen::VectorXd> rc(act_res.data(), K);
                        H_out->noalias() += penalty * (Jc.transpose() * Jc);
                        g_out->noalias() += sqrt_pen * (Jc.transpose() * rc);
                    }
                }
            }
            if (use_esdf) {
                const double sqrt_pen = std::sqrt(penalty);
                Eigen::VectorXd g_row(J);
                for (int si = 0; si < NS_esdf; ++si) {
                    const auto& sp = esdf_spheres[static_cast<size_t>(si)];
                    const Vec3 pw = brot[static_cast<size_t>(sp.body_id)] * sp.local_center +
                                    bpos[static_cast<size_t>(sp.body_id)];
                    Vec3 g_sdf = Vec3::Zero();
                    const double sv = esdf->collision_distance(pw, need_jac ? &g_sdf : nullptr, true);
                    const double viol = world_margin - (sv - sp.radius);
                    const int slot = P + si;
                    if (ineq_out) (*ineq_out)(slot) = viol;
                    const double aug = viol + dual(slot) / penalty;
                    if (aug > 0.0) {
                        const double sr = sqrt_pen * aug;
                        cost += sr * sr;
                        if (need_jac) {
                            g_row.setZero();
                            const int ba = sp.body_id;
                            for (int j = 0; j < J; ++j) {
                                if (ba >= 0 && anc[static_cast<size_t>(ba * J + j)] != 0) {
                                    if (pris[static_cast<size_t>(j)]) {
                                        g_row(j) = -jaxis[static_cast<size_t>(j)].dot(g_sdf);
                                    } else {
                                        g_row(j) = -jaxis[static_cast<size_t>(j)].cross(pw - jorig[static_cast<size_t>(j)]).dot(g_sdf);
                                    }
                                }
                            }
                            H_out->noalias() += penalty * (g_row * g_row.transpose());
                            g_out->noalias() += (sqrt_pen * sr) * g_row;
                        }
                    }
                }
            }
            return cost;
        };

        Eigen::MatrixXd H(J, J);
        Eigen::VectorXd g(J), ineq(total_col);
        for (int outer = 0; outer < outer_rounds; ++outer) {
            if (is_cancelled()) {
                out.success = false;
                out.reason = "planning cancelled";
                return;
            }
            double damping = 1e-3;
            double cost = eval_merit(q, nullptr, nullptr);
            for (int it = 0; it < iterations; ++it) {
                if (is_cancelled()) {
                    out.success = false;
                    out.reason = "planning cancelled";
                    return;
                }
                cost = eval_merit(q, &H, &g);
                std::vector<uint8_t> free(static_cast<size_t>(J), 0);
                double max_g = 0.0;
                for (int j = 0; j < J; ++j) {
                    if (!active_mask[static_cast<size_t>(j)]) continue;
                    const bool at_bound = (q(j) <= lo(j) && g(j) > 0.0) || (q(j) >= hi(j) && g(j) < 0.0);
                    if (!at_bound) {
                        free[static_cast<size_t>(j)] = 1;
                        max_g = std::max(max_g, std::abs(g(j)));
                    }
                }
                if (max_g <= 1e-10) break;
                for (int i = 0; i < J; ++i) {
                    if (!free[static_cast<size_t>(i)]) {
                        H.row(i).setZero();
                        H.col(i).setZero();
                        H(i, i) = 1.0;
                        g(i) = 0.0;
                    }
                }
                bool accepted = false;
                for (int damp_it = 0; damp_it < 8; ++damp_it) {
                    if (is_cancelled()) {
                        out.success = false;
                        out.reason = "planning cancelled";
                        return;
                    }
                    Eigen::MatrixXd sys = H;
                    for (int j = 0; j < J; ++j) {
                        if (free[static_cast<size_t>(j)]) {
                            sys(j, j) += damping * std::max(1.0, H(j, j));
                        }
                    }
                    Eigen::LDLT<Eigen::MatrixXd> ldlt(sys);
                    if (ldlt.info() != Eigen::Success) {
                        damping *= 10.0;
                        continue;
                    }
                    Eigen::VectorXd step = ldlt.solve(-g);
                    Eigen::VectorXd trial = q + step;
                    for (int j = 0; j < J; ++j) {
                        trial(j) = active_mask[static_cast<size_t>(j)] ? std::clamp(trial(j), lo(j), hi(j)) : q(j);
                    }
                    const double trial_cost = eval_merit(trial, nullptr, nullptr);
                    if (trial_cost < cost) {
                        q = trial;
                        cost = trial_cost;
                        damping = std::max(1e-7, damping / 3.0);
                        accepted = true;
                        break;
                    }
                    damping *= 10.0;
                }
                if (!accepted) break;
                if (check_pose_and_collision(q, last_reason)) {
                    const double obj = (q - q0).squaredNorm();
                    if (obj < best_obj) {
                        best_obj = obj;
                        best_q = q;
                    }
                    out.q = best_q;
                    out.success = true;
                    return;
                }
            }
            if (check_pose_and_collision(q, last_reason)) {
                out.q = q;
                out.success = true;
                return;
            }
            if (total_col > 0) {
                eval_merit(q, nullptr, nullptr, &ineq);
                for (int p = 0; p < total_col; ++p) {
                    dual(p) = std::max(0.0, dual(p) + penalty * ineq(p));
                }
                penalty *= 10.0;
            }
        }
        out.success = false;
        out.reason = last_reason.empty() ? "IK found no feasible configuration" : last_reason;
    };

    ThreadPool::instance().parallel_for(B_prob, 1, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) solve_one(static_cast<int>(i));
    });
    return results;
}

RRTResultNative WorldSnapshot::plan_birrt(const Eigen::VectorXd& start, const Eigen::VectorXd& goal,
                           const std::vector<uint8_t>& active_mask,
                           double margin, double world_margin,
                           double step_size, int max_iterations, double timeout_s,
                           uint64_t rng_seed, bool verify_original,
                           int shortcut_iters, int output_waypoints,
                           const std::atomic<bool>* cancel_flag) const {
    const auto t0 = std::chrono::steady_clock::now();
    RRTResultNative out;
    auto is_cancelled = [&]() -> bool {
        return cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed);
    };
    if (is_cancelled()) {
        out.cancelled = true;
        out.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return out;
    }
    const int J = kin.num_joints();
    const Eigen::VectorXd margins = pair_margins(margin, world_margin);
    const Eigen::VectorXd& lo = kin.lower();
    const Eigen::VectorXd& hi = kin.upper();
    const double check_res = std::min(0.05, step_size * 0.25);

    if (!is_config_valid(start.data(), margins, verify_original, world_margin) ||
        !is_config_valid(goal.data(), margins, verify_original, world_margin)) {
        return out;
    }
    if (is_segment_valid(start, goal, margins, check_res, verify_original, world_margin, cancel_flag)) {
        out.waypoints = resample_path({start, goal}, output_waypoints, cancel_flag);
        out.cancelled = is_cancelled();
        out.success = !out.cancelled;
        if (out.cancelled) out.waypoints.clear();
        out.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return out;
    }

    struct Node { Eigen::VectorXd q; int parent; };
    std::vector<Node> tree_a{{start, -1}}, tree_b{{goal, -1}};
    tree_a.reserve(1024);
    tree_b.reserve(1024);
    std::mt19937_64 rng(rng_seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    Eigen::VectorXd s_lo(J), s_hi(J);
    for (int j = 0; j < J; ++j) {
        if (std::isfinite(lo(j)) && std::isfinite(hi(j))) {
            s_lo(j) = lo(j);
            s_hi(j) = hi(j);
        } else {
            const double c = 0.5 * (start(j) + goal(j));
            const double span = std::max(M_PI, std::abs(goal(j) - start(j)));
            s_lo(j) = std::max(lo(j), c - span);
            s_hi(j) = std::min(hi(j), c + span);
        }
    }

    auto nearest = [](const std::vector<Node>& tree, const Eigen::VectorXd& target) -> int {
        int best = 0;
        double best_d2 = (tree[0].q - target).squaredNorm();
        for (int i = 1; i < static_cast<int>(tree.size()); ++i) {
            const double d2 = (tree[static_cast<size_t>(i)].q - target).squaredNorm();
            if (d2 < best_d2) {
                best_d2 = d2;
                best = i;
            }
        }
        return best;
    };

    auto extend = [&](std::vector<Node>& tree, const Eigen::VectorXd& target) -> int {
        if (is_cancelled()) return 0;
        const int near_id = nearest(tree, target);
        const Eigen::VectorXd& q_near = tree[static_cast<size_t>(near_id)].q;
        Eigen::VectorXd diff = target - q_near;
        const double d = diff.norm();
        if (d < 1e-9) return 2;
        const bool reached = (d <= step_size);
        Eigen::VectorXd q_new = reached ? target : (q_near + (step_size / d) * diff);
        if (!is_segment_valid(q_near, q_new, margins, check_res, verify_original, world_margin, cancel_flag)) return 0;
        tree.push_back({std::move(q_new), near_id});
        return reached ? 2 : 1;
    };

    auto connect = [&](std::vector<Node>& tree, const Eigen::VectorXd& target) -> int {
        int status = 1;
        while (status == 1 && !is_cancelled()) status = extend(tree, target);
        return is_cancelled() ? 0 : status;
    };

    bool swapped = false;
    Eigen::VectorXd sample(J);
    for (int it = 0; it < max_iterations; ++it) {
        if (is_cancelled()) {
            out.cancelled = true;
            break;
        }
        if ((it & 15) == 0 && timeout_s > 0.0) {
            const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (elapsed_s >= timeout_s) break;
        }
        out.iterations = it + 1;
        auto& ta = swapped ? tree_b : tree_a;
        auto& tb = swapped ? tree_a : tree_b;
        for (int j = 0; j < J; ++j) {
            sample(j) = active_mask[static_cast<size_t>(j)]
                ? (s_lo(j) + u01(rng) * (s_hi(j) - s_lo(j)))
                : start(j);
        }
        if (extend(ta, sample) != 0) {
            if (connect(tb, ta.back().q) == 2) {
                std::vector<Eigen::VectorXd> pa, pb;
                for (int cur = static_cast<int>(tree_a.size()) - 1; cur >= 0; cur = tree_a[static_cast<size_t>(cur)].parent)
                    pa.push_back(tree_a[static_cast<size_t>(cur)].q);
                std::reverse(pa.begin(), pa.end());
                for (int cur = static_cast<int>(tree_b.size()) - 1; cur >= 0; cur = tree_b[static_cast<size_t>(cur)].parent)
                    pb.push_back(tree_b[static_cast<size_t>(cur)].q);
                if (!pb.empty() && (pa.back() - pb.front()).norm() < 1e-9) {
                    pa.insert(pa.end(), pb.begin() + 1, pb.end());
                } else {
                    pa.insert(pa.end(), pb.begin(), pb.end());
                }
                for (int sc = 0; sc < shortcut_iters && pa.size() > 2; ++sc) {
                    if (is_cancelled()) {
                        out.cancelled = true;
                        out.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                        return out;
                    }
                    const int n = static_cast<int>(pa.size());
                    int i = static_cast<int>(rng() % static_cast<uint64_t>(n - 2));
                    int j = i + 2 + static_cast<int>(rng() % static_cast<uint64_t>(n - i - 2));
                    if (is_segment_valid(pa[static_cast<size_t>(i)], pa[static_cast<size_t>(j)],
                                         margins, check_res, verify_original, world_margin, cancel_flag)) {
                        pa.erase(pa.begin() + i + 1, pa.begin() + j);
                    }
                }
                if (is_cancelled()) {
                    out.cancelled = true;
                    out.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    return out;
                }
                out.waypoints = resample_path(pa, output_waypoints, cancel_flag);
                out.cancelled = is_cancelled();
                out.success = !out.cancelled;
                if (out.cancelled) out.waypoints.clear();
                out.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return out;
            }
        }
        swapped = !swapped;
    }
    if (is_cancelled()) out.cancelled = true;
    out.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

std::vector<Eigen::VectorXd> WorldSnapshot::resample_path(const std::vector<Eigen::VectorXd>& path, int count,
                                                  const std::atomic<bool>* cancel_flag) {
    if (count < 2 || path.size() < 2) return path;
    std::vector<double> cum(path.size(), 0.0);
    for (size_t i = 1; i < path.size(); ++i) {
        cum[i] = cum[i - 1] + (path[i] - path[i - 1]).norm();
    }
    const double total = cum.back();
    std::vector<Eigen::VectorXd> out;
    out.reserve(static_cast<size_t>(count));
    out.push_back(path.front());
    if (total < 1e-12) {
        for (int i = 1; i < count; ++i) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) return {};
            out.push_back(path.back());
        }
        return out;
    }
    size_t seg = 0;
    for (int i = 1; i < count - 1; ++i) {
        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) return {};
        const double s = total * static_cast<double>(i) / static_cast<double>(count - 1);
        while (seg + 1 < path.size() - 1 && cum[seg + 1] < s) ++seg;
        const double seg_len = cum[seg + 1] - cum[seg];
        const double alpha = (seg_len > 1e-12) ? ((s - cum[seg]) / seg_len) : 0.0;
        out.push_back((1.0 - alpha) * path[seg] + alpha * path[seg + 1]);
    }
    out.push_back(path.back());
    return out;
}

GpuSceneExport WorldSnapshot::export_gpu_scene() const {
    GpuSceneExport out;
    out.version = version;
    out.topology_version = topology_version;
    const int B = kin.num_bodies();
    const int J = kin.num_joints();
    const int N_br = static_cast<int>(kin.branches().size());
    out.num_bodies = B;
    out.num_joints = J;
    out.num_branches = N_br;

    out.parent.resize(static_cast<size_t>(B));
    out.kinds.resize(static_cast<size_t>(B));
    out.joint_idx.resize(static_cast<size_t>(B));
    out.body_branch.resize(static_cast<size_t>(B));
    out.a_rot.resize(static_cast<size_t>(B) * 9);
    out.a_pos.resize(static_cast<size_t>(B) * 3);
    out.b_rot.resize(static_cast<size_t>(B) * 9);
    out.b_pos.resize(static_cast<size_t>(B) * 3);
    out.axes.resize(static_cast<size_t>(B) * 3);

    for (int i = 0; i < B; ++i) {
        const size_t si = static_cast<size_t>(i);
        out.parent[si] = static_cast<int32_t>(kin.parent()[si]);
        out.kinds[si] = static_cast<int32_t>(kin.kinds()[si]);
        out.joint_idx[si] = static_cast<int32_t>(kin.joint_idx()[si]);
        out.body_branch[si] = static_cast<int32_t>(kin.body_branch()[si]);
        for (int r = 0; r < 3; ++r) {
            out.a_pos[si * 3 + static_cast<size_t>(r)] = static_cast<float>(kin.a_pos()[si](r));
            out.b_pos[si * 3 + static_cast<size_t>(r)] = static_cast<float>(kin.b_pos()[si](r));
            out.axes[si * 3 + static_cast<size_t>(r)] = static_cast<float>(kin.axes()[si](r));
            for (int c = 0; c < 3; ++c) {
                out.a_rot[si * 9 + static_cast<size_t>(r * 3 + c)] = static_cast<float>(kin.a_rot()[si](r, c));
                out.b_rot[si * 9 + static_cast<size_t>(r * 3 + c)] = static_cast<float>(kin.b_rot()[si](r, c));
            }
        }
    }

    out.root_pos.resize(static_cast<size_t>(N_br) * 3);
    out.root_rot.resize(static_cast<size_t>(N_br) * 9);
    for (int br = 0; br < N_br; ++br) {
        const size_t sb = static_cast<size_t>(br);
        const auto& branch = kin.branches()[sb];
        for (int r = 0; r < 3; ++r) {
            out.root_pos[sb * 3 + static_cast<size_t>(r)] = static_cast<float>(branch.root_pos(r));
            for (int c = 0; c < 3; ++c) {
                out.root_rot[sb * 9 + static_cast<size_t>(r * 3 + c)] = static_cast<float>(branch.root_rot(r, c));
            }
        }
    }

    out.body_ancestor = kin.body_ancestor();
    out.joint_prismatic = kin.joint_prismatic();
    out.lower.resize(static_cast<size_t>(J));
    out.upper.resize(static_cast<size_t>(J));
    out.velocity_limit.resize(static_cast<size_t>(J));
    out.acceleration_limit.resize(static_cast<size_t>(J));
    for (int j = 0; j < J; ++j) {
        const size_t sj = static_cast<size_t>(j);
        out.lower[sj] = static_cast<float>(kin.lower()(j));
        out.upper[sj] = static_cast<float>(kin.upper()(j));
        out.velocity_limit[sj] = static_cast<float>(kin.velocity_limit()(j));
        out.acceleration_limit[sj] = static_cast<float>(kin.acceleration_limit()(j));
    }

    // Link spheres for GPU optimization:
    //  1) Conservative ESDF spheres (exact match to snap.esdf_spheres / world.esdf_distances).
    //  2) Tight non-bloated spheres for static-primitive & self-collision checks (mobile boxes use
    //     flush inset corner/edge/face spheres with 0.0 mm protrusion; fixed-base bodies with zero
    //     movable ancestors are omitted from static checks so bolted bases never corrupt ranking).
    const bool esdf_ok = has_esdf();
    const int J_kin = kin.num_joints();
    std::vector<uint8_t> body_movable(static_cast<size_t>(B), 0);
    for (int b = 0; b < B; ++b) {
        for (int j = 0; j < J_kin; ++j) {
            if (kin.body_ancestor()[static_cast<size_t>(b * J_kin + j)] != 0) {
                body_movable[static_cast<size_t>(b)] = 1;
                break;
            }
        }
    }

    auto source_shape_for = [&](const LinkSphere& sp) -> const WorldShape* {
        if (sp.shape_id >= 0 && sp.shape_id < static_cast<int>(shapes.size())) {
            return &shapes[static_cast<size_t>(sp.shape_id)];
        }
        if (sp.ref_shape_id >= 0 && sp.ref_shape_id < static_cast<int>(shapes.size()) &&
            shapes[static_cast<size_t>(sp.ref_shape_id)].link_key == sp.link_key) {
            return &shapes[static_cast<size_t>(sp.ref_shape_id)];
        }
        return nullptr;
    };

    struct GpuOptSphere {
        int body_id = -1;
        Vec3 local_center = Vec3::Zero();
        double radius = 0.0;
        int layer = 1;
        int mask = 1;
        std::string link_key;
        const WorldShape* src = nullptr;
        bool esdf_active = false;
        bool geom_active = false;
    };

    std::vector<GpuOptSphere> all_spheres;
    all_spheres.reserve(link_spheres.size() * 2);

    // Identify which mobile shapes are boxes (kind == 1) without custom_link_spheres so they get
    // exact flush surface spheres (0.0 mm protrusion) for static/self checks while keeping exact
    // conservative snap.link_spheres for ESDF parity.
    std::unordered_set<int> flush_box_shapes;
    for (const int sid : mobile_shapes) {
        const auto& ws = shapes[static_cast<size_t>(sid)];
        if (ws.body_id >= 0 && ws.shape && ws.shape->kind == 1 && custom_link_spheres.count(ws.link_key) == 0) {
            flush_box_shapes.insert(sid);
        }
    }

    for (const auto& sp : link_spheres) {
        const WorldShape* src = source_shape_for(sp);
        const bool is_esdf = esdf_ok && sp.body_id >= 0 &&
            (((sp.layer & esdf->collision_mask) != 0) || ((sp.mask & esdf->collision_layer) != 0)) &&
            !is_pair_disabled_by_acm(sp.link_key, "::esdf");
        const bool replaced_by_flush = (sp.shape_id >= 0 && flush_box_shapes.count(sp.shape_id) > 0);
        if (!is_esdf && replaced_by_flush) continue;
        GpuOptSphere gs;
        gs.body_id = sp.body_id;
        gs.local_center = sp.local_center;
        gs.radius = sp.radius;
        gs.layer = sp.layer;
        gs.mask = sp.mask;
        gs.link_key = sp.link_key;
        gs.src = src;
        gs.esdf_active = is_esdf;
        gs.geom_active = !replaced_by_flush;
        all_spheres.push_back(std::move(gs));
    }

    // Emit exact flush surface samples (0.0 mm protrusion AND 0.0 mm corner inset gap)
    // for mobile Box shapes: 8 exact corners (r=0), 12 exact edge midpoints (r=0),
    // and inscribed face-tangent spheres (r=min_h).
    for (const int sid : mobile_shapes) {
        if (flush_box_shapes.count(sid) == 0) continue;
        const auto& ws = shapes[static_cast<size_t>(sid)];
        const Vec3 h = ws.shape->box_half_size;
        const double min_h = std::min({h(0), h(1), h(2)});
        if (min_h <= 1e-6) continue;
        auto emit = [&](const Vec3& sc, double sr) {
            GpuOptSphere gs;
            gs.body_id = ws.body_id;
            gs.local_center = ws.local_frame.leftCols<3>() * sc + ws.local_frame.col(3);
            gs.radius = sr;
            gs.layer = ws.layer;
            gs.mask = ws.mask;
            gs.link_key = ws.link_key;
            gs.src = &ws;
            gs.esdf_active = false;
            gs.geom_active = true;
            all_spheres.push_back(std::move(gs));
        };
        // 8 exact corner points (r = 0 -> exact vertex-to-obstacle distance).
        for (int sx : {-1, 1}) {
            for (int sy : {-1, 1}) {
                for (int sz : {-1, 1}) {
                    emit(Vec3(sx * h(0), sy * h(1), sz * h(2)), 0.0);
                }
            }
        }
        // Edge midpoint points (r = 0) along edges longer than 8 cm.
        if (h(0) > 0.04) {
            for (int sy : {-1, 1}) for (int sz : {-1, 1}) emit(Vec3(0.0, sy * h(1), sz * h(2)), 0.0);
        }
        if (h(1) > 0.04) {
            for (int sx : {-1, 1}) for (int sz : {-1, 1}) emit(Vec3(sx * h(0), 0.0, sz * h(2)), 0.0);
        }
        if (h(2) > 0.04) {
            for (int sx : {-1, 1}) for (int sy : {-1, 1}) emit(Vec3(sx * h(0), sy * h(1), 0.0), 0.0);
        }
        // Face-tangent inscribed spheres strictly inside the box (0.0 mm protrusion).
        const double rf = min_h;
        bool emitted_inscribed = false;
        if (h(0) > rf + 1e-4) {
            emit(Vec3(h(0) - rf, 0.0, 0.0), rf);
            emit(Vec3(-(h(0) - rf), 0.0, 0.0), rf);
            emitted_inscribed = true;
        }
        if (h(1) > rf + 1e-4) {
            emit(Vec3(0.0, h(1) - rf, 0.0), rf);
            emit(Vec3(0.0, -(h(1) - rf), 0.0), rf);
            emitted_inscribed = true;
        }
        if (h(2) > rf + 1e-4) {
            emit(Vec3(0.0, 0.0, h(2) - rf), rf);
            emit(Vec3(0.0, 0.0, -(h(2) - rf)), rf);
            emitted_inscribed = true;
        }
        if (!emitted_inscribed) {
            emit(Vec3::Zero(), rf);
        }
    }

    const int NS = static_cast<int>(all_spheres.size());
    out.num_spheres = NS;
    out.sphere_body.resize(static_cast<size_t>(NS));
    out.sphere_center.resize(static_cast<size_t>(NS) * 3);
    out.sphere_radius.resize(static_cast<size_t>(NS));
    out.sphere_esdf_active.assign(static_cast<size_t>(NS), 0);

    for (int i = 0; i < NS; ++i) {
        const size_t si = static_cast<size_t>(i);
        const auto& gs = all_spheres[si];
        out.sphere_body[si] = static_cast<int32_t>(gs.body_id);
        out.sphere_center[si * 3 + 0] = static_cast<float>(gs.local_center(0));
        out.sphere_center[si * 3 + 1] = static_cast<float>(gs.local_center(1));
        out.sphere_center[si * 3 + 2] = static_cast<float>(gs.local_center(2));
        out.sphere_radius[si] = static_cast<float>(gs.radius);
        out.sphere_esdf_active[si] = gs.esdf_active ? 1 : 0;
    }

    // Self-collision sphere pairs filtered by ACM, touch_links, and layer/mask.
    for (int a = 0; a < NS; ++a) {
        const auto& sa = all_spheres[static_cast<size_t>(a)];
        if (!sa.geom_active || sa.body_id < 0) continue;
        for (int b = a + 1; b < NS; ++b) {
            const auto& sb = all_spheres[static_cast<size_t>(b)];
            if (!sb.geom_active || sb.body_id < 0 || sa.body_id == sb.body_id || sa.link_key == sb.link_key) continue;
            if (!body_movable[static_cast<size_t>(sa.body_id)] && !body_movable[static_cast<size_t>(sb.body_id)]) continue;
            if (sa.src != nullptr && sa.src->is_attached && sa.src->attached_touch_links.count(sb.link_key) > 0) continue;
            if (sb.src != nullptr && sb.src->is_attached && sb.src->attached_touch_links.count(sa.link_key) > 0) continue;
            if (is_pair_disabled_by_acm(sa.link_key, sb.link_key)) continue;
            if (((sa.layer & sb.mask) == 0) && ((sb.layer & sa.mask) == 0)) continue;
            out.self_sphere_pairs.push_back(static_cast<int32_t>(a));
            out.self_sphere_pairs.push_back(static_cast<int32_t>(b));
        }
    }

    // Export individual static shapes (never merging multi-shape concave assets into one OBB).
    std::vector<int> static_shape_ids;
    for (int i = 0; i < static_cast<int>(shapes.size()); ++i) {
        if (shapes[static_cast<size_t>(i)].body_id < 0 && shapes[static_cast<size_t>(i)].shape) {
            static_shape_ids.push_back(i);
        }
    }
    const int N_stat = static_cast<int>(static_shape_ids.size());
    out.num_static = N_stat;
    out.static_kind.resize(static_cast<size_t>(N_stat));
    out.static_pos.resize(static_cast<size_t>(N_stat) * 3);
    out.static_rot.resize(static_cast<size_t>(N_stat) * 9);
    out.static_size.resize(static_cast<size_t>(N_stat) * 3);

    for (int k = 0; k < N_stat; ++k) {
        const size_t sk = static_cast<size_t>(k);
        const auto& ws = shapes[static_cast<size_t>(static_shape_ids[sk])];
        const auto& sh = *ws.shape;
        Mat3 R = ws.local_frame.leftCols<3>();
        Vec3 p = ws.local_frame.col(3);
        Vec3 sz = Vec3::Zero();
        int32_t gkind = static_cast<int32_t>(sh.kind);

        if (sh.kind == 1) {
            sz = sh.box_half_size;
        } else if (sh.kind == 2) {
            sz = Vec3(sh.radius, 0.0, 0.0);
        } else if (sh.kind == 3 || sh.kind == 4) {
            sz = Vec3(sh.radius, 0.5 * sh.height, 0.0);
        } else if (sh.kind == 5) {
            // Static mesh -> tight PCA-OBB box proxy (exact Coal mesh verified in C++ finalize).
            gkind = 1;
            if (sh.hull_points.size() >= 3) {
                Vec3 mean = Vec3::Zero();
                for (const auto& pt : sh.hull_points) mean += pt;
                mean /= static_cast<double>(sh.hull_points.size());
                Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
                for (const auto& pt : sh.hull_points) {
                    const Vec3 d = pt - mean;
                    cov.noalias() += d * d.transpose();
                }
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(cov);
                Mat3 basis = Mat3::Identity();
                if (eig.info() == Eigen::Success) {
                    basis = eig.eigenvectors();
                    if (basis.determinant() < 0.0) basis.col(0) = -basis.col(0);
                }
                Vec3 lo = Vec3::Constant(std::numeric_limits<double>::infinity());
                Vec3 hi = Vec3::Constant(-std::numeric_limits<double>::infinity());
                for (const auto& pt : sh.hull_points) {
                    const Vec3 lp = basis.transpose() * (pt - mean);
                    lo = lo.cwiseMin(lp);
                    hi = hi.cwiseMax(lp);
                }
                const Vec3 obb_local_c = mean + basis * (0.5 * (lo + hi));
                p = p + R * obb_local_c;
                R = R * basis;
                sz = 0.5 * (hi - lo);
            } else {
                p = p + R * sh.convex_center;
                sz = sh.convex_half;
            }
        } else if (sh.kind == 6) {
            sz = Vec3::Zero();
        }

        out.static_kind[sk] = gkind;
        for (int r = 0; r < 3; ++r) {
            out.static_pos[sk * 3 + static_cast<size_t>(r)] = static_cast<float>(p(r));
            out.static_size[sk * 3 + static_cast<size_t>(r)] = static_cast<float>(sz(r));
            for (int c = 0; c < 3; ++c) {
                out.static_rot[sk * 9 + static_cast<size_t>(r * 3 + c)] = static_cast<float>(R(r, c));
            }
        }
    }

    // Active (sphere_idx, static_idx) pairs filtered by ACM, touch_links, layer/mask, and movability.
    for (int a = 0; a < NS; ++a) {
        const auto& sa = all_spheres[static_cast<size_t>(a)];
        if (!sa.geom_active || sa.body_id < 0 || !body_movable[static_cast<size_t>(sa.body_id)]) continue;
        for (int k = 0; k < N_stat; ++k) {
            const auto& wb = shapes[static_cast<size_t>(static_shape_ids[static_cast<size_t>(k)])];
            if (sa.link_key == wb.link_key) continue;
            if (sa.src != nullptr && sa.src->is_attached && sa.src->attached_touch_links.count(wb.link_key) > 0) continue;
            if (is_pair_disabled_by_acm(sa.link_key, wb.link_key)) continue;
            if (((sa.layer & wb.mask) == 0) && ((wb.layer & sa.mask) == 0)) continue;
            out.static_sphere_pairs.push_back(static_cast<int32_t>(a));
            out.static_sphere_pairs.push_back(static_cast<int32_t>(k));
        }
    }

    // ESDF metadata and shared grid reference.
    out.has_esdf = esdf_ok;
    if (esdf_ok) {
        out.esdf_nx = esdf->nx;
        out.esdf_ny = esdf->ny;
        out.esdf_nz = esdf->nz;
        out.esdf_origin = {static_cast<float>(esdf->origin(0)),
                           static_cast<float>(esdf->origin(1)),
                           static_cast<float>(esdf->origin(2))};
        out.esdf_resolution = static_cast<float>(esdf->resolution);
        out.esdf_from_occupancy = esdf->from_occupancy ? 1 : 0;
        out.esdf_inflation_radius = static_cast<float>(esdf->inflation_radius);
        out.esdf_max_distance = std::isfinite(esdf->max_distance)
            ? static_cast<float>(std::min(esdf->max_distance, 1e30))
            : 1e30f;
        out.esdf_lipschitz_bound = static_cast<float>(esdf->lipschitz_bound);
        out.esdf_grid = esdf;
    }
    return out;
}

}  // namespace gobot::planning
