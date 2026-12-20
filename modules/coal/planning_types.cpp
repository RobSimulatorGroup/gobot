#include "planning_types.hpp"

#ifdef GOBOT_PLANNING_HAS_TBB
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>
#endif

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace gobot::planning {

struct ThreadPool::Impl {
    Impl() {
#ifndef GOBOT_PLANNING_HAS_TBB
        const unsigned int hw = std::thread::hardware_concurrency();
        num_threads = std::min(16u, std::max(1u, hw));
        workers.reserve(num_threads > 1 ? num_threads - 1 : 0);
        for (unsigned int id = 1; id < num_threads; ++id) {
            workers.emplace_back([this, id] { worker_loop(static_cast<int64_t>(id)); });
        }
#endif
    }

    ~Impl() {
#ifndef GOBOT_PLANNING_HAS_TBB
        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            stop = true;
            ++generation;
        }
        cv_start.notify_all();
        for (auto& worker : workers) {
            if (worker.joinable()) worker.join();
        }
#endif
    }

    unsigned int max_threads() const {
#ifdef GOBOT_PLANNING_HAS_TBB
        return static_cast<unsigned int>(std::max(1, tbb::this_task_arena::max_concurrency()));
#else
        return num_threads;
#endif
    }

    void parallel_for(int64_t count, int64_t min_chunk,
                      const std::function<void(int64_t, int64_t)>& fn) {
        if (count <= 0) return;
        const int64_t grain = std::max<int64_t>(1, min_chunk);
#ifdef GOBOT_PLANNING_HAS_TBB
        if (count < grain * 2) {
            fn(0, count);
            return;
        }
        tbb::parallel_for(
            tbb::blocked_range<int64_t>(0, count, static_cast<size_t>(grain)),
            [&](const tbb::blocked_range<int64_t>& r) {
                fn(r.begin(), r.end());
            });
        return;
#else
        if (num_threads <= 1 || count < grain * 2 || active_dispatch_impl() == this) {
            fn(0, count);
            return;
        }
        std::unique_lock<std::mutex> dispatch_lock(dispatch_mutex, std::try_to_lock);
        if (!dispatch_lock.owns_lock()) {
            fn(0, count);
            return;
        }
        const int64_t max_chunks = std::min<int64_t>(num_threads, (count + grain - 1) / grain);
        if (max_chunks <= 1) {
            fn(0, count);
            return;
        }
        const int64_t chunk = (count + max_chunks - 1) / max_chunks;
        std::vector<std::exception_ptr> errors(static_cast<size_t>(max_chunks), nullptr);
        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            active_fn = &fn;
            active_errors = &errors;
            total_count = count;
            chunk_size = chunk;
            active_chunks = max_chunks;
            pending_workers = max_chunks - 1;
            ++generation;
        }
        cv_start.notify_all();

        try {
            DispatchScope scope(this);
            fn(0, std::min(chunk, count));
        } catch (...) {
            errors[0] = std::current_exception();
        }

        {
            std::unique_lock<std::mutex> lock(queue_mutex);
            cv_done.wait(lock, [this] { return pending_workers == 0; });
            active_fn = nullptr;
            active_errors = nullptr;
        }
        for (const auto& err : errors) {
            if (err) std::rethrow_exception(err);
        }
#endif
    }

#ifndef GOBOT_PLANNING_HAS_TBB
    static const Impl*& active_dispatch_impl() noexcept {
        thread_local const Impl* current = nullptr;
        return current;
    }

    struct DispatchScope {
        const Impl* prev = nullptr;
        explicit DispatchScope(const Impl* self) noexcept : prev(active_dispatch_impl()) {
            active_dispatch_impl() = self;
        }
        ~DispatchScope() {
            active_dispatch_impl() = prev;
        }
    };

    void worker_loop(int64_t id) {
        uint64_t seen = 0;
        while (true) {
            const std::function<void(int64_t, int64_t)>* fn = nullptr;
            std::vector<std::exception_ptr>* errors = nullptr;
            int64_t begin = 0, end = 0;
            bool run = false;
            {
                std::unique_lock<std::mutex> lock(queue_mutex);
                cv_start.wait(lock, [this, seen] { return generation != seen; });
                seen = generation;
                if (stop) return;
                if (id < active_chunks) {
                    fn = active_fn;
                    errors = active_errors;
                    begin = id * chunk_size;
                    end = std::min(begin + chunk_size, total_count);
                    run = true;
                }
            }
            if (run) {
                try {
                    DispatchScope scope(this);
                    if (begin < end) (*fn)(begin, end);
                } catch (...) {
                    (*errors)[static_cast<size_t>(id)] = std::current_exception();
                }
                std::lock_guard<std::mutex> lock(queue_mutex);
                if (--pending_workers == 0) cv_done.notify_one();
            }
        }
    }

    unsigned int num_threads = 1;
    std::vector<std::thread> workers;
    std::mutex dispatch_mutex;
    std::mutex queue_mutex;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    const std::function<void(int64_t, int64_t)>* active_fn = nullptr;
    std::vector<std::exception_ptr>* active_errors = nullptr;
    int64_t total_count = 0;
    int64_t chunk_size = 0;
    int64_t active_chunks = 0;
    int64_t pending_workers = 0;
    uint64_t generation = 0;
    bool stop = false;
#endif
};

ThreadPool::ThreadPool() : impl_(std::make_unique<Impl>()) {}

ThreadPool::~ThreadPool() = default;

ThreadPool& ThreadPool::instance() {
    static ThreadPool pool;
    return pool;
}

unsigned int ThreadPool::max_threads() const {
    return impl_->max_threads();
}

void ThreadPool::parallel_for(int64_t count, int64_t min_chunk,
                              const std::function<void(int64_t, int64_t)>& fn) {
    impl_->parallel_for(count, min_chunk, fn);
}

std::uintptr_t gobot_planning_thread_pool_address() noexcept {
    return reinterpret_cast<std::uintptr_t>(&ThreadPool::instance());
}

void CollisionShape::finalize_bounds() {
    if (!original) original = convex;
    convex->computeLocalAABB();
    original->computeLocalAABB();
    if (kind != 6) {
        const auto& cb = convex->aabb_local;
        convex_center = (cb.min_ + cb.max_) * 0.5;
        convex_half = (cb.max_ - cb.min_) * 0.5;
        const auto& ob = original->aabb_local;
        orig_center = (ob.min_ + ob.max_) * 0.5;
        orig_half = (ob.max_ - ob.min_) * 0.5;
    }
}

void WorldShape::update_fixed_bounds() {
    if (body_id >= 0 || shape->kind == 6) return;
    transform_aabb(local_frame.data(), shape->convex_center, shape->convex_half,
                   fixed_lo_convex.data(), fixed_hi_convex.data());
    transform_aabb(local_frame.data(), shape->orig_center, shape->orig_half,
                   fixed_lo_orig.data(), fixed_hi_orig.data());
}

int PoseConstraintSpec::residual_dim() const {
    int d = 0;
    if (has_position) {
        for (int a = 0; a < 3; ++a) if (std::isfinite(pos_tol(a))) ++d;
    }
    if (has_rotation) {
        int free_count = 0;
        for (int a = 0; a < 3; ++a) if (!std::isfinite(rot_tol(a))) ++free_count;
        if (free_count == 0) d += 3;
        else if (free_count == 1) d += 2;  // singularity-free axis alignment
        else if (free_count == 2) d += 1;  // single constrained rotation component
    }
    return d;
}

void KinematicsModel::initialize(
    std::vector<int> parent,
    std::vector<int> kinds,
    std::vector<int> joint_idx,
    std::vector<Mat3> a_rot,
    std::vector<Vec3> a_pos,
    std::vector<Mat3> b_rot,
    std::vector<Vec3> b_pos,
    std::vector<Vec3> axes,
    std::vector<Branch> branches,
    std::vector<std::string> body_names,
    std::vector<std::string> joint_names,
    Eigen::VectorXd lower,
    Eigen::VectorXd upper,
    Eigen::VectorXd velocity_limit,
    Eigen::VectorXd acceleration_limit,
    Eigen::VectorXd initial_q) {
    parent_ = std::move(parent);
    kinds_ = std::move(kinds);
    joint_idx_ = std::move(joint_idx);
    a_rot_ = std::move(a_rot);
    a_pos_ = std::move(a_pos);
    b_rot_ = std::move(b_rot);
    b_pos_ = std::move(b_pos);
    axes_ = std::move(axes);
    branches_ = std::move(branches);
    body_names_ = std::move(body_names);
    joint_names_ = std::move(joint_names);
    lower_ = std::move(lower);
    upper_ = std::move(upper);
    velocity_limit_ = std::move(velocity_limit);
    acceleration_limit_ = std::move(acceleration_limit);
    jerk_limit_ = Eigen::VectorXd::Constant(static_cast<Eigen::Index>(joint_names_.size()),
                                            std::numeric_limits<double>::infinity());
    initial_q_ = std::move(initial_q);

    const int B = num_bodies();
    const int J = num_joints();
    skew_.resize(static_cast<size_t>(B));
    skew2_.resize(static_cast<size_t>(B));
    for (int i = 0; i < B; ++i) {
        skew_[i] = skew_matrix(axes_[i]);
        skew2_[i] = skew_[i] * skew_[i];
    }
    body_branch_.assign(static_cast<size_t>(B), -1);
    for (size_t br = 0; br < branches_.size(); ++br) {
        body_branch_[static_cast<size_t>(branches_[br].root_body)] = static_cast<int>(br);
    }
    body_ancestor_.assign(static_cast<size_t>(B * J), 0);
    joint_prismatic_.assign(static_cast<size_t>(J), 0);
    body_joint_base_reach_.assign(static_cast<size_t>(B * J), 0.0);
    body_joint_pris_desc_.assign(static_cast<size_t>(B * J), {});
    for (int b = 0; b < B; ++b) {
        if (joint_idx_[b] >= 0 && kinds_[b] == 3) {
            joint_prismatic_[static_cast<size_t>(joint_idx_[b])] = 1;
        }
        // Walk up from body b to root, accumulating exact kinematic chain reach bounds.
        double acc_reach = 0.0;
        std::vector<int> pris_below;
        int cur = b;
        while (cur >= 0) {
            const int j = joint_idx_[cur];
            if (j >= 0) {
                const size_t slot = static_cast<size_t>(b * J + j);
                body_ancestor_[slot] = 1;
                // From joint j's origin to body cur's origin is at most ||b_pos_[cur]||;
                // downstream links add acc_reach + sum(|q_p|) for downstream prismatic joints.
                body_joint_base_reach_[slot] = acc_reach + b_pos_[static_cast<size_t>(cur)].norm();
                body_joint_pris_desc_[slot] = pris_below;
            }
            if (parent_[cur] >= 0) {
                acc_reach += a_pos_[static_cast<size_t>(cur)].norm() + b_pos_[static_cast<size_t>(cur)].norm();
                if (j >= 0 && kinds_[cur] == 3) {
                    pris_below.push_back(j);
                }
            }
            cur = parent_[cur];
        }
    }
}

void KinematicsModel::body_lipschitz_weights(int body_id, double shape_body_radius,
                                             const double* pris_abs_max, double* out_weights) const {
    const int J = num_joints();
    if (body_id < 0) {
        std::fill(out_weights, out_weights + J, 0.0);
        return;
    }
    const uint8_t* anc = body_ancestor_.data() + body_id * J;
    for (int j = 0; j < J; ++j) {
        if (!anc[j]) {
            out_weights[j] = 0.0;
            continue;
        }
        if (joint_prismatic_[static_cast<size_t>(j)]) {
            out_weights[j] = 1.0;
            continue;
        }
        const size_t slot = static_cast<size_t>(body_id * J + j);
        double r = body_joint_base_reach_[slot] + shape_body_radius;
        for (const int pj : body_joint_pris_desc_[slot]) {
            if (pris_abs_max != nullptr) {
                r += pris_abs_max[pj];
            } else {
                const double bound = std::max(std::abs(lower_(pj)), std::abs(upper_(pj)));
                r += std::isfinite(bound) ? bound : 1e6;
            }
        }
        out_weights[j] = r;
    }
}

void KinematicsModel::set_branch_pose(int branch_idx, const Vec3& pos, const Mat3& rot) {
    if (branch_idx < 0 || branch_idx >= static_cast<int>(branches_.size()))
        throw std::out_of_range("invalid robot branch index");
    branches_[static_cast<size_t>(branch_idx)].root_pos = pos;
    branches_[static_cast<size_t>(branch_idx)].root_rot = rot;
}

bool KinematicsModel::eval_pose_constraint(const PoseConstraintSpec& c,
                                           const Vec3* body_pos, const Mat3* body_rot,
                                           const Vec3* j_origin, const Vec3* j_axis,
                                           Eigen::VectorXd& residual,
                                           Eigen::MatrixXd* jacobian) const {
    const int J = num_joints();
    const int dim = c.residual_dim();
    residual.resize(dim);
    if (jacobian) jacobian->setZero(dim, J);
    const Vec3& p = body_pos[c.link_id];
    const Mat3& R = body_rot[c.link_id];
    const uint8_t* anc = body_ancestor_.data() + c.link_id * J;

    int row = 0;
    bool ok = true;

    if (c.has_position) {
        const Vec3 dp = p - c.position;
        // Check tolerance: isotropic L2 if all 3 equal and finite, else per-axis box.
        const bool iso = std::isfinite(c.pos_tol(0)) && c.pos_tol(0) == c.pos_tol(1) && c.pos_tol(1) == c.pos_tol(2);
        if (iso) {
            if (dp.norm() > c.pos_tol(0)) ok = false;
        }
        for (int a = 0; a < 3; ++a) {
            if (!std::isfinite(c.pos_tol(a))) continue;
            if (!iso && std::abs(dp(a)) > c.pos_tol(a)) ok = false;
            residual(row) = dp(a);
            if (jacobian) {
                for (int j = 0; j < J; ++j) {
                    if (!anc[j]) continue;
                    if (joint_prismatic_[j]) {
                        (*jacobian)(row, j) = j_axis[j](a);
                    } else {
                        const Vec3 v = j_axis[j].cross(p - j_origin[j]);
                        (*jacobian)(row, j) = v(a);
                    }
                }
            }
            ++row;
        }
    }

    if (c.has_rotation) {
        int free_axis = -1;
        int free_count = 0;
        for (int a = 0; a < 3; ++a) {
            if (!std::isfinite(c.rot_tol(a))) {
                free_axis = a;
                ++free_count;
            }
        }
        if (free_count == 0) {
            const Mat3 R_rel = c.rotation.transpose() * R;
            const Vec3 phi = rotation_log(R_rel);
            const bool iso = c.rot_tol(0) == c.rot_tol(1) && c.rot_tol(1) == c.rot_tol(2);
            if (iso) {
                if (phi.norm() > c.rot_tol(0)) ok = false;
            } else {
                for (int a = 0; a < 3; ++a)
                    if (std::abs(phi(a)) > c.rot_tol(a)) ok = false;
            }
            residual.segment<3>(row) = phi;
            if (jacobian) {
                const Mat3 J_inv_Rt = so3_left_jacobian_inv(phi) * c.rotation.transpose();
                for (int j = 0; j < J; ++j) {
                    if (!anc[j] || joint_prismatic_[j]) continue;
                    jacobian->block<3, 1>(row, j) = J_inv_Rt * j_axis[j];
                }
            }
            row += 3;
        } else if (free_count == 1) {
            // Singularity-free axis alignment: align link's free_axis with target's free_axis.
            const Vec3 u = R.col(free_axis);
            const Vec3 u_in_t = c.rotation.transpose() * u;
            const int a0 = (free_axis + 1) % 3;
            const int a1 = (free_axis + 2) % 3;
            // Angle between axes = atan2(hypot(u_in_t[a0], u_in_t[a1]), u_in_t[free_axis]).
            const double sin_ang = std::hypot(u_in_t(a0), u_in_t(a1));
            const double ang = std::atan2(sin_ang, u_in_t(free_axis));
            const double tol = std::min(c.rot_tol(a0), c.rot_tol(a1));
            if (ang > tol) ok = false;
            // Residual is projection onto the two orthogonal target axes (scaled to radians when nearly anti-parallel).
            double scale = 1.0;
            if (u_in_t(free_axis) < 0.0 && sin_ang > 1e-8) {
                scale = ang / sin_ang;
            }
            residual(row + 0) = scale * u_in_t(a0);
            residual(row + 1) = scale * u_in_t(a1);
            if (jacobian) {
                // d(R_t^T u)/dq_j = R_t^T (a_j x u)
                for (int j = 0; j < J; ++j) {
                    if (!anc[j] || joint_prismatic_[j]) continue;
                    const Vec3 du_t = c.rotation.transpose() * j_axis[j].cross(u);
                    (*jacobian)(row + 0, j) = du_t(a0);
                    (*jacobian)(row + 1, j) = du_t(a1);
                }
            }
            row += 2;
        } else if (free_count == 2) {
            // Single constrained rotation component via rotation_log.
            const Mat3 R_rel = c.rotation.transpose() * R;
            const Vec3 phi = rotation_log(R_rel);
            const Mat3 J_inv_Rt = jacobian
                ? Mat3(so3_left_jacobian_inv(phi) * c.rotation.transpose())
                : Mat3(Mat3::Identity());
            for (int a = 0; a < 3; ++a) {
                if (!std::isfinite(c.rot_tol(a))) continue;
                if (std::abs(phi(a)) > c.rot_tol(a)) ok = false;
                residual(row) = phi(a);
                if (jacobian) {
                    for (int j = 0; j < J; ++j) {
                        if (!anc[j] || joint_prismatic_[j]) continue;
                        (*jacobian)(row, j) = J_inv_Rt.row(a).dot(j_axis[j]);
                    }
                }
                ++row;
            }
        }
    }
    return ok;
}

void KinematicsModel::set_acceleration_limits(const Eigen::VectorXd& alim) {
    if (alim.size() != num_joints()) {
        throw std::invalid_argument("acceleration_limits length must match num_joints");
    }
    for (Eigen::Index j = 0; j < alim.size(); ++j) {
        if (std::isnan(alim(j)) || alim(j) <= 0.0) {
            throw std::invalid_argument("acceleration_limits entries must be positive and non-NaN");
        }
    }
    acceleration_limit_ = alim;
}

void KinematicsModel::set_jerk_limits(const Eigen::VectorXd& jlim) {
    if (jlim.size() != num_joints()) {
        throw std::invalid_argument("jerk_limits length must match num_joints");
    }
    for (Eigen::Index j = 0; j < jlim.size(); ++j) {
        if (std::isnan(jlim(j)) || jlim(j) <= 0.0) {
            throw std::invalid_argument("jerk_limits entries must be positive and non-NaN");
        }
    }
    jerk_limit_ = jlim;
}

}  // namespace gobot::planning
