#pragma once

#include "planning_spline.hpp"

#include <coal/BV/OBBRSS.h>
#include <coal/BVH/BVH_model.h>
#include <coal/collision.h>
#include <coal/distance.h>
#include <coal/shape/convex.h>
#include <coal/shape/geometric_shapes.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace gobot::planning {

using Geometry = std::shared_ptr<coal::CollisionGeometry>;
using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
using Frame = Eigen::Matrix<double, 3, 4, Eigen::RowMajor>;

class ThreadPool {
public:
    static ThreadPool& instance();

    unsigned int max_threads() const;

    void parallel_for(int64_t count, int64_t min_chunk,
                      const std::function<void(int64_t, int64_t)>& fn);

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

private:
    struct Impl;
    ThreadPool();
    ~ThreadPool();
    std::unique_ptr<Impl> impl_;
};

std::uintptr_t gobot_planning_thread_pool_address() noexcept;

inline Mat3 skew_matrix(const Vec3& v) {
    Mat3 s;
    s << 0.0, -v(2), v(1),
         v(2), 0.0, -v(0),
         -v(1), v(0), 0.0;
    return s;
}

inline Vec3 rotation_log(const Mat3& m) {
    // Shortest rotation vector, well-conditioned near pi.
    const double w = 1.0 + m(0, 0) + m(1, 1) + m(2, 2);
    const double x = 1.0 + m(0, 0) - m(1, 1) - m(2, 2);
    const double y = 1.0 - m(0, 0) + m(1, 1) - m(2, 2);
    const double z = 1.0 - m(0, 0) - m(1, 1) + m(2, 2);
    double q[4];
    if (w >= x && w >= y && w >= z) {
        q[0] = w; q[1] = m(2, 1) - m(1, 2); q[2] = m(0, 2) - m(2, 0); q[3] = m(1, 0) - m(0, 1);
    } else if (x >= y && x >= z) {
        q[0] = m(2, 1) - m(1, 2); q[1] = x; q[2] = m(0, 1) + m(1, 0); q[3] = m(0, 2) + m(2, 0);
    } else if (y >= z) {
        q[0] = m(0, 2) - m(2, 0); q[1] = m(0, 1) + m(1, 0); q[2] = y; q[3] = m(1, 2) + m(2, 1);
    } else {
        q[0] = m(1, 0) - m(0, 1); q[1] = m(0, 2) + m(2, 0); q[2] = m(1, 2) + m(2, 1); q[3] = z;
    }
    if (q[0] < 0.0) {
        for (int i = 0; i < 4; ++i) q[i] = -q[i];
    }
    const Vec3 vec(q[1], q[2], q[3]);
    const double norm = vec.norm();
    constexpr double eps = std::numeric_limits<double>::epsilon();
    const double scale = (norm > eps)
        ? (2.0 * std::atan2(norm, q[0]) / norm)
        : (2.0 / std::max(q[0], eps));
    return vec * scale;
}

inline Mat3 so3_left_jacobian_inv(const Vec3& phi) {
    const double theta = phi.norm();
    const Mat3 S = skew_matrix(phi);
    const Mat3 S2 = S * S;
    if (theta < 1e-5) {
        return Mat3::Identity() - 0.5 * S + (1.0 / 12.0) * S2;
    }
    const double half = 0.5 * theta;
    const double cot_half = std::cos(half) / std::sin(half);
    const double coeff = (1.0 - half * cot_half) / (theta * theta);
    return Mat3::Identity() - 0.5 * S + coeff * S2;
}

inline coal::Transform3s transform_from(const double* data) {
    Eigen::Map<const Frame> frame(data);
    if (!frame.allFinite()) throw std::invalid_argument("nonfinite shape transform");
    return coal::Transform3s(frame.leftCols<3>(), frame.col(3));
}

inline coal::AABB world_aabb(const Geometry& geometry, const coal::Transform3s& pose) {
    const auto& local = geometry->aabb_local;
    const coal::Vec3s center = pose.transform(local.center());
    const coal::Vec3s half = pose.getRotation().cwiseAbs() * ((local.max_ - local.min_) * 0.5);
    return coal::AABB(center - half, center + half);
}

inline void transform_aabb(const double* frame, const Vec3& lc, const Vec3& lh,
                           double* out_lo, double* out_hi) {
    const double eps16 = 16.0 * std::numeric_limits<double>::epsilon();
    const double cx = lc(0), cy = lc(1), cz = lc(2);
    const double hx = lh(0), hy = lh(1), hz = lh(2);
    const double acx = std::abs(cx), acy = std::abs(cy), acz = std::abs(cz);
    for (int a = 0; a < 3; ++a) {
        const double r0 = frame[a * 4 + 0], r1 = frame[a * 4 + 1], r2 = frame[a * 4 + 2], t = frame[a * 4 + 3];
        const double ar0 = std::abs(r0), ar1 = std::abs(r1), ar2 = std::abs(r2);
        const double center = r0 * cx + r1 * cy + r2 * cz + t;
        const double extent0 = ar0 * hx + ar1 * hy + ar2 * hz;
        const double scale = std::abs(t) + (ar0 * acx + ar1 * acy + ar2 * acz) + extent0;
        const double extent = extent0 + eps16 * (1.0 + scale);
        out_lo[a] = center - extent;
        out_hi[a] = center + extent;
    }
}

struct CollisionShape {
    std::string label;
    int kind = 0;  // 1=box, 2=sphere, 3=cylinder, 4=capsule, 5=mesh, 6=plane
    Geometry convex;
    Geometry original;
    Vec3 convex_center = Vec3::Zero();
    Vec3 convex_half = Vec3::Zero();
    Vec3 orig_center = Vec3::Zero();
    Vec3 orig_half = Vec3::Zero();

    // Primitive metadata for optional GPU backends (e.g. MuJoCo Warp).
    Vec3 box_half_size = Vec3::Zero();
    double radius = 0.0;
    double height = 0.0;
    std::vector<Vec3> hull_points;

    void finalize_bounds();
};

struct WorldShape {
    std::string name;
    std::string link_key;  // canonical "robot::link" or "::obstacle"
    int body_id = -1;      // >= 0 if mobile, -1 if static
    Frame local_frame = Frame::Zero();  // link-local if mobile, world if static
    int layer = 1;
    int mask = 1;
    bool is_attached = false;
    std::string detached_link_key;  // original link_key preserved across attach/detach
    std::unordered_set<std::string> attached_touch_links;
    std::shared_ptr<CollisionShape> shape;
    // Cached static world AABBs (only used when body_id < 0).
    Vec3 fixed_lo_convex = Vec3::Zero();
    Vec3 fixed_hi_convex = Vec3::Zero();
    Vec3 fixed_lo_orig = Vec3::Zero();
    Vec3 fixed_hi_orig = Vec3::Zero();

    void update_fixed_bounds();
};

struct PoseConstraintSpec {
    int link_id = -1;
    bool has_position = false;
    bool has_rotation = false;
    Vec3 position = Vec3::Zero();
    Mat3 rotation = Mat3::Identity();
    Vec3 pos_tol = Vec3::Constant(1e-4);
    Vec3 rot_tol = Vec3::Constant(1e-3);
    double weight = 1.0;

    // Count of scalar residual components for Jacobian/SQP assembly.
    // Free axes (tol == inf) are omitted.
    int residual_dim() const;
};

// Multi-branch fixed-or-mutable-base kinematic tree.
class KinematicsModel {
public:
    struct Branch {
        std::string robot_name;
        int root_body = 0;
        Vec3 root_pos = Vec3::Zero();
        Mat3 root_rot = Mat3::Identity();
    };

    int num_bodies() const { return static_cast<int>(parent_.size()); }
    int num_joints() const { return static_cast<int>(lower_.size()); }

    void initialize(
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
        Eigen::VectorXd initial_q);

    // Exact rotation-invariant Lipschitz upper bound R_max(shape, j) on point displacement
    // per unit joint motion dq_j for any point in a shape attached to `body_id`.
    // `shape_body_radius` must be >= max_{x in shape} ||x_in_body_frame||_2.
    // `pris_abs_max` (optional length J) bounds |q_p| for any downstream prismatic joints.
    void body_lipschitz_weights(int body_id, double shape_body_radius,
                                const double* pris_abs_max, double* out_weights) const;

    void set_branch_pose(int branch_idx, const Vec3& pos, const Mat3& rot);

    // Single-configuration FK into caller-provided buffers (zero heap alloc on hot path).
    void fk_single(const double* q, Vec3* pos, Mat3* rot,
                   Vec3* j_origin = nullptr, Vec3* j_axis = nullptr) const {
        const int B = num_bodies();
        const Mat3 eye3 = Mat3::Identity();
        for (int i = 0; i < B; ++i) {
            const int p = parent_[i];
            if (p < 0) {
                const auto& br = branches_[static_cast<size_t>(body_branch_[i])];
                pos[i] = br.root_pos;
                rot[i] = br.root_rot;
                continue;
            }
            const int j = joint_idx_[i];
            const int kind = kinds_[i];
            const Mat3 anchor_r = rot[p] * a_rot_[i];
            Vec3 anchor_p = pos[p] + rot[p] * a_pos_[i];
            Mat3 moving_r = anchor_r;
            if (kind == 1 || kind == 2) {
                const double angle = q[j];
                moving_r.noalias() = anchor_r * (eye3 + std::sin(angle) * skew_[i] + (1.0 - std::cos(angle)) * skew2_[i]);
            }
            Vec3 world_axis;
            if (kind == 3 || (j_origin != nullptr && j >= 0)) {
                world_axis.noalias() = anchor_r * axes_[i];
            }
            if (j_origin != nullptr && j >= 0) {
                j_origin[j] = anchor_p;
                j_axis[j] = world_axis;
            }
            if (kind == 3) {
                anchor_p.noalias() += world_axis * q[j];
            }
            pos[i].noalias() = anchor_p + moving_r * b_pos_[i];
            rot[i].noalias() = moving_r * b_rot_[i];
        }
    }

    // Evaluate PoseConstraint residual and analytic Jacobian for a single configuration.
    // Returns true if residual satisfies constraint tolerances.
    bool eval_pose_constraint(const PoseConstraintSpec& c,
                              const Vec3* body_pos, const Mat3* body_rot,
                              const Vec3* j_origin, const Vec3* j_axis,
                              Eigen::VectorXd& residual,
                              Eigen::MatrixXd* jacobian = nullptr) const;

    const std::vector<int>& parent() const { return parent_; }
    const std::vector<int>& kinds() const { return kinds_; }
    const std::vector<int>& joint_idx() const { return joint_idx_; }
    const std::vector<Mat3>& a_rot() const { return a_rot_; }
    const std::vector<Vec3>& a_pos() const { return a_pos_; }
    const std::vector<Mat3>& b_rot() const { return b_rot_; }
    const std::vector<Vec3>& b_pos() const { return b_pos_; }
    const std::vector<Vec3>& axes() const { return axes_; }
    const std::vector<int>& body_branch() const { return body_branch_; }
    const std::vector<std::string>& body_names() const { return body_names_; }
    const std::vector<std::string>& joint_names() const { return joint_names_; }
    const std::vector<Branch>& branches() const { return branches_; }
    const Eigen::VectorXd& lower() const { return lower_; }
    const Eigen::VectorXd& upper() const { return upper_; }
    const Eigen::VectorXd& velocity_limit() const { return velocity_limit_; }
    const Eigen::VectorXd& acceleration_limit() const { return acceleration_limit_; }
    const Eigen::VectorXd& jerk_limit() const { return jerk_limit_; }
    const Eigen::VectorXd& initial_q() const { return initial_q_; }

    void set_acceleration_limits(const Eigen::VectorXd& alim);
    void set_jerk_limits(const Eigen::VectorXd& jlim);

    const std::vector<uint8_t>& body_ancestor() const { return body_ancestor_; }
    const std::vector<uint8_t>& joint_prismatic() const { return joint_prismatic_; }

private:
    std::vector<int> parent_;
    std::vector<int> kinds_;
    std::vector<int> joint_idx_;
    std::vector<Mat3> a_rot_, b_rot_;
    std::vector<Vec3> a_pos_, b_pos_, axes_;
    std::vector<Mat3> skew_, skew2_;
    std::vector<Branch> branches_;
    std::vector<int> body_branch_;
    std::vector<std::string> body_names_;
    std::vector<std::string> joint_names_;
    Eigen::VectorXd lower_, upper_, velocity_limit_, acceleration_limit_, jerk_limit_, initial_q_;
    std::vector<uint8_t> body_ancestor_;
    std::vector<uint8_t> joint_prismatic_;
    std::vector<double> body_joint_base_reach_;
    std::vector<std::vector<int>> body_joint_pris_desc_;
};

// Exact total variation int_{u0}^{u1} |dp/du| du of a scalar cubic Hermite segment
// with displacement d = p1 - p0, endpoint velocities v0, v1, duration h, over [u0, u1] in [0, 1].
inline double hermite_scalar_total_variation(double d, double v0, double v1, double h,
                                             double u0, double u1) {
    if (u1 <= u0) return 0.0;
    if (h <= 0.0) return std::abs(d);
    const double hv0 = h * v0;
    const double hv1 = h * v1;
    auto eval = [&](double u) {
        const double u2 = u * u;
        const double u3 = u2 * u;
        return (3.0 * u2 - 2.0 * u3) * d + (u3 - 2.0 * u2 + u) * hv0 + (u3 - u2) * hv1;
    };
    // Roots of dp/du = c2 * u^2 + c1 * u + hv0 = 0 strictly inside (u0, u1).
    // Working in u-derivative keeps exact invariance under (h, v) -> (s*h, v/s) for any h > 0.
    const double c1 = 6.0 * d - 4.0 * hv0 - 2.0 * hv1;
    const double c2 = -6.0 * d + 3.0 * (hv0 + hv1);

    double pts[4];
    int n_pts = 0;
    pts[n_pts++] = u0;
    double roots[2];
    const int nr = solve_quadratic_in_interval(c2, c1, hv0, u0, u1, roots);
    for (int i = 0; i < nr; ++i) pts[n_pts++] = roots[i];
    pts[n_pts++] = u1;

    double tv = 0.0;
    double prev = eval(pts[0]);
    for (int i = 1; i < n_pts; ++i) {
        const double cur = eval(pts[i]);
        tv += std::abs(cur - prev);
        prev = cur;
    }
    return tv;
}

// Exact maximum of |p(u)| for a scalar cubic Hermite segment p(u) over u in [0, 1]
// with endpoints p0, p1, endpoint velocities v0, v1, and duration h.
inline double hermite_scalar_abs_max(double p0, double p1, double v0, double v1, double h) {
    const auto [lo, hi] = cubic_hermite_scalar_range(p0, p1, v0, v1, h);
    return std::max(std::abs(lo), std::abs(hi));
}

struct PlanningAbiInfo {
    int abi_version = 1;
    int eigen_max_align_bytes = 0;
    int eigen_max_static_align_bytes = 0;
    int eigen_malloc_already_aligned = 0;
    std::size_t frame_size = 0;
    std::size_t frame_align = 0;
    std::size_t world_shape_size = 0;
    std::size_t world_shape_align = 0;
    std::size_t collision_shape_size = 0;
    std::size_t collision_shape_align = 0;
    std::size_t kinematics_model_size = 0;
    std::size_t kinematics_model_align = 0;

    bool operator==(const PlanningAbiInfo& other) const noexcept = default;
};

static inline PlanningAbiInfo current_tu_planning_abi_info() noexcept {
    PlanningAbiInfo info;
    info.abi_version = 1;
    info.eigen_max_align_bytes = EIGEN_MAX_ALIGN_BYTES;
    info.eigen_max_static_align_bytes = EIGEN_MAX_STATIC_ALIGN_BYTES;
    info.eigen_malloc_already_aligned = EIGEN_MALLOC_ALREADY_ALIGNED;
    info.frame_size = sizeof(Frame);
    info.frame_align = alignof(Frame);
    info.world_shape_size = sizeof(WorldShape);
    info.world_shape_align = alignof(WorldShape);
    info.collision_shape_size = sizeof(CollisionShape);
    info.collision_shape_align = alignof(CollisionShape);
    info.kinematics_model_size = sizeof(KinematicsModel);
    info.kinematics_model_align = alignof(KinematicsModel);
    return info;
}

PlanningAbiInfo gobot_planning_abi_info() noexcept;

}  // namespace gobot::planning
