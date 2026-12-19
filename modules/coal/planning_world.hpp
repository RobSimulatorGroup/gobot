#pragma once

#include "planning_esdf.hpp"
#include "planning_types.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace gobot::planning {

struct ActivePair {
    int shape_a = 0;
    int shape_b = 0;
    bool is_self = false;
    bool is_plane = false;
};

struct CollisionEvalResult {
    std::vector<int64_t> rows;
    std::vector<int64_t> pair_ids;
    std::vector<double> residuals;
    std::vector<double> gradients;   // [K, J] when linearize == true
    std::vector<double> witnesses;   // [K, 6] world (p_a, p_b) for diagnostics/debug draw
    std::vector<double> frames;      // [S, N_shapes, 12]
    std::vector<uint8_t> seg_ok;     // [S / group_size]
};

struct IKProblem {
    std::vector<PoseConstraintSpec> targets;
    Eigen::VectorXd seed;
};

struct IKResultNative {
    Eigen::VectorXd q;
    bool success = false;
    std::string reason;
};

struct RRTResultNative {
    bool success = false;
    bool cancelled = false;
    std::vector<Eigen::VectorXd> waypoints;
    std::vector<Eigen::VectorXd> dense_waypoints;  // un-downsampled verified chain (for constrained BiRRT)
    int iterations = 0;
    double elapsed_ms = 0.0;
};

struct ContinuousViolation {
    int seg = 0;
    double u = 0.0;
    int64_t pair_id = 0;
    double distance = 0.0;
};

struct GpuSceneExport {
    uint64_t version = 0;
    uint64_t topology_version = 0;
    int num_bodies = 0;
    int num_joints = 0;
    int num_branches = 0;

    // Kinematics (flat C-order arrays ready for float32/int32 GPU upload).
    std::vector<int32_t> parent;           // [B]
    std::vector<int32_t> kinds;            // [B]
    std::vector<int32_t> joint_idx;        // [B]
    std::vector<int32_t> body_branch;      // [B]
    std::vector<float> a_rot;              // [B * 9]
    std::vector<float> a_pos;              // [B * 3]
    std::vector<float> b_rot;              // [B * 9]
    std::vector<float> b_pos;              // [B * 3]
    std::vector<float> axes;               // [B * 3]
    std::vector<float> root_pos;           // [N_br * 3]
    std::vector<float> root_rot;           // [N_br * 9]
    std::vector<uint8_t> body_ancestor;    // [B * J]
    std::vector<uint8_t> joint_prismatic;  // [J]
    std::vector<float> lower;              // [J]
    std::vector<float> upper;              // [J]
    std::vector<float> velocity_limit;     // [J]
    std::vector<float> acceleration_limit; // [J]

    // Link spheres (all mobile link/payload spheres in body_id frame).
    int num_spheres = 0;
    std::vector<int32_t> sphere_body;      // [NS]
    std::vector<float> sphere_center;      // [NS * 3]
    std::vector<float> sphere_radius;      // [NS]
    std::vector<uint8_t> sphere_esdf_active;  // [NS]

    // Self-collision sphere pairs filtered by ACM, layer/mask, and attached_touch_links.
    std::vector<int32_t> self_sphere_pairs;   // [N_self * 2]

    // Static obstacles (exported individually; static meshes use tight PCA-OBB box proxies).
    int num_static = 0;
    std::vector<int32_t> static_kind;         // [N_stat] 1=box/OBB, 2=sphere, 3=cyl, 4=cap, 6=plane
    std::vector<float> static_pos;            // [N_stat * 3]
    std::vector<float> static_rot;            // [N_stat * 9]
    std::vector<float> static_size;           // [N_stat * 3]
    std::vector<int32_t> static_sphere_pairs; // [N_sp_stat * 2] (sphere_idx, static_idx)

    // 3D ESDF snapshot (shared immutable float32 grid).
    bool has_esdf = false;
    int esdf_nx = 0;
    int esdf_ny = 0;
    int esdf_nz = 0;
    std::array<float, 3> esdf_origin{0.0f, 0.0f, 0.0f};
    float esdf_resolution = 0.05f;
    int32_t esdf_from_occupancy = 0;
    float esdf_inflation_radius = 0.0f;
    float esdf_max_distance = 1e30f;
    float esdf_lipschitz_bound = 1.0f;
    std::shared_ptr<const VoxelESDF> esdf_grid;
};

struct SyncBaseUpdate {
    int branch_idx = 0;
    Vec3 pos = Vec3::Zero();
    Mat3 rot = Mat3::Identity();
};

struct SyncPoseUpdate {
    std::string name;
    Frame world_frame = Frame::Zero();
};

struct SyncShapeReplacement {
    std::string name;
    std::string link_key;
    Frame world_frame = Frame::Zero();
    int layer = 1;
    int mask = 1;
    std::shared_ptr<CollisionShape> shape;  // nullptr => reuse existing CollisionShape/BVH
};

struct SyncBatch {
    std::vector<SyncBaseUpdate> base_updates;
    std::vector<SyncPoseUpdate> pose_updates;
    std::vector<std::string> remove_names;
    std::vector<SyncShapeReplacement> replace_shapes;
    std::vector<WorldShape> add_shapes;
};

struct SyncResultNative {
    uint64_t version = 0;
    uint64_t topology_version = 0;
    bool changed = false;
    int poses_updated = 0;
    int shapes_added = 0;
    int shapes_removed = 0;
    int shapes_replaced = 0;
    int robot_bases_updated = 0;
};

inline std::string canonical_pair_key(const std::string& a, const std::string& b) {
    return (a < b) ? (a + "\x1f" + b) : (b + "\x1f" + a);
}

void eval_coal_distance(const CollisionShape& a, const CollisionShape& b,
                        const double* fa, const double* fb,
                        bool verify, double clearance, double* out);

bool eval_coal_clearance(const CollisionShape& a, const CollisionShape& b,
                         const double* fa, const double* fb,
                         bool verify, double margin);

// Immutable Copy-on-Write snapshot of a PlanningWorld.
// All query and planning methods operate lock-free on a const WorldSnapshot.
class WorldSnapshot {
public:
    KinematicsModel kin;
    std::unordered_map<std::string, int> link_index;
    std::vector<WorldShape> shapes;
    std::unordered_map<std::string, int> shape_index;
    std::unordered_set<std::string> auto_disabled_pairs;
    std::unordered_map<std::string, bool> user_acm_overrides;

    std::vector<ActivePair> pairs;
    std::vector<int> mobile_shapes;
    std::vector<int> shape_move_slot;
    std::vector<double> mobile_body_radius_convex;
    std::vector<double> mobile_body_radius_orig;
    std::shared_ptr<const VoxelESDF> esdf;
    std::unordered_map<std::string, CustomLinkSpheres> custom_link_spheres;
    std::vector<LinkSphere> link_spheres;
    std::vector<LinkSphere> esdf_spheres;
    int self_pair_count = 0;
    bool has_mesh = false;
    uint64_t version = 0;
    uint64_t topology_version = 0;

    bool has_esdf() const {
        return esdf && esdf->valid() && !esdf->is_empty && !esdf_spheres.empty();
    }

    bool has_collision_checks() const {
        return !pairs.empty() || has_esdf();
    }

    double resolve_esdf_margin(const double* margins, double explicit_margin) const {
        if (explicit_margin >= 0.0) return explicit_margin;
        if (margins != nullptr) {
            if (static_cast<int>(pairs.size()) > self_pair_count) return margins[self_pair_count];
            if (!pairs.empty()) return margins[0];
        }
        return 0.0;
    }

    double resolve_esdf_margin(const Eigen::VectorXd& margins, double explicit_margin) const {
        if (explicit_margin >= 0.0) return explicit_margin;
        if (margins.size() > self_pair_count) return margins(self_pair_count);
        if (margins.size() > 0) return margins(0);
        return 0.0;
    }

    bool is_pair_disabled_by_acm(const std::string& link_a, const std::string& link_b) const {
        const auto key = canonical_pair_key(link_a, link_b);
        auto it = user_acm_overrides.find(key);
        if (it != user_acm_overrides.end()) return !it->second;
        return auto_disabled_pairs.count(key) > 0;
    }

    std::vector<std::string> attached_shape_names() const;
    std::vector<std::string> shape_names() const;

    int link_id(const std::string& link_key) const {
        auto it = link_index.find(link_key);
        if (it == link_index.end()) throw std::invalid_argument("unknown link: " + link_key);
        return it->second;
    }

    std::string pair_display_name(int64_t pid) const;
    void rebuild_esdf_spheres();
    void rebuild_link_spheres();
    void rebuild_pairs();
    Eigen::VectorXd pair_margins(double margin, double world_margin) const;

    void compute_frames(const double* q_batch, int64_t S,
                        double* out_frames,
                        double* out_jorig = nullptr,
                        double* out_jaxis = nullptr) const;

    void screen_aabbs(const double* frames, int64_t S, const double* thresholds,
                      bool verify_original, int64_t group_size,
                      std::vector<int64_t>& out_rows, std::vector<int64_t>& out_pairs) const;

    void query_distances_indexed(const double* frames, int64_t S,
                                 const int64_t* rows, const int64_t* pair_ids, int64_t K,
                                 bool verify, double* out) const;

    std::optional<std::pair<int64_t, int64_t>> first_violation_indexed(
        const double* frames, int64_t S,
        const int64_t* rows, const int64_t* pair_ids, int64_t K,
        const double* margins, bool verify) const;

    void violating_pairs_indexed(
        const double* frames, int64_t S,
        const int64_t* rows, const int64_t* pair_ids, int64_t K,
        const double* margins, bool verify,
        std::vector<int64_t>& out_rows, std::vector<int64_t>& out_pairs) const;

    void compute_esdf_sphere_centers(const double* q_samples, const double* frames, int64_t S,
                                     std::vector<Vec3>& out_centers) const;

    std::optional<std::pair<int64_t, int64_t>> first_esdf_violation_samples(
        const double* q_samples, const double* frames, int64_t S, double esdf_margin) const;

    void violating_esdf_samples(
        const double* q_samples, const double* frames, int64_t S, double esdf_margin,
        std::vector<int64_t>& out_rows, std::vector<int64_t>& out_pids) const;

    void query_esdf_sphere_distances(const double* q_batch, int64_t S, double* out_dists) const;

    std::optional<ContinuousViolation> first_violation_continuous(
        const double* q_waypoints, int T, int substeps,
        const double* frames, const double* margins,
        bool verify_original = false, double disp_tol = 5e-4,
        const double* times = nullptr, const double* velocities = nullptr,
        bool strict = false,
        const double* accelerations = nullptr, int spline_order = 3,
        double esdf_margin = -1.0,
        const std::atomic<bool>* cancel_flag = nullptr,
        bool* was_cancelled = nullptr) const;

    void compute_analytic_gradients(const double* frames, const double* jorig, const double* jaxis,
                                    const int64_t* rows, const int64_t* pair_ids, const double* data,
                                    int64_t K, double* out_grad, double* out_witnesses = nullptr) const;

    CollisionEvalResult eval_collision_rows(const double* q_batch, int64_t S,
                                            const double* opt_margins, const double* check_margins,
                                            double buffer, bool linearize, int64_t group_size,
                                            bool segment_minimum,
                                            double esdf_opt_margin = -1.0,
                                            double esdf_check_margin = -1.0) const;

    bool is_config_valid(const double* q, const Eigen::VectorXd& margins, bool verify_original,
                         double esdf_margin = -1.0) const;

    bool is_segment_valid(const Eigen::VectorXd& qa, const Eigen::VectorXd& qb,
                          const Eigen::VectorXd& margins, double max_step, bool verify_original,
                          double esdf_margin = -1.0, const std::atomic<bool>* cancel_flag = nullptr) const;

    std::vector<IKResultNative> solve_ik_batch(const std::vector<IKProblem>& problems,
                                               const std::vector<uint8_t>& active_mask,
                                               double margin, double world_margin,
                                               int iterations, bool verify_original,
                                               const std::atomic<bool>* cancel_flag = nullptr) const;

    RRTResultNative plan_birrt(const Eigen::VectorXd& start, const Eigen::VectorXd& goal,
                               const std::vector<uint8_t>& active_mask,
                               double margin, double world_margin,
                               double step_size, int max_iterations, double timeout_s,
                               uint64_t rng_seed, bool verify_original,
                               int shortcut_iters, int output_waypoints,
                               const std::atomic<bool>* cancel_flag = nullptr) const;

    static std::vector<Eigen::VectorXd> resample_path(const std::vector<Eigen::VectorXd>& path, int count,
                                                      const std::atomic<bool>* cancel_flag = nullptr);

    // Atomic collision validation (FK + AABB screen + discrete check + continuous CCD for convex
    // and optional original mesh) executed entirely on this immutable WorldSnapshot.
    struct ValidationResult {
        bool valid = true;
        std::string reason;
    };

    ValidationResult validate_trajectory_collision(
        const double* q_waypoints, int T,
        const double* samples, int64_t S, int substeps,
        double margin, double world_margin,
        bool verify_original = true, double disp_tol = 5e-4,
        const double* times = nullptr, const double* velocities = nullptr,
        bool strict_ccd = false,
        const double* accelerations = nullptr, int spline_order = 3) const;

    GpuSceneExport export_gpu_scene() const;
};

// Thread-safe mutable PlanningWorld backed by Copy-on-Write WorldSnapshot.
// Mutations clone the lightweight snapshot metadata (sharing immutable CollisionShape pointers),
// while concurrent planners/queries read an immutable snapshot lock-free.
class PlanningWorld {
public:
    PlanningWorld() : state_(std::make_shared<WorldSnapshot>()) {}

    std::shared_ptr<const WorldSnapshot> snapshot() const {
        std::lock_guard<std::mutex> lock(state_mutex_);
        return state_;
    }

    uint64_t version() const { return snapshot()->version; }
    uint64_t topology_version() const { return snapshot()->topology_version; }
    int num_bodies() const { return snapshot()->kin.num_bodies(); }
    int num_joints() const { return snapshot()->kin.num_joints(); }
    int num_shapes() const { return static_cast<int>(snapshot()->shapes.size()); }
    int num_pairs() const { return static_cast<int>(snapshot()->pairs.size()); }
    int self_pair_count() const { return snapshot()->self_pair_count; }
    bool has_mesh() const { return snapshot()->has_mesh; }
    bool has_esdf() const { return snapshot()->has_esdf(); }
    int num_link_spheres() const { return static_cast<int>(snapshot()->link_spheres.size()); }
    int num_esdf_spheres() const { return static_cast<int>(snapshot()->esdf_spheres.size()); }

    void init_kinematics(
        std::vector<int> parent,
        std::vector<int> kinds,
        std::vector<int> joint_idx,
        std::vector<Mat3> a_rot,
        std::vector<Vec3> a_pos,
        std::vector<Mat3> b_rot,
        std::vector<Vec3> b_pos,
        std::vector<Vec3> axes,
        std::vector<KinematicsModel::Branch> branches,
        std::vector<std::string> body_names,
        std::vector<std::string> joint_names,
        Eigen::VectorXd lower,
        Eigen::VectorXd upper,
        Eigen::VectorXd velocity_limit,
        Eigen::VectorXd acceleration_limit,
        Eigen::VectorXd initial_q,
        std::unordered_map<std::string, int> link_index);
    void add_shape(WorldShape ws);
    void update_obstacle_pose(const std::string& name, const Frame& world_frame);
    void remove_obstacle(const std::string& name);
    void attach_object(const std::string& name, const std::string& link_key,
                       const Frame& local_frame, const std::vector<std::string>& touch_links);
    void detach_object(const std::string& name, const Eigen::VectorXd& q_current);
    void set_auto_collision_disabled(const std::string& link_a, const std::string& link_b);
    void set_collision_enabled(const std::string& link_a, const std::string& link_b, bool enabled);
    void set_robot_base_pose(int branch_idx, const Vec3& pos, const Mat3& rot);
    void set_acceleration_limits(const Eigen::VectorXd& acceleration_limits);
    void set_jerk_limits(const Eigen::VectorXd& jerk_limits);
    void set_occupancy_grid(const uint8_t* occupied, int nx, int ny, int nz,
                            const Vec3& origin, double resolution,
                            double max_distance = std::numeric_limits<double>::infinity(),
                            double inflation_radius = 0.0,
                            int collision_layer = 1, int collision_mask = 1);
    void set_point_cloud(const double* points_xyz, int64_t num_points, double resolution,
                         const std::optional<Vec3>& origin = std::nullopt,
                         const std::optional<std::array<int, 3>>& shape = std::nullopt,
                         double padding = 0.2,
                         double point_radius = 0.0,
                         double max_distance = std::numeric_limits<double>::infinity(),
                         int collision_layer = 1, int collision_mask = 1);
    void set_esdf(const double* values, int nx, int ny, int nz,
                  const Vec3& origin, double resolution,
                  int collision_layer = 1, int collision_mask = 1);
    void clear_esdf();
    void set_link_spheres(const std::string& link_key,
                          const std::vector<std::pair<Vec3, double>>& spheres,
                          int collision_layer = 1, int collision_mask = 1);
    void clear_link_spheres(const std::string& link_key = "");
    std::vector<LinkSphere> link_spheres() const;
    std::vector<LinkSphere> esdf_spheres() const;
    void query_esdf(const double* points_xyz, int64_t N, double* out_dist, double* out_grad = nullptr) const;
    void query_esdf_sphere_distances(const double* q_batch, int64_t S, double* out_dists) const;
    SyncResultNative apply_sync_batch(const SyncBatch& batch);
    std::vector<std::string> attached_shape_names() const;
    std::vector<std::string> shape_names() const;
    Eigen::VectorXd pair_margins(double margin, double world_margin) const;
    void compute_frames(const double* q_batch, int64_t S, double* out_frames,
                        double* out_jorig = nullptr, double* out_jaxis = nullptr) const;
    void screen_aabbs(const double* frames, int64_t S, const double* thresholds,
                      bool verify_original, int64_t group_size,
                      std::vector<int64_t>& out_rows, std::vector<int64_t>& out_pairs) const;
    void query_distances_indexed(const double* frames, int64_t S,
                                 const int64_t* rows, const int64_t* pair_ids, int64_t K,
                                 bool verify, double* out) const;
    std::optional<std::pair<int64_t, int64_t>> first_violation_indexed(
        const double* frames, int64_t S, const int64_t* rows, const int64_t* pair_ids,
        int64_t K, const double* margins, bool verify) const;
    void violating_pairs_indexed(
        const double* frames, int64_t S, const int64_t* rows, const int64_t* pair_ids,
        int64_t K, const double* margins, bool verify,
        std::vector<int64_t>& out_rows, std::vector<int64_t>& out_pairs) const;
    std::optional<ContinuousViolation> first_violation_continuous(
        const double* q_waypoints, int T, int substeps, const double* frames,
        const double* margins, bool verify_original = false, double disp_tol = 5e-4,
        const double* times = nullptr, const double* velocities = nullptr,
        bool strict = false, const double* accelerations = nullptr, int spline_order = 3,
        double esdf_margin = -1.0) const;
    void compute_analytic_gradients(const double* frames, const double* jorig, const double* jaxis,
                                    const int64_t* rows, const int64_t* pair_ids, const double* data,
                                    int64_t K, double* out_grad, double* out_witnesses = nullptr) const;
    CollisionEvalResult eval_collision_rows(const double* q_batch, int64_t S,
                                            const double* opt_margins, const double* check_margins,
                                            double buffer, bool linearize, int64_t group_size,
                                            bool segment_minimum,
                                            double esdf_opt_margin = -1.0,
                                            double esdf_check_margin = -1.0) const;
    std::vector<IKResultNative> solve_ik_batch(const std::vector<IKProblem>& problems,
                                               const std::vector<uint8_t>& active_mask,
                                               double margin, double world_margin,
                                               int iterations, bool verify_original) const;
    RRTResultNative plan_birrt(const Eigen::VectorXd& start, const Eigen::VectorXd& goal,
                               const std::vector<uint8_t>& active_mask,
                               double margin, double world_margin,
                               double step_size, int max_iterations, double timeout_s,
                               uint64_t rng_seed, bool verify_original,
                               int shortcut_iters, int output_waypoints) const;

private:
    mutable std::mutex state_mutex_;
    std::shared_ptr<const WorldSnapshot> state_;
};

std::size_t gobot_planning_world_snapshot_size() noexcept;
std::size_t gobot_planning_world_snapshot_align() noexcept;

}  // namespace gobot::planning
