/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "gobot/core/color.hpp"
#include "gobot/core/constraint_impedance.hpp"
#include "gobot/core/math/geometry.hpp"
#include "gobot/core/ref_counted.hpp"
#include "gobot/core/robotics_types.hpp"
#include "gobot/core/tactile_sensor_parameters.hpp"
#include "gobot/core/tactile_optical_data.hpp"
#include "gobot/physics/joint_controller.hpp"

namespace gobot {

enum class PhysicsBackendType {
    Null,
    MuJoCoCpu
};

enum class PhysicsSolverConvergenceStatus {
    Unknown,
    Converged,
    Stopped,
    Diverged
};

enum class PhysicsShapeType {
    Unknown,
    Box,
    Sphere,
    Cylinder,
    Capsule,
    Mesh,
    Plane
};

enum class PhysicsLinkRole {
    Physical,
    VirtualRoot
};

enum class PhysicsSensorType {
    Unknown,
    IMU,
    AngularMomentum,
    Contact,
    RayCast,
    TerrainHeight,
    HeightScanner
};

struct PhysicsBackendInfo {
    PhysicsBackendType type{PhysicsBackendType::Null};
    std::string name;
    bool available{false};
    bool cpu{true};
    bool gpu{false};
    bool robotics_focused{false};
    std::string status;
};

struct PhysicsBackendCapabilities {
    bool deterministic_fixed_step{true};
    bool environment_batch{false};
    bool device_native{false};
    bool graph_capture{false};
    bool masked_reset{false};
    bool runtime_checkpoint{false};
    bool exact_contact_wrench{false};
    bool dynamic_attachments{false};
    bool sensor_batch{false};
    bool solver_substeps{false};
};

enum class DynamicAttachmentType : std::uint8_t {
    Weld = 0,     // 6-DOF rigid/compliant relative pose constraint (mjEQ_WELD)
    Connect = 1,  // 3-DOF ball-socket point constraint (mjEQ_CONNECT)
};

struct DynamicAttachmentPoolSettings {
    DynamicAttachmentPoolMode mode{DynamicAttachmentPoolMode::Auto};
    std::size_t weld_slot_capacity{0};
    std::size_t connect_slot_capacity{0};

    static constexpr DynamicAttachmentPoolSettings Auto() noexcept {
        return {DynamicAttachmentPoolMode::Auto, 0, 0};
    }
    static constexpr DynamicAttachmentPoolSettings Disabled() noexcept {
        return {DynamicAttachmentPoolMode::Disabled, 0, 0};
    }
    static constexpr DynamicAttachmentPoolSettings Explicit(std::size_t weld_slots,
                                                            std::size_t connect_slots = 0) noexcept {
        return {DynamicAttachmentPoolMode::Explicit, weld_slots, connect_slots};
    }
};

struct DynamicAttachmentPoolCapacity {
    std::size_t weld_slots{0};
    std::size_t connect_slots{0};

    constexpr std::size_t TotalSlots() const noexcept { return weld_slots + connect_slots; }
    constexpr bool operator==(const DynamicAttachmentPoolCapacity& other) const noexcept = default;
};

struct DynamicAttachmentHandle {
    static constexpr std::uint32_t kInvalidSlot = std::numeric_limits<std::uint32_t>::max();

    std::uint32_t slot{kInvalidSlot};
    std::uint64_t generation{0};

    constexpr bool IsValid() const noexcept { return slot != kInvalidSlot && generation != 0; }
    constexpr bool operator==(const DynamicAttachmentHandle& other) const noexcept = default;
};

enum class AttachmentWrenchValidity : std::uint8_t {
    Unattached = 0,
    PendingFirstStep = 1, // Attached at current sim time before next physics step
    Valid = 2,            // Exact equality constraint rows present & finite
    Invalid = 3,          // Missing/unexpected row count, non-finite force, or bad frame
};

enum class AttachmentWrenchInvalidReason : std::uint8_t {
    None = 0,
    MissingEqualityRows = 1,
    UnexpectedRowCount = 2,
    NonFiniteForce = 3,
    InvalidBodyFrame = 4,
    InvalidBodyId = 5,
};

inline constexpr const char* AttachmentWrenchInvalidReasonToString(
        AttachmentWrenchInvalidReason reason) noexcept {
    switch (reason) {
        case AttachmentWrenchInvalidReason::None:
            return "";
        case AttachmentWrenchInvalidReason::MissingEqualityRows:
            return "equality constraint rows missing from solver output";
        case AttachmentWrenchInvalidReason::UnexpectedRowCount:
            return "unexpected equality constraint row count";
        case AttachmentWrenchInvalidReason::NonFiniteForce:
            return "non-finite equality constraint force";
        case AttachmentWrenchInvalidReason::InvalidBodyFrame:
            return "non-finite or degenerate body frame";
        case AttachmentWrenchInvalidReason::InvalidBodyId:
            return "invalid body id on equality slot";
    }
    return "unknown invalid wrench reason";
}

struct DynamicAttachmentCompliance {
    // Explicit f64 (double) precision.
    std::array<double, 2> solref{0.006, 1.0};
    std::array<double, 5> solimp{0.95, 0.99, 0.001, 0.5, 2.0};
    double torquescale{1.0};
};

inline bool ValidateDynamicAttachmentCompliance(const DynamicAttachmentCompliance& compliance,
                                                DynamicAttachmentType type,
                                                std::string* out_error = nullptr) {
    if (!std::isfinite(compliance.solref[0]) || !std::isfinite(compliance.solref[1])) {
        if (out_error) *out_error = "Dynamic attachment solref values must be finite.";
        return false;
    }
    const bool standard_solref = compliance.solref[0] > 0.0 && compliance.solref[1] >= 0.0;
    const bool direct_solref = compliance.solref[0] <= 0.0 && compliance.solref[1] <= 0.0 &&
                               (compliance.solref[0] < 0.0 || compliance.solref[1] < 0.0);
    if (!standard_solref && !direct_solref) {
        if (out_error) {
            *out_error = "Dynamic attachment solref must be (timeconst > 0, dampratio >= 0) or direct (-stiffness, -damping) with at least one negative entry.";
        }
        return false;
    }
    if (!IsValidConstraintImpedance(compliance.solimp)) {
        if (out_error) *out_error = "Dynamic attachment solimp impedance curve is invalid.";
        return false;
    }
    if (!std::isfinite(compliance.torquescale) ||
        (type == DynamicAttachmentType::Weld && compliance.torquescale <= 0.0) ||
        (type == DynamicAttachmentType::Connect && compliance.torquescale < 0.0)) {
        if (out_error) *out_error = "Dynamic attachment torquescale must be finite and positive for Weld.";
        return false;
    }
    if (out_error) out_error->clear();
    return true;
}

struct DynamicAttachmentBodyRef {
    std::string robot_name;
    std::string link_name;

    static DynamicAttachmentBodyRef World() { return {{}, {}}; }
    bool IsWorld() const noexcept {
        return robot_name.empty() && (link_name.empty() || link_name == "world");
    }
    bool operator==(const DynamicAttachmentBodyRef& other) const = default;
};

struct DynamicAttachmentSpec {
    std::string attachment_id;
    DynamicAttachmentType type{DynamicAttachmentType::Weld};
    DynamicAttachmentBodyRef body_a;
    DynamicAttachmentBodyRef body_b;

    // Explicit f64 (double) precision.
    // When capture_current_relative_pose is true:
    //   - anchor_a_local is respected (default zero = body_a origin);
    //   - anchor_b_local is solved so body_b's anchor coincides with body_a's world anchor;
    //   - rel_quat_a_to_b is captured as conj(q_a) * q_b (for Weld).
    bool capture_current_relative_pose{true};
    Vector3d anchor_a_local{Vector3d::Zero()};
    Vector3d anchor_b_local{Vector3d::Zero()};
    Quaterniond rel_quat_a_to_b{Quaterniond::Identity()};

    DynamicAttachmentCompliance compliance;
};

struct DynamicAttachmentState {
    DynamicAttachmentHandle handle;
    std::string attachment_id;
    DynamicAttachmentType type{DynamicAttachmentType::Weld};
    bool active{false};
    DynamicAttachmentBodyRef body_a;
    DynamicAttachmentBodyRef body_b;

    double attached_at_time_s{0.0};
    double measured_time_s{0.0};

    // Exact 6D constraint wrench exerted BY body_b ON body_a ("PayloadOnTool"),
    // expressed in world frame and resolved at anchor_a_world (application point on body_a).
    // Equal-and-opposite wrench on body_b acts at anchor_b_world: (-force_world, -torque_world).
    AttachmentWrenchValidity wrench_validity{AttachmentWrenchValidity::Unattached};
    AttachmentWrenchInvalidReason invalid_reason{AttachmentWrenchInvalidReason::None};
    Vector3d anchor_a_world{Vector3d::Zero()};
    Vector3d anchor_b_world{Vector3d::Zero()};
    Vector3d force_world{Vector3d::Zero()};
    Vector3d torque_world{Vector3d::Zero()}; // Always zero for Connect

    DynamicAttachmentCompliance compliance;
};

struct AttachmentPadRef {
    std::string robot_name;
    std::string pad_name;

    bool operator==(const AttachmentPadRef& other) const = default;
};

enum class AttachmentPadRejectReason : std::uint8_t {
    None = 0,
    UnsupportedBackend = 1,
    InvalidEnvironment = 2,
    PadNotFound = 3,
    PadDisabled = 4,
    UnsupportedMechanism = 5,
    AlreadyAttached = 6,
    NotAttached = 7,
    InvalidPadFrame = 8,
    NoContactPoints = 9,
    NoEligibleCandidate = 10,
    InsufficientEngagedPoints = 11,
    TargetFilterMismatch = 12,
    SlotPoolExhausted = 13,
    AttachmentCreateFailed = 14,
    InvalidObservation = 15,
};

inline constexpr const char* AttachmentPadRejectReasonToString(
        AttachmentPadRejectReason reason) noexcept {
    switch (reason) {
        case AttachmentPadRejectReason::None:
            return "";
        case AttachmentPadRejectReason::UnsupportedBackend:
            return "unsupported_backend";
        case AttachmentPadRejectReason::InvalidEnvironment:
            return "invalid_environment";
        case AttachmentPadRejectReason::PadNotFound:
            return "pad_not_found";
        case AttachmentPadRejectReason::PadDisabled:
            return "pad_disabled";
        case AttachmentPadRejectReason::UnsupportedMechanism:
            return "unsupported_mechanism";
        case AttachmentPadRejectReason::AlreadyAttached:
            return "already_attached";
        case AttachmentPadRejectReason::NotAttached:
            return "not_attached";
        case AttachmentPadRejectReason::InvalidPadFrame:
            return "invalid_pad_frame";
        case AttachmentPadRejectReason::NoContactPoints:
            return "no_contact_points";
        case AttachmentPadRejectReason::NoEligibleCandidate:
            return "no_eligible_candidate";
        case AttachmentPadRejectReason::InsufficientEngagedPoints:
            return "insufficient_engaged_points";
        case AttachmentPadRejectReason::TargetFilterMismatch:
            return "target_filter_mismatch";
        case AttachmentPadRejectReason::SlotPoolExhausted:
            return "slot_pool_exhausted";
        case AttachmentPadRejectReason::AttachmentCreateFailed:
            return "attachment_create_failed";
        case AttachmentPadRejectReason::InvalidObservation:
            return "invalid_observation";
    }
    return "unknown";
}

enum class AttachmentPadPointRejectReason : std::uint8_t {
    None = 0,
    NoHit = 1,
    OutOfRange = 2,
    MisalignedNormal = 3,
    IneligibleStaticBody = 4,
    IneligibleSelfRobot = 5,
    TargetFilterMismatch = 6,
    UnmappedBody = 7,
};

inline constexpr const char* AttachmentPadPointRejectReasonToString(
        AttachmentPadPointRejectReason reason) noexcept {
    switch (reason) {
        case AttachmentPadPointRejectReason::None:
            return "";
        case AttachmentPadPointRejectReason::NoHit:
            return "no_hit";
        case AttachmentPadPointRejectReason::OutOfRange:
            return "out_of_range";
        case AttachmentPadPointRejectReason::MisalignedNormal:
            return "misaligned_normal";
        case AttachmentPadPointRejectReason::IneligibleStaticBody:
            return "ineligible_static_body";
        case AttachmentPadPointRejectReason::IneligibleSelfRobot:
            return "ineligible_self_robot";
        case AttachmentPadPointRejectReason::TargetFilterMismatch:
            return "target_filter_mismatch";
        case AttachmentPadPointRejectReason::UnmappedBody:
            return "unmapped_body";
    }
    return "unknown";
}

struct AttachmentPadContactOptions {
    // Optional restriction to a specific target rigid body/link.
    // Solid occluders still block rays (no x-ray attachment through closer geometry).
    std::optional<DynamicAttachmentBodyRef> target_filter;

    // By default, disallow attaching to static world/terrain/world-welded bodies.
    bool allow_static_targets{false};

    // By default, disallow attaching to other links of the pad's own robot.
    bool allow_self_robot_attachment{false};

    // Optional attachment_id override for the created DynamicAttachment.
    // Empty => deterministic default "pad:<robot_name>::<pad_name>".
    std::string attachment_id;
};

struct AttachmentPadContactSample {
    std::uint32_t point_index{0};
    Vector3d sample_origin_world{Vector3d::Zero()};
    bool hit{false};
    bool engaged{false};
    AttachmentPadPointRejectReason reject_reason{AttachmentPadPointRejectReason::NoHit};
    double signed_distance_m{0.0};
    double alignment_angle_deg{180.0};
    Vector3d hit_point_world{Vector3d::Zero()};
    Vector3d hit_normal_world{Vector3d::Zero()};
    DynamicAttachmentBodyRef hit_body;
    std::string hit_shape_name;
};

struct AttachmentPadEngagementResult {
    AttachmentPadRef pad;
    AttachmentPadMechanism mechanism{AttachmentPadMechanism::Vacuum};
    DynamicAttachmentType constraint_type{DynamicAttachmentType::Weld};
    bool enabled{false};
    bool already_attached{false};
    bool eligible{false};
    AttachmentPadRejectReason reject_reason{AttachmentPadRejectReason::None};

    Vector3d pad_origin_world{Vector3d::Zero()};
    Vector3d pad_normal_world{Vector3d::Zero()};

    std::uint32_t min_engaged_points{1};
    std::uint32_t total_engaged_points{0};
    std::uint32_t candidate_engaged_points{0};
    std::uint32_t distinct_eligible_bodies{0};
    double mean_candidate_distance_m{0.0};
    double max_candidate_alignment_angle_deg{0.0};

    bool has_candidate{false};
    DynamicAttachmentBodyRef candidate_body;
    DynamicAttachmentHandle active_handle;

    std::vector<AttachmentPadContactSample> samples;
    std::string message;
};

// Exact f64 (double) pad-frame 4-component wrench decomposition.
// Sign convention: PayloadOnPad (wrench exerted BY attached payload ON attachment pad),
// expressed in the pad's local frame (with world-frame quantities also reported for
// diagnostics and multi-pad reference-point aggregation).
//   - normal_force_signed_n > 0: outward pull / tension along +pad_normal
//   - normal_force_signed_n < 0: inward push / compression along -pad_normal
//   - normal_tension_n      = max(0, normal_force_signed_n) >= 0
//   - tangential_shear_n    = ||F_pad - (F_pad . n_local) n_local||_2 >= 0
//   - twist_moment_signed_nm = tau_pad . n_local        (Weld only; 0 when unobservable)
//   - twist_moment_nm       = |twist_moment_signed_nm|  (Weld only; 0 when unobservable)
//   - peel_moment_nm        = ||tau_pad - (tau_pad . n_local) n_local||_2 >= 0 (Weld only)
//
// Connect observability contract:
//   Connect constrains 3 translational DOFs only. When valid, linear_forces_observable is true
//   and lever_arm_torque_world = (anchor_a_world - reference_point_world) x force_world is
//   reported explicitly, while rotational_moments_observable is ALWAYS false and
//   direct_constraint_torque_world / total_torque_at_ref_world / torque_pad /
//   twist_moment_* / peel_moment_nm remain zero (unobservable, never interpreted as 6D Weld).
struct AttachmentPadWrench {
    AttachmentWrenchValidity wrench_validity{AttachmentWrenchValidity::Unattached};
    AttachmentWrenchInvalidReason invalid_reason{AttachmentWrenchInvalidReason::None};
    DynamicAttachmentType constraint_type{DynamicAttachmentType::Weld};
    double measured_time_s{0.0};

    bool linear_forces_observable{false};
    bool rotational_moments_observable{false};

    Vector3d pad_origin_world{Vector3d::Zero()};
    Vector3d pad_normal_world{0.0, 0.0, 1.0};
    Vector3d anchor_a_world{Vector3d::Zero()};
    Vector3d reference_point_world{Vector3d::Zero()};
    Vector3d moment_arm_world{Vector3d::Zero()}; // anchor_a_world - reference_point_world

    // PayloadOnPad linear force in world frame and pad local frame.
    Vector3d force_world{Vector3d::Zero()};
    Vector3d force_pad{Vector3d::Zero()};

    // Explicit separation of point-force lever-arm torque vs direct rotational constraint torque.
    Vector3d lever_arm_torque_world{Vector3d::Zero()};         // moment_arm_world x force_world
    Vector3d direct_constraint_torque_world{Vector3d::Zero()}; // Weld direct torque at anchor_a_world
    Vector3d total_torque_at_ref_world{Vector3d::Zero()};      // direct + lever_arm (Weld only)
    Vector3d torque_pad{Vector3d::Zero()};                     // R_world_pad^T * total_torque_at_ref_world (Weld only)

    // Pad-frame decomposition of the pure constraint wrench (explicit double precision).
    // Overload break evaluation ALWAYS uses these pure constraint quantities, never unilateral pushing.
    double normal_force_signed_n{0.0};
    double normal_tension_n{0.0};
    double tangential_shear_n{0.0};
    double twist_moment_signed_nm{0.0};
    double twist_moment_nm{0.0};
    double peel_moment_nm{0.0};

    // Direct unilateral contact wrench between this pad's owned host subtree and the attached payload
    // body (PayloadOnPad, resolved about reference_point_world, double precision).
    // Contacts are uniquely partitioned across active pads (deepest host link, then nearest pad origin,
    // deterministic tie-break) so no contact is ever double-counted by multiple pads.
    // NOTE: This is strictly the pad-host <-> attached-payload unilateral contact wrench, NOT a full
    // wrist 6-axis F/T sensor reading (excludes contacts with environment or non-attached bodies).
    bool direct_contact_observable{false};
    std::uint32_t direct_contact_count{0};
    Vector3d direct_contact_force_world{Vector3d::Zero()};
    Vector3d direct_contact_force_pad{Vector3d::Zero()};
    Vector3d direct_contact_torque_at_ref_world{Vector3d::Zero()};
    Vector3d direct_contact_torque_pad{Vector3d::Zero()};

    // Combined pad-payload interaction wrench = pure constraint wrench + direct unilateral contact wrench
    // (PayloadOnPad, resolved about reference_point_world, double precision).
    // For Connect constraints (rotational_moments_observable == false), combined_force_observable is true
    // while combined_torque_observable remains false and combined rotational moments stay strictly zero.
    bool combined_force_observable{false};
    bool combined_torque_observable{false};
    Vector3d combined_force_world{Vector3d::Zero()};
    Vector3d combined_force_pad{Vector3d::Zero()};
    Vector3d combined_torque_at_ref_world{Vector3d::Zero()};
    Vector3d combined_torque_pad{Vector3d::Zero()};

    // Appended at tail to preserve legacy C++ positional aggregate initialization order.
    // Total pure-constraint magnitudes (explicit double precision):
    //   total_force_n = ||force_world|| = sqrt(normal_force_signed_n^2 + tangential_shear_n^2),
    //                   explicitly including compressive normal force (normal_force_signed_n < 0).
    //   total_torque_nm = ||total_torque_at_ref_world|| = sqrt(peel_moment_nm^2 + twist_moment_nm^2)
    //                     for Weld constraints (strictly 0.0 when rotational_moments_observable == false).
    double total_force_n{0.0};
    double total_torque_nm{0.0};
};

inline AttachmentPadWrench DecomposeAttachmentPadWrench(
        DynamicAttachmentType constraint_type,
        AttachmentWrenchValidity source_validity,
        AttachmentWrenchInvalidReason source_invalid_reason,
        double measured_time_s,
        const Vector3d& pad_origin_world,
        const Eigen::Matrix3d& pad_rotation_world,
        const Vector3d& pad_normal_local,
        const Vector3d& anchor_a_world,
        const Vector3d& force_world,
        const Vector3d& torque_world,
        const std::optional<Vector3d>& reference_point_world = std::nullopt) noexcept {
    AttachmentPadWrench out;
    out.constraint_type = constraint_type;
    out.measured_time_s = std::isfinite(measured_time_s) ? measured_time_s : 0.0;

    auto make_invalid = [&](AttachmentWrenchInvalidReason reason) noexcept -> AttachmentPadWrench {
        AttachmentPadWrench invalid;
        invalid.constraint_type = constraint_type;
        invalid.wrench_validity = AttachmentWrenchValidity::Invalid;
        invalid.invalid_reason = reason;
        invalid.measured_time_s = std::isfinite(measured_time_s) ? measured_time_s : 0.0;
        if (pad_origin_world.allFinite()) {
            invalid.pad_origin_world = pad_origin_world;
        }
        if (reference_point_world.has_value() && reference_point_world->allFinite()) {
            invalid.reference_point_world = *reference_point_world;
        } else if (pad_origin_world.allFinite()) {
            invalid.reference_point_world = pad_origin_world;
        }
        if (pad_rotation_world.allFinite() && pad_normal_local.allFinite() &&
            pad_normal_local.squaredNorm() > 1.0e-18) {
            const Vector3d n_world = pad_rotation_world * pad_normal_local.normalized();
            if (n_world.allFinite() && n_world.squaredNorm() > 1.0e-18) {
                invalid.pad_normal_world = n_world.normalized();
            }
        }
        return invalid;
    };

    if (!pad_origin_world.allFinite() || !pad_rotation_world.allFinite() ||
        !pad_normal_local.allFinite() || pad_normal_local.squaredNorm() <= 1.0e-18) {
        return make_invalid(AttachmentWrenchInvalidReason::InvalidBodyFrame);
    }
    const Eigen::Matrix3d ortho_err =
            pad_rotation_world.transpose() * pad_rotation_world - Eigen::Matrix3d::Identity();
    const double det = pad_rotation_world.determinant();
    if (!ortho_err.allFinite() || ortho_err.norm() > 1.0e-3 || !std::isfinite(det) || det <= 0.5) {
        return make_invalid(AttachmentWrenchInvalidReason::InvalidBodyFrame);
    }
    if (reference_point_world.has_value() && !reference_point_world->allFinite()) {
        return make_invalid(AttachmentWrenchInvalidReason::InvalidBodyFrame);
    }

    const Vector3d n_local = pad_normal_local.normalized();
    Vector3d n_world = pad_rotation_world * n_local;
    if (!n_world.allFinite() || n_world.squaredNorm() <= 1.0e-18) {
        return make_invalid(AttachmentWrenchInvalidReason::InvalidBodyFrame);
    }
    n_world.normalize();

    out.pad_origin_world = pad_origin_world;
    out.pad_normal_world = n_world;
    out.reference_point_world = reference_point_world.value_or(pad_origin_world);

    if (source_validity == AttachmentWrenchValidity::Unattached) {
        out.wrench_validity = AttachmentWrenchValidity::Unattached;
        out.invalid_reason = AttachmentWrenchInvalidReason::None;
        return out;
    }
    if (source_validity == AttachmentWrenchValidity::PendingFirstStep) {
        if (anchor_a_world.allFinite()) {
            out.anchor_a_world = anchor_a_world;
            out.moment_arm_world = anchor_a_world - out.reference_point_world;
        }
        out.wrench_validity = AttachmentWrenchValidity::PendingFirstStep;
        out.invalid_reason = AttachmentWrenchInvalidReason::None;
        return out;
    }
    if (source_validity != AttachmentWrenchValidity::Valid) {
        const AttachmentWrenchInvalidReason reason =
                source_invalid_reason != AttachmentWrenchInvalidReason::None
                        ? source_invalid_reason
                        : AttachmentWrenchInvalidReason::MissingEqualityRows;
        return make_invalid(reason);
    }

    if (!std::isfinite(measured_time_s) || !force_world.allFinite() || !torque_world.allFinite()) {
        return make_invalid(AttachmentWrenchInvalidReason::NonFiniteForce);
    }
    if (!anchor_a_world.allFinite()) {
        return make_invalid(AttachmentWrenchInvalidReason::InvalidBodyFrame);
    }

    const Vector3d moment_arm = anchor_a_world - out.reference_point_world;
    const Vector3d force_pad = pad_rotation_world.transpose() * force_world;
    const double normal_signed = force_pad.dot(n_local);
    const double normal_tension = normal_signed > 0.0 ? normal_signed : 0.0;
    const Vector3d tangential_pad = force_pad - normal_signed * n_local;
    const double tangential_shear = tangential_pad.norm();
    const double total_force_mag = force_world.norm();
    const Vector3d lever_torque_world = moment_arm.cross(force_world);

    if (!moment_arm.allFinite() || !force_pad.allFinite() || !std::isfinite(normal_signed) ||
        !std::isfinite(normal_tension) || !std::isfinite(tangential_shear) ||
        !std::isfinite(total_force_mag) || !lever_torque_world.allFinite()) {
        return make_invalid(AttachmentWrenchInvalidReason::NonFiniteForce);
    }

    out.anchor_a_world = anchor_a_world;
    out.moment_arm_world = moment_arm;
    out.force_world = force_world;
    out.force_pad = force_pad;
    out.lever_arm_torque_world = lever_torque_world;
    out.normal_force_signed_n = normal_signed;
    out.normal_tension_n = normal_tension;
    out.tangential_shear_n = tangential_shear;
    out.total_force_n = total_force_mag;
    out.linear_forces_observable = true;

    if (constraint_type == DynamicAttachmentType::Weld) {
        const Vector3d total_torque_world = torque_world + lever_torque_world;
        const Vector3d torque_pad = pad_rotation_world.transpose() * total_torque_world;
        const double twist_signed = torque_pad.dot(n_local);
        const double twist_mag = std::abs(twist_signed);
        const Vector3d peel_pad = torque_pad - twist_signed * n_local;
        const double peel_mag = peel_pad.norm();
        const double total_torque_mag = total_torque_world.norm();
        if (!total_torque_world.allFinite() || !torque_pad.allFinite() ||
            !std::isfinite(twist_signed) || !std::isfinite(twist_mag) ||
            !std::isfinite(peel_mag) || !std::isfinite(total_torque_mag)) {
            return make_invalid(AttachmentWrenchInvalidReason::NonFiniteForce);
        }
        out.direct_constraint_torque_world = torque_world;
        out.total_torque_at_ref_world = total_torque_world;
        out.torque_pad = torque_pad;
        out.twist_moment_signed_nm = twist_signed;
        out.twist_moment_nm = twist_mag;
        out.peel_moment_nm = peel_mag;
        out.total_torque_nm = total_torque_mag;
        out.rotational_moments_observable = true;
    } else {
        // Connect constrains translational DOFs only: rotational moments are unobservable.
        out.rotational_moments_observable = false;
        out.direct_constraint_torque_world.setZero();
        out.total_torque_at_ref_world.setZero();
        out.torque_pad.setZero();
        out.twist_moment_signed_nm = 0.0;
        out.twist_moment_nm = 0.0;
        out.peel_moment_nm = 0.0;
        out.total_torque_nm = 0.0;
    }

    out.wrench_validity = AttachmentWrenchValidity::Valid;
    out.invalid_reason = AttachmentWrenchInvalidReason::None;
    return out;
}

// Applies direct unilateral host-subtree <-> attached-payload contact wrench (accumulated about
// wrench.pad_origin_world, PayloadOnPad sign, world frame) onto an already decomposed
// AttachmentPadWrench, transporting moments to wrench.reference_point_world and forming the
// combined pad-payload interaction wrench without fabricating unobservable Connect moments.
inline void ApplyAttachmentPadDirectContactWrench(
        AttachmentPadWrench& wrench,
        const Eigen::Matrix3d& pad_rotation_world,
        std::uint32_t direct_contact_count,
        const Vector3d& direct_contact_force_world,
        const Vector3d& direct_contact_torque_at_pad_origin_world,
        bool direct_contact_data_valid) noexcept {
    auto clear_direct_and_combined = [&]() noexcept {
        wrench.direct_contact_observable = false;
        wrench.direct_contact_count = 0;
        wrench.direct_contact_force_world.setZero();
        wrench.direct_contact_force_pad.setZero();
        wrench.direct_contact_torque_at_ref_world.setZero();
        wrench.direct_contact_torque_pad.setZero();
        wrench.combined_force_observable = false;
        wrench.combined_torque_observable = false;
        wrench.combined_force_world.setZero();
        wrench.combined_force_pad.setZero();
        wrench.combined_torque_at_ref_world.setZero();
        wrench.combined_torque_pad.setZero();
    };

    if (wrench.wrench_validity != AttachmentWrenchValidity::Valid) {
        clear_direct_and_combined();
        return;
    }

    auto fail_closed_non_finite = [&]() noexcept {
        wrench.wrench_validity = AttachmentWrenchValidity::Invalid;
        wrench.invalid_reason = AttachmentWrenchInvalidReason::NonFiniteForce;
        wrench.linear_forces_observable = false;
        wrench.rotational_moments_observable = false;
        wrench.force_world.setZero();
        wrench.force_pad.setZero();
        wrench.lever_arm_torque_world.setZero();
        wrench.direct_constraint_torque_world.setZero();
        wrench.total_torque_at_ref_world.setZero();
        wrench.torque_pad.setZero();
        wrench.normal_force_signed_n = 0.0;
        wrench.normal_tension_n = 0.0;
        wrench.tangential_shear_n = 0.0;
        wrench.total_force_n = 0.0;
        wrench.twist_moment_signed_nm = 0.0;
        wrench.twist_moment_nm = 0.0;
        wrench.peel_moment_nm = 0.0;
        wrench.total_torque_nm = 0.0;
        clear_direct_and_combined();
    };

    if (!direct_contact_data_valid ||
        !direct_contact_force_world.allFinite() ||
        !direct_contact_torque_at_pad_origin_world.allFinite() ||
        !pad_rotation_world.allFinite() ||
        !wrench.pad_origin_world.allFinite() ||
        !wrench.reference_point_world.allFinite()) {
        fail_closed_non_finite();
        return;
    }

    // Rigid-body moment transport from pad_origin_world to reference_point_world:
    //   tau(ref) = tau(pad_origin) + (pad_origin - ref) x F_direct
    const Vector3d transport_arm = wrench.pad_origin_world - wrench.reference_point_world;
    const Vector3d direct_torque_ref_world =
            direct_contact_torque_at_pad_origin_world + transport_arm.cross(direct_contact_force_world);
    const Vector3d direct_force_pad = pad_rotation_world.transpose() * direct_contact_force_world;
    const Vector3d direct_torque_pad = pad_rotation_world.transpose() * direct_torque_ref_world;

    const Vector3d combined_force_world = wrench.force_world + direct_contact_force_world;
    const Vector3d combined_force_pad = wrench.force_pad + direct_force_pad;

    if (!direct_torque_ref_world.allFinite() || !direct_force_pad.allFinite() ||
        !direct_torque_pad.allFinite() || !combined_force_world.allFinite() ||
        !combined_force_pad.allFinite()) {
        fail_closed_non_finite();
        return;
    }

    wrench.direct_contact_observable = true;
    wrench.direct_contact_count = direct_contact_count;
    wrench.direct_contact_force_world = direct_contact_force_world;
    wrench.direct_contact_force_pad = direct_force_pad;
    wrench.direct_contact_torque_at_ref_world = direct_torque_ref_world;
    wrench.direct_contact_torque_pad = direct_torque_pad;

    wrench.combined_force_observable = wrench.linear_forces_observable;
    if (wrench.combined_force_observable) {
        wrench.combined_force_world = combined_force_world;
        wrench.combined_force_pad = combined_force_pad;
    } else {
        wrench.combined_force_world.setZero();
        wrench.combined_force_pad.setZero();
    }

    if (wrench.rotational_moments_observable) {
        const Vector3d combined_torque_ref_world =
                wrench.total_torque_at_ref_world + direct_torque_ref_world;
        const Vector3d combined_torque_pad = wrench.torque_pad + direct_torque_pad;
        if (!combined_torque_ref_world.allFinite() || !combined_torque_pad.allFinite()) {
            fail_closed_non_finite();
            return;
        }
        wrench.combined_torque_observable = true;
        wrench.combined_torque_at_ref_world = combined_torque_ref_world;
        wrench.combined_torque_pad = combined_torque_pad;
    } else {
        wrench.combined_torque_observable = false;
        wrench.combined_torque_at_ref_world.setZero();
        wrench.combined_torque_pad.setZero();
    }
}

enum class AttachmentPadLoadStatus : std::uint8_t {
    Unattached = 0,
    PendingFirstStep = 1,
    Normal = 2,
    OverloadedPendingBreak = 3,
    BrokenOverload = 4,
    InvalidObservation = 5,
};

inline constexpr const char* AttachmentPadLoadStatusToString(
        AttachmentPadLoadStatus status) noexcept {
    switch (status) {
        case AttachmentPadLoadStatus::Unattached:
            return "unattached";
        case AttachmentPadLoadStatus::PendingFirstStep:
            return "pending_first_step";
        case AttachmentPadLoadStatus::Normal:
            return "normal";
        case AttachmentPadLoadStatus::OverloadedPendingBreak:
            return "overloaded_pending_break";
        case AttachmentPadLoadStatus::BrokenOverload:
            return "broken_overload";
        case AttachmentPadLoadStatus::InvalidObservation:
            return "invalid_observation";
    }
    return "unknown";
}

struct AttachmentPadOverloadLimits {
    double max_normal_tension_n{80.0};
    double max_tangential_shear_n{40.0};
    double max_peel_moment_nm{4.0};
    double max_twist_moment_nm{4.0};
    double overload_break_time_s{0.05};

    // Appended at tail to preserve legacy 5-argument C++ positional aggregate initialization.
    // Optional combined total force magnitude limit ||F|| (N), including compressive normal force.
    // 0.0 disables this check (default, backward compatible).
    double max_total_force_n{0.0};
    // Optional combined total torque magnitude limit ||tau|| (N*m) about the pad reference point.
    // 0.0 disables this check (default, backward compatible).
    double max_total_torque_nm{0.0};
};

struct AttachmentPadOverloadState {
    AttachmentPadLoadStatus status{AttachmentPadLoadStatus::Unattached};
    double overload_elapsed_s{0.0};
    double overload_break_time_s{0.05};
    bool normal_tension_exceeded{false};
    bool tangential_shear_exceeded{false};
    bool peel_moment_exceeded{false};
    bool twist_moment_exceeded{false};
    std::uint64_t overload_break_count{0};
    double last_overload_break_time_s{0.0};
    bool observation_fault_active{false};
    AttachmentWrenchInvalidReason observation_fault_reason{AttachmentWrenchInvalidReason::None};

    // Appended at tail to preserve legacy 11-argument C++ positional aggregate initialization.
    bool total_force_exceeded{false};
    bool total_torque_exceeded{false};
};

inline void ClearAttachmentPadOverloadFlags(AttachmentPadOverloadState& state) noexcept {
    state.normal_tension_exceeded = false;
    state.tangential_shear_exceeded = false;
    state.total_force_exceeded = false;
    state.peel_moment_exceeded = false;
    state.twist_moment_exceeded = false;
    state.total_torque_exceeded = false;
}

// Evaluates one physics simulation step of duration sim_dt_s (strictly simulation time, never
// wall-clock / render frame time) for an AttachmentPad3D.
// Returns true iff sustained valid overload reached overload_break_time_s on this step and the
// underlying dynamic attachment MUST be physically released.
//
// Fail-closed invariants:
//   - Invalid observation (wrench_validity != Valid, NaN/Inf/negative sim_dt_s, invalid limits,
//     or observation_fault_active) transitions status to InvalidObservation, resets
//     overload_elapsed_s & component flags, and ALWAYS returns false (never auto-releases an
//     already-attached/suspended payload).
//   - Connect constraints (rotational_moments_observable == false) evaluate observable linear
//     limits only and never trigger peel, twist, or total-torque overload.
//   - Optional total limits (max_total_force_n, max_total_torque_nm) are disabled when == 0.0.
//     When enabled (> 0.0), all 6 flags combine with logical OR onto the single shared timer.
//   - Paused simulation (sim_dt_s == 0.0) never advances overload_elapsed_s and never breaks.
inline bool EvaluateAttachmentPadOverloadStep(
        bool attached,
        const AttachmentPadWrench& wrench,
        const AttachmentPadOverloadLimits& limits,
        double sim_dt_s,
        double current_sim_time_s,
        AttachmentPadOverloadState& state) noexcept {
    const auto clear_exceeded = [&]() noexcept { ClearAttachmentPadOverloadFlags(state); };

    const bool break_time_valid =
            std::isfinite(limits.overload_break_time_s) && limits.overload_break_time_s >= 0.0;
    state.overload_break_time_s = break_time_valid ? limits.overload_break_time_s : 0.0;

    if (!attached) {
        if (state.observation_fault_active ||
            wrench.wrench_validity == AttachmentWrenchValidity::Invalid) {
            state.status = AttachmentPadLoadStatus::InvalidObservation;
            state.overload_elapsed_s = 0.0;
            clear_exceeded();
        } else if (state.status != AttachmentPadLoadStatus::BrokenOverload) {
            state.status = AttachmentPadLoadStatus::Unattached;
            state.overload_elapsed_s = 0.0;
            clear_exceeded();
        }
        return false;
    }

    if (state.observation_fault_active) {
        state.status = AttachmentPadLoadStatus::InvalidObservation;
        state.overload_elapsed_s = 0.0;
        clear_exceeded();
        return false;
    }

    if (wrench.wrench_validity == AttachmentWrenchValidity::PendingFirstStep) {
        state.status = AttachmentPadLoadStatus::PendingFirstStep;
        state.overload_elapsed_s = 0.0;
        clear_exceeded();
        return false;
    }

    const bool limits_valid =
            break_time_valid &&
            std::isfinite(limits.max_normal_tension_n) && limits.max_normal_tension_n > 0.0 &&
            std::isfinite(limits.max_tangential_shear_n) && limits.max_tangential_shear_n > 0.0 &&
            std::isfinite(limits.max_total_force_n) && limits.max_total_force_n >= 0.0 &&
            std::isfinite(limits.max_peel_moment_nm) && limits.max_peel_moment_nm > 0.0 &&
            std::isfinite(limits.max_twist_moment_nm) && limits.max_twist_moment_nm > 0.0 &&
            std::isfinite(limits.max_total_torque_nm) && limits.max_total_torque_nm >= 0.0;
    const bool wrench_valid =
            wrench.wrench_validity == AttachmentWrenchValidity::Valid &&
            wrench.linear_forces_observable &&
            std::isfinite(wrench.normal_tension_n) &&
            std::isfinite(wrench.tangential_shear_n) &&
            std::isfinite(wrench.total_force_n) && wrench.total_force_n >= 0.0 &&
            (!wrench.rotational_moments_observable ||
             (std::isfinite(wrench.peel_moment_nm) &&
              std::isfinite(wrench.twist_moment_nm) &&
              std::isfinite(wrench.total_torque_nm) && wrench.total_torque_nm >= 0.0));
    const bool dt_valid = std::isfinite(sim_dt_s) && sim_dt_s >= 0.0;

    if (!limits_valid || !wrench_valid || !dt_valid) {
        state.status = AttachmentPadLoadStatus::InvalidObservation;
        state.overload_elapsed_s = 0.0;
        clear_exceeded();
        return false;
    }

    state.normal_tension_exceeded = wrench.normal_tension_n > limits.max_normal_tension_n;
    state.tangential_shear_exceeded = wrench.tangential_shear_n > limits.max_tangential_shear_n;
    state.total_force_exceeded =
            limits.max_total_force_n > 0.0 &&
            (wrench.total_force_n > limits.max_total_force_n);
    state.peel_moment_exceeded =
            wrench.rotational_moments_observable &&
            (wrench.peel_moment_nm > limits.max_peel_moment_nm);
    state.twist_moment_exceeded =
            wrench.rotational_moments_observable &&
            (wrench.twist_moment_nm > limits.max_twist_moment_nm);
    state.total_torque_exceeded =
            wrench.rotational_moments_observable &&
            limits.max_total_torque_nm > 0.0 &&
            (wrench.total_torque_nm > limits.max_total_torque_nm);

    const bool any_exceeded =
            state.normal_tension_exceeded ||
            state.tangential_shear_exceeded ||
            state.total_force_exceeded ||
            state.peel_moment_exceeded ||
            state.twist_moment_exceeded ||
            state.total_torque_exceeded;

    if (!any_exceeded) {
        state.overload_elapsed_s = 0.0;
        state.status = AttachmentPadLoadStatus::Normal;
        return false;
    }

    if (sim_dt_s == 0.0) {
        state.status = AttachmentPadLoadStatus::OverloadedPendingBreak;
        return false;
    }

    state.overload_elapsed_s += sim_dt_s;
    // Relative tolerance max(1e-12, 1e-6 * break_time) (= 50 ns at 50 ms) absorbs both f64 and
    // f32 RealType step-size quantization (e.g. 10 * float(0.005) = 0.0499999988824..., short by
    // 1.12 ns) so exact integer-multiple step schedules do not slip by one full tick.
    // Note: external f64-only evaluators using a fixed 1e-9 s tolerance differ only when
    // overload_elapsed_s falls inside (break_time - 50 ns, break_time - 1 ns).
    const double sim_time_eps = std::max(1.0e-12, 1.0e-6 * limits.overload_break_time_s);
    if (state.overload_elapsed_s + sim_time_eps >= limits.overload_break_time_s) {
        state.status = AttachmentPadLoadStatus::BrokenOverload;
        state.overload_break_count += 1;
        state.last_overload_break_time_s =
                std::isfinite(current_sim_time_s) ? current_sim_time_s : 0.0;
        return true;
    }

    state.status = AttachmentPadLoadStatus::OverloadedPendingBreak;
    return false;
}

struct AttachmentPadState {
    AttachmentPadRef pad;
    std::string host_link_name;
    AttachmentPadMechanism mechanism{AttachmentPadMechanism::Vacuum};
    DynamicAttachmentType constraint_type{DynamicAttachmentType::Weld};
    bool enabled{true};
    bool attached{false};
    DynamicAttachmentHandle active_handle;
    DynamicAttachmentBodyRef attached_body;
    double attached_at_time_s{0.0};
    AttachmentPadWrench wrench;
    AttachmentPadOverloadState overload;
};

struct MuJoCoSolverSettings {
    PhysicsSolverType solver{PhysicsSolverType::Newton};
    PhysicsIntegratorType integrator{PhysicsIntegratorType::Euler};
    PhysicsFrictionConeType cone{PhysicsFrictionConeType::Pyramidal};
    PhysicsJacobianType jacobian{PhysicsJacobianType::Auto};
    int iterations{100};
    int line_search_iterations{50};
    int no_slip_iterations{0};
    int convex_collision_iterations{35};
    RealType tolerance{static_cast<RealType>(1.0e-8)};
    RealType line_search_tolerance{static_cast<RealType>(0.01)};
    RealType no_slip_tolerance{static_cast<RealType>(1.0e-6)};
    RealType convex_collision_tolerance{static_cast<RealType>(1.0e-6)};
    RealType impedance_ratio{static_cast<RealType>(1.0)};
    // Matches MuJoCo 3.17.0 defaults: multiccd & nativeccd enabled, gravity enabled, sleep & contact override disabled.
    bool enable_multiccd{true};
    bool disable_nativeccd{false};
    bool disable_gravity{false};
    bool enable_sleep{false};
    bool enable_contact_override{false};
    RealType override_margin{static_cast<RealType>(0.0)};
    std::vector<RealType> override_solref{
            static_cast<RealType>(0.02),
            static_cast<RealType>(1.0)};
    std::vector<RealType> override_solimp{
            static_cast<RealType>(0.9),
            static_cast<RealType>(0.95),
            static_cast<RealType>(0.001),
            static_cast<RealType>(0.5),
            static_cast<RealType>(2.0)};
    std::vector<RealType> override_friction{
            static_cast<RealType>(1.0),
            static_cast<RealType>(1.0),
            static_cast<RealType>(0.005),
            static_cast<RealType>(0.0001),
            static_cast<RealType>(0.0001)};
    // Optional explicit MuJoCo arena+stack memory budget in MiB (0 = MuJoCo auto).
    int memory_size_mb{0};
};

struct PhysicsSolverStageTiming {
    std::string name;
    double time_seconds{0.0};
    std::uint64_t calls{0};
    // Inclusive scope time summed across parallel tasks, not exclusive wall time.
    bool parallel_sum{false};
};

struct PhysicsSolverDiagnostics {
    double total_step_time_seconds{0.0};
    double solve_time_seconds{0.0};
    int newton_iterations{0};
    int line_search_iterations{0};
    RealType residual_norm{0.0};
    PhysicsSolverConvergenceStatus convergence{PhysicsSolverConvergenceStatus::Unknown};
    std::string execution_device{"cpu"};
    bool device_native{false};
    bool graph_capture{false};
    bool timings_available{false};
    std::uint64_t linear_iterations{0};
    std::vector<PhysicsSolverStageTiming> stage_timings;
};

struct PhysicsStepResult {
    bool completed{false};
    RealType advanced_time{0.0};
    bool state_valid{true};
    PhysicsSolverDiagnostics diagnostics;
    std::string error;
};

struct PhysicsWorldSettings {
    Vector3 gravity{0.0, 0.0, -9.81};
    RealType fixed_time_step{0.002};
    JointControllerGains default_joint_gains{100.0, 10.0, 0.0, 0.0};
    MuJoCoSolverSettings mujoco_solver;
    DynamicAttachmentPoolSettings dynamic_attachment_pool{};
    bool debug_draw_contacts{false};
    bool debug_draw_contact_forces{false};
    RealType debug_contact_force_scale{0.08};
    RealType debug_contact_force_max_length{0.8};
};

struct PhysicsWorldSettingsOverrideMask {
    bool gravity{false};
    bool fixed_time_step{false};
    bool dynamic_attachment_pool{false};
    bool solver{false};
    bool integrator{false};
    bool cone{false};
    bool jacobian{false};
    bool iterations{false};
    bool line_search_iterations{false};
    bool no_slip_iterations{false};
    bool convex_collision_iterations{false};
    bool tolerance{false};
    bool line_search_tolerance{false};
    bool no_slip_tolerance{false};
    bool convex_collision_tolerance{false};
    bool impedance_ratio{false};
    bool enable_multiccd{false};
    bool disable_nativeccd{false};
    bool disable_gravity{false};
    bool enable_sleep{false};
    bool enable_contact_override{false};
    bool override_margin{false};
    bool override_solref{false};
    bool override_solimp{false};
    bool override_friction{false};
    bool memory_size_mb{false};

    void SetAllMuJoCoSolver(bool value = true) noexcept {
        solver = value;
        integrator = value;
        cone = value;
        jacobian = value;
        iterations = value;
        line_search_iterations = value;
        no_slip_iterations = value;
        convex_collision_iterations = value;
        tolerance = value;
        line_search_tolerance = value;
        no_slip_tolerance = value;
        convex_collision_tolerance = value;
        impedance_ratio = value;
        enable_multiccd = value;
        disable_nativeccd = value;
        disable_gravity = value;
        enable_sleep = value;
        enable_contact_override = value;
        override_margin = value;
        override_solref = value;
        override_solimp = value;
        override_friction = value;
        memory_size_mb = value;
    }

    void Clear() noexcept {
        *this = {};
    }

    [[nodiscard]] bool HasAny() const noexcept {
        return gravity || fixed_time_step || dynamic_attachment_pool ||
               solver || integrator || cone || jacobian ||
               iterations || line_search_iterations || no_slip_iterations ||
               convex_collision_iterations || tolerance || line_search_tolerance ||
               no_slip_tolerance || convex_collision_tolerance || impedance_ratio ||
               enable_multiccd || disable_nativeccd || disable_gravity || enable_sleep ||
               enable_contact_override || override_margin || override_solref ||
               override_solimp || override_friction || memory_size_mb;
    }

    [[nodiscard]] std::vector<std::string> ListActiveNames() const {
        std::vector<std::string> names;
        if (gravity) names.emplace_back("gravity");
        if (fixed_time_step) names.emplace_back("fixed_time_step");
        if (dynamic_attachment_pool) names.emplace_back("dynamic_attachment_pool");
        if (solver) names.emplace_back("mujoco_solver.solver");
        if (integrator) names.emplace_back("mujoco_solver.integrator");
        if (cone) names.emplace_back("mujoco_solver.cone");
        if (jacobian) names.emplace_back("mujoco_solver.jacobian");
        if (iterations) names.emplace_back("mujoco_solver.iterations");
        if (line_search_iterations) names.emplace_back("mujoco_solver.line_search_iterations");
        if (no_slip_iterations) names.emplace_back("mujoco_solver.no_slip_iterations");
        if (convex_collision_iterations) names.emplace_back("mujoco_solver.convex_collision_iterations");
        if (tolerance) names.emplace_back("mujoco_solver.tolerance");
        if (line_search_tolerance) names.emplace_back("mujoco_solver.line_search_tolerance");
        if (no_slip_tolerance) names.emplace_back("mujoco_solver.no_slip_tolerance");
        if (convex_collision_tolerance) names.emplace_back("mujoco_solver.convex_collision_tolerance");
        if (impedance_ratio) names.emplace_back("mujoco_solver.impedance_ratio");
        if (enable_multiccd) names.emplace_back("mujoco_solver.enable_multiccd");
        if (disable_nativeccd) names.emplace_back("mujoco_solver.disable_nativeccd");
        if (disable_gravity) names.emplace_back("mujoco_solver.disable_gravity");
        if (enable_sleep) names.emplace_back("mujoco_solver.enable_sleep");
        if (enable_contact_override) names.emplace_back("mujoco_solver.enable_contact_override");
        if (override_margin) names.emplace_back("mujoco_solver.override_margin");
        if (override_solref) names.emplace_back("mujoco_solver.override_solref");
        if (override_solimp) names.emplace_back("mujoco_solver.override_solimp");
        if (override_friction) names.emplace_back("mujoco_solver.override_friction");
        if (memory_size_mb) names.emplace_back("mujoco_solver.memory_size_mb");
        return names;
    }
};

inline bool ValidateMuJoCoSolverSettings(const MuJoCoSolverSettings& solver,
                                         std::string* out_error = nullptr) {
    auto fail = [&](std::string msg) {
        if (out_error) {
            *out_error = std::move(msg);
        }
        return false;
    };
    if (solver.iterations < 0 || solver.line_search_iterations < 0 ||
        solver.no_slip_iterations < 0 || solver.convex_collision_iterations < 0) {
        return fail("MuJoCo solver iteration counts must be non-negative.");
    }
    if (!std::isfinite(solver.tolerance) || solver.tolerance < static_cast<RealType>(0.0) ||
        !std::isfinite(solver.line_search_tolerance) ||
        solver.line_search_tolerance < static_cast<RealType>(0.0) ||
        !std::isfinite(solver.no_slip_tolerance) ||
        solver.no_slip_tolerance < static_cast<RealType>(0.0) ||
        !std::isfinite(solver.convex_collision_tolerance) ||
        solver.convex_collision_tolerance < static_cast<RealType>(0.0)) {
        return fail("MuJoCo solver tolerances must be finite and non-negative.");
    }
    if (!std::isfinite(solver.impedance_ratio) ||
        solver.impedance_ratio <= static_cast<RealType>(0.0)) {
        return fail("MuJoCo solver impedance_ratio must be finite and greater than zero.");
    }
    if (!std::isfinite(solver.override_margin)) {
        return fail("MuJoCo contact override_margin must be finite.");
    }
    if (solver.override_solref.size() != 2 ||
        !std::isfinite(solver.override_solref[0]) ||
        !std::isfinite(solver.override_solref[1])) {
        return fail("MuJoCo contact override_solref must contain 2 finite values.");
    }
    if (!IsValidConstraintImpedance(solver.override_solimp)) {
        return fail("MuJoCo contact override_solimp must be a valid 5-element impedance curve.");
    }
    if (solver.override_friction.size() != 5) {
        return fail("MuJoCo contact override_friction must contain 5 finite non-negative values.");
    }
    for (RealType f : solver.override_friction) {
        if (!std::isfinite(f) || f < static_cast<RealType>(0.0)) {
            return fail("MuJoCo contact override_friction must contain 5 finite non-negative values.");
        }
    }
    if (solver.memory_size_mb < 0) {
        return fail("MuJoCo memory_size_mb must be non-negative.");
    }
    return true;
}

inline bool ValidatePhysicsWorldSettings(const PhysicsWorldSettings& settings,
                                         std::string* out_error = nullptr) {
    auto fail = [&](std::string msg) {
        if (out_error) {
            *out_error = std::move(msg);
        }
        return false;
    };
    if (!settings.gravity.allFinite()) {
        return fail("PhysicsWorldSettings gravity must be finite.");
    }
    if (!std::isfinite(settings.fixed_time_step) ||
        settings.fixed_time_step <= static_cast<RealType>(0.0)) {
        return fail("PhysicsWorldSettings fixed_time_step must be finite and greater than zero.");
    }
    return ValidateMuJoCoSolverSettings(settings.mujoco_solver, out_error);
}

inline PhysicsWorldSettings ResolveEffectivePhysicsWorldSettings(
        const PhysicsWorldSettings& imperative,
        const PhysicsWorldSettingsOverrideMask& mask,
        const std::optional<PhysicsWorldSettings>& scene_authored) {
    if (!scene_authored.has_value()) {
        return imperative;
    }
    PhysicsWorldSettings effective = *scene_authored;
    // Non-scene-authored runtime settings always come from imperative state.
    effective.default_joint_gains = imperative.default_joint_gains;
    effective.debug_draw_contacts = imperative.debug_draw_contacts;
    effective.debug_draw_contact_forces = imperative.debug_draw_contact_forces;
    effective.debug_contact_force_scale = imperative.debug_contact_force_scale;
    effective.debug_contact_force_max_length = imperative.debug_contact_force_max_length;

    if (mask.gravity) effective.gravity = imperative.gravity;
    if (mask.fixed_time_step) effective.fixed_time_step = imperative.fixed_time_step;
    if (mask.dynamic_attachment_pool) {
        effective.dynamic_attachment_pool = imperative.dynamic_attachment_pool;
    }
    if (mask.solver) effective.mujoco_solver.solver = imperative.mujoco_solver.solver;
    if (mask.integrator) effective.mujoco_solver.integrator = imperative.mujoco_solver.integrator;
    if (mask.cone) effective.mujoco_solver.cone = imperative.mujoco_solver.cone;
    if (mask.jacobian) effective.mujoco_solver.jacobian = imperative.mujoco_solver.jacobian;
    if (mask.iterations) effective.mujoco_solver.iterations = imperative.mujoco_solver.iterations;
    if (mask.line_search_iterations) {
        effective.mujoco_solver.line_search_iterations = imperative.mujoco_solver.line_search_iterations;
    }
    if (mask.no_slip_iterations) {
        effective.mujoco_solver.no_slip_iterations = imperative.mujoco_solver.no_slip_iterations;
    }
    if (mask.convex_collision_iterations) {
        effective.mujoco_solver.convex_collision_iterations =
                imperative.mujoco_solver.convex_collision_iterations;
    }
    if (mask.tolerance) effective.mujoco_solver.tolerance = imperative.mujoco_solver.tolerance;
    if (mask.line_search_tolerance) {
        effective.mujoco_solver.line_search_tolerance = imperative.mujoco_solver.line_search_tolerance;
    }
    if (mask.no_slip_tolerance) {
        effective.mujoco_solver.no_slip_tolerance = imperative.mujoco_solver.no_slip_tolerance;
    }
    if (mask.convex_collision_tolerance) {
        effective.mujoco_solver.convex_collision_tolerance =
                imperative.mujoco_solver.convex_collision_tolerance;
    }
    if (mask.impedance_ratio) {
        effective.mujoco_solver.impedance_ratio = imperative.mujoco_solver.impedance_ratio;
    }
    if (mask.enable_multiccd) {
        effective.mujoco_solver.enable_multiccd = imperative.mujoco_solver.enable_multiccd;
    }
    if (mask.disable_nativeccd) {
        effective.mujoco_solver.disable_nativeccd = imperative.mujoco_solver.disable_nativeccd;
    }
    if (mask.disable_gravity) {
        effective.mujoco_solver.disable_gravity = imperative.mujoco_solver.disable_gravity;
    }
    if (mask.enable_sleep) effective.mujoco_solver.enable_sleep = imperative.mujoco_solver.enable_sleep;
    if (mask.enable_contact_override) {
        effective.mujoco_solver.enable_contact_override = imperative.mujoco_solver.enable_contact_override;
    }
    if (mask.override_margin) {
        effective.mujoco_solver.override_margin = imperative.mujoco_solver.override_margin;
    }
    if (mask.override_solref) {
        effective.mujoco_solver.override_solref = imperative.mujoco_solver.override_solref;
    }
    if (mask.override_solimp) {
        effective.mujoco_solver.override_solimp = imperative.mujoco_solver.override_solimp;
    }
    if (mask.override_friction) {
        effective.mujoco_solver.override_friction = imperative.mujoco_solver.override_friction;
    }
    if (mask.memory_size_mb) {
        effective.mujoco_solver.memory_size_mb = imperative.mujoco_solver.memory_size_mb;
    }
    return effective;
}

struct PhysicsMaterialSnapshot {
    RealType sliding_friction{1.0};
    RealType torsional_friction{0.005};
    RealType rolling_friction{0.0001};
    RealType restitution{0.0};
    RealType contact_compliance{0.0};
    RealType contact_damping{1.0};
    std::string contact_friction_mode{"auto"};
    int contact_priority{0};
    std::vector<RealType> contact_impedance{0.9, 0.95, 0.001, 0.5, 2.0};
};

struct PhysicsShapeSnapshot {
    std::string name;
    std::string scene_path;
    std::uint64_t stable_id{0};
    PhysicsShapeType type{PhysicsShapeType::Unknown};
    bool convex{true};
    Affine3 global_transform{Affine3::Identity()};
    Vector3 box_size{Vector3::Ones()};
    RealType radius{0.0};
    RealType height{0.0};
    std::vector<Vector3> vertices;
    std::vector<std::uint32_t> indices;
    PhysicsMaterialSnapshot material;
    std::uint32_t collision_layer{1};
    std::uint32_t collision_mask{1};
    RealType contact_offset{0.0};
    RealType rest_offset{0.0};
    bool disabled{false};
};

struct PhysicsLinkSnapshot {
    std::string name;
    std::string scene_path;
    std::uint64_t stable_id{0};
    PhysicsLinkRole role{PhysicsLinkRole::Physical};
    PhysicsLinkRole authored_role{PhysicsLinkRole::Physical};
    bool has_inertial{false};
    Affine3 local_transform{Affine3::Identity()};
    Affine3 global_transform{Affine3::Identity()};
    RealType mass{0.0};
    Vector3 center_of_mass{Vector3::Zero()};
    Quaternion inertia_orientation{Quaternion::Identity()};
    Vector3 inertia_diagonal{Vector3::Zero()};
    Vector3 inertia_off_diagonal{Vector3::Zero()};
    RealType gravity_compensation{0.0};
    Vector3 initial_linear_velocity{Vector3::Zero()};
    Vector3 initial_angular_velocity{Vector3::Zero()};
    std::vector<PhysicsShapeSnapshot> collision_shapes;
};

struct PhysicsTactileSnapshot {
    std::vector<Vector3> gel_vertices;
    std::vector<std::uint32_t> gel_tetrahedra;
    std::vector<std::uint32_t> gel_surface_triangles;
    std::optional<TactileSensorParameters> parameters;
    std::optional<TactileOpticalData> optical_calibration;
    std::string attachment_link_path;
    Affine3 attachment_transform{Affine3::Identity()};
    std::uint32_t collision_layer{1};
    std::uint32_t collision_mask{0xffffffffU};
};

struct PhysicsSensorSnapshot {
    std::size_t scene_order{0};
    PhysicsSensorType type{PhysicsSensorType::Unknown};
    std::string name;
    std::string scene_path;
    std::uint64_t stable_id{0};
    std::string link_name;
    Affine3 global_transform{Affine3::Identity()};
    Affine3 local_transform{Affine3::Identity()};
    bool enabled{true};
    RealType sensor_period{0.0};
    RealType noise_stddev{0.0};
    bool has_noise_model{false};
    RealType noise_bias_mean{0.0};
    RealType noise_bias_stddev{0.0};
    RealType noise_random_walk_stddev{0.0};
    RealType noise_quantization_step{0.0};
    RealType noise_clip_min{-std::numeric_limits<RealType>::infinity()};
    RealType noise_clip_max{std::numeric_limits<RealType>::infinity()};
    std::uint32_t noise_seed_offset{0};
    bool visualize_debug{false};
    bool visible{true};
    RealType debug_marker_radius{0.0};
    RealType radius{0.0};
    RealType min_threshold{0.0};
    RealType max_threshold{0.0};
    std::vector<Vector3> sample_offsets;
    Vector3 ray_direction{0.0, 0.0, -1.0};
    bool ray_direction_world_space{true};
    RealType max_distance{3.0};
    RayReductionMode reduction_mode{RayReductionMode::None};
    RayPatternMode pattern_mode{RayPatternMode::Custom};
    Vector2 grid_size{1.0, 1.0};
    RealType grid_resolution{0.1};
    RayAlignmentMode ray_alignment{RayAlignmentMode::World};
    std::vector<std::string> channel_names;
    std::optional<PhysicsTactileSnapshot> tactile;
};

struct PhysicsJointSnapshot {
    std::string name;
    std::string scene_path;
    std::uint64_t stable_id{0};
    std::string parent_link;
    std::string child_link;
    // Authored names above are independent of the structural Scene hierarchy.
    std::string structural_parent_link_path;
    std::vector<std::string> structural_child_link_paths;
    Affine3 local_transform{Affine3::Identity()};
    Affine3 global_transform{Affine3::Identity()};
    Vector3 axis{Vector3::UnitX()};
    RealType lower_limit{0.0};
    RealType upper_limit{0.0};
    RealType effort_limit{0.0};
    RealType velocity_limit{0.0};
    RealType damping{0.0};
    RealType armature{0.0};
    RealType friction_loss{0.0};
    RealType limit_stiffness{0.0};
    RealType limit_damping{0.0};
    RealType limit_compliance{0.0};
    RealType limit_damping_ratio{1.0};
    std::vector<RealType> limit_impedance{0.9, 0.95, 0.001, 0.5, 2.0};
    JointActuatorModel actuator_model;
    RealType joint_position{0.0};
    RealType joint_reference_position{0.0};
    RealType initial_position{0.0};
    bool has_authored_initial_position{false};
    RealType initial_velocity{0.0};
    int drive_mode{0};
    RealType drive_stiffness{0.0};
    RealType drive_damping{0.0};
    RealType control_lower_limit{0.0};
    RealType control_upper_limit{0.0};
    RealType force_lower_limit{0.0};
    RealType force_upper_limit{0.0};
    std::vector<RealType> gear{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    bool affine_actuator_enabled{false};
    RealType affine_actuator_control_gain{0.0};
    RealType affine_actuator_force_offset{0.0};
    RealType affine_actuator_position_gain{0.0};
    RealType affine_actuator_velocity_gain{0.0};
    RealType affine_actuator_inherit_range{0.0};
    std::string mimic_joint;
    RealType mimic_multiplier{1.0};
    RealType mimic_offset{0.0};
    RealType mimic_stiffness{0.0};
    RealType mimic_damping{0.0};
    RealType mimic_compliance{0.0};
    RealType mimic_damping_ratio{1.0};
    std::vector<RealType> mimic_impedance{0.9, 0.95, 0.001, 0.5, 2.0};
    int joint_type{0};
};

struct PhysicsAttachmentPadSnapshot {
    std::string name;
    std::string scene_path;
    std::uint64_t stable_id{0};
    std::string robot_name;
    std::string link_name;
    Affine3 local_transform{Affine3::Identity()};
    Affine3 global_transform{Affine3::Identity()};
    bool enabled{true};
    AttachmentPadMechanism mechanism{AttachmentPadMechanism::Vacuum};
    DynamicAttachmentType constraint_type{DynamicAttachmentType::Weld};
    Vector3d pad_normal{0.0, 0.0, 1.0};
    double pad_radius{0.025};
    std::vector<Vector3d> contact_point_offsets{Vector3d::Zero()};
    double engagement_distance{0.015};
    double max_alignment_angle_deg{25.0};
    std::uint32_t min_engaged_points{1};
    double max_normal_tension_n{80.0};
    double max_tangential_shear_n{40.0};
    double max_peel_moment_nm{4.0};
    double max_twist_moment_nm{4.0};
    double overload_break_time_s{0.05};
    DynamicAttachmentCompliance compliance;
    bool visualize_debug{true};

    // Appended at tail to preserve legacy C++ positional aggregate initialization order.
    double max_total_force_n{0.0};
    double max_total_torque_nm{0.0};
};

struct PhysicsRobotSnapshot {
    std::string name;
    std::string scene_path;
    std::uint64_t stable_id{0};
    bool standalone_rigid_body{false};
    Affine3 global_transform{Affine3::Identity()};
    std::vector<PhysicsLinkSnapshot> links;
    std::vector<PhysicsJointSnapshot> joints;
    std::vector<PhysicsSensorSnapshot> sensors;
    std::vector<PhysicsAttachmentPadSnapshot> attachment_pads;
    std::vector<std::array<std::string, 2>> collision_exclusions;
};

struct PhysicsDeformableSnapshot {
    std::string name;
    std::string scene_path;
    std::uint64_t stable_id{0};
    Affine3 global_transform{Affine3::Identity()};
    std::vector<Vector3> vertices;
    std::vector<std::uint32_t> tetrahedra;
    std::vector<std::uint32_t> surface_triangles;
    int model{0};
    RealType density{1000.0};
    RealType young_modulus{100000.0};
    RealType poisson_ratio{0.45};
    RealType damping{0.0};
    RealType thickness{0.001};
    RealType bending_stiffness{0.001};
    PhysicsMaterialSnapshot material;
    bool kinematic{false};
    std::uint32_t collision_layer{1};
    std::uint32_t collision_mask{0xffffffffU};
    bool self_collision_enabled{false};
};

struct PhysicsCouplingSnapshot {
    std::string name;
    std::string scene_path;
    std::uint64_t stable_id{0};
    bool enabled{true};
    std::string rigid_link_path;
    int mode{0};
    RealType force_scale{1.0};
    RealType torque_scale{1.0};
};

struct PhysicsDeformableAttachmentSnapshot {
    std::string scene_path;
    std::uint64_t stable_id{0};
    bool enabled{true};
    std::string deformable_body_path;
    std::string rigid_link_path;
    std::vector<std::uint32_t> vertex_indices;
    RealType strength_rate{100.0};
};

struct PhysicsTerrainBoxSnapshot {
    Affine3 global_transform{Affine3::Identity()};
    Vector3 size{Vector3::Ones()};
    Vector2 xy_min{Vector2::Zero()};
    Vector2 xy_max{Vector2::Zero()};
    bool has_xy_bounds{false};
};

struct PhysicsTerrainHeightFieldSnapshot {
    Affine3 global_transform{Affine3::Identity()};
    Vector2 size{1.0, 1.0};
    int rows{0};
    int cols{0};
    std::vector<RealType> heights;
    std::vector<RealType> normalized_elevation;
    RealType base_thickness{0.1};
    RealType z_offset{0.0};
    Vector2 xy_min{Vector2::Zero()};
    Vector2 xy_max{Vector2::Zero()};
    bool has_xy_bounds{false};
};

struct PhysicsTerrainMeshPatchSnapshot {
    Affine3 global_transform{Affine3::Identity()};
    std::vector<Vector3> vertices;
    std::vector<std::uint32_t> indices;
    Color color{1.0f, 1.0f, 1.0f, 1.0f};
    Vector2 xy_min{Vector2::Zero()};
    Vector2 xy_max{Vector2::Zero()};
    bool has_xy_bounds{false};
};

struct PhysicsTerrainSnapshot {
    std::string name;
    std::string scene_path;
    std::uint64_t stable_id{0};
    Color surface_color{0.48f, 0.56f, 0.50f, 1.0f};
    PhysicsMaterialSnapshot material;
    std::uint32_t collision_layer{1};
    std::uint32_t collision_mask{1};
    RealType contact_offset{0.0};
    RealType rest_offset{0.0};
    std::vector<PhysicsTerrainBoxSnapshot> boxes;
    std::vector<PhysicsTerrainHeightFieldSnapshot> heightfields;
    std::vector<PhysicsTerrainMeshPatchSnapshot> mesh_patches;
    std::vector<Vector3> spawn_origins;
};

struct PhysicsSettingsSnapshot {
    std::string name;
    std::string scene_path;
    bool enabled{true};
    PhysicsWorldSettings settings;
};

struct PhysicsSceneSnapshot {
    std::string scene_name;
    std::vector<PhysicsRobotSnapshot> robots;
    std::vector<PhysicsTerrainSnapshot> terrains;
    std::vector<PhysicsShapeSnapshot> loose_collision_shapes;
    std::vector<PhysicsSensorSnapshot> loose_sensors;
    std::vector<PhysicsAttachmentPadSnapshot> loose_attachment_pads;
    std::vector<PhysicsDeformableSnapshot> deformables;
    std::vector<PhysicsCouplingSnapshot> couplings;
    std::vector<PhysicsDeformableAttachmentSnapshot> deformable_attachments;
    std::vector<PhysicsSettingsSnapshot> physics_settings;
    std::optional<PhysicsWorldSettings> authored_world_settings;
    std::string authored_world_settings_path;
    std::size_t total_link_count{0};
    std::size_t total_joint_count{0};
    std::size_t total_collision_shape_count{0};
    std::size_t total_sensor_count{0};
    std::size_t total_attachment_pad_count{0};
    std::size_t total_terrain_count{0};
    std::size_t total_deformable_count{0};
    std::size_t total_coupling_count{0};
    std::size_t required_dynamic_weld_slots{0};
    std::size_t required_dynamic_connect_slots{0};
};

inline bool ResolveDynamicAttachmentPoolCapacity(const PhysicsSceneSnapshot& snapshot,
                                                 const PhysicsWorldSettings& settings,
                                                 DynamicAttachmentPoolCapacity* out_capacity,
                                                 std::string* out_error = nullptr) {
    std::size_t declared_weld = 0;
    std::size_t declared_connect = 0;
    for (const PhysicsRobotSnapshot& robot : snapshot.robots) {
        for (const PhysicsAttachmentPadSnapshot& pad : robot.attachment_pads) {
            if (!pad.enabled) {
                continue;
            }
            if (pad.constraint_type == DynamicAttachmentType::Connect) {
                ++declared_connect;
            } else {
                ++declared_weld;
            }
        }
    }
    const std::size_t req_weld = std::max(snapshot.required_dynamic_weld_slots, declared_weld);
    const std::size_t req_connect =
            std::max(snapshot.required_dynamic_connect_slots, declared_connect);
    const auto& pool = settings.dynamic_attachment_pool;
    DynamicAttachmentPoolCapacity resolved{};
    switch (pool.mode) {
        case DynamicAttachmentPoolMode::Auto:
            resolved.weld_slots = req_weld;
            resolved.connect_slots = req_connect;
            break;
        case DynamicAttachmentPoolMode::Disabled:
            if (req_weld > 0 || req_connect > 0) {
                if (out_error) {
                    *out_error = "Dynamic attachment pool is explicitly disabled, but the scene requires " +
                                 std::to_string(req_weld) + " Weld and " +
                                 std::to_string(req_connect) + " Connect slot(s).";
                }
                return false;
            }
            resolved = {0, 0};
            break;
        case DynamicAttachmentPoolMode::Explicit:
            if (pool.weld_slot_capacity < req_weld || pool.connect_slot_capacity < req_connect) {
                if (out_error) {
                    *out_error = "Explicit dynamic attachment pool capacity (weld=" +
                                 std::to_string(pool.weld_slot_capacity) + ", connect=" +
                                 std::to_string(pool.connect_slot_capacity) +
                                 ") is smaller than scene-declared requirement (weld=" +
                                 std::to_string(req_weld) + ", connect=" +
                                 std::to_string(req_connect) + ").";
                }
                return false;
            }
            resolved.weld_slots = pool.weld_slot_capacity;
            resolved.connect_slots = pool.connect_slot_capacity;
            break;
    }
    if (out_capacity) *out_capacity = resolved;
    if (out_error) out_error->clear();
    return true;
}

inline std::uint64_t AllocateDynamicAttachmentGeneration() noexcept {
    static std::atomic<std::uint64_t> counter{1};
    return counter.fetch_add(1, std::memory_order_relaxed);
}

inline constexpr std::size_t kInvalidPhysicsTopologyIndex =
        std::numeric_limits<std::size_t>::max();

struct PhysicsLinkTopology {
    std::size_t index{kInvalidPhysicsTopologyIndex};
    std::size_t scene_index{kInvalidPhysicsTopologyIndex};
    std::string name;
    PhysicsLinkRole role{PhysicsLinkRole::Physical};
    std::vector<std::size_t> incoming_joint_indices;
    std::vector<std::size_t> outgoing_joint_indices;
};

struct PhysicsJointTopology {
    std::size_t index{kInvalidPhysicsTopologyIndex};
    std::size_t scene_index{kInvalidPhysicsTopologyIndex};
    std::string name;
    int joint_type{0};
    std::string parent_link;
    std::string child_link;
    std::size_t parent_link_index{kInvalidPhysicsTopologyIndex};
    std::size_t child_link_index{kInvalidPhysicsTopologyIndex};
};

struct PhysicsRobotTopology {
    std::size_t index{kInvalidPhysicsTopologyIndex};
    std::string name;
    std::vector<PhysicsLinkTopology> links;
    std::vector<PhysicsJointTopology> joints;
};

// PhysicsWorld exposes this value through a const reference. It is rebuilt only
// when a new authored snapshot is built, while PhysicsSceneState remains mutable.
struct PhysicsSceneTopology {
    std::vector<PhysicsRobotTopology> robots;
    std::size_t total_link_count{0};
    std::size_t total_joint_count{0};
};

struct PhysicsArtifactControlTopology {
    std::int32_t index{-1};
    std::string name;
    std::string joint;
    std::string mode;
    std::string robot;
};

struct PhysicsArtifactRobotTopology {
    std::string name;
    std::string runtime_prefix;
    std::vector<std::string> body_names;
    std::vector<std::string> joint_names;
    std::vector<std::int32_t> control_indices;
};

struct PhysicsSceneArtifact {
    std::uint32_t schema_version{0};
    PhysicsBackendType backend{PhysicsBackendType::Null};
    std::string producer;
    std::string format;
    std::string content;
    std::string content_digest;
    std::string producer_version;
    std::string backend_version;
    std::size_t nq{0};
    std::size_t nv{0};
    std::size_t nu{0};
    std::size_t nbody{0};
    std::size_t njoint{0};
    std::size_t ngeom{0};
    std::size_t nsensor{0};
    std::size_t nhfield{0};
    std::size_t dynamic_weld_slot_count{0};
    std::size_t dynamic_connect_slot_count{0};
    std::vector<std::string> robot_names;
    std::vector<std::string> robot_prefixes;
    std::vector<PhysicsArtifactRobotTopology> robots;
    std::vector<PhysicsArtifactControlTopology> controls;
    std::vector<std::int32_t> terrain_geom_groups;
};

struct PhysicsContactShapeGroup {
    std::string name;
    std::vector<std::string> shape_names;
    RealType force_threshold{0.0};
};

struct PhysicsRobotBatchStepRequest {
    std::string robot_name;
    std::string base_link;
    std::vector<std::string> joint_names;
    std::vector<std::string> link_names;
    std::vector<std::string> sensor_names;
    std::vector<RealType> target_positions;
    std::vector<RealType> joint_position_stiffness;
    std::vector<RealType> joint_velocity_damping;
    std::vector<std::string> override_link_names;
    std::vector<RealType> link_mass_delta;
    std::vector<RealType> link_center_of_mass_offset;
    std::vector<std::string> override_shape_names;
    std::vector<RealType> shape_friction;
    std::vector<std::uint8_t> shape_friction_enabled;
    std::string external_wrench_link;
    std::vector<RealType> external_force;
    std::vector<RealType> external_torque;
    RealType ground_contact_force_threshold{0.0};
    RealType self_contact_force_threshold{0.0};
    std::vector<PhysicsContactShapeGroup> contact_shape_groups;
    bool collect_contact_history{false};
    std::uint64_t ticks{1};
    std::size_t worker_count{0};
    bool kinematic_readback{false};
};

struct PhysicsRobotBatchStepResult {
    std::string robot_name;
    std::string base_link;
    std::vector<std::string> joint_names;
    std::vector<std::string> link_names;
    std::vector<std::string> sensor_names;
    std::vector<std::string> shape_names;
    std::vector<std::string> shape_paths;
    std::vector<std::uint64_t> shape_stable_ids;
    std::size_t environment_count{0};
    std::size_t max_sensor_values{0};
    std::size_t max_sensor_hits{0};
    std::size_t max_contact_count{0};
    std::vector<RealType> base_position;
    std::vector<RealType> base_quaternion;
    std::vector<RealType> base_linear_velocity;
    std::vector<RealType> base_angular_velocity;
    std::vector<RealType> joint_position;
    std::vector<RealType> joint_velocity;
    std::vector<RealType> joint_acceleration;
    std::vector<RealType> joint_effort;
    std::vector<RealType> joint_target_position;
    std::vector<RealType> joint_target_velocity;
    std::vector<RealType> joint_target_effort;
    std::vector<RealType> joint_lower_limit;
    std::vector<RealType> joint_upper_limit;
    std::vector<RealType> link_position;
    std::vector<RealType> link_quaternion;
    std::vector<RealType> link_linear_velocity;
    std::vector<RealType> link_angular_velocity;
    std::vector<std::int32_t> sensor_value_count;
    std::vector<std::int32_t> sensor_hit_count;
    std::vector<RealType> sensor_position;
    std::vector<RealType> sensor_quaternion;
    std::vector<RealType> sensor_linear_velocity;
    std::vector<RealType> sensor_values;
    std::vector<std::uint8_t> sensor_hit;
    std::vector<RealType> sensor_hit_origin;
    std::vector<RealType> sensor_hit_point;
    std::vector<RealType> sensor_hit_normal;
    std::vector<RealType> sensor_hit_distance;
    std::vector<std::int32_t> contact_count;
    std::vector<std::int32_t> contact_link_index;
    std::vector<std::int32_t> contact_shape_index;
    std::vector<RealType> contact_position;
    std::vector<RealType> contact_normal;
    std::vector<RealType> contact_force;
    std::vector<RealType> contact_tangent_force;
    std::vector<RealType> contact_torque;
    std::vector<RealType> contact_normal_force;
    std::vector<RealType> contact_normal_impulse;
    std::vector<RealType> contact_distance;
    std::vector<std::int32_t> link_contact_tick_count;
    std::vector<std::int32_t> shape_contact_tick_count;
    std::vector<std::string> contact_shape_group_names;
    std::vector<std::int32_t> contact_shape_group_tick_count;
    std::size_t contact_history_tick_count{0};
    std::vector<std::uint8_t> contact_shape_group_history;
    std::vector<std::int32_t> self_contact_tick_count;
};

struct PhysicsJointState {
    std::string robot_name;
    std::string joint_name;
    int joint_type{0};
    RealType position{0.0};
    RealType velocity{0.0};
    RealType effort{0.0};
    PhysicsJointControlMode control_mode{PhysicsJointControlMode::Passive};
    RealType target_position{0.0};
    RealType target_velocity{0.0};
    RealType target_effort{0.0};
    bool compensate_bias{false};
    std::optional<JointControllerGains> joint_gains_override;
    RealType commanded_target{0.0};
    RealType applied_target{0.0};
    RealType tracking_error{0.0};
    RealType applied_effort{0.0};
    bool command_delayed{false};
    bool command_deadband_applied{false};
    bool command_rate_limited{false};
    bool effort_saturated{false};
};

struct PhysicsLinkState {
    std::string robot_name;
    std::string link_name;
    PhysicsLinkRole role{PhysicsLinkRole::Physical};
    Affine3 global_transform{Affine3::Identity()};
    Vector3 linear_velocity{Vector3::Zero()}; // World frame.
    Vector3 angular_velocity{Vector3::Zero()}; // World frame.
};

struct PhysicsContactState {
    std::string robot_name;
    std::string link_name;
    std::string other_robot_name;
    std::string other_link_name;
    std::string shape_name;
    std::string shape_path;
    std::uint64_t shape_stable_id{0};
    std::string other_shape_name;
    std::string other_shape_path;
    std::uint64_t other_shape_stable_id{0};
    Vector3 position{Vector3::Zero()};
    Vector3 normal{Vector3::UnitZ()};
    Vector3 force{Vector3::Zero()};
    Vector3 tangent_force{Vector3::Zero()};
    Vector3 torque{Vector3::Zero()};
    RealType normal_force{0.0};
    RealType normal_impulse{0.0};
    RealType distance{0.0};
};

struct PhysicsRaycastQuery {
    Vector3 origin{Vector3::Zero()};
    Vector3 direction{0.0, 0.0, -1.0};
    RealType max_distance{1.0};
};

struct PhysicsRaycastHit {
    bool hit{false};
    Vector3 origin{Vector3::Zero()};
    Vector3 point{Vector3::Zero()};
    Vector3 normal{Vector3::UnitZ()};
    RealType distance{0.0};
    std::string terrain_name;
};

struct PhysicsSensorRaycastHit {
    bool hit{false};
    Vector3 origin{Vector3::Zero()};
    Vector3 point{Vector3::Zero()};
    Vector3 normal{Vector3::UnitZ()};
    RealType distance{0.0};
    std::string terrain_name;
};

enum class PhysicsSensorTimingDomain : std::uint8_t {
    // All channels represent instantaneous state at `state_time_s` (e.g. RayCast, AngularMomentum).
    CurrentState = 0,
    // All channels represent completed-step interval dynamics over
    // `[dynamics_interval_start_time_s, dynamics_interval_end_time_s]` (or instantaneous
    // forward `[t, t]` immediately after Build/Reset/state-teleport), e.g. ContactSensor3D.
    CompletedStepInterval = 1,
    // Kinematic channels (`orientation`, `angular_velocity`, `linear_velocity`) represent
    // instantaneous state at `state_time_s`, while dynamics/acceleration channels
    // (`linear_acceleration`) represent completed-step dynamics over
    // `[dynamics_interval_start_time_s, dynamics_interval_end_time_s]` (or `[t, t]` on
    // instantaneous forward), e.g. IMUSensor3D.
    MixedStateAndStepDynamics = 2,
};

struct PhysicsSensorState {
    std::string robot_name;
    std::string link_name;
    std::string sensor_name;
    PhysicsSensorType type{PhysicsSensorType::Unknown};
    bool enabled{true};
    bool visualize_debug{false};
    bool visible{true};
    RealType debug_marker_radius{0.0};
    Affine3 global_transform{Affine3::Identity()};
    std::vector<RealType> values;
    std::vector<RealType> noise_bias;
    std::vector<RealType> noise_random_walk;
    std::vector<PhysicsSensorRaycastHit> hits;
    std::vector<std::string> channel_names;
    RealType timestamp{0.0};
    std::uint64_t sample_count{0};
    // Canonical sampling and physical measurement timing contract (appended at tail).
    std::uint64_t sample_tick{0};
    RealType sample_time_s{0.0};
    bool valid{false};
    PhysicsSensorTimingDomain timing_domain{PhysicsSensorTimingDomain::CurrentState};
    RealType state_time_s{0.0};
    RealType dynamics_interval_start_time_s{0.0};
    RealType dynamics_interval_end_time_s{0.0};
};

struct PhysicsExternalForce {
    std::string robot_name;
    std::string link_name;
    Vector3 point{Vector3::Zero()};
    Vector3 local_point{Vector3::Zero()};
    Vector3 target_point{Vector3::Zero()};
    Vector3 force{Vector3::Zero()};
    bool use_spring{false};
};

struct PhysicsDeformableExternalForces {
    std::uint64_t stable_id{0};
    std::vector<Vector3> forces;
};

struct PhysicsEnvironmentRobotResetState {
    std::size_t environment_index{0};
    std::string robot_name;
    std::string base_link_name;
    Vector3 base_position{Vector3::Zero()};
    Quaternion base_orientation{Quaternion::Identity()};
    Vector3 base_linear_velocity{Vector3::Zero()}; // World frame.
    Vector3 base_angular_velocity{Vector3::Zero()}; // World frame.
    std::vector<std::string> joint_names;
    std::vector<RealType> joint_positions;
    std::vector<RealType> joint_velocities;
    std::vector<RealType> joint_position_targets;
};

struct PhysicsRobotState {
    std::string name;
    std::vector<PhysicsLinkState> links;
    std::vector<PhysicsJointState> joints;
    std::vector<PhysicsSensorState> sensors;
};

struct PhysicsDeformableState {
    std::uint64_t stable_id{0};
    std::vector<Vector3> local_vertices;
    std::vector<Vector3> local_velocities;
    std::vector<Vector3> contact_forces_world;
};

struct PhysicsSceneState {
    std::vector<PhysicsRobotState> robots;
    std::vector<PhysicsDeformableState> deformables;
    std::vector<PhysicsContactState> contacts;
    std::vector<PhysicsSensorState> loose_sensors;
    std::vector<DynamicAttachmentState> dynamic_attachments;
    std::vector<AttachmentPadState> attachment_pads;
    std::size_t total_link_count{0};
    std::size_t total_joint_count{0};
    std::size_t total_sensor_count{0};
    std::size_t total_deformable_count{0};
    // Canonical physics clock and dynamics measurement interval (appended at tail):
    // - `physics_tick` and `simulation_time_s` identify the current state observation time t_curr.
    // - When `has_step_interval` is true, completed-step dynamics quantities (contacts,
    //   normal_impulse, attachment pad wrenches, joint efforts, ContactSensor3D, and
    //   IMUSensor3D linear_acceleration) correspond to the last integrated interval
    //   `[dynamics_interval_start_time_s, dynamics_interval_end_time_s]`.
    // - When `has_step_interval` is false (immediately after Build/Reset/state-teleport),
    //   all state and dynamics quantities come from instantaneous forward evaluation at `[t, t]`.
    std::uint64_t physics_tick{0};
    RealType simulation_time_s{0.0};
    bool has_step_interval{false};
    RealType dynamics_interval_start_time_s{0.0};
    RealType dynamics_interval_end_time_s{0.0};
};

struct PhysicsGeneralizedLinkPose {
    std::size_t robot_index{0};
    std::size_t link_index{0};
    std::array<double, 3> position_m{0.0, 0.0, 0.0};
    std::array<double, 4> quaternion_wxyz{1.0, 0.0, 0.0, 0.0};
};

// Backend-neutral double-precision snapshot of generalized coordinates,
// internal solver/actuation buffers, and body world poses.
struct PhysicsGeneralizedState {
    double sim_time_s{0.0};
    std::vector<double> qpos0;
    std::vector<double> qpos;
    std::vector<double> qvel;
    std::vector<double> ctrl;
    std::vector<double> act;
    std::vector<double> qacc;
    std::vector<double> qacc_warmstart;
    std::vector<double> qfrc_applied;
    std::vector<double> xfrc_applied;
    std::vector<double> mocap_pos;
    std::vector<double> mocap_quat;
    std::vector<std::uint8_t> dynamic_eq_active;
    std::vector<PhysicsGeneralizedLinkPose> link_world_poses;
};

struct PhysicsDynamicAttachmentCheckpointSlot {
    bool active{false};
    bool pending_first_step{false};
    DynamicAttachmentType type{DynamicAttachmentType::Weld};
    int body_a_id{-1};
    int body_b_id{-1};
    std::string attachment_id;
    DynamicAttachmentBodyRef body_a;
    DynamicAttachmentBodyRef body_b;
    double attached_at_time_s{0.0};
    DynamicAttachmentCompliance compliance;
};

struct PhysicsAttachmentPadCheckpointEntry {
    bool attached{false};
    std::uint32_t slot{DynamicAttachmentHandle::kInvalidSlot};
    DynamicAttachmentBodyRef attached_body;
    double attached_at_time_s{0.0};
    bool has_measured_pad_frame{false};
    Vector3d last_pad_origin_world{Vector3d::Zero()};
    Eigen::Matrix3d last_pad_rotation_world{Eigen::Matrix3d::Identity()};
    AttachmentPadWrench wrench;
    AttachmentPadOverloadState overload;
};

class GOBOT_EXPORT PhysicsRuntimeCheckpoint : public RefCounted {
    GOBCLASS(PhysicsRuntimeCheckpoint, RefCounted)

public:
    std::uint32_t GetSchemaVersion() const { return schema_version_; }
    PhysicsBackendType GetBackendType() const { return backend_; }
    const std::string& GetArtifactDigest() const { return artifact_digest_; }
    std::size_t GetEnvironmentCount() const { return environment_count_; }
    RealType GetFixedTimeStep() const { return fixed_time_step_; }
    bool HasEnvironmentSimTime(std::size_t environment_index = 0) const {
        return environment_index < environment_sim_times_s_.size();
    }
    double GetEnvironmentSimTime(std::size_t environment_index = 0) const {
        return environment_index < environment_sim_times_s_.size()
                       ? environment_sim_times_s_[environment_index]
                       : std::numeric_limits<double>::quiet_NaN();
    }

private:
    friend class PhysicsWorld;
    friend class MuJoCoPhysicsWorld;

    std::uint32_t schema_version_{2};
    PhysicsBackendType backend_{PhysicsBackendType::Null};
    std::string artifact_digest_;
    std::size_t environment_count_{0};
    RealType fixed_time_step_{0.0};
    std::vector<PhysicsSceneState> scene_states_;
    std::vector<PhysicsExternalForce> external_forces_;
    std::vector<std::vector<PhysicsExternalForce>> env_external_forces_;
    std::vector<PhysicsDeformableExternalForces> deformable_external_forces_;
    std::vector<std::vector<double>> backend_states_;
    std::vector<std::vector<std::uint8_t>> backend_state_blobs_;
    std::vector<JointControllerRuntimeState> controller_states_;
    std::vector<std::vector<PhysicsDynamicAttachmentCheckpointSlot>> dynamic_attachment_slots_;
    std::vector<std::vector<PhysicsAttachmentPadCheckpointEntry>> attachment_pad_states_;
    std::vector<double> environment_sim_times_s_;
};

} // namespace gobot
