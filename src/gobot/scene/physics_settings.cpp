/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/physics_settings.hpp"

#include <cmath>

#include "gobot/core/constraint_impedance.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/log.hpp"

namespace gobot {
namespace {

const std::vector<RealType>& DefaultOverrideSolref() {
    static const std::vector<RealType> kDefault{
            static_cast<RealType>(0.02),
            static_cast<RealType>(1.0)};
    return kDefault;
}

const std::vector<RealType>& DefaultOverrideSolimp() {
    static const std::vector<RealType> kDefault{
            static_cast<RealType>(0.9),
            static_cast<RealType>(0.95),
            static_cast<RealType>(0.001),
            static_cast<RealType>(0.5),
            static_cast<RealType>(2.0)};
    return kDefault;
}

const std::vector<RealType>& DefaultOverrideFriction() {
    static const std::vector<RealType> kDefault{
            static_cast<RealType>(1.0),
            static_cast<RealType>(1.0),
            static_cast<RealType>(0.005),
            static_cast<RealType>(0.0001),
            static_cast<RealType>(0.0001)};
    return kDefault;
}

bool IsValidSolref(const std::vector<RealType>& solref) {
    return solref.size() == 2 &&
           std::isfinite(solref[0]) &&
           std::isfinite(solref[1]);
}

bool IsValidOverrideFriction(const std::vector<RealType>& friction) {
    if (friction.size() != 5) {
        return false;
    }
    for (RealType v : friction) {
        if (!std::isfinite(v) || v < static_cast<RealType>(0.0)) {
            return false;
        }
    }
    return true;
}

} // namespace

void PhysicsSettings::SetEnabled(bool enabled) { enabled_ = enabled; }
bool PhysicsSettings::IsEnabled() const { return enabled_; }

void PhysicsSettings::SetGravity(const Vector3& gravity) {
    if (!gravity.allFinite()) {
        LOG_ERROR("PhysicsSettings gravity must be finite.");
        return;
    }
    gravity_ = gravity;
}
const Vector3& PhysicsSettings::GetGravity() const { return gravity_; }

void PhysicsSettings::SetFixedTimeStep(RealType fixed_time_step) {
    if (!std::isfinite(fixed_time_step) || fixed_time_step <= static_cast<RealType>(0.0)) {
        LOG_ERROR("PhysicsSettings fixed_time_step must be finite and greater than zero.");
        return;
    }
    fixed_time_step_ = fixed_time_step;
}
RealType PhysicsSettings::GetFixedTimeStep() const { return fixed_time_step_; }

void PhysicsSettings::SetSolver(PhysicsSolverType solver) { solver_ = solver; }
PhysicsSolverType PhysicsSettings::GetSolver() const { return solver_; }

void PhysicsSettings::SetIntegrator(PhysicsIntegratorType integrator) { integrator_ = integrator; }
PhysicsIntegratorType PhysicsSettings::GetIntegrator() const { return integrator_; }

void PhysicsSettings::SetCone(PhysicsFrictionConeType cone) { cone_ = cone; }
PhysicsFrictionConeType PhysicsSettings::GetCone() const { return cone_; }

void PhysicsSettings::SetJacobian(PhysicsJacobianType jacobian) { jacobian_ = jacobian; }
PhysicsJacobianType PhysicsSettings::GetJacobian() const { return jacobian_; }

void PhysicsSettings::SetIterations(int iterations) {
    if (iterations < 0) {
        LOG_ERROR("PhysicsSettings iterations must be non-negative.");
        return;
    }
    iterations_ = iterations;
}
int PhysicsSettings::GetIterations() const { return iterations_; }

void PhysicsSettings::SetLineSearchIterations(int iterations) {
    if (iterations < 0) {
        LOG_ERROR("PhysicsSettings line_search_iterations must be non-negative.");
        return;
    }
    line_search_iterations_ = iterations;
}
int PhysicsSettings::GetLineSearchIterations() const { return line_search_iterations_; }

void PhysicsSettings::SetNoSlipIterations(int iterations) {
    if (iterations < 0) {
        LOG_ERROR("PhysicsSettings no_slip_iterations must be non-negative.");
        return;
    }
    no_slip_iterations_ = iterations;
}
int PhysicsSettings::GetNoSlipIterations() const { return no_slip_iterations_; }

void PhysicsSettings::SetConvexCollisionIterations(int iterations) {
    if (iterations < 0) {
        LOG_ERROR("PhysicsSettings convex_collision_iterations must be non-negative.");
        return;
    }
    convex_collision_iterations_ = iterations;
}
int PhysicsSettings::GetConvexCollisionIterations() const { return convex_collision_iterations_; }

void PhysicsSettings::SetTolerance(RealType tolerance) {
    if (!std::isfinite(tolerance) || tolerance < static_cast<RealType>(0.0)) {
        LOG_ERROR("PhysicsSettings tolerance must be finite and non-negative.");
        return;
    }
    tolerance_ = tolerance;
}
RealType PhysicsSettings::GetTolerance() const { return tolerance_; }

void PhysicsSettings::SetLineSearchTolerance(RealType tolerance) {
    if (!std::isfinite(tolerance) || tolerance < static_cast<RealType>(0.0)) {
        LOG_ERROR("PhysicsSettings line_search_tolerance must be finite and non-negative.");
        return;
    }
    line_search_tolerance_ = tolerance;
}
RealType PhysicsSettings::GetLineSearchTolerance() const { return line_search_tolerance_; }

void PhysicsSettings::SetNoSlipTolerance(RealType tolerance) {
    if (!std::isfinite(tolerance) || tolerance < static_cast<RealType>(0.0)) {
        LOG_ERROR("PhysicsSettings no_slip_tolerance must be finite and non-negative.");
        return;
    }
    no_slip_tolerance_ = tolerance;
}
RealType PhysicsSettings::GetNoSlipTolerance() const { return no_slip_tolerance_; }

void PhysicsSettings::SetConvexCollisionTolerance(RealType tolerance) {
    if (!std::isfinite(tolerance) || tolerance < static_cast<RealType>(0.0)) {
        LOG_ERROR("PhysicsSettings convex_collision_tolerance must be finite and non-negative.");
        return;
    }
    convex_collision_tolerance_ = tolerance;
}
RealType PhysicsSettings::GetConvexCollisionTolerance() const { return convex_collision_tolerance_; }

void PhysicsSettings::SetImpedanceRatio(RealType impedance_ratio) {
    if (!std::isfinite(impedance_ratio) || impedance_ratio <= static_cast<RealType>(0.0)) {
        LOG_ERROR("PhysicsSettings impedance_ratio must be finite and greater than zero.");
        return;
    }
    impedance_ratio_ = impedance_ratio;
}
RealType PhysicsSettings::GetImpedanceRatio() const { return impedance_ratio_; }

void PhysicsSettings::SetEnableMultiCcd(bool enabled) { enable_multiccd_ = enabled; }
bool PhysicsSettings::GetEnableMultiCcd() const { return enable_multiccd_; }

void PhysicsSettings::SetDisableNativeCcd(bool disabled) { disable_nativeccd_ = disabled; }
bool PhysicsSettings::GetDisableNativeCcd() const { return disable_nativeccd_; }

void PhysicsSettings::SetDisableGravity(bool disabled) { disable_gravity_ = disabled; }
bool PhysicsSettings::GetDisableGravity() const { return disable_gravity_; }

void PhysicsSettings::SetEnableSleep(bool enabled) { enable_sleep_ = enabled; }
bool PhysicsSettings::GetEnableSleep() const { return enable_sleep_; }

void PhysicsSettings::SetEnableContactOverride(bool enabled) { enable_contact_override_ = enabled; }
bool PhysicsSettings::GetEnableContactOverride() const { return enable_contact_override_; }

void PhysicsSettings::SetOverrideMargin(RealType margin) {
    if (!std::isfinite(margin)) {
        LOG_ERROR("PhysicsSettings override_margin must be finite.");
        return;
    }
    override_margin_ = margin;
}
RealType PhysicsSettings::GetOverrideMargin() const { return override_margin_; }

void PhysicsSettings::SetOverrideSolref(const std::vector<RealType>& solref) {
    if (!IsValidSolref(solref)) {
        LOG_ERROR("PhysicsSettings override_solref must contain 2 finite values.");
        return;
    }
    override_solref_ = solref;
}
const std::vector<RealType>& PhysicsSettings::GetOverrideSolref() const { return override_solref_; }

void PhysicsSettings::SetOverrideSolimp(const std::vector<RealType>& solimp) {
    if (!IsValidConstraintImpedance(solimp)) {
        LOG_ERROR("PhysicsSettings override_solimp must be a valid 5-element impedance curve.");
        return;
    }
    override_solimp_ = solimp;
}
const std::vector<RealType>& PhysicsSettings::GetOverrideSolimp() const { return override_solimp_; }

void PhysicsSettings::SetOverrideFriction(const std::vector<RealType>& friction) {
    if (!IsValidOverrideFriction(friction)) {
        LOG_ERROR("PhysicsSettings override_friction must contain 5 finite non-negative values.");
        return;
    }
    override_friction_ = friction;
}
const std::vector<RealType>& PhysicsSettings::GetOverrideFriction() const { return override_friction_; }

void PhysicsSettings::SetMemorySizeMb(int memory_size_mb) {
    if (memory_size_mb < 0) {
        LOG_ERROR("PhysicsSettings memory_size_mb must be non-negative.");
        return;
    }
    memory_size_mb_ = memory_size_mb;
}
int PhysicsSettings::GetMemorySizeMb() const { return memory_size_mb_; }

void PhysicsSettings::SetDynamicAttachmentPoolMode(DynamicAttachmentPoolMode mode) {
    dynamic_attachment_pool_mode_ = mode;
}
DynamicAttachmentPoolMode PhysicsSettings::GetDynamicAttachmentPoolMode() const {
    return dynamic_attachment_pool_mode_;
}

void PhysicsSettings::SetWeldSlotCapacity(int capacity) {
    if (capacity < 0) {
        LOG_ERROR("PhysicsSettings weld_slot_capacity must be non-negative.");
        return;
    }
    weld_slot_capacity_ = capacity;
}
int PhysicsSettings::GetWeldSlotCapacity() const { return weld_slot_capacity_; }

void PhysicsSettings::SetConnectSlotCapacity(int capacity) {
    if (capacity < 0) {
        LOG_ERROR("PhysicsSettings connect_slot_capacity must be non-negative.");
        return;
    }
    connect_slot_capacity_ = capacity;
}
int PhysicsSettings::GetConnectSlotCapacity() const { return connect_slot_capacity_; }

PropertySerializationAction PhysicsSettings::ResolveSerializedProperty(
        const std::string& property_name,
        Variant* out_value) const {
    if (property_name == "enable_multiccd" && enable_multiccd_) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "disable_nativeccd" && !disable_nativeccd_) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "disable_gravity" && !disable_gravity_) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "enable_sleep" && !enable_sleep_) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "enable_contact_override" && !enable_contact_override_) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "override_margin" && override_margin_ == static_cast<RealType>(0.0)) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "override_solref" && override_solref_ == DefaultOverrideSolref()) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "override_solimp" && override_solimp_ == DefaultOverrideSolimp()) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "override_friction" && override_friction_ == DefaultOverrideFriction()) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "memory_size_mb" && memory_size_mb_ == 0) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "dynamic_attachment_pool_mode" &&
        dynamic_attachment_pool_mode_ == DynamicAttachmentPoolMode::Auto) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "weld_slot_capacity" && weld_slot_capacity_ == 0) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "connect_slot_capacity" && connect_slot_capacity_ == 0) {
        return PropertySerializationAction::Skip;
    }
    return Node::ResolveSerializedProperty(property_name, out_value);
}

bool PhysicsSettings::ValidatePropertyValue(
        const std::string& property_name,
        const Variant& value,
        Variant* out_accepted_value) const {
    if (!value.is_valid()) {
        return false;
    }
    if (property_name == "gravity") {
        bool ok = false;
        const Vector3 g = value.convert<Vector3>(&ok);
        if (!ok || !g.allFinite()) {
            return false;
        }
        if (out_accepted_value) *out_accepted_value = Variant(g);
        return true;
    }
    if (property_name == "fixed_time_step" || property_name == "impedance_ratio") {
        bool ok = false;
        const RealType v = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(v) || v <= static_cast<RealType>(0.0)) {
            return false;
        }
        if (out_accepted_value) *out_accepted_value = Variant(v);
        return true;
    }
    if (property_name == "tolerance" ||
        property_name == "line_search_tolerance" ||
        property_name == "no_slip_tolerance" ||
        property_name == "convex_collision_tolerance") {
        bool ok = false;
        const RealType v = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(v) || v < static_cast<RealType>(0.0)) {
            return false;
        }
        if (out_accepted_value) *out_accepted_value = Variant(v);
        return true;
    }
    if (property_name == "override_margin") {
        bool ok = false;
        const RealType v = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(v)) {
            return false;
        }
        if (out_accepted_value) *out_accepted_value = Variant(v);
        return true;
    }
    if (property_name == "iterations" ||
        property_name == "line_search_iterations" ||
        property_name == "no_slip_iterations" ||
        property_name == "convex_collision_iterations" ||
        property_name == "memory_size_mb" ||
        property_name == "weld_slot_capacity" ||
        property_name == "connect_slot_capacity") {
        bool ok = false;
        const int v = value.convert<int>(&ok);
        if (!ok || v < 0) {
            return false;
        }
        if (out_accepted_value) *out_accepted_value = Variant(v);
        return true;
    }
    if (property_name == "override_solref") {
        bool ok = false;
        const auto vec = value.convert<std::vector<RealType>>(&ok);
        if (!ok || !IsValidSolref(vec)) {
            return false;
        }
        if (out_accepted_value) *out_accepted_value = Variant(vec);
        return true;
    }
    if (property_name == "override_solimp") {
        bool ok = false;
        const auto vec = value.convert<std::vector<RealType>>(&ok);
        if (!ok || !IsValidConstraintImpedance(vec)) {
            return false;
        }
        if (out_accepted_value) *out_accepted_value = Variant(vec);
        return true;
    }
    if (property_name == "override_friction") {
        bool ok = false;
        const auto vec = value.convert<std::vector<RealType>>(&ok);
        if (!ok || !IsValidOverrideFriction(vec)) {
            return false;
        }
        if (out_accepted_value) *out_accepted_value = Variant(vec);
        return true;
    }
    return Node::ValidatePropertyValue(property_name, value, out_accepted_value);
}

} // namespace gobot

GOBOT_REGISTRATION {
    USING_ENUM_BITWISE_OPERATORS;

    const auto contact_override_enabled =
            PropertyCondition::Equals("enable_contact_override", true);
    const auto explicit_pool_mode =
            PropertyCondition::Equals("dynamic_attachment_pool_mode",
                                      gobot::DynamicAttachmentPoolMode::Explicit);

    Class_<gobot::PhysicsSettings>("PhysicsSettings")
            .constructor()(CtorAsRawPtr)
            .property("enabled", &gobot::PhysicsSettings::IsEnabled,
                      &gobot::PhysicsSettings::SetEnabled)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("General")))
            .property("gravity", &gobot::PhysicsSettings::GetGravity,
                      &gobot::PhysicsSettings::SetGravity)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("World").SetUnit("m/s^2")))
            .property("fixed_time_step", &gobot::PhysicsSettings::GetFixedTimeStep,
                      &gobot::PhysicsSettings::SetFixedTimeStep)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                    .SetGroup("World")
                                    .SetUnit("s")
                                    .SetRange(1.0e-6, std::nullopt, 0.0005, false, true)))
            .property("solver", &gobot::PhysicsSettings::GetSolver,
                      &gobot::PhysicsSettings::SetSolver)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Solver")))
            .property("integrator", &gobot::PhysicsSettings::GetIntegrator,
                      &gobot::PhysicsSettings::SetIntegrator)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Solver")))
            .property("cone", &gobot::PhysicsSettings::GetCone,
                      &gobot::PhysicsSettings::SetCone)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Solver")))
            .property("jacobian", &gobot::PhysicsSettings::GetJacobian,
                      &gobot::PhysicsSettings::SetJacobian)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Solver")))
            .property("iterations", &gobot::PhysicsSettings::GetIterations,
                      &gobot::PhysicsSettings::SetIterations)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                    .SetGroup("Solver")
                                    .SetRange(0.0, std::nullopt, 1.0, false, true)))
            .property("line_search_iterations", &gobot::PhysicsSettings::GetLineSearchIterations,
                      &gobot::PhysicsSettings::SetLineSearchIterations)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                    .SetGroup("Solver")
                                    .SetRange(0.0, std::nullopt, 1.0, false, true)))
            .property("no_slip_iterations", &gobot::PhysicsSettings::GetNoSlipIterations,
                      &gobot::PhysicsSettings::SetNoSlipIterations)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                    .SetGroup("Solver")
                                    .SetRange(0.0, std::nullopt, 1.0, false, true)))
            .property("convex_collision_iterations",
                      &gobot::PhysicsSettings::GetConvexCollisionIterations,
                      &gobot::PhysicsSettings::SetConvexCollisionIterations)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                    .SetGroup("Solver")
                                    .SetRange(0.0, std::nullopt, 1.0, false, true)))
            .property("tolerance", &gobot::PhysicsSettings::GetTolerance,
                      &gobot::PhysicsSettings::SetTolerance)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                    .SetGroup("Solver")
                                    .SetRange(0.0, std::nullopt, 0.0, false, true)))
            .property("line_search_tolerance", &gobot::PhysicsSettings::GetLineSearchTolerance,
                      &gobot::PhysicsSettings::SetLineSearchTolerance)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                    .SetGroup("Solver")
                                    .SetRange(0.0, std::nullopt, 0.0, false, true)))
            .property("no_slip_tolerance", &gobot::PhysicsSettings::GetNoSlipTolerance,
                      &gobot::PhysicsSettings::SetNoSlipTolerance)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                    .SetGroup("Solver")
                                    .SetRange(0.0, std::nullopt, 0.0, false, true)))
            .property("convex_collision_tolerance",
                      &gobot::PhysicsSettings::GetConvexCollisionTolerance,
                      &gobot::PhysicsSettings::SetConvexCollisionTolerance)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                    .SetGroup("Solver")
                                    .SetRange(0.0, std::nullopt, 0.0, false, true)))
            .property("impedance_ratio", &gobot::PhysicsSettings::GetImpedanceRatio,
                      &gobot::PhysicsSettings::SetImpedanceRatio)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                    .SetGroup("Solver")
                                    .SetRange(1.0e-6, std::nullopt, 0.1, false, true)))
            .property("enable_multiccd", &gobot::PhysicsSettings::GetEnableMultiCcd,
                      &gobot::PhysicsSettings::SetEnableMultiCcd)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("MuJoCo Flags", false)))
            .property("disable_nativeccd", &gobot::PhysicsSettings::GetDisableNativeCcd,
                      &gobot::PhysicsSettings::SetDisableNativeCcd)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("MuJoCo Flags", false)))
            .property("disable_gravity", &gobot::PhysicsSettings::GetDisableGravity,
                      &gobot::PhysicsSettings::SetDisableGravity)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("MuJoCo Flags", false)))
            .property("enable_sleep", &gobot::PhysicsSettings::GetEnableSleep,
                      &gobot::PhysicsSettings::SetEnableSleep)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("MuJoCo Flags", false)))
            .property("enable_contact_override", &gobot::PhysicsSettings::GetEnableContactOverride,
                      &gobot::PhysicsSettings::SetEnableContactOverride)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("MuJoCo Flags", false)))
            .property("memory_size_mb", &gobot::PhysicsSettings::GetMemorySizeMb,
                      &gobot::PhysicsSettings::SetMemorySizeMb)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                    .SetGroup("MuJoCo Flags", false)
                                    .SetUnit("MiB")
                                    .SetRange(0.0, std::nullopt, 1.0, false, true)))
            .property("override_margin", &gobot::PhysicsSettings::GetOverrideMargin,
                      &gobot::PhysicsSettings::SetOverrideMargin)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                    .SetGroup("Contact Override", false)
                                    .SetUnit("m")
                                    .AddVisibleWhen(contact_override_enabled)))
            .property("override_solref", &gobot::PhysicsSettings::GetOverrideSolref,
                      &gobot::PhysicsSettings::SetOverrideSolref)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                    .SetGroup("Contact Override", false)
                                    .AddVisibleWhen(contact_override_enabled)
                                    .SetFixedContainerSize(2, {"timeconst", "dampratio"})))
            .property("override_solimp", &gobot::PhysicsSettings::GetOverrideSolimp,
                      &gobot::PhysicsSettings::SetOverrideSolimp)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                    .SetGroup("Contact Override", false)
                                    .AddVisibleWhen(contact_override_enabled)
                                    .SetFixedContainerSize(5, {"min", "max", "width", "midpoint", "power"})))
            .property("override_friction", &gobot::PhysicsSettings::GetOverrideFriction,
                      &gobot::PhysicsSettings::SetOverrideFriction)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                    .SetGroup("Contact Override", false)
                                    .AddVisibleWhen(contact_override_enabled)
                                    .SetFixedContainerSize(
                                            5, {"slide1", "slide2", "torsion", "roll1", "roll2"})))
            .property("dynamic_attachment_pool_mode",
                      &gobot::PhysicsSettings::GetDynamicAttachmentPoolMode,
                      &gobot::PhysicsSettings::SetDynamicAttachmentPoolMode)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Dynamic Attachments", false)))
            .property("weld_slot_capacity", &gobot::PhysicsSettings::GetWeldSlotCapacity,
                      &gobot::PhysicsSettings::SetWeldSlotCapacity)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                    .SetGroup("Dynamic Attachments", false)
                                    .SetRange(0.0, std::nullopt, 1.0, false, true)
                                    .AddVisibleWhen(explicit_pool_mode)))
            .property("connect_slot_capacity", &gobot::PhysicsSettings::GetConnectSlotCapacity,
                      &gobot::PhysicsSettings::SetConnectSlotCapacity)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                    .SetGroup("Dynamic Attachments", false)
                                    .SetRange(0.0, std::nullopt, 1.0, false, true)
                                    .AddVisibleWhen(explicit_pool_mode)));
};
