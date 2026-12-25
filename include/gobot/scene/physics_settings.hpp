/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <vector>

#include "gobot/core/math/math_defs.hpp"
#include "gobot/core/math/matrix.hpp"
#include "gobot/core/robotics_types.hpp"
#include "gobot/scene/node.hpp"

namespace gobot {

// Declarative scene-level physics world configuration node (non-spatial).
// At most one enabled PhysicsSettings node is permitted per compiled physics scene.
// Effective simulation settings follow the precedence:
//   Engine defaults -> Scene PhysicsSettings -> Imperative runtime overrides.
class GOBOT_EXPORT PhysicsSettings : public Node {
    GOBCLASS(PhysicsSettings, Node)

public:
    void SetEnabled(bool enabled);
    [[nodiscard]] bool IsEnabled() const;

    void SetGravity(const Vector3& gravity);
    [[nodiscard]] const Vector3& GetGravity() const;

    void SetFixedTimeStep(RealType fixed_time_step);
    [[nodiscard]] RealType GetFixedTimeStep() const;

    void SetSolver(PhysicsSolverType solver);
    [[nodiscard]] PhysicsSolverType GetSolver() const;

    void SetIntegrator(PhysicsIntegratorType integrator);
    [[nodiscard]] PhysicsIntegratorType GetIntegrator() const;

    void SetCone(PhysicsFrictionConeType cone);
    [[nodiscard]] PhysicsFrictionConeType GetCone() const;

    void SetJacobian(PhysicsJacobianType jacobian);
    [[nodiscard]] PhysicsJacobianType GetJacobian() const;

    void SetIterations(int iterations);
    [[nodiscard]] int GetIterations() const;

    void SetLineSearchIterations(int iterations);
    [[nodiscard]] int GetLineSearchIterations() const;

    void SetNoSlipIterations(int iterations);
    [[nodiscard]] int GetNoSlipIterations() const;

    void SetConvexCollisionIterations(int iterations);
    [[nodiscard]] int GetConvexCollisionIterations() const;

    void SetTolerance(RealType tolerance);
    [[nodiscard]] RealType GetTolerance() const;

    void SetLineSearchTolerance(RealType tolerance);
    [[nodiscard]] RealType GetLineSearchTolerance() const;

    void SetNoSlipTolerance(RealType tolerance);
    [[nodiscard]] RealType GetNoSlipTolerance() const;

    void SetConvexCollisionTolerance(RealType tolerance);
    [[nodiscard]] RealType GetConvexCollisionTolerance() const;

    void SetImpedanceRatio(RealType impedance_ratio);
    [[nodiscard]] RealType GetImpedanceRatio() const;

    void SetEnableMultiCcd(bool enabled);
    [[nodiscard]] bool GetEnableMultiCcd() const;

    void SetDisableNativeCcd(bool disabled);
    [[nodiscard]] bool GetDisableNativeCcd() const;

    void SetDisableGravity(bool disabled);
    [[nodiscard]] bool GetDisableGravity() const;

    void SetEnableSleep(bool enabled);
    [[nodiscard]] bool GetEnableSleep() const;

    void SetEnableContactOverride(bool enabled);
    [[nodiscard]] bool GetEnableContactOverride() const;

    void SetOverrideMargin(RealType margin);
    [[nodiscard]] RealType GetOverrideMargin() const;

    void SetOverrideSolref(const std::vector<RealType>& solref);
    [[nodiscard]] const std::vector<RealType>& GetOverrideSolref() const;

    void SetOverrideSolimp(const std::vector<RealType>& solimp);
    [[nodiscard]] const std::vector<RealType>& GetOverrideSolimp() const;

    void SetOverrideFriction(const std::vector<RealType>& friction);
    [[nodiscard]] const std::vector<RealType>& GetOverrideFriction() const;

    void SetMemorySizeMb(int memory_size_mb);
    [[nodiscard]] int GetMemorySizeMb() const;

    void SetDynamicAttachmentPoolMode(DynamicAttachmentPoolMode mode);
    [[nodiscard]] DynamicAttachmentPoolMode GetDynamicAttachmentPoolMode() const;

    void SetWeldSlotCapacity(int capacity);
    [[nodiscard]] int GetWeldSlotCapacity() const;

    void SetConnectSlotCapacity(int capacity);
    [[nodiscard]] int GetConnectSlotCapacity() const;

    PropertySerializationAction ResolveSerializedProperty(
            const std::string& property_name,
            Variant* out_value) const override;

    bool ValidatePropertyValue(
            const std::string& property_name,
            const Variant& value,
            Variant* out_accepted_value = nullptr) const override;

private:
    bool enabled_{true};
    Vector3 gravity_{static_cast<RealType>(0.0),
                     static_cast<RealType>(0.0),
                     static_cast<RealType>(-9.81)};
    RealType fixed_time_step_{static_cast<RealType>(0.002)};
    PhysicsSolverType solver_{PhysicsSolverType::Newton};
    PhysicsIntegratorType integrator_{PhysicsIntegratorType::Euler};
    PhysicsFrictionConeType cone_{PhysicsFrictionConeType::Pyramidal};
    PhysicsJacobianType jacobian_{PhysicsJacobianType::Auto};
    int iterations_{100};
    int line_search_iterations_{50};
    int no_slip_iterations_{0};
    int convex_collision_iterations_{35};
    RealType tolerance_{static_cast<RealType>(1.0e-8)};
    RealType line_search_tolerance_{static_cast<RealType>(0.01)};
    RealType no_slip_tolerance_{static_cast<RealType>(1.0e-6)};
    RealType convex_collision_tolerance_{static_cast<RealType>(1.0e-6)};
    RealType impedance_ratio_{static_cast<RealType>(1.0)};
    bool enable_multiccd_{true};
    bool disable_nativeccd_{false};
    bool disable_gravity_{false};
    bool enable_sleep_{false};
    bool enable_contact_override_{false};
    RealType override_margin_{static_cast<RealType>(0.0)};
    std::vector<RealType> override_solref_{
            static_cast<RealType>(0.02),
            static_cast<RealType>(1.0)};
    std::vector<RealType> override_solimp_{
            static_cast<RealType>(0.9),
            static_cast<RealType>(0.95),
            static_cast<RealType>(0.001),
            static_cast<RealType>(0.5),
            static_cast<RealType>(2.0)};
    std::vector<RealType> override_friction_{
            static_cast<RealType>(1.0),
            static_cast<RealType>(1.0),
            static_cast<RealType>(0.005),
            static_cast<RealType>(0.0001),
            static_cast<RealType>(0.0001)};
    int memory_size_mb_{0};
    DynamicAttachmentPoolMode dynamic_attachment_pool_mode_{DynamicAttachmentPoolMode::Auto};
    int weld_slot_capacity_{0};
    int connect_slot_capacity_{0};
};

} // namespace gobot
