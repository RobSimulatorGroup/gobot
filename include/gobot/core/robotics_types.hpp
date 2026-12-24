/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>

namespace gobot {

enum class DeformableBodyModel {
    Volumetric,
    ThinShell,
};

enum class PhysicsCouplingMode {
    OneWay,
    TwoWay,
};


enum class JointType {
    Fixed,
    Revolute,
    Continuous,
    Prismatic,
    Floating,
    Planar,
    Ball
};

enum class JointDriveMode {
    Passive,
    Motor,
    Position,
    Velocity
};

enum class RayReductionMode {
    None,
    Min,
    Max,
    Mean,
};

enum class RayPatternMode {
    Custom,
    Grid,
};

enum class RayAlignmentMode {
    World,
    Base,
    Yaw,
};

enum class AttachmentPadMechanism {
    Vacuum,
    Magnetic,
};

enum class AttachmentPadConstraintType {
    Weld,
    Connect,
};

enum class PhysicsSolverType : int {
    ProjectedGaussSeidel = 0,
    ConjugateGradient = 1,
    Newton = 2,
};

enum class PhysicsIntegratorType : int {
    Euler = 0,
    RungeKutta4 = 1,
    Implicit = 2,
    ImplicitFast = 3,
};

enum class PhysicsFrictionConeType : int {
    Pyramidal = 0,
    Elliptic = 1,
};

enum class PhysicsJacobianType : int {
    Dense = 0,
    Sparse = 1,
    Auto = 2,
};

enum class DynamicAttachmentPoolMode : std::uint8_t {
    Auto = 0,      // Pre-allocate exact scene-declared demand (0 when none declared)
    Disabled = 1,  // Explicitly 0 slots; build fails if scene declares > 0 demand
    Explicit = 2,  // Explicitly pre-allocate weld/connect capacities; build fails if < scene demand
};

} // namespace gobot
