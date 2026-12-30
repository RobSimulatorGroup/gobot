/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/physics/physics_types.hpp"

#ifdef GOBOT_HAS_MUJOCO
#include <mujoco/mujoco.h>
#include <fmt/format.h>
#include <memory>
#include <algorithm>
#include <cmath>
#include <cctype>
#include <set>
#include <unordered_set>

namespace gobot::mujoco_detail {

inline constexpr RealType kMuJoCoActuatorEpsilon = 1.0e-9;
inline constexpr int kGobotTerrainGeomGroup = 5;
inline constexpr std::size_t kMuJoCoErrorBufferSize = 1024;

struct ModelDeleter {
    void operator()(mjModel* model) const { mj_deleteModel(model); }
};

struct SpecDeleter {
    void operator()(mjSpec* spec) const { mj_deleteSpec(spec); }
};

struct InitialStateKeyframeData {
    bool valid{false};
    bool emit_qpos{false};
    bool emit_qvel{false};
    bool emit_ctrl{false};
    std::vector<double> qpos;
    std::vector<double> qvel;
    std::vector<double> ctrl;
};

struct CompileModelOptions {
    // When false, CompileModel skips mj_saveXMLString + high-precision XML rewriting and
    // transfers the single-compiled mjSpec and validated initial_state keyframe to CompiledModel
    // so MuJoCoPhysicsWorld can lazily materialize GetSceneArtifact() on demand.
    bool serialize_xml{true};
};

struct CompiledModel {
    std::unique_ptr<mjModel, ModelDeleter> model;
    std::unique_ptr<mjSpec, SpecDeleter> spec;
    InitialStateKeyframeData initial_state_keyframe;
    PhysicsSceneArtifact artifact;
    std::vector<std::string> robot_prefixes;
    std::vector<int> dynamic_weld_eq_ids;
    std::vector<int> dynamic_connect_eq_ids;
};

bool CompileModel(const PhysicsSceneSnapshot& snapshot,
                  const PhysicsWorldSettings& settings,
                  const CompileModelOptions& options,
                  CompiledModel* result,
                  std::string* error);

bool CompileModel(const PhysicsSceneSnapshot& snapshot,
                  const PhysicsWorldSettings& settings,
                  CompiledModel* result,
                  std::string* error);

bool SerializeCompiledSpec(const mjSpec* spec,
                           const InitialStateKeyframeData& keyframe,
                           std::string* out_xml,
                           std::string* out_digest,
                           std::string* error);

inline bool EndsWith(const std::string& value, const std::string& suffix) {
    return value.size() >= suffix.size() &&
           value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline std::string SanitizeMuJoCoName(std::string name) {
    for (char& c : name) {
        const bool valid = std::isalnum(static_cast<unsigned char>(c)) || c == '_';
        if (!valid) {
            c = '_';
        }
    }

    if (name.empty()) {
        return "robot";
    }

    return name;
}

inline std::string ResolveRobotShapeMuJoCoName(const std::string& robot_prefix,
                                               const PhysicsLinkSnapshot& link,
                                               const PhysicsShapeSnapshot& shape,
                                               std::size_t shape_index) {
    if (shape.name.empty()) {
        return fmt::format("{}{}_geom_{}", robot_prefix, link.name, shape_index);
    }
    // Preserve '/' scope separators from mounted articulated sub-robots so scoped
    // shapes (`mount/col`) never collide with flat shapes (`mount_col`).
    std::string sanitized = shape.name;
    for (char& c : sanitized) {
        const bool valid = std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '/';
        if (!valid) {
            c = '_';
        }
    }
    if (sanitized.empty()) {
        sanitized = "robot";
    }
    return robot_prefix + sanitized;
}

inline void SetMuJoCoVector3(double* target, const Vector3& value) {
    target[0] = value.x();
    target[1] = value.y();
    target[2] = value.z();
}

inline std::string SensorComponentName(const std::string& prefix,
                                const PhysicsSensorSnapshot& sensor,
                                std::string_view component) {
    return prefix + sensor.link_name + "_" + sensor.name + "_" + std::string(component);
}

inline bool IsSupportedMuJoCoShapeType(PhysicsShapeType type) {
    return type == PhysicsShapeType::Box ||
           type == PhysicsShapeType::Sphere ||
           type == PhysicsShapeType::Cylinder ||
           type == PhysicsShapeType::Capsule ||
           type == PhysicsShapeType::Mesh ||
           type == PhysicsShapeType::Plane;
}

inline std::vector<std::string> ResolveRobotPrefixes(const PhysicsSceneSnapshot& snapshot) {
    std::vector<std::string> prefixes;
    prefixes.reserve(snapshot.robots.size());
    std::set<std::string> used_prefixes;
    for (const PhysicsRobotSnapshot& robot : snapshot.robots) {
        const std::string base_prefix = SanitizeMuJoCoName(robot.name);
        std::string prefix = base_prefix + "_";
        int duplicate_index = 2;
        while (used_prefixes.contains(prefix)) {
            prefix = fmt::format("{}{}_", base_prefix, duplicate_index++);
        }
        used_prefixes.insert(prefix);
        prefixes.push_back(std::move(prefix));
    }
    return prefixes;
}

// Deterministically resolves MuJoCo runtime geom names for loose static
// CollisionShape3D nodes while preserving authored names and avoiding
// collisions with robot geoms, terrain geoms, earlier loose geoms, and mesh assets.
inline std::vector<std::string> ResolveLooseSceneGeomNames(const PhysicsSceneSnapshot& snapshot) {
    std::vector<std::string> names(snapshot.loose_collision_shapes.size());
    if (snapshot.loose_collision_shapes.empty()) {
        return names;
    }

    std::unordered_set<std::string> used_geom_names;
    std::unordered_set<std::string> used_mesh_names;
    const std::vector<std::string> prefixes = ResolveRobotPrefixes(snapshot);
    for (std::size_t robot_index = 0; robot_index < snapshot.robots.size(); ++robot_index) {
        const PhysicsRobotSnapshot& robot = snapshot.robots[robot_index];
        const std::string& prefix = prefixes[robot_index];
        for (const PhysicsLinkSnapshot& link : robot.links) {
            if (link.name.empty() || link.role == PhysicsLinkRole::VirtualRoot) {
                continue;
            }
            for (std::size_t shape_index = 0; shape_index < link.collision_shapes.size(); ++shape_index) {
                const PhysicsShapeSnapshot& shape = link.collision_shapes[shape_index];
                if (shape.disabled || !IsSupportedMuJoCoShapeType(shape.type)) {
                    continue;
                }
                const std::string geom_name =
                        ResolveRobotShapeMuJoCoName(prefix, link, shape, shape_index);
                used_geom_names.insert(geom_name);
                if (shape.type == PhysicsShapeType::Mesh) {
                    used_mesh_names.insert(geom_name + "_mesh");
                }
            }
        }
    }

    for (std::size_t terrain_index = 0; terrain_index < snapshot.terrains.size(); ++terrain_index) {
        const PhysicsTerrainSnapshot& terrain = snapshot.terrains[terrain_index];
        const std::string terrain_name = SanitizeMuJoCoName(
                terrain.name.empty() ? fmt::format("terrain_{}", terrain_index) : terrain.name);
        for (std::size_t box_index = 0; box_index < terrain.boxes.size(); ++box_index) {
            used_geom_names.insert(fmt::format("gobot_{}_box_{}", terrain_name, box_index));
        }
        for (std::size_t hfield_index = 0; hfield_index < terrain.heightfields.size(); ++hfield_index) {
            used_geom_names.insert(fmt::format("gobot_{}_hfield_{}_geom", terrain_name, hfield_index));
        }
        for (std::size_t mesh_index = 0; mesh_index < terrain.mesh_patches.size(); ++mesh_index) {
            const std::string mesh_name = fmt::format("gobot_{}_mesh_{}", terrain_name, mesh_index);
            used_mesh_names.insert(mesh_name);
            used_geom_names.insert(mesh_name + "_geom");
        }
    }

    for (std::size_t shape_index = 0; shape_index < snapshot.loose_collision_shapes.size(); ++shape_index) {
        const PhysicsShapeSnapshot& shape = snapshot.loose_collision_shapes[shape_index];
        if (shape.disabled || !IsSupportedMuJoCoShapeType(shape.type)) {
            continue;
        }
        const std::string base_name = shape.name.empty()
                                              ? fmt::format("gobot_loose_box_{}", shape_index)
                                              : SanitizeMuJoCoName(shape.name);
        const bool needs_mesh = shape.type == PhysicsShapeType::Mesh;
        std::string candidate = base_name;
        int duplicate_index = 2;
        while (used_geom_names.contains(candidate) ||
               (needs_mesh && used_mesh_names.contains(candidate + "_mesh"))) {
            candidate = fmt::format("{}_{}", base_name, duplicate_index++);
        }
        used_geom_names.insert(candidate);
        if (needs_mesh) {
            used_mesh_names.insert(candidate + "_mesh");
        }
        names[shape_index] = std::move(candidate);
    }
    return names;
}

inline void ApplyMuJoCoOptions(mjOption* option, const PhysicsWorldSettings& settings) {
    static_assert(static_cast<int>(PhysicsSolverType::ProjectedGaussSeidel) == mjSOL_PGS);
    static_assert(static_cast<int>(PhysicsSolverType::ConjugateGradient) == mjSOL_CG);
    static_assert(static_cast<int>(PhysicsSolverType::Newton) == mjSOL_NEWTON);
    static_assert(static_cast<int>(PhysicsIntegratorType::Euler) == mjINT_EULER);
    static_assert(static_cast<int>(PhysicsIntegratorType::RungeKutta4) == mjINT_RK4);
    static_assert(static_cast<int>(PhysicsIntegratorType::Implicit) == mjINT_IMPLICIT);
    static_assert(static_cast<int>(PhysicsIntegratorType::ImplicitFast) == mjINT_IMPLICITFAST);
    static_assert(static_cast<int>(PhysicsFrictionConeType::Pyramidal) == mjCONE_PYRAMIDAL);
    static_assert(static_cast<int>(PhysicsFrictionConeType::Elliptic) == mjCONE_ELLIPTIC);
    static_assert(static_cast<int>(PhysicsJacobianType::Dense) == mjJAC_DENSE);
    static_assert(static_cast<int>(PhysicsJacobianType::Sparse) == mjJAC_SPARSE);
    static_assert(static_cast<int>(PhysicsJacobianType::Auto) == mjJAC_AUTO);

    if (!option) {
        return;
    }

    option->timestep = settings.fixed_time_step;
    SetMuJoCoVector3(option->gravity, settings.gravity);
    option->solver = static_cast<int>(settings.mujoco_solver.solver);
    option->integrator = static_cast<int>(settings.mujoco_solver.integrator);
    option->cone = static_cast<int>(settings.mujoco_solver.cone);
    option->jacobian = static_cast<int>(settings.mujoco_solver.jacobian);
    option->iterations = settings.mujoco_solver.iterations;
    option->ls_iterations = settings.mujoco_solver.line_search_iterations;
    option->noslip_iterations = settings.mujoco_solver.no_slip_iterations;
    option->ccd_iterations = settings.mujoco_solver.convex_collision_iterations;
    option->tolerance = settings.mujoco_solver.tolerance;
    option->ls_tolerance = settings.mujoco_solver.line_search_tolerance;
    option->noslip_tolerance = settings.mujoco_solver.no_slip_tolerance;
    option->ccd_tolerance = settings.mujoco_solver.convex_collision_tolerance;
    option->impratio = settings.mujoco_solver.impedance_ratio;

    const auto set_bit = [](int& flags, int bit, bool enabled) {
        if (enabled) {
            flags |= bit;
        } else {
            flags &= ~bit;
        }
    };
    set_bit(option->disableflags, mjDSBL_MULTICCD, !settings.mujoco_solver.enable_multiccd);
    set_bit(option->disableflags, mjDSBL_NATIVECCD, settings.mujoco_solver.disable_nativeccd);
    set_bit(option->disableflags, mjDSBL_GRAVITY, settings.mujoco_solver.disable_gravity);
    set_bit(option->enableflags, mjENBL_SLEEP, settings.mujoco_solver.enable_sleep);
    set_bit(option->enableflags, mjENBL_OVERRIDE, settings.mujoco_solver.enable_contact_override);

    option->o_margin = static_cast<mjtNum>(settings.mujoco_solver.override_margin);
    if (settings.mujoco_solver.override_solref.size() == 2) {
        option->o_solref[0] = static_cast<mjtNum>(settings.mujoco_solver.override_solref[0]);
        option->o_solref[1] = static_cast<mjtNum>(settings.mujoco_solver.override_solref[1]);
    }
    if (settings.mujoco_solver.override_solimp.size() == 5) {
        for (int i = 0; i < 5; ++i) {
            option->o_solimp[i] = static_cast<mjtNum>(settings.mujoco_solver.override_solimp[i]);
        }
    }
    if (settings.mujoco_solver.override_friction.size() == 5) {
        for (int i = 0; i < 5; ++i) {
            option->o_friction[i] = static_cast<mjtNum>(settings.mujoco_solver.override_friction[i]);
        }
    }
}

} // namespace gobot::mujoco_detail
#endif
