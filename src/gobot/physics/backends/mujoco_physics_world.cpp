/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/physics/backends/mujoco_physics_world.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <set>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <unordered_map>

#include "gobot/core/profile.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/log.hpp"
#include "gobot/physics/backends/mujoco_scene_compiler.hpp"
#include "gobot/physics/joint_controller.hpp"
#include "gobot/physics/physics_server.hpp"
#include "mujoco_bundle_loader.hpp"
#include "mujoco_compiled_model.hpp"
#include "mujoco_physics_world_internal.hpp"

namespace gobot {
namespace {

Ref<PhysicsWorld> CreateMuJoCoPhysicsWorld() {
    return MakeRef<MuJoCoPhysicsWorld>();
}

const bool s_mujoco_backend_registered = PhysicsServer::RegisterBackend(
        {
                PhysicsBackendType::MuJoCoCpu,
                "MuJoCo CPU",
                MuJoCoPhysicsWorld::IsBackendAvailable(),
                true,
                false,
                true,
                MuJoCoPhysicsWorld::IsBackendAvailable()
                        ? "Available."
                        : MuJoCoPhysicsWorld::GetUnavailableReason()
        },
        &CreateMuJoCoPhysicsWorld,
        &MuJoCoSceneCompiler::Compile,
        &mujoco_detail::VerifyCompiledBundle);

#ifdef GOBOT_HAS_MUJOCO
using namespace mujoco_detail;

PhysicsStepResult AdvanceMuJoCo(mjModel* model, mjData* data, RealType delta_time) {
    const double previous_time = data->time;
    const std::array<int, 3> warnings{data->warning[mjWARN_BADQPOS].number,
            data->warning[mjWARN_BADQVEL].number, data->warning[mjWARN_BADQACC].number};
    {
        GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::mj_step");
        try {
            mujoco_detail::MuJoCoBatch::Step(model, data);
        } catch (const std::exception& error) {
            return {.state_valid = false, .error = error.what()};
        }
    }
    const double elapsed = data->time - previous_time;
    const auto finite_value = [](mjtNum value) { return std::isfinite(value); };
    const bool finite = std::isfinite(elapsed) &&
            std::all_of(data->qpos, data->qpos + model->nq, finite_value) &&
            std::all_of(data->qvel, data->qvel + model->nv, finite_value) &&
            std::all_of(data->qacc, data->qacc + model->nv, finite_value);
    // SDK automatic reset can leave finite arrays and time == dt on the very first tick.
    const bool reset = warnings != std::array<int, 3>{data->warning[mjWARN_BADQPOS].number,
            data->warning[mjWARN_BADQVEL].number, data->warning[mjWARN_BADQACC].number};
    if (!finite || reset || std::abs(elapsed - delta_time) > std::max(1e-9, double(delta_time) * 1e-5)) {
        return {.advanced_time = std::isfinite(elapsed) && elapsed > 0 && elapsed <= delta_time
                        ? static_cast<RealType>(elapsed) : RealType(0),
                .state_valid = false, .error = "MuJoCo step reset or produced invalid state; reset is required."};
    }
    return {.completed = true, .advanced_time = static_cast<RealType>(elapsed)};
}

struct MuJoCoJointActuatorIds {
    int motor{-1};
    int position{-1};
    int velocity{-1};
};

bool IsActuatorForJoint(const mjModel* model, int actuator_id, int joint_id) {
    const int transmission_type = model->actuator_trntype[actuator_id];
    const int transmission_id = model->actuator_trnid[2 * actuator_id];
    return (transmission_type == mjTRN_JOINT || transmission_type == mjTRN_JOINTINPARENT) &&
           transmission_id == joint_id;
}

std::string GetMuJoCoName(const mjModel* model, int object_type, int object_id) {
    const char* name = mj_id2name(model, object_type, object_id);
    return name != nullptr ? name : "";
}

bool LooksLikeMotorActuator(const mjModel* model, int actuator_id) {
    return model->actuator_gaintype[actuator_id] == mjGAIN_FIXED &&
           model->actuator_biastype[actuator_id] == mjBIAS_NONE;
}

bool LooksLikePositionActuator(const mjModel* model, int actuator_id) {
    const mjtNum* gain = model->actuator_gainprm + mjNGAIN * actuator_id;
    const mjtNum* bias = model->actuator_biasprm + mjNBIAS * actuator_id;
    return model->actuator_gaintype[actuator_id] == mjGAIN_FIXED &&
           model->actuator_biastype[actuator_id] == mjBIAS_AFFINE &&
           std::abs(bias[0]) <= kMuJoCoActuatorEpsilon &&
           std::abs(bias[1]) > kMuJoCoActuatorEpsilon &&
           std::abs(gain[0] + bias[1]) <= std::max<mjtNum>(1.0, std::abs(gain[0])) * 1.0e-6;
}

bool LooksLikeVelocityActuator(const mjModel* model, int actuator_id) {
    const mjtNum* gain = model->actuator_gainprm + mjNGAIN * actuator_id;
    const mjtNum* bias = model->actuator_biasprm + mjNBIAS * actuator_id;
    return model->actuator_gaintype[actuator_id] == mjGAIN_FIXED &&
           model->actuator_biastype[actuator_id] == mjBIAS_AFFINE &&
           std::abs(bias[0]) <= kMuJoCoActuatorEpsilon &&
           std::abs(bias[1]) <= kMuJoCoActuatorEpsilon &&
           std::abs(bias[2]) > kMuJoCoActuatorEpsilon &&
           std::abs(gain[0] + bias[2]) <= std::max<mjtNum>(1.0, std::abs(gain[0])) * 1.0e-6;
}

bool LooksLikeCustomAffineActuator(const mjModel* model, int actuator_id) {
    return model->actuator_gaintype[actuator_id] == mjGAIN_FIXED &&
           model->actuator_biastype[actuator_id] == mjBIAS_AFFINE &&
           !LooksLikePositionActuator(model, actuator_id) &&
           !LooksLikeVelocityActuator(model, actuator_id);
}

bool HasUnitGearVector(const std::vector<RealType>& gear) {
    if (gear.empty()) {
        return true;
    }
    if (!std::isfinite(gear[0]) || std::abs(gear[0] - RealType{1.0}) > RealType{1.0e-6}) {
        return false;
    }
    for (std::size_t i = 1; i < std::min<std::size_t>(gear.size(), 6); ++i) {
        if (!std::isfinite(gear[i]) || std::abs(gear[i]) > RealType{1.0e-6}) {
            return false;
        }
    }
    return true;
}

bool HasUnitMuJoCoActuatorGear(const mjModel* model, int actuator_id) {
    const mjtNum* gear = model->actuator_gear + 6 * actuator_id;
    return std::isfinite(gear[0]) && std::abs(gear[0] - 1.0) <= 1.0e-6 &&
           std::isfinite(gear[1]) && std::abs(gear[1]) <= 1.0e-6 &&
           std::isfinite(gear[2]) && std::abs(gear[2]) <= 1.0e-6 &&
           std::isfinite(gear[3]) && std::abs(gear[3]) <= 1.0e-6 &&
           std::isfinite(gear[4]) && std::abs(gear[4]) <= 1.0e-6 &&
           std::isfinite(gear[5]) && std::abs(gear[5]) <= 1.0e-6;
}

bool IsSymmetricPositiveRange(mjtNum lower, mjtNum upper) {
    return std::isfinite(lower) && std::isfinite(upper) &&
           upper > lower &&
           upper > 0.0 &&
           std::abs(lower + upper) <= std::max<mjtNum>(1.0, upper) * 1.0e-6;
}

bool HasZeroHigherParams(const mjtNum* params, int start, int count) {
    for (int i = start; i < count; ++i) {
        if (!std::isfinite(params[i]) || std::abs(params[i]) > kMuJoCoActuatorEpsilon) {
            return false;
        }
    }
    return true;
}

bool IsStandardUnitMotorActuator(const mjModel* model, int actuator_id) {
    const mjtNum* gain = model->actuator_gainprm + mjNGAIN * actuator_id;
    return !EndsWith(GetMuJoCoName(model, mjOBJ_ACTUATOR, actuator_id), "_affine") &&
           model->actuator_dyntype[actuator_id] == mjDYN_NONE &&
           model->actuator_gaintype[actuator_id] == mjGAIN_FIXED &&
           model->actuator_biastype[actuator_id] == mjBIAS_NONE &&
           std::isfinite(gain[0]) &&
           std::abs(gain[0] - 1.0) <= 1.0e-6 &&
           HasZeroHigherParams(gain, 1, mjNGAIN);
}

bool IsStandardMutablePositionActuator(const mjModel* model, int actuator_id) {
    const mjtNum* gain = model->actuator_gainprm + mjNGAIN * actuator_id;
    const mjtNum* bias = model->actuator_biasprm + mjNBIAS * actuator_id;
    return !EndsWith(GetMuJoCoName(model, mjOBJ_ACTUATOR, actuator_id), "_affine") &&
           model->actuator_dyntype[actuator_id] == mjDYN_NONE &&
           model->actuator_gaintype[actuator_id] == mjGAIN_FIXED &&
           model->actuator_biastype[actuator_id] == mjBIAS_AFFINE &&
           std::isfinite(gain[0]) && gain[0] >= -kMuJoCoActuatorEpsilon &&
           std::isfinite(bias[0]) && std::abs(bias[0]) <= kMuJoCoActuatorEpsilon &&
           std::isfinite(bias[1]) &&
           std::abs(gain[0] + bias[1]) <= std::max<mjtNum>(1.0, std::abs(gain[0])) * 1.0e-6 &&
           std::isfinite(bias[2]) && bias[2] <= kMuJoCoActuatorEpsilon &&
           HasZeroHigherParams(gain, 1, mjNGAIN) &&
           HasZeroHigherParams(bias, 3, mjNBIAS);
}

bool IsStandardMutableVelocityActuator(const mjModel* model, int actuator_id) {
    const mjtNum* gain = model->actuator_gainprm + mjNGAIN * actuator_id;
    const mjtNum* bias = model->actuator_biasprm + mjNBIAS * actuator_id;
    return !EndsWith(GetMuJoCoName(model, mjOBJ_ACTUATOR, actuator_id), "_affine") &&
           model->actuator_dyntype[actuator_id] == mjDYN_NONE &&
           model->actuator_gaintype[actuator_id] == mjGAIN_FIXED &&
           model->actuator_biastype[actuator_id] == mjBIAS_AFFINE &&
           std::isfinite(gain[0]) && gain[0] >= -kMuJoCoActuatorEpsilon &&
           std::isfinite(bias[0]) && std::abs(bias[0]) <= kMuJoCoActuatorEpsilon &&
           std::isfinite(bias[1]) && std::abs(bias[1]) <= kMuJoCoActuatorEpsilon &&
           std::isfinite(bias[2]) &&
           std::abs(gain[0] + bias[2]) <= std::max<mjtNum>(1.0, std::abs(gain[0])) * 1.0e-6 &&
           HasZeroHigherParams(gain, 1, mjNGAIN) &&
           HasZeroHigherParams(bias, 3, mjNBIAS);
}

MuJoCoJointActuatorIds FindActuatorsForJoint(const mjModel* model, int joint_id, const std::string& joint_name) {
    MuJoCoJointActuatorIds ids;
    if (!model || joint_id < 0) {
        return ids;
    }

    int fallback_actuator_id = -1;
    int custom_affine_actuator_id = -1;
    for (int actuator_id = 0; actuator_id < model->nu; ++actuator_id) {
        if (!IsActuatorForJoint(model, actuator_id, joint_id)) {
            continue;
        }

        const std::string actuator_name = GetMuJoCoName(model, mjOBJ_ACTUATOR, actuator_id);
        if (EndsWith(actuator_name, "_affine") || LooksLikeCustomAffineActuator(model, actuator_id)) {
            if (custom_affine_actuator_id < 0) {
                custom_affine_actuator_id = actuator_id;
            }
            continue;
        }

        if (fallback_actuator_id < 0) {
            fallback_actuator_id = actuator_id;
        }

        if (ids.motor < 0 && (EndsWith(actuator_name, "_motor") ||
                              LooksLikeMotorActuator(model, actuator_id))) {
            ids.motor = actuator_id;
            continue;
        }
        if (ids.position < 0 && (EndsWith(actuator_name, "_position") ||
                                 EndsWith(actuator_name, "_pos") ||
                                 LooksLikePositionActuator(model, actuator_id))) {
            ids.position = actuator_id;
            continue;
        }
        if (ids.velocity < 0 && (EndsWith(actuator_name, "_velocity") ||
                                 EndsWith(actuator_name, "_vel") ||
                                 LooksLikeVelocityActuator(model, actuator_id))) {
            ids.velocity = actuator_id;
        }
    }

    const int named_motor_id = mj_name2id(model, mjOBJ_ACTUATOR, (joint_name + "_motor").c_str());
    if (named_motor_id >= 0) {
        ids.motor = named_motor_id;
    }
    const int named_position_id = mj_name2id(model, mjOBJ_ACTUATOR, (joint_name + "_position").c_str());
    if (named_position_id >= 0) {
        ids.position = named_position_id;
    }
    const int named_velocity_id = mj_name2id(model, mjOBJ_ACTUATOR, (joint_name + "_velocity").c_str());
    if (named_velocity_id >= 0) {
        ids.velocity = named_velocity_id;
    }

    const int named_joint_id = mj_name2id(model, mjOBJ_ACTUATOR, joint_name.c_str());
    if (ids.motor < 0 && named_joint_id >= 0 &&
        !LooksLikeCustomAffineActuator(model, named_joint_id)) {
        ids.motor = named_joint_id;
    }
    if (ids.position < 0 && custom_affine_actuator_id >= 0) {
        ids.position = custom_affine_actuator_id;
    }
    if (ids.motor < 0 && ids.position < 0 && ids.velocity < 0) {
        ids.motor = fallback_actuator_id;
    }
    return ids;
}
#endif

} // namespace

#ifdef GOBOT_HAS_MUJOCO
struct MuJoCoPhysicsWorld::PendingArtifactState {
    std::unique_ptr<mjSpec, mujoco_detail::SpecDeleter> spec;
    mujoco_detail::InitialStateKeyframeData keyframe;
};
#endif

MuJoCoPhysicsWorld::MuJoCoPhysicsWorld()
    : available_(IsBackendAvailable()) {
    if (!available_) {
        SetLastError(GetUnavailableReason());
    }
}

MuJoCoPhysicsWorld::~MuJoCoPhysicsWorld() {
#ifdef GOBOT_HAS_MUJOCO
    FreeModel();
#endif
}

bool MuJoCoPhysicsWorld::IsBackendAvailable() {
#ifdef GOBOT_HAS_MUJOCO
    return true;
#else
    return false;
#endif
}

std::string MuJoCoPhysicsWorld::GetUnavailableReason() {
#ifdef GOBOT_HAS_MUJOCO
    return {};
#else
    return "MuJoCo support is not enabled. Configure with -DGOB_BUILD_MUJOCO=ON and provide the MuJoCo SDK/package.";
#endif
}

PhysicsBackendType MuJoCoPhysicsWorld::GetBackendType() const {
    return PhysicsBackendType::MuJoCoCpu;
}

bool MuJoCoPhysicsWorld::IsAvailable() const {
    return available_;
}

const std::string& MuJoCoPhysicsWorld::GetLastError() const {
    return last_error_;
}

PhysicsBackendCapabilities MuJoCoPhysicsWorld::GetCapabilities() const {
    PhysicsBackendCapabilities capabilities;
    capabilities.environment_batch = true;
    capabilities.masked_reset = true;
    capabilities.runtime_checkpoint = true;
    capabilities.exact_contact_wrench = true;
    capabilities.dynamic_attachments = true;
    capabilities.sensor_batch = true;
    return capabilities;
}

const PhysicsSceneArtifact* MuJoCoPhysicsWorld::GetSceneArtifact() const {
#ifdef GOBOT_HAS_MUJOCO
    std::scoped_lock lock(artifact_mutex_);
    if (!artifact_xml_ready_ && pending_artifact_ && pending_artifact_->spec) {
        std::string serialize_error;
        if (mujoco_detail::SerializeCompiledSpec(
                    pending_artifact_->spec.get(),
                    pending_artifact_->keyframe,
                    &scene_artifact_.content,
                    &scene_artifact_.content_digest,
                    &serialize_error)) {
            artifact_xml_ready_ = true;
            pending_artifact_.reset();
        } else {
            LOG_ERROR("Failed to lazily serialize compiled MuJoCo scene artifact: {}", serialize_error);
            return nullptr;
        }
    }
    return scene_artifact_.content.empty() ? nullptr : &scene_artifact_;
#else
    return scene_artifact_.content.empty() ? nullptr : &scene_artifact_;
#endif
}

void MuJoCoPhysicsWorld::SetSettings(const PhysicsWorldSettings& settings) {
#ifdef GOBOT_HAS_MUJOCO
    PhysicsWorldSettings effective = settings;
    if (model_ != nullptr) {
        // Build-time allocations (arena memory budget & pre-allocated dynamic equality slots)
        // cannot be resized on an already-compiled mjModel without rebuilding the world.
        effective.mujoco_solver.memory_size_mb = settings_.mujoco_solver.memory_size_mb;
        effective.dynamic_attachment_pool = settings_.dynamic_attachment_pool;
    }
    PhysicsWorld::SetSettings(effective);
    if (auto* template_model = static_cast<mjModel*>(model_)) {
        ApplyMuJoCoOptions(&template_model->opt, settings_);
    }
    if (!batch_runtime_) {
        return;
    }
    const std::size_t env_count = GetEnvironmentCount();
    for (std::size_t env = 0; env < env_count; ++env) {
        mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(env));
        if (auto* model = static_cast<mjModel*>(ModelForEnvironment(env))) {
            ApplyMuJoCoOptions(&model->opt, settings_);
        }
    }
#else
    PhysicsWorld::SetSettings(settings);
#endif
}

bool MuJoCoPhysicsWorld::Build(PhysicsSceneSnapshot scene_snapshot) {
    GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::Build");
    PhysicsWorld::Build(std::move(scene_snapshot));

    if (!available_) {
        SetLastError(GetUnavailableReason());
        return false;
    }

#ifdef GOBOT_HAS_MUJOCO
    FreeModel();
    mujoco_detail::CompiledModel compiled;
    mujoco_detail::CompileModelOptions compile_options;
    compile_options.serialize_xml = false;
    if (!mujoco_detail::CompileModel(scene_snapshot_, settings_, compile_options, &compiled, &last_error_)) {
        return false;
    }
    model_ = compiled.model.release();
    authoritative_initial_ctrl_ = compiled.initial_state_keyframe.ctrl;
    {
        std::scoped_lock lock(artifact_mutex_);
        scene_artifact_ = std::move(compiled.artifact);
        if (compiled.spec) {
            auto pending = std::make_unique<PendingArtifactState>();
            pending->spec = std::move(compiled.spec);
            pending->keyframe = std::move(compiled.initial_state_keyframe);
            pending_artifact_ = std::move(pending);
            artifact_xml_ready_ = false;
        } else {
            pending_artifact_.reset();
            artifact_xml_ready_ = !scene_artifact_.content.empty();
        }
    }
    dynamic_attachment_capacity_ = {
            compiled.dynamic_weld_eq_ids.size(),
            compiled.dynamic_connect_eq_ids.size()};
    dynamic_attachment_eq_ids_.clear();
    dynamic_attachment_eq_ids_.reserve(dynamic_attachment_capacity_.TotalSlots());
    dynamic_attachment_eq_ids_.insert(dynamic_attachment_eq_ids_.end(),
                                      compiled.dynamic_weld_eq_ids.begin(),
                                      compiled.dynamic_weld_eq_ids.end());
    dynamic_attachment_eq_ids_.insert(dynamic_attachment_eq_ids_.end(),
                                      compiled.dynamic_connect_eq_ids.begin(),
                                      compiled.dynamic_connect_eq_ids.end());
    for (std::size_t index = 0; index < compiled.robot_prefixes.size(); ++index) {
        robot_bindings_.push_back({index, std::move(compiled.robot_prefixes[index])});
    }
    BuildLinkBindings();
    BuildShapeBindings();
    BuildAttachmentPadBindings();
    BuildJointBindings();
    BuildSensorBindings();

    if (!ConfigureEnvironmentBatch(1)) {
        return false;
    }
    last_error_.clear();
    return true;
#else
    return false;
#endif
}

bool MuJoCoPhysicsWorld::BuildFromCompiledBundle(
        PhysicsSceneSnapshot scene_snapshot,
        const PhysicsBundleContract& contract,
        PhysicsBundleVerificationReport* out_report) {
    GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::BuildFromCompiledBundle");
    auto fail = [&](const char* code, std::string message) {
        SetLastError(message);
        if (out_report != nullptr) {
            *out_report = {};
            out_report->ok = false;
            out_report->error_code = code;
            out_report->error = std::move(message);
        }
        return false;
    };

    if (!available_) {
        return fail("backend_unavailable", GetUnavailableReason());
    }

#ifdef GOBOT_HAS_MUJOCO
    if (contract.robots.size() != scene_snapshot.robots.size()) {
        return fail("model_descriptor_mismatch",
                    fmt::format("Compiled bundle robot count ({}) disagrees with snapshot robot count ({}).",
                                contract.robots.size(), scene_snapshot.robots.size()));
    }
    for (std::size_t i = 0; i < contract.robots.size(); ++i) {
        if (contract.robots[i].name != scene_snapshot.robots[i].name) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Compiled bundle robot[{}] name '{}' disagrees with snapshot robot '{}'.",
                                    i, contract.robots[i].name, scene_snapshot.robots[i].name));
        }
    }

    std::unique_ptr<mjModel, mujoco_detail::ModelDeleter> loaded_model;
    std::unique_ptr<mjData, mujoco_detail::DataDeleter> loaded_data;
    PhysicsBundleVerificationReport report;
    std::vector<int> dynamic_eq_ids;
    if (!mujoco_detail::LoadAndVerifyBundleModel(
                contract, &loaded_model, &loaded_data, &report, &dynamic_eq_ids)) {
        SetLastError(report.error.empty() ? "Failed to verify compiled MuJoCo scene bundle." : report.error);
        if (out_report != nullptr) {
            *out_report = std::move(report);
        }
        return false;
    }
    loaded_data.reset();

    PhysicsWorld::Build(std::move(scene_snapshot));
    ClearExternalForces();
    ClearDeformableExternalForces();
    FreeModel();

    model_ = loaded_model.release();

    scene_artifact_ = {};
    scene_artifact_.schema_version = 3;
    scene_artifact_.backend = PhysicsBackendType::MuJoCoCpu;
    scene_artifact_.producer = "gobot_scene_bundle";
    scene_artifact_.format = "mjcf";
    scene_artifact_.content = contract.compiled_xml_bytes;
    if (!contract.content_digest.empty()) {
        scene_artifact_.content_digest = contract.content_digest;
    } else {
        std::uint64_t digest = 14695981039346656037ULL;
        for (const unsigned char byte : contract.compiled_xml_bytes) {
            digest ^= byte;
            digest *= 1099511628211ULL;
        }
        scene_artifact_.content_digest = fmt::format("fnv1a64:{:016x}", digest);
    }
    scene_artifact_.nq = report.nq;
    scene_artifact_.nv = report.nv;
    scene_artifact_.nu = report.nu;
    scene_artifact_.nbody = report.nbody;
    scene_artifact_.njoint = report.njoint;
    scene_artifact_.ngeom = report.ngeom;
    scene_artifact_.nsensor = report.nsensor;
    scene_artifact_.nhfield = report.nhfield;
    scene_artifact_.dynamic_weld_slot_count = contract.dynamic_weld_slot_count;
    scene_artifact_.dynamic_connect_slot_count = contract.dynamic_connect_slot_count;
    scene_artifact_.robot_names.reserve(contract.robots.size());
    scene_artifact_.robot_prefixes.reserve(contract.robots.size());
    robot_bindings_.reserve(contract.robots.size());
    for (std::size_t index = 0; index < contract.robots.size(); ++index) {
        scene_artifact_.robot_names.push_back(contract.robots[index].name);
        scene_artifact_.robot_prefixes.push_back(contract.robots[index].runtime_prefix);
        robot_bindings_.push_back({index, contract.robots[index].runtime_prefix});
    }
    {
        std::scoped_lock lock(artifact_mutex_);
        pending_artifact_.reset();
        artifact_xml_ready_ = !scene_artifact_.content.empty();
    }

    dynamic_attachment_capacity_ = {
            contract.dynamic_weld_slot_count,
            contract.dynamic_connect_slot_count};
    dynamic_attachment_eq_ids_ = std::move(dynamic_eq_ids);

    has_bundle_initial_state_ = true;
    bundle_initial_qpos_ = report.initial_qpos;
    bundle_initial_qvel_ = report.initial_qvel;
    authoritative_initial_ctrl_ = report.initial_ctrl;

    BuildLinkBindings();
    BuildShapeBindings();
    BuildAttachmentPadBindings();
    BuildJointBindings();
    BuildSensorBindings();

    if (!ConfigureEnvironmentBatch(1)) {
        const std::string batch_error =
                last_error_.empty() ? "Failed to initialize MuJoCo batch runtime for bundle." : last_error_;
        FreeModel();
        return fail("model_load_failed", batch_error);
    }

    if (out_report != nullptr) {
        *out_report = std::move(report);
    }
    last_error_.clear();
    return true;
#else
    GOB_UNUSED(scene_snapshot);
    GOB_UNUSED(contract);
    return fail("backend_unavailable", GetUnavailableReason());
#endif
}

bool MuJoCoPhysicsWorld::QueryGeneralizedState(PhysicsGeneralizedState* out_state,
                                               std::size_t environment_index) const {
    if (out_state == nullptr) {
        return false;
    }
    *out_state = {};
#ifdef GOBOT_HAS_MUJOCO
    if (!available_ || !IsEnvironmentIndexValid(environment_index)) {
        return false;
    }
    mujoco_detail::MuJoCoBatch::Lease runtime_access(
            batch_runtime_.get(), static_cast<int>(environment_index));
    const auto* model = static_cast<const mjModel*>(ModelForEnvironment(environment_index));
    const auto* data = static_cast<const mjData*>(DataForEnvironment(environment_index));
    if (model == nullptr || data == nullptr) {
        return false;
    }
    out_state->sim_time_s = static_cast<double>(data->time);
    if (model->nq > 0) {
        if (model->qpos0 != nullptr) {
            out_state->qpos0.assign(model->qpos0, model->qpos0 + model->nq);
        }
        if (data->qpos != nullptr) {
            out_state->qpos.assign(data->qpos, data->qpos + model->nq);
        }
    }
    if (model->nv > 0) {
        if (data->qvel != nullptr) {
            out_state->qvel.assign(data->qvel, data->qvel + model->nv);
        }
        if (data->qacc != nullptr) {
            out_state->qacc.assign(data->qacc, data->qacc + model->nv);
        }
        if (data->qacc_warmstart != nullptr) {
            out_state->qacc_warmstart.assign(data->qacc_warmstart, data->qacc_warmstart + model->nv);
        }
        if (data->qfrc_applied != nullptr) {
            out_state->qfrc_applied.assign(data->qfrc_applied, data->qfrc_applied + model->nv);
        }
    }
    if (model->nu > 0 && data->ctrl != nullptr) {
        out_state->ctrl.assign(data->ctrl, data->ctrl + model->nu);
    }
    if (model->na > 0 && data->act != nullptr) {
        out_state->act.assign(data->act, data->act + model->na);
    }
    if (model->nbody > 0 && data->xfrc_applied != nullptr) {
        out_state->xfrc_applied.assign(data->xfrc_applied, data->xfrc_applied + 6 * model->nbody);
    }
    if (model->nmocap > 0) {
        if (data->mocap_pos != nullptr) {
            out_state->mocap_pos.assign(data->mocap_pos, data->mocap_pos + 3 * model->nmocap);
        }
        if (data->mocap_quat != nullptr) {
            out_state->mocap_quat.assign(data->mocap_quat, data->mocap_quat + 4 * model->nmocap);
        }
    }
    out_state->dynamic_eq_active.reserve(dynamic_attachment_eq_ids_.size());
    for (const int eq_id : dynamic_attachment_eq_ids_) {
        const std::uint8_t active =
                (eq_id >= 0 && eq_id < model->neq && data->eq_active != nullptr && data->eq_active[eq_id] != 0)
                        ? 1U
                        : 0U;
        out_state->dynamic_eq_active.push_back(active);
    }
    out_state->link_world_poses.reserve(link_bindings_.size());
    for (const MuJoCoLinkBinding& binding : link_bindings_) {
        if (binding.body_id < 0 || binding.body_id >= model->nbody) {
            continue;
        }
        PhysicsGeneralizedLinkPose pose;
        pose.robot_index = binding.robot_index;
        pose.link_index = binding.link_index;
        pose.position_m = {
                static_cast<double>(data->xpos[3 * binding.body_id + 0]),
                static_cast<double>(data->xpos[3 * binding.body_id + 1]),
                static_cast<double>(data->xpos[3 * binding.body_id + 2])};
        pose.quaternion_wxyz = {
                static_cast<double>(data->xquat[4 * binding.body_id + 0]),
                static_cast<double>(data->xquat[4 * binding.body_id + 1]),
                static_cast<double>(data->xquat[4 * binding.body_id + 2]),
                static_cast<double>(data->xquat[4 * binding.body_id + 3])};
        out_state->link_world_poses.push_back(pose);
    }
    return true;
#else
    GOB_UNUSED(environment_index);
    return false;
#endif
}

void MuJoCoPhysicsWorld::Reset() {
    if (!available_) {
        PhysicsWorld::Reset();
        return;
    }

#ifdef GOBOT_HAS_MUJOCO
    if (!batch_runtime_ || GetEnvironmentCount() == 0) {
        PhysicsWorld::Reset();
        return;
    }
    ClearDeformableExternalForces();
    external_forces_.clear();
    const std::size_t environment_count = GetEnvironmentCount();
    for (std::size_t i = 0; i < environment_count; ++i) {
        if (!ResetEnvironment(i)) {
            return;
        }
    }
    last_error_.clear();
#else
    PhysicsWorld::Reset();
#endif
}

bool MuJoCoPhysicsWorld::SetLinkExternalForce(const std::string& robot_name,
                                              const std::string& link_name,
                                              const Vector3& point,
                                              const Vector3& force) {
    if (!PhysicsWorld::SetLinkExternalForce(robot_name, link_name, point, force)) {
        return false;
    }
#ifdef GOBOT_HAS_MUJOCO
    for (std::size_t env = 0; env < env_external_forces_.size(); ++env) {
        if (!SetLinkExternalForceIn(
                    env_external_forces_[env], EnvironmentState(env), robot_name, link_name, point, force)) {
            return false;
        }
    }
#endif
    return true;
}

bool MuJoCoPhysicsWorld::SetEnvironmentLinkExternalForce(std::size_t environment_index,
                                                         const std::string& robot_name,
                                                         const std::string& link_name,
                                                         const Vector3& point,
                                                         const Vector3& force) {
#ifdef GOBOT_HAS_MUJOCO
    if (!IsEnvironmentIndexValid(environment_index) ||
        environment_index >= env_external_forces_.size()) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }
    if (!SetLinkExternalForceIn(env_external_forces_[environment_index],
                                EnvironmentState(environment_index),
                                robot_name,
                                link_name,
                                point,
                                force)) {
        return false;
    }
    if (GetEnvironmentCount() == 1 && environment_index == 0) {
        external_forces_ = env_external_forces_[0];
    }
    last_error_.clear();
    return true;
#else
    return PhysicsWorld::SetEnvironmentLinkExternalForce(
            environment_index, robot_name, link_name, point, force);
#endif
}

bool MuJoCoPhysicsWorld::SetLinkSpringForce(const std::string& robot_name,
                                            const std::string& link_name,
                                            const Vector3& local_point,
                                            const Vector3& target_point,
                                            const Vector3& force_hint) {
    if (!PhysicsWorld::SetLinkSpringForce(robot_name, link_name, local_point, target_point, force_hint)) {
        return false;
    }
#ifdef GOBOT_HAS_MUJOCO
    for (std::size_t env = 0; env < env_external_forces_.size(); ++env) {
        if (!SetLinkSpringForceIn(env_external_forces_[env],
                                  EnvironmentState(env),
                                  robot_name,
                                  link_name,
                                  local_point,
                                  target_point,
                                  force_hint)) {
            return false;
        }
    }
#endif
    return true;
}

bool MuJoCoPhysicsWorld::SetEnvironmentLinkSpringForce(std::size_t environment_index,
                                                       const std::string& robot_name,
                                                       const std::string& link_name,
                                                       const Vector3& local_point,
                                                       const Vector3& target_point,
                                                       const Vector3& force_hint) {
#ifdef GOBOT_HAS_MUJOCO
    if (!IsEnvironmentIndexValid(environment_index) ||
        environment_index >= env_external_forces_.size()) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }
    if (!SetLinkSpringForceIn(env_external_forces_[environment_index],
                              EnvironmentState(environment_index),
                              robot_name,
                              link_name,
                              local_point,
                              target_point,
                              force_hint)) {
        return false;
    }
    if (GetEnvironmentCount() == 1 && environment_index == 0) {
        external_forces_ = env_external_forces_[0];
    }
    last_error_.clear();
    return true;
#else
    return PhysicsWorld::SetEnvironmentLinkSpringForce(
            environment_index, robot_name, link_name, local_point, target_point, force_hint);
#endif
}

void MuJoCoPhysicsWorld::ClearExternalForces() {
    PhysicsWorld::ClearExternalForces();
#ifdef GOBOT_HAS_MUJOCO
    for (auto& forces : env_external_forces_) {
        forces.clear();
    }
    for (std::size_t environment_index = 0; environment_index < GetEnvironmentCount(); ++environment_index) {
        mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
        auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
        if (model != nullptr && model->nbody > 0) {
            auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
            if (data != nullptr) {
                mju_zero(data->xfrc_applied, 6 * model->nbody);
            }
        }
    }
#endif
}

bool MuJoCoPhysicsWorld::ClearEnvironmentExternalForces(std::size_t environment_index) {
#ifdef GOBOT_HAS_MUJOCO
    if (!IsEnvironmentIndexValid(environment_index) ||
        environment_index >= env_external_forces_.size()) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }
    env_external_forces_[environment_index].clear();
    if (GetEnvironmentCount() == 1 && environment_index == 0) {
        external_forces_.clear();
    }
    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    if (model != nullptr && model->nbody > 0) {
        auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
        if (data != nullptr) {
            mju_zero(data->xfrc_applied, 6 * model->nbody);
        }
    }
    last_error_.clear();
    return true;
#else
    return PhysicsWorld::ClearEnvironmentExternalForces(environment_index);
#endif
}

MuJoCoPhysicsWorld::Diagnostics MuJoCoPhysicsWorld::GetDiagnostics() const {
    Diagnostics diagnostics;
#ifdef GOBOT_HAS_MUJOCO
    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), 0);
    const auto* model = static_cast<const mjModel*>(
            batch_runtime_ ? ModelForEnvironment(0) : model_);
    if (model == nullptr) {
        return diagnostics;
    }

    diagnostics.timestep = static_cast<RealType>(model->opt.timestep);
    diagnostics.gravity = Vector3{
            static_cast<RealType>(model->opt.gravity[0]),
            static_cast<RealType>(model->opt.gravity[1]),
            static_cast<RealType>(model->opt.gravity[2])};
    diagnostics.solver = static_cast<PhysicsSolverType>(model->opt.solver);
    diagnostics.integrator = static_cast<PhysicsIntegratorType>(model->opt.integrator);
    diagnostics.cone = static_cast<PhysicsFrictionConeType>(model->opt.cone);
    diagnostics.jacobian = static_cast<PhysicsJacobianType>(model->opt.jacobian);
    diagnostics.iterations = model->opt.iterations;
    diagnostics.line_search_iterations = model->opt.ls_iterations;
    diagnostics.no_slip_iterations = model->opt.noslip_iterations;
    diagnostics.convex_collision_iterations = model->opt.ccd_iterations;
    diagnostics.tolerance = static_cast<RealType>(model->opt.tolerance);
    diagnostics.line_search_tolerance = static_cast<RealType>(model->opt.ls_tolerance);
    diagnostics.no_slip_tolerance = static_cast<RealType>(model->opt.noslip_tolerance);
    diagnostics.convex_collision_tolerance = static_cast<RealType>(model->opt.ccd_tolerance);
    diagnostics.impedance_ratio = static_cast<RealType>(model->opt.impratio);
    diagnostics.enable_multiccd = (model->opt.disableflags & mjDSBL_MULTICCD) == 0;
    diagnostics.disable_nativeccd = (model->opt.disableflags & mjDSBL_NATIVECCD) != 0;
    diagnostics.disable_gravity = (model->opt.disableflags & mjDSBL_GRAVITY) != 0;
    diagnostics.enable_sleep = (model->opt.enableflags & mjENBL_SLEEP) != 0;
    diagnostics.enable_contact_override = (model->opt.enableflags & mjENBL_OVERRIDE) != 0;
    diagnostics.override_margin = static_cast<RealType>(model->opt.o_margin);
    diagnostics.override_solref = Vector2{
            static_cast<RealType>(model->opt.o_solref[0]),
            static_cast<RealType>(model->opt.o_solref[1])};
    diagnostics.override_solimp.assign(5, static_cast<RealType>(0.0));
    for (int i = 0; i < 5; ++i) {
        diagnostics.override_solimp[static_cast<std::size_t>(i)] =
                static_cast<RealType>(model->opt.o_solimp[i]);
    }
    diagnostics.override_friction.assign(5, static_cast<RealType>(0.0));
    for (int i = 0; i < 5; ++i) {
        diagnostics.override_friction[static_cast<std::size_t>(i)] =
                static_cast<RealType>(model->opt.o_friction[i]);
    }
    diagnostics.arena_memory_bytes = static_cast<std::uint64_t>(model->narena);
    diagnostics.actuator_count = model->nu;

    for (const MuJoCoJointBinding& binding : joint_bindings_) {
        if (diagnostics.first_position_actuator_stiffness <= 0.0 &&
            binding.position_actuator_id >= 0 &&
            binding.position_actuator_id < model->nu) {
            const int actuator_id = binding.position_actuator_id;
            diagnostics.first_position_actuator_stiffness =
                    static_cast<RealType>(std::abs(model->actuator_gainprm[
                            mjNGAIN * actuator_id + 0]));
            diagnostics.first_position_actuator_control_limited = model->actuator_ctrllimited[actuator_id];
            diagnostics.first_position_actuator_control_range = Vector2{
                    static_cast<RealType>(model->actuator_ctrlrange[2 * actuator_id + 0]),
                    static_cast<RealType>(model->actuator_ctrlrange[2 * actuator_id + 1])};
            diagnostics.first_position_actuator_force_limited = model->actuator_forcelimited[actuator_id];
            diagnostics.first_position_actuator_force_range = Vector2{
                    static_cast<RealType>(model->actuator_forcerange[2 * actuator_id + 0]),
                    static_cast<RealType>(model->actuator_forcerange[2 * actuator_id + 1])};
            const auto* data = static_cast<const mjData*>(DataForEnvironment(0));
            if (data != nullptr && actuator_id < model->nu) {
                diagnostics.first_position_actuator_control_value =
                        static_cast<RealType>(data->ctrl[actuator_id]);
            }
        }
        if (diagnostics.first_controllable_joint_damping <= 0.0 &&
            binding.dof_address >= 0 &&
            binding.dof_address < model->nv) {
            diagnostics.first_controllable_joint_damping =
                    static_cast<RealType>(model->dof_damping[binding.dof_address]);
        }
    }

    if (model->ngeom > 0) {
        diagnostics.first_collision_friction = Vector3{
                static_cast<RealType>(model->geom_friction[0]),
                static_cast<RealType>(model->geom_friction[1]),
                static_cast<RealType>(model->geom_friction[2])};
        diagnostics.first_collision_contact_dimension = model->geom_condim[0];
        diagnostics.first_collision_solref = Vector2{
                static_cast<RealType>(model->geom_solref[0]),
                static_cast<RealType>(model->geom_solref[1])};
        diagnostics.first_collision_solimp.reserve(mjNIMP);
        for (int index = 0; index < mjNIMP; ++index) {
            diagnostics.first_collision_solimp.push_back(
                    static_cast<RealType>(model->geom_solimp[index]));
        }
    }
#endif
    return diagnostics;
}

std::uint64_t MuJoCoPhysicsWorld::GetArenaMemoryBytes() const {
    return GetDiagnostics().arena_memory_bytes;
}

bool MuJoCoPhysicsWorld::RestoreCompatibleState(const PhysicsSceneState& previous_state) {
    RestoreCompatibleMechanicalState(previous_state);

#ifdef GOBOT_HAS_MUJOCO
    for (const MuJoCoJointBinding& binding : joint_bindings_) {
        if (binding.supports_unified_torque_control ||
            binding.robot_index >= scene_state_.robots.size()) {
            continue;
        }
        PhysicsRobotState& robot_state = scene_state_.robots[binding.robot_index];
        if (binding.joint_index >= robot_state.joints.size()) {
            continue;
        }
        PhysicsJointState& joint_state = robot_state.joints[binding.joint_index];
        if (RequiresUnifiedTorqueControl(joint_state)) {
            joint_state.compensate_bias = false;
            joint_state.joint_gains_override.reset();
            if (joint_state.control_mode == PhysicsJointControlMode::Position) {
                joint_state.target_velocity = 0.0;
                joint_state.target_effort = 0.0;
            } else if (joint_state.control_mode == PhysicsJointControlMode::Velocity) {
                joint_state.target_effort = 0.0;
            }
        }
    }

    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), 0);
    auto* model = static_cast<mjModel*>(ModelForEnvironment(0));
    auto* data = static_cast<mjData*>(DataForEnvironment(0));
    if (model && data) {
        if (!env_external_forces_.empty()) {
            env_external_forces_[0].clear();
            if (GetEnvironmentCount() == 1) {
                external_forces_.clear();
            }
        }
        RestoreBaselineActuatorGains(static_cast<const mjModel*>(model_), model);
        RestoreBaselineDynamicEqualities(0);
        InitializeDynamicAttachmentStatesForEnvironment(0);
        AdvanceDynamicAttachmentGenerationBarrier(0);
        for (MuJoCoJointBinding& binding : joint_bindings_) {
            if (!binding.controllers.empty()) {
                binding.controllers[0].Reset();
                binding.controllers[0].SetGains(settings_.default_joint_gains);
            }
        }
        mujoco_detail::MuJoCoBatch::Reset(model, data);
        if (model->nu > 0 && data->ctrl != nullptr &&
            authoritative_initial_ctrl_.size() == static_cast<std::size_t>(model->nu)) {
            std::copy_n(authoritative_initial_ctrl_.data(), model->nu, data->ctrl);
        }
        // Write restored mechanical state into MuJoCo buffers before evaluating controls
        // so unified torque control, bias compensation, and velocity-dependent envelopes
        // observe the restored (qpos, qvel), then apply the shared control configuration
        // without advancing stateful controller internals (delay/filter/integrator).
        WriteStateToMuJoCoBuffers(0);
        ApplyControlsToMuJoCoInternal(0, RealType{0.0}, /*advance_controller_state=*/false);
        mujoco_detail::MuJoCoBatch::Forward(model, data);
        SyncStateFromMuJoCo(0, /*force_sensor_resample=*/false);
    }
#else
    UpdateSensorGlobalTransformsAndRaycastSensors(scene_state_, 0.0, 0, true);
#endif

    last_error_.clear();
    return true;
}

PhysicsStepResult MuJoCoPhysicsWorld::Step(RealType delta_time) {
    GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::Step");
    if (!available_) {
        SetLastError(GetUnavailableReason());
        return {.error = last_error_};
    }
    if (!std::isfinite(delta_time) || delta_time <= 0.0) {
        SetLastError("MuJoCo step duration must be positive and finite.");
        return {.error = last_error_};
    }

#ifdef GOBOT_HAS_MUJOCO
    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), 0);
    auto* model = static_cast<mjModel*>(ModelForEnvironment(0));
    auto* data = static_cast<mjData*>(DataForEnvironment(0));
    if (!model || !data) {
        SetLastError("MuJoCo world has not been built.");
        return {.error = last_error_};
    }

    auto result = StepEnvironmentTick(0, delta_time);
    if (!result.completed) {
        SetLastError(result.error);
        return result;
    }
    MarkDynamicAttachmentsStepped(0);
    EvaluateAttachmentPadsAfterStep(0, static_cast<double>(result.advanced_time));
    try {
        mujoco_detail::MuJoCoBatch::RefreshKinematics(model, data);
    } catch (const std::exception& error) {
        SetLastError(error.what());
        return {.state_valid = false, .error = error.what()};
    }
    {
        GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::SyncStateFromMuJoCo");
        SyncStateFromMuJoCo(0);
    }
    last_error_.clear();
    return result;
#else
    GOB_UNUSED(delta_time);
    return {.error = GetUnavailableReason()};
#endif
}

bool MuJoCoPhysicsWorld::ConfigureEnvironmentBatch(std::size_t environment_count) {
    if (environment_count == 0) {
        SetLastError("MuJoCo environment batch size must be greater than zero.");
        return false;
    }

    if (!available_) {
        SetLastError(GetUnavailableReason());
        return false;
    }

#ifdef GOBOT_HAS_MUJOCO
    auto* model = static_cast<mjModel*>(model_);
    if (!model) {
        SetLastError("MuJoCo model has not been built.");
        return false;
    }

    if (environment_count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        SetLastError("MuJoCo environment batch is too large.");
        return false;
    }
    try {
        batch_runtime_ = std::make_unique<mujoco_detail::MuJoCoBatch>(
                model, static_cast<int>(environment_count), dynamic_attachment_eq_ids_);
    } catch (const std::exception& error) {
        SetLastError(error.what());
        return false;
    }

    scene_state_ = MakeSceneStateFromSnapshot();
    environment_states_.assign(environment_count, scene_state_);
    external_forces_.clear();
    env_external_forces_.assign(environment_count, {});
    env_contact_recycle_pools_.assign(environment_count, {});
    env_dynamic_attachments_.assign(
            environment_count,
            std::vector<MuJoCoDynamicAttachmentSlot>(dynamic_attachment_eq_ids_.size()));
    env_attachment_pads_.assign(
            environment_count,
            std::vector<MuJoCoAttachmentPadRuntimeSlot>(attachment_pad_bindings_.size()));
    {
        const std::size_t slot_count = dynamic_attachment_eq_ids_.size();
        std::vector<std::vector<std::uint64_t>> next_watermarks(
                environment_count, std::vector<std::uint64_t>(slot_count, 0));
        const std::size_t preserved_envs =
                std::min(environment_count, env_dynamic_attachment_generation_watermarks_.size());
        for (std::size_t i = 0; i < preserved_envs; ++i) {
            if (env_dynamic_attachment_generation_watermarks_[i].size() == slot_count) {
                next_watermarks[i] = env_dynamic_attachment_generation_watermarks_[i];
            }
        }
        env_dynamic_attachment_generation_watermarks_ = std::move(next_watermarks);
    }
    for (MuJoCoJointBinding& binding : joint_bindings_) {
        binding.controllers.assign(environment_count, JointController(settings_.default_joint_gains));
        if (binding.robot_index < scene_snapshot_.robots.size() &&
            binding.joint_index < scene_snapshot_.robots[binding.robot_index].joints.size()) {
            const JointActuatorModel& model =
                    scene_snapshot_.robots[binding.robot_index].joints[binding.joint_index].actuator_model;
            for (JointController& controller : binding.controllers) {
                controller.SetActuatorModel(model);
            }
        }
    }
    for (std::size_t i = 0; i < environment_count; ++i) {
        mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(i));
        auto* environment_model = static_cast<mjModel*>(ModelForEnvironment(i));
        auto* environment_data = static_cast<mjData*>(DataForEnvironment(i));
        RestoreBaselineDynamicEqualities(i);
        InitializeDynamicAttachmentStatesForEnvironment(i);
        AdvanceDynamicAttachmentGenerationBarrier(i);
        mujoco_detail::MuJoCoBatch::Reset(environment_model, environment_data);
        RestoreAuthoritativeInitialStateToMuJoCo(i);
        SyncStateFromMuJoCo(i);
    }

    last_error_.clear();
    return true;
#else
    GOB_UNUSED(environment_count);
    return false;
#endif
}

Ref<PhysicsRuntimeCheckpoint> MuJoCoPhysicsWorld::CaptureCheckpoint() const {
#ifdef GOBOT_HAS_MUJOCO
    static_assert(std::is_same_v<mjtNum, double>);
    Ref<PhysicsRuntimeCheckpoint> checkpoint = PhysicsWorld::CaptureCheckpoint();
    if (!checkpoint.IsValid()) {
        return {};
    }
    const std::size_t environment_count = GetEnvironmentCount();
    checkpoint->env_external_forces_ = env_external_forces_;
    if (!env_external_forces_.empty()) {
        checkpoint->external_forces_ = env_external_forces_[0];
    }
    checkpoint->backend_state_blobs_.resize(environment_count);
    checkpoint->dynamic_attachment_slots_.resize(environment_count);
    checkpoint->attachment_pad_states_.resize(environment_count);
    checkpoint->environment_sim_times_s_.resize(environment_count, 0.0);
    for (std::size_t i = 0; i < environment_count; ++i) {
        checkpoint->backend_state_blobs_[i] = batch_runtime_->Capture(static_cast<int>(i));
        {
            mujoco_detail::MuJoCoBatch::Lease runtime_access(
                    batch_runtime_.get(), static_cast<int>(i));
            const auto* data = static_cast<const mjData*>(DataForEnvironment(i));
            checkpoint->environment_sim_times_s_[i] =
                    data != nullptr ? static_cast<double>(data->time) : 0.0;
        }
        if (i < env_dynamic_attachments_.size()) {
            auto& saved_slots = checkpoint->dynamic_attachment_slots_[i];
            saved_slots.reserve(env_dynamic_attachments_[i].size());
            for (const MuJoCoDynamicAttachmentSlot& slot : env_dynamic_attachments_[i]) {
                PhysicsDynamicAttachmentCheckpointSlot entry;
                entry.active = slot.active;
                entry.pending_first_step = slot.pending_first_step;
                entry.type = slot.type;
                entry.body_a_id = slot.body_a_id;
                entry.body_b_id = slot.body_b_id;
                entry.attachment_id = slot.attachment_id;
                entry.body_a = slot.body_a;
                entry.body_b = slot.body_b;
                entry.attached_at_time_s = slot.attached_at_time_s;
                entry.compliance = slot.compliance;
                saved_slots.push_back(std::move(entry));
            }
        }
        if (i < env_attachment_pads_.size()) {
            auto& saved_pads = checkpoint->attachment_pad_states_[i];
            saved_pads.reserve(env_attachment_pads_[i].size());
            for (const MuJoCoAttachmentPadRuntimeSlot& pad_slot : env_attachment_pads_[i]) {
                PhysicsAttachmentPadCheckpointEntry entry;
                entry.attached = pad_slot.attached && pad_slot.active_handle.IsValid();
                entry.slot = entry.attached ? pad_slot.active_handle.slot
                                            : DynamicAttachmentHandle::kInvalidSlot;
                entry.attached_body = pad_slot.attached_body;
                entry.attached_at_time_s = pad_slot.attached_at_time_s;
                entry.has_measured_pad_frame = pad_slot.has_measured_pad_frame;
                entry.last_pad_origin_world = pad_slot.last_pad_origin_world;
                entry.last_pad_rotation_world = pad_slot.last_pad_rotation_world;
                entry.wrench = pad_slot.wrench;
                entry.overload = pad_slot.overload;
                saved_pads.push_back(std::move(entry));
            }
        }
    }
    checkpoint->controller_states_.reserve(joint_bindings_.size() * environment_count);
    for (const MuJoCoJointBinding& binding : joint_bindings_) {
        if (binding.controllers.size() != environment_count) {
            return {};
        }
        for (const JointController& controller : binding.controllers) {
            checkpoint->controller_states_.push_back(controller.CaptureRuntimeState());
        }
    }
    return checkpoint;
#else
    return {};
#endif
}

bool MuJoCoPhysicsWorld::RestoreCheckpoint(
        const Ref<PhysicsRuntimeCheckpoint>& checkpoint,
        const std::vector<std::size_t>& environment_indices) {
#ifdef GOBOT_HAS_MUJOCO
    static_assert(std::is_same_v<mjtNum, double>);
    std::vector<std::size_t> resolved_indices;
    std::string error;
    if (!ValidateCheckpoint(checkpoint, environment_indices, &resolved_indices, &error)) {
        SetLastError(std::move(error));
        return false;
    }
    const std::size_t environment_count = GetEnvironmentCount();
    if (checkpoint->backend_state_blobs_.size() != environment_count ||
        checkpoint->controller_states_.size() != joint_bindings_.size() * environment_count ||
        checkpoint->dynamic_attachment_slots_.size() != environment_count ||
        checkpoint->attachment_pad_states_.size() != environment_count ||
        checkpoint->environment_sim_times_s_.size() != environment_count) {
        SetLastError("MuJoCo runtime checkpoint payload has incompatible dimensions.");
        return false;
    }
    for (const std::size_t environment_index : resolved_indices) {
        if (checkpoint->backend_state_blobs_[environment_index].empty()) {
            SetLastError("MuJoCo runtime checkpoint payload is empty.");
            return false;
        }
        if (!std::isfinite(checkpoint->environment_sim_times_s_[environment_index]) ||
            checkpoint->environment_sim_times_s_[environment_index] < 0.0) {
            SetLastError("MuJoCo runtime checkpoint simulation time is invalid.");
            return false;
        }
        if (checkpoint->dynamic_attachment_slots_[environment_index].size() !=
            dynamic_attachment_eq_ids_.size()) {
            SetLastError("MuJoCo runtime checkpoint dynamic attachment pool dimensions do not match.");
            return false;
        }
        if (checkpoint->attachment_pad_states_[environment_index].size() !=
            attachment_pad_bindings_.size()) {
            SetLastError("MuJoCo runtime checkpoint attachment pad dimensions do not match.");
            return false;
        }
    }
    for (const std::size_t environment_index : resolved_indices) {
        try {
            batch_runtime_->RestoreSnapshot(static_cast<int>(environment_index),
                                           checkpoint->backend_state_blobs_[environment_index]);
        } catch (const std::exception& error) {
            SetLastError(error.what());
            return false;
        }
        mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
        PhysicsSceneState& restored_state = EnvironmentState(environment_index);
        restored_state = checkpoint->scene_states_[environment_index];
        if (environment_index < env_dynamic_attachments_.size()) {
            // Raise per-slot generation watermarks unconditionally before restoring slots so
            // watermarks never regress and every pre-rollback unconsumed command is invalidated.
            AdvanceDynamicAttachmentGenerationBarrier(environment_index);
            auto& slots = env_dynamic_attachments_[environment_index];
            const auto& saved_slots = checkpoint->dynamic_attachment_slots_[environment_index];
            restored_state.dynamic_attachments.resize(slots.size());
            for (std::size_t s = 0; s < slots.size(); ++s) {
                const auto& src = saved_slots[s];
                auto& dst = slots[s];
                dst.active = src.active;
                dst.pending_first_step = src.pending_first_step;
                dst.type = src.type;
                dst.body_a_id = src.body_a_id;
                dst.body_b_id = src.body_b_id;
                dst.attachment_id = src.attachment_id;
                dst.body_a = src.body_a;
                dst.body_b = src.body_b;
                dst.attached_at_time_s = src.attached_at_time_s;
                dst.compliance = src.compliance;
                // Re-mint strictly monotonic generations on checkpoint restore so all
                // stale pre-rollback and discarded-branch handles are deterministically rejected.
                if (src.active) {
                    const std::uint64_t next_gen = AllocateNextDynamicAttachmentGeneration(
                            environment_index, static_cast<std::uint32_t>(s));
                    dst.handle = DynamicAttachmentHandle{static_cast<std::uint32_t>(s), next_gen};
                    if (environment_index < env_dynamic_attachment_generation_watermarks_.size() &&
                        s < env_dynamic_attachment_generation_watermarks_[environment_index].size()) {
                        env_dynamic_attachment_generation_watermarks_[environment_index][s] = next_gen;
                    }
                } else {
                    dst.handle = DynamicAttachmentHandle{};
                }
                auto& pub = restored_state.dynamic_attachments[s];
                pub.handle = dst.handle;
                pub.attachment_id = dst.attachment_id;
                pub.type = dst.type;
                pub.active = dst.active;
                pub.body_a = dst.body_a;
                pub.body_b = dst.body_b;
                pub.attached_at_time_s = dst.attached_at_time_s;
                pub.compliance = dst.compliance;
            }
        }
        if (environment_index < env_attachment_pads_.size()) {
            auto& pad_slots = env_attachment_pads_[environment_index];
            const auto& saved_pads = checkpoint->attachment_pad_states_[environment_index];
            const auto& dyn_slots = env_dynamic_attachments_[environment_index];
            if (restored_state.attachment_pads.size() != pad_slots.size()) {
                restored_state.attachment_pads.resize(pad_slots.size());
            }
            for (std::size_t p = 0; p < pad_slots.size(); ++p) {
                const auto& src = saved_pads[p];
                auto& dst = pad_slots[p];
                if (src.attached && src.slot < dyn_slots.size() && dyn_slots[src.slot].active) {
                    dst.attached = true;
                    dst.active_handle = dyn_slots[src.slot].handle;
                    dst.attached_body = src.attached_body;
                    dst.attached_at_time_s = src.attached_at_time_s;
                    dst.has_measured_pad_frame = src.has_measured_pad_frame;
                    dst.last_pad_origin_world = src.last_pad_origin_world;
                    dst.last_pad_rotation_world = src.last_pad_rotation_world;
                    dst.last_direct_contact_valid = src.wrench.direct_contact_observable;
                    dst.last_direct_contact_count = src.wrench.direct_contact_count;
                    dst.last_direct_contact_force_world = src.wrench.direct_contact_force_world;
                    dst.last_direct_contact_torque_pad_origin_world =
                            src.wrench.direct_contact_torque_at_ref_world;
                    dst.wrench = src.wrench;
                    dst.overload = src.overload;
                } else {
                    dst = {};
                    dst.wrench.constraint_type = attachment_pad_bindings_[p].constraint_type;
                    dst.wrench.wrench_validity = AttachmentWrenchValidity::Unattached;
                    dst.overload = src.overload;
                }
                const MuJoCoAttachmentPadBinding& binding = attachment_pad_bindings_[p];
                auto& pub = restored_state.attachment_pads[p];
                pub.pad = {binding.robot_name, binding.pad_name};
                pub.host_link_name = binding.host_link_name;
                pub.mechanism = binding.mechanism;
                pub.constraint_type = binding.constraint_type;
                pub.enabled = binding.enabled;
                pub.attached = dst.attached;
                pub.active_handle = dst.active_handle;
                pub.attached_body = dst.attached_body;
                pub.attached_at_time_s = dst.attached_at_time_s;
                pub.wrench = dst.wrench;
                pub.overload = dst.overload;
            }
        }
        for (std::size_t binding_index = 0; binding_index < joint_bindings_.size();
             ++binding_index) {
            MuJoCoJointBinding& binding = joint_bindings_[binding_index];
            JointController& controller = binding.controllers[environment_index];
            if (binding.robot_index < restored_state.robots.size() &&
                binding.joint_index < restored_state.robots[binding.robot_index].joints.size()) {
                const PhysicsJointState& restored_joint =
                        restored_state.robots[binding.robot_index].joints[binding.joint_index];
                controller.SetGains(ResolveEffectiveJointGains(
                        binding, restored_joint, restored_joint.control_mode));
            } else {
                controller.SetGains(settings_.default_joint_gains);
            }
            controller.RestoreRuntimeState(
                    checkpoint->controller_states_[binding_index * environment_count +
                                                   environment_index]);
        }
        SyncStateFromMuJoCo(environment_index);
        // Preserve exact checkpointed sensor state (sample_count, timestamp, noise state, values)
        // so restoring a checkpoint does not spuriously re-sample sensors at the same timestamp.
        const PhysicsSceneState& saved_scene_state = checkpoint->scene_states_[environment_index];
        const std::size_t robot_count =
                std::min(restored_state.robots.size(), saved_scene_state.robots.size());
        for (std::size_t ri = 0; ri < robot_count; ++ri) {
            restored_state.robots[ri].sensors = saved_scene_state.robots[ri].sensors;
        }
        restored_state.loose_sensors = saved_scene_state.loose_sensors;
        if (environment_index < env_external_forces_.size()) {
            if (environment_index < checkpoint->env_external_forces_.size()) {
                env_external_forces_[environment_index] = checkpoint->env_external_forces_[environment_index];
            } else {
                env_external_forces_[environment_index] = checkpoint->external_forces_;
            }
        }
    }
    if (environment_count == 1 && !env_external_forces_.empty()) {
        external_forces_ = env_external_forces_[0];
    } else if (resolved_indices.size() == environment_count) {
        external_forces_ = checkpoint->external_forces_;
    }
    last_error_.clear();
    return true;
#else
    GOB_UNUSED(checkpoint);
    GOB_UNUSED(environment_indices);
    SetLastError(GetUnavailableReason());
    return false;
#endif
}

std::size_t MuJoCoPhysicsWorld::GetEnvironmentCount() const {
#ifdef GOBOT_HAS_MUJOCO
    return batch_runtime_ ? static_cast<std::size_t>(batch_runtime_->num_sims()) : 0;
#else
    return 0;
#endif
}

const PhysicsSceneState* MuJoCoPhysicsWorld::GetEnvironmentState(std::size_t environment_index) const {
#ifdef GOBOT_HAS_MUJOCO
    if (!IsEnvironmentIndexValid(environment_index)) {
        return nullptr;
    }
    return &EnvironmentState(environment_index);
#else
    GOB_UNUSED(environment_index);
    return nullptr;
#endif
}

bool MuJoCoPhysicsWorld::ResetEnvironment(std::size_t environment_index) {
#ifdef GOBOT_HAS_MUJOCO
    if (!IsEnvironmentIndexValid(environment_index)) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }

    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    if (!model || !data) {
        SetLastError("MuJoCo environment data is unavailable.");
        return false;
    }

    if (environment_index < env_external_forces_.size()) {
        env_external_forces_[environment_index].clear();
        if (GetEnvironmentCount() == 1 && environment_index == 0) {
            external_forces_.clear();
        }
    }
    if (has_bundle_initial_state_ && model_ != nullptr) {
        model->opt = static_cast<const mjModel*>(model_)->opt;
    } else {
        ApplyMuJoCoOptions(&model->opt, settings_);
    }
    RestoreBaselineActuatorGains(static_cast<const mjModel*>(model_), model);
    RestoreBaselineDynamicEqualities(environment_index);
    EnvironmentState(environment_index) = MakeSceneStateFromSnapshot();
    InitializeDynamicAttachmentStatesForEnvironment(environment_index);
    AdvanceDynamicAttachmentGenerationBarrier(environment_index);
    for (MuJoCoJointBinding& binding : joint_bindings_) {
        if (environment_index < binding.controllers.size()) {
            binding.controllers[environment_index].Reset();
            binding.controllers[environment_index].SetGains(settings_.default_joint_gains);
        }
    }
    mujoco_detail::MuJoCoBatch::Reset(model, data);
    RestoreAuthoritativeInitialStateToMuJoCo(environment_index);
    SyncStateFromMuJoCo(environment_index);
    last_error_.clear();
    return true;
#else
    GOB_UNUSED(environment_index);
    return false;
#endif
}

bool MuJoCoPhysicsWorld::StepEnvironment(std::size_t environment_index, RealType delta_time) {
    GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::StepEnvironment");
#ifdef GOBOT_HAS_MUJOCO
    if (!IsEnvironmentIndexValid(environment_index)) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }

    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    if (!model || !data) {
        SetLastError("MuJoCo environment data is unavailable.");
        return false;
    }

    const auto result = StepEnvironmentTick(environment_index, delta_time);
    if (!result.completed) {
        SetLastError(result.error);
        return false;
    }
    MarkDynamicAttachmentsStepped(environment_index);
    EvaluateAttachmentPadsAfterStep(environment_index, static_cast<double>(result.advanced_time));
    try {
        mujoco_detail::MuJoCoBatch::RefreshKinematics(model, data);
    } catch (const std::exception& error) {
        SetLastError(error.what());
        return false;
    }
    {
        GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::SyncStateFromMuJoCo");
        SyncStateFromMuJoCo(environment_index);
    }
    last_error_.clear();
    return true;
#else
    GOB_UNUSED(environment_index);
    GOB_UNUSED(delta_time);
    return false;
#endif
}

std::size_t MuJoCoPhysicsWorld::ResolveBatchWorkerCount(std::size_t requested_workers,
                                                        std::size_t environment_count) const {
#ifdef GOBOT_HAS_MUJOCO
    if (environment_count == 0) {
        return 0;
    }
    std::size_t worker_count = requested_workers;
    if (worker_count == 0) {
        worker_count = static_cast<std::size_t>(std::thread::hardware_concurrency());
    }
    if (worker_count == 0) {
        worker_count = 1;
    }
    return std::min(environment_count, worker_count);
#else
    GOB_UNUSED(requested_workers);
    GOB_UNUSED(environment_count);
    return 0;
#endif
}

bool MuJoCoPhysicsWorld::RunEnvironmentBatchTask(std::size_t environment_count,
                                                std::size_t worker_count,
                                                BatchEnvironmentTask task) {
#ifdef GOBOT_HAS_MUJOCO
    if (!batch_runtime_ || !task) {
        SetLastError("MuJoCo batch runtime or task is unavailable.");
        return false;
    }
    try {
        batch_runtime_->Run(static_cast<int>(environment_count),
                           static_cast<int>(ResolveBatchWorkerCount(worker_count, environment_count)),
                           [&](int index) { task(static_cast<std::size_t>(index)); });
        return true;
    } catch (const std::exception& error) {
        SetLastError(error.what());
    } catch (...) {
        SetLastError("MuJoCo batch environment task failed with an unknown error.");
    }
    return false;
#else
    GOB_UNUSED(environment_count);
    GOB_UNUSED(worker_count);
    GOB_UNUSED(task);
    return false;
#endif
}

bool MuJoCoPhysicsWorld::StepEnvironmentBatch(RealType delta_time, std::uint64_t ticks, std::size_t worker_count) {
    return StepEnvironmentBatchInternal(delta_time, ticks, worker_count);
}

bool MuJoCoPhysicsWorld::StepEnvironmentBatchInternal(RealType delta_time,
                                                      std::uint64_t ticks,
                                                      std::size_t worker_count) {
#ifdef GOBOT_HAS_MUJOCO
    if (!std::isfinite(delta_time) || delta_time <= 0) {
        SetLastError("MuJoCo timestep must be finite and positive.");
        return false;
    }
    if (ticks == 0) {
        last_error_.clear();
        return true;
    }

    const std::size_t environment_count = GetEnvironmentCount();
    if (environment_count == 0) {
        SetLastError("MuJoCo environment batch has not been configured.");
        return false;
    }

    if (model_ == nullptr) {
        SetLastError("MuJoCo model has not been built.");
        return false;
    }

    const bool track_intermediate_sensors = (ticks > 1) && HasEnabledBatchSensors();
    mujoco_detail::MuJoCoBatch::Predicate needs_intermediate_kinematics;
    mujoco_detail::MuJoCoBatch::Task after_intermediate_kinematics;
    if (track_intermediate_sensors) {
        needs_intermediate_kinematics = [this](int environment_index) {
            return HasAnySensorDueForEnvironment(static_cast<std::size_t>(environment_index));
        };
        after_intermediate_kinematics = [this](int environment_index) {
            SyncSensorsForBatchTick(static_cast<std::size_t>(environment_index));
        };
    }

    try {
        batch_runtime_->Advance(static_cast<int>(environment_count),
                static_cast<int>(ResolveBatchWorkerCount(worker_count, environment_count)), ticks,
                [this, delta_time](int environment_index) {
                    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
                    if (has_bundle_initial_state_ && model_ != nullptr) {
                        model->opt = static_cast<const mjModel*>(model_)->opt;
                    } else {
                        ApplyMuJoCoOptions(&model->opt, settings_);
                    }
                    model->opt.timestep = delta_time;
                    ApplyControlsToMuJoCo(environment_index, delta_time);
                    ApplyExternalForcesToMuJoCo(environment_index);
                },
                [this, delta_time](int environment_index) {
                    const auto env = static_cast<std::size_t>(environment_index);
                    MarkDynamicAttachmentsStepped(env);
                    EvaluateAttachmentPadsAfterStep(env, static_cast<double>(delta_time));
                },
                {},
                needs_intermediate_kinematics,
                after_intermediate_kinematics);
        for (std::size_t i = 0; i < environment_count; ++i) {
            auto access = batch_runtime_->Access(static_cast<int>(i));
            mujoco_detail::MuJoCoBatch::RefreshKinematics(batch_runtime_->Model(i), batch_runtime_->Data(i));
            SyncStateFromMuJoCo(i);
        }
    } catch (const std::exception& error) {
        SetLastError(error.what());
        return false;
    }

    last_error_.clear();
    return true;
#else
    GOB_UNUSED(delta_time);
    GOB_UNUSED(ticks);
    GOB_UNUSED(worker_count);
    return false;
#endif
}

std::size_t MuJoCoPhysicsWorld::ResolveEnvironmentBatchWorkerCount(std::size_t worker_count) const {
#ifdef GOBOT_HAS_MUJOCO
    return ResolveBatchWorkerCount(worker_count, GetEnvironmentCount());
#else
    GOB_UNUSED(worker_count);
    return 0;
#endif
}

PhysicsRaycastHit MuJoCoPhysicsWorld::RaycastTerrain(const PhysicsRaycastQuery& query) const {
    GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::RaycastTerrain");
#ifdef GOBOT_HAS_MUJOCO
    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), 0);
    if (ModelForEnvironment(0) && DataForEnvironment(0)) {
        return RaycastTerrainWithMuJoCo(query, 0);
    }
#endif
    return RaycastTerrainFallback(query);
}

PhysicsRaycastHit MuJoCoPhysicsWorld::RaycastTerrainForSensor(const PhysicsRaycastQuery& query,
                                                              std::size_t environment_index) const {
#ifdef GOBOT_HAS_MUJOCO
    if (batch_runtime_) {
        if (!IsEnvironmentIndexValid(environment_index)) {
            PhysicsRaycastHit miss;
            miss.origin = query.origin;
            if (query.origin.allFinite() && query.direction.allFinite() &&
                std::isfinite(query.max_distance) &&
                query.direction.squaredNorm() > CMP_EPSILON2 && query.max_distance > 0.0) {
                const Vector3 direction = query.direction.normalized();
                miss.point = query.origin + direction * query.max_distance;
                miss.distance = query.max_distance;
            } else {
                miss.point = query.origin;
                miss.distance = 0.0;
            }
            return miss;
        }
        return RaycastTerrainWithMuJoCo(query, environment_index, /*use_authored_terrain_name=*/true);
    }
#else
    GOB_UNUSED(environment_index);
#endif
    return RaycastTerrainFallback(query, true);
}

#ifdef GOBOT_HAS_MUJOCO
PhysicsRaycastHit MuJoCoPhysicsWorld::RaycastTerrainWithMuJoCo(const PhysicsRaycastQuery& query,
                                                               std::size_t environment_index,
                                                               bool use_authored_terrain_name) const {
    PhysicsRaycastHit result;
    result.origin = query.origin;

    Vector3 direction = query.direction;
    if (!query.origin.allFinite() || !direction.allFinite() || !std::isfinite(query.max_distance) ||
        direction.squaredNorm() <= CMP_EPSILON2 || query.max_distance <= 0.0) {
        result.point = query.origin;
        result.distance = 0.0;
        return result;
    }
    direction.normalize();
    result.point = query.origin + direction * query.max_distance;
    result.distance = query.max_distance;

    if (!batch_runtime_ || !IsEnvironmentIndexValid(environment_index)) {
        return result;
    }

    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    if (!model || !data) {
        return result;
    }

    mjtByte geom_group[mjNGROUP] = {};
    geom_group[std::min(kGobotTerrainGeomGroup, mjNGROUP - 1)] = 1;
    const mjtNum origin[3] = {query.origin.x(), query.origin.y(), query.origin.z()};
    const mjtNum ray_direction[3] = {direction.x(), direction.y(), direction.z()};
    int geom_id = -1;
    mjtNum normal[3] = {0.0, 0.0, 0.0};
    const mjtNum distance = mj_ray(model,
                                   data,
                                   origin,
                                   ray_direction,
                                   geom_group,
                                   1,
                                   -1,
                                   &geom_id,
                                   normal);
    if (!std::isfinite(static_cast<double>(distance)) ||
        distance < 0.0 || distance > query.max_distance ||
        geom_id < 0 || geom_id >= model->ngeom) {
        return result;
    }

    result.hit = true;
    result.distance = static_cast<RealType>(distance);
    result.point = query.origin + direction * result.distance;
    const Vector3 hit_normal(normal[0], normal[1], normal[2]);
    if (hit_normal.allFinite() && hit_normal.squaredNorm() > CMP_EPSILON2) {
        result.normal = hit_normal.normalized();
    }
    if (use_authored_terrain_name &&
        static_cast<std::size_t>(geom_id) < terrain_geom_id_to_name_.size() &&
        !terrain_geom_id_to_name_[static_cast<std::size_t>(geom_id)].empty()) {
        result.terrain_name = terrain_geom_id_to_name_[static_cast<std::size_t>(geom_id)];
    } else {
        result.terrain_name = GetMuJoCoName(model, mjOBJ_GEOM, geom_id);
    }
    return result;
}

void MuJoCoPhysicsWorld::BuildLinkBindings() {
    link_bindings_.clear();
    body_id_to_link_binding_.clear();
    link_body_id_lookup_.clear();

    auto* model = static_cast<mjModel*>(model_);
    if (!model) {
        return;
    }
    body_id_to_link_binding_.assign(static_cast<std::size_t>(std::max<mjtSize>(0, model->nbody)), -1);

    for (std::size_t robot_index = 0; robot_index < scene_state_.robots.size(); ++robot_index) {
        PhysicsRobotState& robot_state = scene_state_.robots[robot_index];
        const std::string prefix = GetRobotPrefix(robot_index);
        if (prefix.empty()) {
            LOG_WARN("MuJoCo has no loaded model prefix for Gobot robot '{}'. Its links will not be synchronized.",
                     robot_state.name);
            continue;
        }

        for (std::size_t link_index = 0; link_index < robot_state.links.size(); ++link_index) {
            PhysicsLinkState& link_state = robot_state.links[link_index];
            const PhysicsLinkSnapshot* link_snapshot = robot_index < scene_snapshot_.robots.size()
                                                               ? FindLinkSnapshot(scene_snapshot_.robots[robot_index],
                                                                                  link_state.link_name)
                                                               : nullptr;
            if (link_snapshot != nullptr && link_snapshot->role == PhysicsLinkRole::VirtualRoot) {
                continue;
            }

            const std::string body_name = prefix + link_state.link_name;
            const int body_id = mj_name2id(model, mjOBJ_BODY, body_name.c_str());
            if (body_id < 0) {
                LOG_WARN("MuJoCo model does not contain body '{}' for Gobot link '{}::{}'. It will not be synchronized.",
                         body_name,
                         robot_state.name,
                         link_state.link_name);
                continue;
            }

            MuJoCoLinkBinding binding;
            binding.robot_index = robot_index;
            binding.link_index = link_index;
            binding.body_id = body_id;
            const int binding_index = static_cast<int>(link_bindings_.size());
            link_bindings_.emplace_back(binding);
            if (body_id >= 0 && static_cast<std::size_t>(body_id) < body_id_to_link_binding_.size()) {
                body_id_to_link_binding_[static_cast<std::size_t>(body_id)] = binding_index;
            }
            std::string key;
            key.reserve(robot_state.name.size() + 1 + link_state.link_name.size());
            key.append(robot_state.name);
            key.push_back('\0');
            key.append(link_state.link_name);
            link_body_id_lookup_.emplace(std::move(key), body_id);
        }
    }

    LOG_INFO("MuJoCo link bindings built: {} of {} Gobot links.",
             link_bindings_.size(),
             scene_state_.total_link_count);
}

void MuJoCoPhysicsWorld::BuildShapeBindings() {
    shape_bindings_.clear();
    geom_id_to_shape_binding_.clear();
    terrain_geom_id_to_name_.clear();
    auto* model = static_cast<mjModel*>(model_);
    if (model == nullptr) {
        return;
    }
    geom_id_to_shape_binding_.assign(static_cast<std::size_t>(std::max<mjtSize>(0, model->ngeom)), -1);
    terrain_geom_id_to_name_.assign(static_cast<std::size_t>(std::max<mjtSize>(0, model->ngeom)), {});
    const auto add_binding = [this, model](const std::string& runtime_name,
                                           const std::string& authored_name,
                                           const std::string& scene_path,
                                           std::uint64_t stable_id) -> int {
        const int geom_id = mj_name2id(model, mjOBJ_GEOM, runtime_name.c_str());
        if (geom_id >= 0) {
            const int binding_index = static_cast<int>(shape_bindings_.size());
            shape_bindings_.push_back({
                    geom_id,
                    authored_name.empty() ? runtime_name : authored_name,
                    scene_path,
                    stable_id});
            if (static_cast<std::size_t>(geom_id) < geom_id_to_shape_binding_.size()) {
                geom_id_to_shape_binding_[static_cast<std::size_t>(geom_id)] = binding_index;
            }
        }
        return geom_id;
    };

    for (std::size_t robot_index = 0; robot_index < scene_snapshot_.robots.size(); ++robot_index) {
        const PhysicsRobotSnapshot& robot = scene_snapshot_.robots[robot_index];
        const std::string prefix = GetRobotPrefix(robot_index);
        for (std::size_t link_index = 0; link_index < robot.links.size(); ++link_index) {
            const PhysicsLinkSnapshot& link = robot.links[link_index];
            for (std::size_t shape_index = 0; shape_index < link.collision_shapes.size(); ++shape_index) {
                const PhysicsShapeSnapshot& shape = link.collision_shapes[shape_index];
                const std::string runtime_name =
                        mujoco_detail::ResolveRobotShapeMuJoCoName(prefix, link, shape, shape_index);
                add_binding(runtime_name, shape.name, shape.scene_path, shape.stable_id);
            }
        }
    }

    const std::vector<std::string> loose_geom_names =
            mujoco_detail::ResolveLooseSceneGeomNames(scene_snapshot_);
    for (std::size_t shape_index = 0;
         shape_index < scene_snapshot_.loose_collision_shapes.size();
         ++shape_index) {
        const PhysicsShapeSnapshot& shape =
                scene_snapshot_.loose_collision_shapes[shape_index];
        if (loose_geom_names[shape_index].empty()) {
            continue;
        }
        add_binding(loose_geom_names[shape_index],
                    shape.name,
                    shape.scene_path,
                    shape.stable_id);
    }

    for (std::size_t terrain_index = 0;
         terrain_index < scene_snapshot_.terrains.size();
         ++terrain_index) {
        const PhysicsTerrainSnapshot& terrain = scene_snapshot_.terrains[terrain_index];
        const std::string authored_terrain_name =
                terrain.name.empty() ? fmt::format("terrain_{}", terrain_index) : terrain.name;
        const std::string terrain_name = SanitizeMuJoCoName(authored_terrain_name);
        const auto register_terrain_geom = [&](const std::string& runtime_name) {
            const int geom_id = add_binding(runtime_name, runtime_name, terrain.scene_path, terrain.stable_id);
            if (geom_id >= 0 && static_cast<std::size_t>(geom_id) < terrain_geom_id_to_name_.size()) {
                terrain_geom_id_to_name_[static_cast<std::size_t>(geom_id)] = authored_terrain_name;
            }
        };
        for (std::size_t box_index = 0; box_index < terrain.boxes.size(); ++box_index) {
            register_terrain_geom(fmt::format("gobot_{}_box_{}", terrain_name, box_index));
        }
        for (std::size_t hfield_index = 0;
             hfield_index < terrain.heightfields.size();
             ++hfield_index) {
            register_terrain_geom(fmt::format("gobot_{}_hfield_{}_geom", terrain_name, hfield_index));
        }
        for (std::size_t mesh_index = 0;
             mesh_index < terrain.mesh_patches.size();
             ++mesh_index) {
            register_terrain_geom(fmt::format("gobot_{}_mesh_{}_geom", terrain_name, mesh_index));
        }
    }
}

void MuJoCoPhysicsWorld::BuildAttachmentPadBindings() {
    attachment_pad_bindings_.clear();

    for (std::size_t robot_index = 0; robot_index < scene_snapshot_.robots.size(); ++robot_index) {
        const PhysicsRobotSnapshot& robot = scene_snapshot_.robots[robot_index];
        for (std::size_t pad_index = 0; pad_index < robot.attachment_pads.size(); ++pad_index) {
            const PhysicsAttachmentPadSnapshot& pad = robot.attachment_pads[pad_index];
            MuJoCoAttachmentPadBinding binding;
            binding.pad_state_index = attachment_pad_bindings_.size();
            binding.robot_index = robot_index;
            binding.pad_index = pad_index;
            binding.robot_name = pad.robot_name.empty() ? robot.name : pad.robot_name;
            binding.pad_name = pad.name;
            binding.host_link_name = pad.link_name;
            binding.pad_in_link_position = pad.local_transform.translation().cast<double>();
            {
                const Eigen::Matrix3d rot = pad.local_transform.rotation().cast<double>();
                Quaterniond q(rot);
                if (q.coeffs().allFinite() && q.norm() > 1.0e-12) {
                    q.normalize();
                    binding.pad_in_link_rotation = q;
                } else {
                    binding.pad_in_link_rotation = Quaterniond::Identity();
                }
            }
            binding.pad_normal_local = pad.pad_normal;
            if (binding.pad_normal_local.allFinite() &&
                binding.pad_normal_local.squaredNorm() > 1.0e-18) {
                binding.pad_normal_local.normalize();
            } else {
                binding.pad_normal_local = Vector3d(0.0, 0.0, 1.0);
            }
            binding.contact_point_offsets = pad.contact_point_offsets;
            binding.mechanism = pad.mechanism;
            binding.constraint_type = pad.constraint_type;
            binding.enabled = pad.enabled;
            binding.engagement_distance = pad.engagement_distance;
            binding.max_alignment_angle_deg = pad.max_alignment_angle_deg;
            binding.min_engaged_points = pad.min_engaged_points;
            binding.overload_limits.max_normal_tension_n = pad.max_normal_tension_n;
            binding.overload_limits.max_tangential_shear_n = pad.max_tangential_shear_n;
            binding.overload_limits.max_total_force_n = pad.max_total_force_n;
            binding.overload_limits.max_peel_moment_nm = pad.max_peel_moment_nm;
            binding.overload_limits.max_twist_moment_nm = pad.max_twist_moment_nm;
            binding.overload_limits.max_total_torque_nm = pad.max_total_torque_nm;
            binding.overload_limits.overload_break_time_s = pad.overload_break_time_s;
            binding.compliance = pad.compliance;

            int host_body_id = -1;
            if (ResolveDynamicAttachmentBodyId({binding.robot_name, binding.host_link_name},
                                               &host_body_id,
                                               nullptr)) {
                binding.host_body_id = host_body_id;
            } else {
                LOG_WARN("MuJoCo model does not contain host body '{}::{}' for AttachmentPad3D '{}'.",
                         binding.robot_name,
                         binding.host_link_name,
                         binding.pad_name);
            }

            attachment_pad_bindings_.emplace_back(std::move(binding));
        }
    }
}

void MuJoCoPhysicsWorld::BuildJointBindings() {
    joint_bindings_.clear();

    auto* model = static_cast<mjModel*>(model_);
    if (!model) {
        return;
    }

    for (std::size_t robot_index = 0; robot_index < scene_state_.robots.size(); ++robot_index) {
        PhysicsRobotState& robot_state = scene_state_.robots[robot_index];
        const std::string prefix = GetRobotPrefix(robot_index);
        if (prefix.empty()) {
            LOG_WARN("MuJoCo has no loaded model prefix for Gobot robot '{}'. Its joints will not be synchronized.",
                     robot_state.name);
            continue;
        }

        for (std::size_t joint_index = 0; joint_index < robot_state.joints.size(); ++joint_index) {
            PhysicsJointState& joint_state = robot_state.joints[joint_index];
            const std::string joint_name = prefix + joint_state.joint_name;
            const int joint_id = mj_name2id(model, mjOBJ_JOINT, joint_name.c_str());
            if (joint_id < 0) {
                LOG_WARN("MuJoCo model does not contain joint '{}' for Gobot joint '{}::{}'. It will not be synchronized.",
                         joint_name,
                         robot_state.name,
                         joint_state.joint_name);
                continue;
            }

            MuJoCoJointBinding binding;
            binding.robot_index = robot_index;
            binding.joint_index = joint_index;
            binding.mujoco_joint_id = joint_id;
            for (int actuator_id = 0; actuator_id < model->nu; ++actuator_id) {
                if (IsActuatorForJoint(model, actuator_id, joint_id)) {
                    binding.all_actuator_ids.push_back(actuator_id);
                }
            }
            const MuJoCoJointActuatorIds actuator_ids = FindActuatorsForJoint(model, joint_id, joint_name);
            binding.motor_actuator_id = actuator_ids.motor;
            binding.position_actuator_id = actuator_ids.position;
            binding.velocity_actuator_id = actuator_ids.velocity;
            if (binding.position_actuator_id >= 0) {
                binding.position_actuator_is_standard =
                        !EndsWith(GetMuJoCoName(model, mjOBJ_ACTUATOR, binding.position_actuator_id), "_affine") &&
                        LooksLikePositionActuator(model, binding.position_actuator_id);
                binding.position_stiffness =
                        std::abs(model->actuator_gainprm[mjNGAIN * binding.position_actuator_id + 0]);
                if (model->actuator_biastype[binding.position_actuator_id] == mjBIAS_AFFINE) {
                    const mjtNum bias_vel = model->actuator_biasprm[mjNBIAS * binding.position_actuator_id + 2];
                    if (bias_vel < -kMuJoCoActuatorEpsilon) {
                        binding.position_damping = static_cast<RealType>(-bias_vel);
                    }
                }
            }
            if (binding.velocity_actuator_id >= 0) {
                binding.velocity_actuator_is_standard =
                        LooksLikeVelocityActuator(model, binding.velocity_actuator_id);
                binding.velocity_damping =
                        std::abs(model->actuator_gainprm[mjNGAIN * binding.velocity_actuator_id + 0]);
            }
            binding.qpos_address = model->jnt_qposadr[joint_id];
            binding.dof_address = model->jnt_dofadr[joint_id];
            binding.joint_type = model->jnt_type[joint_id];
            if (binding.dof_address >= 0 && binding.dof_address < model->nv) {
                binding.passive_damping = static_cast<RealType>(model->dof_damping[binding.dof_address]);
            }

            // Classify actuator topology compatibility for unified composite torque control.
            binding.supports_unified_torque_control = true;
            const auto reject_unified = [&](const std::string& reason) {
                binding.supports_unified_torque_control = false;
                if (binding.unified_torque_control_error.empty()) {
                    binding.unified_torque_control_error = fmt::format(
                            "Joint '{}::{}' does not support unified composite torque control: {}",
                            robot_state.name,
                            joint_state.joint_name,
                            reason);
                }
            };
            if (binding.joint_type != mjJNT_HINGE && binding.joint_type != mjJNT_SLIDE) {
                reject_unified("only 1-DOF revolute and prismatic joints are supported.");
            } else if (binding.dof_address < 0 || binding.dof_address >= model->nv ||
                       binding.qpos_address < 0 || binding.qpos_address >= model->nq) {
                reject_unified("joint has no valid 1-DOF generalized coordinate.");
            }
            const PhysicsJointSnapshot* joint_snapshot =
                    (robot_index < scene_snapshot_.robots.size() &&
                     joint_index < scene_snapshot_.robots[robot_index].joints.size())
                            ? &scene_snapshot_.robots[robot_index].joints[joint_index]
                            : nullptr;
            if (joint_snapshot != nullptr) {
                if (joint_snapshot->affine_actuator_enabled) {
                    reject_unified("affine native actuators are not supported.");
                }
                if (!HasUnitGearVector(joint_snapshot->gear)) {
                    reject_unified("non-unit actuator gear is not supported.");
                }
                if (joint_snapshot->force_upper_limit > joint_snapshot->force_lower_limit &&
                    !IsSymmetricPositiveRange(joint_snapshot->force_lower_limit,
                                              joint_snapshot->force_upper_limit)) {
                    reject_unified("asymmetric joint force limits are not supported.");
                }
            }
            if (model->jnt_actfrclimited[joint_id] &&
                !IsSymmetricPositiveRange(model->jnt_actfrcrange[2 * joint_id + 0],
                                          model->jnt_actfrcrange[2 * joint_id + 1])) {
                reject_unified("asymmetric joint actuator force limits are not supported.");
            }
            for (int actuator_id : binding.all_actuator_ids) {
                if (model->actuator_trntype[actuator_id] != mjTRN_JOINT) {
                    reject_unified("non-joint actuator transmission is not supported.");
                    break;
                }
                if (model->actuator_dyntype[actuator_id] != mjDYN_NONE) {
                    reject_unified("stateful actuator dynamics are not supported.");
                    break;
                }
                if (!HasUnitMuJoCoActuatorGear(model, actuator_id)) {
                    reject_unified("non-unit native actuator gear is not supported.");
                    break;
                }
                const bool is_std_motor =
                        actuator_id == binding.motor_actuator_id &&
                        IsStandardUnitMotorActuator(model, actuator_id);
                const bool is_std_position =
                        actuator_id == binding.position_actuator_id &&
                        IsStandardMutablePositionActuator(model, actuator_id);
                const bool is_std_velocity =
                        actuator_id == binding.velocity_actuator_id &&
                        IsStandardMutableVelocityActuator(model, actuator_id);
                if (!is_std_motor && !is_std_position && !is_std_velocity) {
                    reject_unified("non-standard or affine native actuator topology is not supported.");
                    break;
                }
                if (is_std_motor) {
                    if (model->actuator_forcelimited[actuator_id] &&
                        !IsSymmetricPositiveRange(model->actuator_forcerange[2 * actuator_id + 0],
                                                  model->actuator_forcerange[2 * actuator_id + 1])) {
                        reject_unified("asymmetric motor actuator force limits are not supported.");
                        break;
                    }
                    if (model->actuator_ctrllimited[actuator_id] &&
                        !IsSymmetricPositiveRange(model->actuator_ctrlrange[2 * actuator_id + 0],
                                                  model->actuator_ctrlrange[2 * actuator_id + 1])) {
                        reject_unified("asymmetric motor actuator control limits are not supported.");
                        break;
                    }
                }
            }
            joint_bindings_.emplace_back(std::move(binding));
        }
    }

    LOG_INFO("MuJoCo joint bindings built: {} of {} Gobot joints.",
             joint_bindings_.size(),
             scene_state_.total_joint_count);
}

void MuJoCoPhysicsWorld::BuildSensorBindings() {
    sensor_bindings_.clear();
    raycast_sensor_bindings_.clear();

    auto* model = static_cast<mjModel*>(model_);
    if (!model) {
        return;
    }

    const auto is_raycast_sensor_type = [](PhysicsSensorType type) {
        return type == PhysicsSensorType::RayCast ||
               type == PhysicsSensorType::TerrainHeight ||
               type == PhysicsSensorType::HeightScanner;
    };

    for (std::size_t robot_index = 0; robot_index < scene_state_.robots.size(); ++robot_index) {
        PhysicsRobotState& robot_state = scene_state_.robots[robot_index];
        if (robot_index >= scene_snapshot_.robots.size()) {
            continue;
        }
        const PhysicsRobotSnapshot& robot_snapshot = scene_snapshot_.robots[robot_index];

        for (std::size_t sensor_index = 0; sensor_index < robot_state.sensors.size(); ++sensor_index) {
            if (sensor_index >= robot_snapshot.sensors.size()) {
                continue;
            }
            const PhysicsSensorSnapshot& sensor_snapshot = robot_snapshot.sensors[sensor_index];
            if (!sensor_snapshot.enabled || !is_raycast_sensor_type(sensor_snapshot.type) ||
                sensor_snapshot.sample_offsets.empty()) {
                continue;
            }
            int parent_body_id = -1;
            std::string lookup_key;
            lookup_key.reserve(robot_state.name.size() + 1 + sensor_snapshot.link_name.size());
            lookup_key.append(robot_state.name);
            lookup_key.push_back('\0');
            lookup_key.append(sensor_snapshot.link_name);
            if (const auto it = link_body_id_lookup_.find(lookup_key); it != link_body_id_lookup_.end()) {
                parent_body_id = it->second;
            }
            std::size_t parent_link_index = robot_snapshot.links.size();
            for (std::size_t link_index = 0; link_index < robot_snapshot.links.size(); ++link_index) {
                if (robot_snapshot.links[link_index].name == sensor_snapshot.link_name) {
                    parent_link_index = link_index;
                    break;
                }
            }
            raycast_sensor_bindings_.push_back({
                    /*is_loose=*/false,
                    robot_index,
                    sensor_index,
                    parent_body_id,
                    parent_link_index});
        }

        const std::string prefix = GetRobotPrefix(robot_index);
        if (prefix.empty()) {
            LOG_WARN("MuJoCo has no loaded model prefix for Gobot robot '{}'. Its sensors will not be synchronized.",
                     robot_state.name);
            continue;
        }

        for (std::size_t sensor_index = 0; sensor_index < robot_state.sensors.size(); ++sensor_index) {
            if (sensor_index >= robot_snapshot.sensors.size()) {
                continue;
            }

            const PhysicsSensorSnapshot& sensor_snapshot = robot_snapshot.sensors[sensor_index];
            if (!sensor_snapshot.enabled || sensor_snapshot.channel_names.empty()) {
                continue;
            }

            MuJoCoSensorBinding binding;
            binding.robot_index = robot_index;
            binding.sensor_index = sensor_index;
            std::size_t expected_components = 0;
            std::size_t total_component_dim = 0;
            bool component_bounds_ok = true;

            auto add_component = [&](std::string_view component, std::size_t value_offset) {
                ++expected_components;
                const std::string component_name = SensorComponentName(prefix, sensor_snapshot, component);
                const int sensor_id = mj_name2id(model, mjOBJ_SENSOR, component_name.c_str());
                if (sensor_id < 0 || sensor_id >= model->nsensor) {
                    LOG_WARN("MuJoCo model does not contain sensor '{}' for Gobot sensor '{}::{}::{}'.",
                             component_name,
                             robot_state.name,
                             sensor_snapshot.link_name,
                             sensor_snapshot.name);
                    component_bounds_ok = false;
                    return;
                }
                const int dimension = model->sensor_dim[sensor_id];
                if (dimension <= 0 ||
                    value_offset > sensor_snapshot.channel_names.size() ||
                    static_cast<std::size_t>(dimension) > sensor_snapshot.channel_names.size() - value_offset) {
                    component_bounds_ok = false;
                    return;
                }
                total_component_dim += static_cast<std::size_t>(dimension);
                binding.components.push_back({sensor_id, value_offset});
            };

            switch (sensor_snapshot.type) {
                case PhysicsSensorType::IMU:
                    add_component("orientation", 0);
                    add_component("angular_velocity", 4);
                    add_component("linear_velocity", 7);
                    add_component("linear_acceleration", 10);
                    break;
                case PhysicsSensorType::AngularMomentum:
                    add_component("angular_momentum", 0);
                    break;
                case PhysicsSensorType::Contact:
                    add_component("contact", 0);
                    break;
                case PhysicsSensorType::RayCast:
                case PhysicsSensorType::TerrainHeight:
                case PhysicsSensorType::HeightScanner:
                case PhysicsSensorType::Unknown:
                    break;
            }

            if (expected_components > 0 &&
                component_bounds_ok &&
                binding.components.size() == expected_components &&
                total_component_dim == sensor_snapshot.channel_names.size()) {
                sensor_bindings_.emplace_back(std::move(binding));
            }
        }
    }

    for (std::size_t sensor_index = 0; sensor_index < scene_snapshot_.loose_sensors.size(); ++sensor_index) {
        const PhysicsSensorSnapshot& sensor_snapshot = scene_snapshot_.loose_sensors[sensor_index];
        if (!sensor_snapshot.enabled || !is_raycast_sensor_type(sensor_snapshot.type) ||
            sensor_snapshot.sample_offsets.empty()) {
            continue;
        }
        raycast_sensor_bindings_.push_back({
                /*is_loose=*/true,
                0,
                sensor_index,
                -1,
                0});
    }

    LOG_INFO("MuJoCo sensor bindings built: {} of {} Gobot sensors.",
             sensor_bindings_.size(),
             scene_state_.total_sensor_count);
}

std::string MuJoCoPhysicsWorld::GetRobotPrefix(std::size_t robot_index) const {
    for (const MuJoCoRobotBinding& binding : robot_bindings_) {
        if (binding.robot_index == robot_index) {
            return binding.prefix;
        }
    }

    return {};
}

const MuJoCoPhysicsWorld::MuJoCoJointBinding* MuJoCoPhysicsWorld::FindJointBinding(
        const std::string& robot_name,
        const std::string& joint_name) const {
    for (const MuJoCoJointBinding& binding : joint_bindings_) {
        if (binding.robot_index >= scene_state_.robots.size()) {
            continue;
        }
        const PhysicsRobotState& robot = scene_state_.robots[binding.robot_index];
        if (robot.name != robot_name || binding.joint_index >= robot.joints.size()) {
            continue;
        }
        if (robot.joints[binding.joint_index].joint_name == joint_name) {
            return &binding;
        }
    }
    return nullptr;
}

bool MuJoCoPhysicsWorld::ValidateUnifiedTorqueControlTopology(const std::string& robot_name,
                                                              const std::string& joint_name,
                                                              std::string* error) const {
    const MuJoCoJointBinding* binding = FindJointBinding(robot_name, joint_name);
    if (binding == nullptr) {
        if (error != nullptr) {
            *error = fmt::format(
                    "Joint '{}::{}' has no controllable 1-DOF MuJoCo binding for unified composite torque control.",
                    robot_name,
                    joint_name);
        }
        return false;
    }
    if (!binding->supports_unified_torque_control) {
        if (error != nullptr) {
            *error = binding->unified_torque_control_error.empty()
                             ? fmt::format("Joint '{}::{}' does not support unified composite torque control.",
                                           robot_name,
                                           joint_name)
                             : binding->unified_torque_control_error;
        }
        return false;
    }
    if (error != nullptr) {
        error->clear();
    }
    return true;
}

JointControllerGains MuJoCoPhysicsWorld::ResolveEffectiveJointGains(
        const MuJoCoJointBinding& binding,
        const PhysicsJointState& joint_state,
        PhysicsJointControlMode effective_mode) const {
    if (joint_state.joint_gains_override.has_value()) {
        return *joint_state.joint_gains_override;
    }

    JointControllerGains effective_gains = settings_.default_joint_gains;
    if (binding.position_stiffness > 0.0) {
        effective_gains.position_stiffness = binding.position_stiffness;
    }
    if (effective_mode == PhysicsJointControlMode::Position) {
        if (binding.position_damping > 0.0) {
            effective_gains.velocity_damping = binding.position_damping;
        } else if (binding.velocity_actuator_id >= 0 &&
                   settings_.default_joint_gains.velocity_damping > 0.0) {
            effective_gains.velocity_damping =
                    binding.velocity_damping > 0.0
                            ? binding.velocity_damping
                            : settings_.default_joint_gains.velocity_damping;
        } else if (binding.position_actuator_id >= 0 &&
                   binding.passive_damping > 0.0) {
            effective_gains.velocity_damping = 0.0;
        }
    } else if (effective_mode == PhysicsJointControlMode::Velocity &&
               binding.velocity_damping > 0.0) {
        effective_gains.velocity_damping = binding.velocity_damping;
    }
    return effective_gains;
}

void MuJoCoPhysicsWorld::ResetJointControllerState(std::size_t environment_index,
                                                   const std::string& robot_name,
                                                   const std::string& joint_name) {
    mujoco_detail::MuJoCoBatch::Lease runtime_access(
            batch_runtime_.get(), static_cast<int>(environment_index));
    const auto* baseline_model = static_cast<const mjModel*>(model_);
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));

    for (MuJoCoJointBinding& binding : joint_bindings_) {
        if (binding.robot_index >= scene_state_.robots.size()) {
            continue;
        }
        const PhysicsRobotState& robot = scene_state_.robots[binding.robot_index];
        if (robot.name != robot_name || binding.joint_index >= robot.joints.size()) {
            continue;
        }
        if (robot.joints[binding.joint_index].joint_name == joint_name) {
            if (environment_index < binding.controllers.size()) {
                binding.controllers[environment_index].Reset();
            }
            if (model != nullptr && data != nullptr) {
                if (binding.joint_type != mjJNT_FREE &&
                    binding.joint_type != mjJNT_BALL &&
                    binding.dof_address >= 0 &&
                    binding.dof_address < model->nv) {
                    data->qfrc_applied[binding.dof_address] = 0.0;
                }
                for (int actuator_id : binding.all_actuator_ids) {
                    if (actuator_id < 0 || actuator_id >= model->nu) {
                        continue;
                    }
                    if (baseline_model != nullptr) {
                        RestoreActuatorFromBaseline(baseline_model, model, actuator_id);
                    }
                    data->ctrl[actuator_id] = 0.0;
                    const int act_adr = model->actuator_actadr[actuator_id];
                    const int act_num = model->actuator_actnum[actuator_id];
                    if (act_adr >= 0 && act_num > 0 && act_adr + act_num <= model->na) {
                        mju_zero(data->act + act_adr, act_num);
                    }
                }
            }
            return;
        }
    }
}

bool MuJoCoPhysicsWorld::IsEnvironmentIndexValid(std::size_t environment_index) const {
    return batch_runtime_ && environment_index < GetEnvironmentCount() &&
           environment_index < environment_states_.size();
}

PhysicsSceneState& MuJoCoPhysicsWorld::EnvironmentState(std::size_t environment_index) {
    return environment_index == 0 ? scene_state_ : environment_states_[environment_index];
}

const PhysicsSceneState& MuJoCoPhysicsWorld::EnvironmentState(std::size_t environment_index) const {
    return environment_index == 0 ? scene_state_ : environment_states_[environment_index];
}

void* MuJoCoPhysicsWorld::ModelForEnvironment(std::size_t environment_index) const {
    return batch_runtime_ ? batch_runtime_->Model(static_cast<int>(environment_index)) : nullptr;
}

void* MuJoCoPhysicsWorld::DataForEnvironment(std::size_t environment_index) const {
    return batch_runtime_ ? batch_runtime_->Data(static_cast<int>(environment_index)) : nullptr;
}

PhysicsStepResult MuJoCoPhysicsWorld::StepEnvironmentTick(std::size_t environment_index, RealType delta_time) {
    if (!std::isfinite(delta_time) || delta_time <= 0) {
        return {.state_valid = false, .error = "MuJoCo timestep must be finite and positive."};
    }
    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    if (model == nullptr || data == nullptr) {
        return {.state_valid = false, .error = "MuJoCo environment data is unavailable."};
    }

    if (has_bundle_initial_state_ && model_ != nullptr) {
        model->opt = static_cast<const mjModel*>(model_)->opt;
    } else {
        ApplyMuJoCoOptions(&model->opt, settings_);
    }
    model->opt.timestep = delta_time;
    {
        GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::ApplyControls");
        ApplyControlsToMuJoCo(environment_index, delta_time);
    }
    {
        GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::ApplyExternalForces");
        ApplyExternalForcesToMuJoCo(environment_index);
    }
    return AdvanceMuJoCo(model, data, delta_time);
}

void MuJoCoPhysicsWorld::FreeModel() {
    robot_batch_layout_.reset();
    robot_bindings_.clear();
    {
        std::scoped_lock lock(artifact_mutex_);
        pending_artifact_.reset();
        artifact_xml_ready_ = false;
        scene_artifact_ = {};
    }

    sensor_bindings_.clear();
    raycast_sensor_bindings_.clear();
    link_bindings_.clear();
    body_id_to_link_binding_.clear();
    link_body_id_lookup_.clear();
    shape_bindings_.clear();
    geom_id_to_shape_binding_.clear();
    terrain_geom_id_to_name_.clear();
    attachment_pad_bindings_.clear();
    env_attachment_pads_.clear();
    joint_bindings_.clear();
    dynamic_attachment_capacity_ = {};
    dynamic_attachment_eq_ids_.clear();
    env_dynamic_attachments_.clear();
    env_dynamic_attachment_generation_watermarks_.clear();

    batch_runtime_.reset();
    environment_states_.clear();
    env_external_forces_.clear();
    env_contact_recycle_pools_.clear();
    has_bundle_initial_state_ = false;
    bundle_initial_qpos_.clear();
    bundle_initial_qvel_.clear();
    authoritative_initial_ctrl_.clear();

    if (model_) {
        mj_deleteModel(static_cast<mjModel*>(model_));
        model_ = nullptr;
    }
}
#endif

} // namespace gobot

GOBOT_REGISTRATION {

    Class_<MuJoCoPhysicsWorld>("MuJoCoPhysicsWorld")
            .constructor()(CtorAsRawPtr)
            .method("is_backend_available", &MuJoCoPhysicsWorld::IsBackendAvailable);

    gobot::Type::register_wrapper_converter_for_base_classes<Ref<MuJoCoPhysicsWorld>, Ref<PhysicsWorld>>();

};
