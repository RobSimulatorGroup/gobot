/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "libuipc_solver_session.hpp"

#include "device_coupling_workspace.hpp"

#include <uipc/uipc.h>
#include <uipc/builtin/attribute_name.h>
#include <uipc/core/affine_body_state_accessor_feature.h>
#include <uipc/core/contact_system_feature.h>
#include <uipc/core/finite_element_external_force_accessor_feature.h>
#include <uipc/core/finite_element_state_accessor_feature.h>
#include <uipc/core/soft_position_constraint_accessor_feature.h>
#include <uipc/core/soft_transform_constraint_accessor_feature.h>
#include <uipc/core/solver_control_feature.h>
#include <uipc/core/solver_diagnostics_feature.h>

#include <Eigen/Geometry>
#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gobot::libuipc_solver {
namespace {

using Json = nlohmann::json;
using uipc::Float;
using uipc::IndexT;
using uipc::Matrix4x4;
using uipc::Vector3;
using uipc::core::AffineBodyStateAccessorFeature;
using uipc::core::ContactSystemFeature;
using uipc::core::Engine;
using uipc::core::FiniteElementExternalForceAccessorFeature;
using uipc::core::FiniteElementStateAccessorFeature;
using uipc::core::Scene;
using uipc::core::SoftPositionConstraintAccessorFeature;
using uipc::core::SoftTransformConstraintAccessorFeature;
using uipc::core::SolverControlFeature;
using uipc::core::SolverDiagnostics;
using uipc::core::SolverDiagnosticsFeature;
using uipc::core::SolverRuntimeOptions;
using uipc::core::SubsceneElement;
using uipc::core::World;
using uipc::geometry::Geometry;
using uipc::geometry::SimplicialComplex;
using uipc::geometry::view;

}  // namespace

bool DeviceNativeCouplingEnabled() {
    const char* value = std::getenv("GOBOT_LIBUIPC_DEVICE_NATIVE_COUPLING");
    if (value == nullptr) {
        return true;
    }
    const std::string_view text{value};
    return text != "0" && text != "false" && text != "off";
}

void ValidateOutputFlags(std::uint32_t flags) {
    if ((flags & ~IpcBatchSolverOutputAll) != 0) {
        throw std::runtime_error(
                "libuipc batch output flags contain unknown bits");
    }
}

std::string MakeBatchWorkspaceSuffix() {
    static std::atomic<std::uint64_t> serial{0};
    const auto timestamp = std::chrono::steady_clock::now()
                                   .time_since_epoch()
                                   .count();
    return fmt::format("batch_session_{:x}_{:x}", timestamp,
                       serial.fetch_add(1, std::memory_order_relaxed));
}

bool ContactMasksMatch(const ContactElementRecord& first,
                       const ContactElementRecord& second) {
    return first.always_enabled || second.always_enabled ||
           (first.contact_type & second.contact_affinity) != 0U ||
           (second.contact_type & first.contact_affinity) != 0U;
}

void WriteError(char* destination, std::size_t capacity, std::string_view message) {
    if (destination == nullptr || capacity == 0) {
        return;
    }
    const std::size_t count = std::min(capacity - 1, message.size());
    std::memcpy(destination, message.data(), count);
    destination[count] = '\0';
}

Session::Session(const IpcSolverArtifactView& artifact,
                 const IpcSolverModuleConfig& config,
                 std::size_t environment_count,
                 bool external_affine_proxies,
                 std::string workspace_suffix,
                 std::string contact_constitution,
                 double al_ipc_mu_scale_fem,
                 double al_ipc_mu_scale_abd,
                 double al_ipc_toi_threshold,
                 double al_ipc_alpha_lower_bound,
                 double al_ipc_decay_factor,
                 std::uint32_t newton_max_iterations,
                 std::uint32_t line_search_max_iterations,
                 double linear_system_tolerance_rate,
                 bool strict_convergence,
                 std::uint32_t output_flags)
    : environment_count_(environment_count),
      device_index_(config.device_index),
      external_affine_proxies_(external_affine_proxies),
      contact_constitution_(std::move(contact_constitution)),
      exact_contact_wrench_(contact_constitution_ == "ipc"),
      device_native_coupling_enabled_(DeviceNativeCouplingEnabled()),
      output_flags_(output_flags) {
    ValidateConfig(config);
    ValidateOutputFlags(output_flags_);
    if (newton_max_iterations == 0 ||
        line_search_max_iterations == 0 ||
        !std::isfinite(linear_system_tolerance_rate) ||
        linear_system_tolerance_rate <= 0.0) {
        throw std::runtime_error(
                "libuipc solver iteration parameters are invalid");
    }
    if (contact_constitution_ != "ipc" &&
        contact_constitution_ != "al-ipc") {
        throw std::runtime_error(
                "libuipc contact constitution must be 'ipc' or 'al-ipc'");
    }
    const std::array<double, 5> al_parameters{
            al_ipc_mu_scale_fem, al_ipc_mu_scale_abd,
            al_ipc_toi_threshold, al_ipc_alpha_lower_bound,
            al_ipc_decay_factor};
    if (!std::ranges::all_of(al_parameters, [](double value) {
            return std::isfinite(value) && value > 0.0;
        }) ||
        al_ipc_toi_threshold > 1.0 ||
        al_ipc_alpha_lower_bound > 1.0 || al_ipc_decay_factor > 1.0) {
        throw std::runtime_error("libuipc AL-IPC parameters are invalid");
    }
    if (environment_count_ == 0) {
        throw std::runtime_error(
                "libuipc environment count must be positive");
    }
    ActivateDevice();
    ConfigureLibuipc(config);
    const Json manifest = Json::parse(
            std::string_view(artifact.manifest, artifact.manifest_size));
    if ((artifact.schema_version != 3 && artifact.schema_version != 4 &&
         artifact.schema_version != 5) ||
        manifest.value("schema_version", 0) != artifact.schema_version ||
        manifest.value("format", std::string{}) != "gobot-ipc") {
        throw std::runtime_error(
                "libuipc module requires a Gobot IPC schema v3, v4, or v5 artifact");
    }
    for (std::size_t index = 0; index < artifact.blob_count; ++index) {
        const IpcSolverArtifactBlobView& blob = artifact.blobs[index];
        if (blob.id == nullptr || blob.encoding == nullptr || blob.data == nullptr) {
            throw std::runtime_error("IPC artifact contains an invalid blob view");
        }
        blobs_.emplace(blob.id, blob);
    }

    auto engine_config = Engine::default_config();
    engine_config["gpu"]["device"] = config.device_index;
    std::filesystem::path workspace = ResolveWorkspace(config);
    if (!external_affine_proxies_ && !manifest.value("tactile_sensors", Json::array()).empty()) {
        // Each tactile session owns its initial-state dump, including when
        // a new Play starts before the old worker finishes retiring.
        workspace /= "tactile_" + MakeBatchWorkspaceSuffix();
        tactile_workspace_.path = workspace;
        tactile_workspace_.owned = true;
    }
    if (!workspace_suffix.empty()) {
        workspace /= workspace_suffix;
    }
    std::error_code workspace_error;
    std::filesystem::create_directories(workspace, workspace_error);
    if (workspace_error) {
        throw std::runtime_error(
                "cannot create libuipc workspace '" + workspace.string() +
                "': " + workspace_error.message());
    }
    engine_ = std::make_unique<Engine>("cuda", workspace.string(), engine_config);
    world_ = std::make_unique<World>(*engine_);

    auto scene_config = Scene::default_config();
    scene_config["dt"] = config.fixed_time_step;
    scene_config["gravity"] = Vector3{config.gravity[0], config.gravity[1], config.gravity[2]};
    scene_config["contact"]["enable"] = true;
    scene_config["contact"]["d_hat"] = config.contact_activation_distance;
    scene_config["contact"]["friction"]["enable"] =
            config.friction_coefficient > 0.0;
    scene_config["contact"]["constitution"] = contact_constitution_;
    scene_config["contact"]["al-ipc"]["mu_scale_fem"] =
            al_ipc_mu_scale_fem;
    scene_config["contact"]["al-ipc"]["mu_scale_abd"] =
            al_ipc_mu_scale_abd;
    scene_config["contact"]["al-ipc"]["toi_threshold"] =
            al_ipc_toi_threshold;
    scene_config["contact"]["al-ipc"]["alpha_lower_bound"] =
            al_ipc_alpha_lower_bound;
    scene_config["contact"]["al-ipc"]["decay_factor"] =
            al_ipc_decay_factor;
    // Honor Gobot's explicit non-negative contact_resistance and disabled
    // pairs verbatim instead of clamping them into libuipc's scene-wide
    // heuristic kappa corridor.
    scene_config["contact"]["adaptive"]["clamp_explicit_kappa"] = 0;
    // libuipc's strict offline defaults can spend hundreds of Newton
    // iterations resolving driven affine joints.  These are the same
    // tolerances used by its interactive affine-body examples.
    scene_config["newton"]["max_iter"] = newton_max_iterations;
    // Preserve Gobot's fully implicit integration and at least one
    // reassembly after the first displacement. Upstream now defaults to
    // min_iter=0, which can export pre-displacement (zero) friction forces.
    scene_config["newton"]["min_iter"] = 1;
    scene_config["newton"]["semi_implicit"]["enable"] = false;
    scene_config["newton"]["velocity_tol"] = 0.1;
    scene_config["newton"]["transrate_tol"] = 10.0;
    scene_config["newton"]["ccd_tol"] = 5.0e-4;
    scene_config["line_search"]["max_iter"] =
            line_search_max_iterations;
    scene_config["linear_system"]["tol_rate"] =
            linear_system_tolerance_rate;
    scene_config["extras"]["strict_mode"]["enable"] =
            strict_convergence;
    scene_ = std::make_unique<Scene>(scene_config);
    scene_->contact_tabular().default_model(
            config.friction_coefficient, config.contact_resistance);
    const auto contact = scene_->contact_tabular().default_element();

    std::vector<SubsceneElement> subscenes;
    subscenes.reserve(environment_count_);
    if (environment_count_ == 1) {
        subscenes.push_back(scene_->subscene_tabular().default_element());
    } else {
        for (std::size_t environment = 0;
             environment < environment_count_; ++environment) {
            subscenes.push_back(scene_->subscene_tabular().create(
                    fmt::format("environment_{}", environment)));
        }
    }

    const Json deformable_attachments =
            manifest.value("deformable_attachments", Json::array());
    std::vector<DeformableAttachmentSpec> attachment_specs =
            ParseDeformableAttachments(
                    manifest.value("deformable_bodies", Json::array()),
                    manifest.value("couplings", Json::array()),
                    deformable_attachments);
    Json bodies = manifest.value("deformable_bodies", Json::array());
    const auto sensors = manifest.value("tactile_sensors", Json::array());
    for (const auto& sensor : sensors) {
        const auto path = sensor.at("path").get<std::string>();
        Json body = sensor;
        body["mesh_blob"] = sensor.at("gel_mesh_blob");
        body["model"] = "volumetric";
        body["self_collision"] = false;
        body["kinematic"] = false;
        body["tactile_gel"] = true;
        if (!sensor.at("attachment").is_null()) {
            DeformableAttachmentSpec spec;
            spec.deformable_path = path;
            spec.rigid_link_path = sensor.at("attachment").at("link_path").get<std::string>();
            spec.strength_rate = sensor.value("attachment_strength", 10000.0);
            for (auto index : sensor.at("stick_vertex_indices"))
                spec.vertex_indices.push_back(index.get<IndexT>());
            attachment_specs.push_back(std::move(spec));
            body["stick_vertex_indices"] = Json::array();
        }
        bodies.push_back(std::move(body));
    }
    has_tactile_ = !sensors.empty();
    BuildDeformables(bodies, attachment_specs, contact, subscenes, config);
    const Json affine_robots = external_affine_proxies_
                                       ? SelectExternalAffineRobots(manifest)
                                       : manifest.value("robots", Json::array());
    BuildAffineBodies(affine_robots, contact, config, subscenes);
    BuildStaticColliders(
            manifest.value("static_colliders", Json::array()), contact,
            config, subscenes);
    ValidateDeformableAttachmentMappings(attachment_specs);
    if (deformable_bodies_.empty()) {
        throw std::runtime_error("libuipc module requires at least one deformable body");
    }

    world_->init(*scene_);
    if (!world_->is_valid()) {
        throw std::runtime_error("libuipc rejected the compiled Gobot scene");
    }
    ResolveDeformableBackendLayout();
    InitializeAccessors();
    InitializeContactForceExport(config.fixed_time_step);
    if (external_affine_proxies_ || has_tactile_) {
        if (world_->frame() != 0 || !world_->dump()) {
            throw std::runtime_error(
                    "libuipc solver could not snapshot its initial state");
        }
        initial_state_dumped_ = true;
    }
    if (!external_affine_proxies_) {
        Refresh(false);
    }
}

Session::~Session() {
    try {
        world_->sync();
        if (external_force_accessor_ != nullptr &&
            external_force_accessor_->has_bound_external_forces()) {
            external_force_accessor_->unbind_external_forces();
        }
        if (soft_position_accessor_ != nullptr &&
            soft_position_accessor_->has_bound_aim_positions()) {
            soft_position_accessor_->unbind_aim_positions();
        }
        if (soft_transform_accessor_ != nullptr &&
            soft_transform_accessor_->has_bound_aim_transforms()) {
            soft_transform_accessor_->unbind_aim_transforms();
        }
    } catch (...) {
        // Destruction must not propagate through the C ABI.
    }
}

void Session::Step(std::uint32_t steps) {
    if (steps == 0) {
        throw std::runtime_error("libuipc step count must be positive");
    }
    const auto start = std::chrono::steady_clock::now();
    for (std::uint32_t index = 0; index < steps; ++index) {
        world_->advance();
        if (!world_->is_valid()) {
            throw std::runtime_error("libuipc world became invalid while stepping");
        }
    }
    world_->retrieve();
    frame_ += steps;
    Refresh(true);
    const auto end = std::chrono::steady_clock::now();
    last_step_latency_ms_ =
            std::chrono::duration<double, std::milli>(end - start).count();
}

void Session::Reset() {
    if (has_tactile_) {
        if (!initial_state_dumped_ || !world_->recover(0))
            throw std::runtime_error("libuipc could not recover the tactile initial state");
        for (const auto& [path, target] : affine_targets_) target->value = target->initial;
        for (const auto& [path, target] : joint_targets_) target->value = target->initial;
        attachment_target_transforms_ = initial_affine_transforms_;
        world_->retrieve();
        frame_ = world_->frame();
        if (frame_ != 0) throw std::runtime_error("invalid tactile reset frame");
        Refresh(false);
        return;
    }
    if (fem_accessor_ != nullptr) {
        auto position = fem_state_->vertices().find<Vector3>(uipc::builtin::position);
        auto velocity = fem_state_->vertices().find<Vector3>(uipc::builtin::velocity);
        std::ranges::copy(initial_fem_positions_, view(*position).begin());
        std::ranges::fill(view(*velocity), Vector3::Zero());
        fem_accessor_->copy_from(*fem_state_);
    }
    if (affine_accessor_ != nullptr) {
        auto transform = affine_state_->instances().find<Matrix4x4>(uipc::builtin::transform);
        auto velocity = affine_state_->instances().find<Matrix4x4>(uipc::builtin::velocity);
        std::ranges::copy(initial_affine_transforms_, view(*transform).begin());
        std::ranges::fill(view(*velocity), Matrix4x4::Zero());
        for (const auto& [path, target] : affine_targets_) {
            target->value = target->initial;
        }
        attachment_target_transforms_ = initial_affine_transforms_;
        for (const auto& [path, target] : joint_targets_) {
            target->value = target->initial;
            auto geometry = target->geometry->geometry().as<SimplicialComplex>();
            auto state = geometry->edges().find<Float>(target->state_attribute);
            auto aim = geometry->edges().find<Float>(target->aim_attribute);
            view(*state)[0] = target->initial;
            view(*aim)[0] = target->initial;
        }
        affine_accessor_->copy_from(*affine_state_);
    }
    world_->retrieve();
    frame_ = 0;
    Refresh(false);
}

void Session::SetAffineTarget(std::string_view path, const double* row_major) {
    const auto found = affine_targets_.find(std::string(path));
    if (found == affine_targets_.end()) {
        throw std::runtime_error("libuipc scene has no affine body '" + std::string(path) + "'");
    }
    Matrix4x4 transform;
    for (std::size_t index = 0; index < 16; ++index) {
        if (!std::isfinite(row_major[index])) {
            throw std::runtime_error("libuipc affine target contains a non-finite value");
        }
        transform(static_cast<Eigen::Index>(index / 4),
                  static_cast<Eigen::Index>(index % 4)) = row_major[index];
    }
    found->second->value = transform;
    const auto attachment_body = affine_output_offsets_.find(
            AffineEnvironmentKey(0, path));
    if (attachment_body != affine_output_offsets_.end()) {
        attachment_target_transforms_.at(attachment_body->second) = transform;
    }
}

void Session::SetJointTarget(std::string_view path, double position) {
    const auto found = joint_targets_.find(std::string(path));
    if (found == joint_targets_.end()) {
        throw std::runtime_error("libuipc scene has no driven joint '" +
                                 std::string(path) + "'");
    }
    if (!std::isfinite(position)) {
        throw std::runtime_error("libuipc joint target contains a non-finite value");
    }
    found->second->value = position;
}

bool Session::IsValid() const {
    return world_->is_valid();
}

SolverDiagnostics Session::GetSolverDiagnostics() const {
    return solver_diagnostics_->diagnostics();
}

void Session::SetRuntimeOptions(const IpcBatchSolverRuntimeOptions& options) {
    solver_control_->set_options(SolverRuntimeOptions{
            options.newton_max_iterations,
            options.line_search_max_iterations,
            options.linear_system_tolerance_rate,
            options.strict_convergence});
}

void Session::ValidateConfig(const IpcSolverModuleConfig& config) {
    if (!std::isfinite(config.fixed_time_step) || config.fixed_time_step <= 0.0 ||
        !std::isfinite(config.friction_coefficient) || config.friction_coefficient < 0.0 ||
        !std::isfinite(config.contact_activation_distance) ||
        config.contact_activation_distance <= 0.0 ||
        !std::isfinite(config.contact_resistance) || config.contact_resistance <= 0.0 ||
        !std::isfinite(config.affine_stiffness) || config.affine_stiffness <= 0.0 ||
        !std::isfinite(config.kinematic_strength) || config.kinematic_strength <= 0.0) {
        throw std::runtime_error("libuipc solver configuration contains invalid values");
    }
    for (double gravity : config.gravity) {
        if (!std::isfinite(gravity)) {
            throw std::runtime_error("libuipc gravity contains a non-finite value");
        }
    }
}

std::string Session::AffineEnvironmentKey(
        std::size_t environment, std::string_view path) {
    return fmt::format("{}#{}", environment, path);
}

std::string Session::ResolveWorkspace(const IpcSolverModuleConfig& config) {
    if (config.workspace != nullptr && config.workspace[0] != '\0') {
        return config.workspace;
    }
    return (std::filesystem::temp_directory_path() / "gobot-libuipc").string();
}

void Session::ConfigureLibuipc(const IpcSolverModuleConfig& config) {
    static std::mutex mutex;
    static std::optional<std::string> configured_directory;
    std::lock_guard lock(mutex);
    std::string directory;
    if (config.backend_module_directory != nullptr &&
        config.backend_module_directory[0] != '\0') {
        directory = config.backend_module_directory;
    } else {
        directory = GOBOT_LIBUIPC_BACKEND_BUILD_DIR;
    }
    directory = std::filesystem::absolute(directory).lexically_normal().string();
    if (configured_directory.has_value() && *configured_directory != directory) {
        throw std::runtime_error(
                "libuipc backend module directory cannot change after the first session");
    }
    if (!configured_directory.has_value()) {
        uipc::init(Json{{"module_dir", directory}});
        uipc::logger::set_level(spdlog::level::warn);
        configured_directory = directory;
    }
}

const IpcSolverArtifactBlobView& Session::FindBlob(
        std::string_view id,
        std::string_view expected_encoding,
        std::string_view description) const {
    const auto found = blobs_.find(std::string(id));
    if (found == blobs_.end()) {
        throw std::runtime_error("IPC artifact is missing mesh blob '" + std::string(id) + "'");
    }
    if (std::string_view(found->second.encoding) != expected_encoding) {
        throw std::runtime_error(std::string(description) +
                                 " blob has unsupported encoding");
    }
    return found->second;
}

void Session::InitializeAccessors() {
    solver_diagnostics_ =
            world_->features().find<SolverDiagnosticsFeature>();
    solver_control_ = world_->features().find<SolverControlFeature>();
    if (solver_diagnostics_ == nullptr || solver_control_ == nullptr) {
        throw std::runtime_error(
                "libuipc CUDA backend has no solver diagnostics/control feature");
    }
    fem_accessor_ = world_->features().find<FiniteElementStateAccessorFeature>();
    if (fem_accessor_ == nullptr) {
        throw std::runtime_error("libuipc CUDA backend has no FEM state accessor");
    }
    fem_state_ = std::make_unique<SimplicialComplex>(fem_accessor_->create_geometry());
    fem_state_->vertices().create<Vector3>(uipc::builtin::position);
    fem_state_->vertices().create<Vector3>(uipc::builtin::velocity);
    external_force_accessor_ = world_->features().find<
            FiniteElementExternalForceAccessorFeature>();
    if (external_force_accessor_ == nullptr) {
        throw std::runtime_error(
                "libuipc CUDA backend has no FEM external-force accessor");
    }

    if (!affine_bodies_.empty()) {
        affine_accessor_ = world_->features().find<AffineBodyStateAccessorFeature>();
        if (affine_accessor_ == nullptr) {
            throw std::runtime_error("libuipc CUDA backend has no affine-body state accessor");
        }
        affine_state_ = std::make_unique<SimplicialComplex>(
                affine_accessor_->create_geometry(
                        0, initial_affine_transforms_.size()));
        affine_state_->instances().create<Matrix4x4>(uipc::builtin::transform);
        affine_state_->instances().create<Matrix4x4>(uipc::builtin::velocity);
        if (external_affine_proxies_) {
            soft_transform_accessor_ =
                    world_->features()
                            .find<SoftTransformConstraintAccessorFeature>();
            if (soft_transform_accessor_ == nullptr) {
                throw std::runtime_error(
                        "libuipc CUDA backend has no soft-transform device accessor");
            }
        }
    }
    if (!deformable_attachment_vertices_.empty()) {
        soft_position_accessor_ =
                world_->features()
                        .find<SoftPositionConstraintAccessorFeature>();
    }
}

void Session::InitializeContactForceExport(double fixed_time_step) {
    contact_forces_.assign(initial_fem_positions_.size() * 3, 0.0);
    affine_contact_wrenches_.assign(initial_affine_transforms_.size() * 6,
                                    0.0);
    inverse_time_step_squared_ =
            1.0 / (fixed_time_step * fixed_time_step);

    // The current libuipc AL pipeline does not expose the simplex contact
    // gradient used by the exact wrench path. The composite provider uses
    // the affine proxy-constraint reaction for AL-IPC instead.
    if (!exact_contact_wrench_) {
        return;
    }

    contact_system_ = world_->features().find<ContactSystemFeature>();
    if (contact_system_ == nullptr) {
        throw std::runtime_error(
                "libuipc CUDA backend has no contact-system feature");
    }

    for (DeformableContactRange& range : deformable_contact_ranges_) {
        auto global_offset = range.geometry->geometry().meta().find<IndexT>(
                uipc::builtin::global_vertex_offset);
        if (global_offset == nullptr) {
            throw std::runtime_error(
                    "libuipc deformable geometry has no global vertex offset");
        }
        const auto offsets = view(*global_offset);
        if (offsets.size() != 1 || offsets[0] < 0) {
            throw std::runtime_error(
                    "libuipc deformable geometry has an invalid global vertex offset");
        }
        range.global_vertex_offset = offsets[0];
    }
    for (AffineContactRange& range : affine_contact_ranges_) {
        auto global_offset = range.geometry->geometry().meta().find<IndexT>(
                uipc::builtin::global_vertex_offset);
        if (global_offset == nullptr) {
            throw std::runtime_error(
                    "libuipc affine geometry has no global vertex offset");
        }
        const auto offsets = view(*global_offset);
        if (offsets.size() != 1 || offsets[0] < 0) {
            throw std::runtime_error(
                    "libuipc affine geometry has an invalid global vertex offset");
        }
        range.global_vertex_offset = offsets[0];
    }

    constexpr std::array<std::string_view, 8> kSimplexContactTypes{
            "PT+N", "EE+N", "PE+N", "PP+N",
            "PT+F", "EE+F", "PE+F", "PP+F"};
    for (const std::string& primitive_type :
         contact_system_->contact_primitive_types()) {
        if (std::ranges::find(kSimplexContactTypes, primitive_type) ==
            kSimplexContactTypes.end()) {
            continue;
        }
        contact_gradient_buffers_.push_back(ContactGradientBuffer{
                primitive_type, std::make_unique<Geometry>()});
    }
    if (contact_gradient_buffers_.empty()) {
        throw std::runtime_error(
                "libuipc CUDA backend has no simplex contact-gradient exporters");
    }
    device_contact_gradient_views_.reserve(
        contact_gradient_buffers_.size());
}

std::optional<std::size_t> Session::FindDeformableVertex(
        IndexT global_vertex) const {
    for (const DeformableContactRange& range : deformable_contact_ranges_) {
        if (global_vertex < range.global_vertex_offset) {
            continue;
        }
        const IndexT relative = global_vertex - range.global_vertex_offset;
        if (static_cast<std::size_t>(relative) < range.vertex_count) {
            return range.output_offset + static_cast<std::size_t>(relative);
        }
    }
    return std::nullopt;
}

std::optional<std::pair<std::size_t, std::size_t>> Session::FindAffineVertex(
        IndexT global_vertex) const {
    for (std::size_t range_index = 0;
         range_index < affine_contact_ranges_.size(); ++range_index) {
        const AffineContactRange& range = affine_contact_ranges_[range_index];
        if (global_vertex < range.global_vertex_offset) {
            continue;
        }
        const IndexT relative = global_vertex - range.global_vertex_offset;
        if (static_cast<std::size_t>(relative) < range.vertex_count) {
            return std::pair{range_index, static_cast<std::size_t>(relative)};
        }
    }
    return std::nullopt;
}

void Session::RefreshContactForces() {
    std::ranges::fill(contact_forces_, 0.0);
    std::ranges::fill(affine_contact_wrenches_, 0.0);
    std::span<const Matrix4x4> affine_transforms;
    if (!affine_contact_ranges_.empty()) {
        auto transforms = affine_state_->instances().find<Matrix4x4>(
                uipc::builtin::transform);
        if (transforms == nullptr) {
            throw std::runtime_error(
                    "libuipc affine state has no transforms for contact wrench export");
        }
        affine_transforms = view(*transforms);
    }
    for (ContactGradientBuffer& buffer : contact_gradient_buffers_) {
        contact_system_->contact_gradient(buffer.primitive_type,
                                           *buffer.geometry);
        auto indices = buffer.geometry->instances().find<IndexT>("i");
        auto gradients = buffer.geometry->instances().find<Vector3>("grad");
        if (indices == nullptr || gradients == nullptr) {
            throw std::runtime_error(
                    "libuipc contact-gradient exporter returned incomplete data");
        }
        const auto index_values = view(*indices);
        const auto gradient_values = view(*gradients);
        if (index_values.size() != gradient_values.size()) {
            throw std::runtime_error(
                    "libuipc contact-gradient exporter returned inconsistent data");
        }
        for (std::size_t index = 0; index < index_values.size(); ++index) {
            // libuipc assembles dt^2 times the physical IPC potential.
            const Vector3 force =
                    -gradient_values[index] * inverse_time_step_squared_;
            if (!force.allFinite()) {
                throw std::runtime_error(
                        "libuipc contact-gradient exporter returned a non-finite force");
            }
            if (const auto output_vertex =
                        FindDeformableVertex(index_values[index]);
                output_vertex.has_value()) {
                for (std::size_t axis = 0; axis < 3; ++axis) {
                    double& value = contact_forces_[*output_vertex * 3 + axis];
                    value += force[static_cast<Eigen::Index>(axis)];
                    if (!std::isfinite(value)) {
                        throw std::runtime_error(
                                "libuipc accumulated a non-finite deformable contact force");
                    }
                }
                continue;
            }
            const auto affine_vertex = FindAffineVertex(index_values[index]);
            if (!affine_vertex.has_value()) {
                continue;
            }
            const AffineContactRange& range =
                    affine_contact_ranges_[affine_vertex->first];
            if (range.output_offset >= affine_transforms.size() ||
                affine_vertex->second >= range.local_vertices.size()) {
                throw std::runtime_error(
                        "libuipc affine contact vertex mapping is out of range");
            }
            const Matrix4x4& transform = affine_transforms[range.output_offset];
            const Vector3 world_point = TransformPoint(
                    transform, range.local_vertices[affine_vertex->second]);
            const Vector3 world_center = TransformPoint(
                    transform, range.local_center_of_mass);
            const Vector3 torque = (world_point - world_center).cross(force);
            if (!torque.allFinite()) {
                throw std::runtime_error(
                        "libuipc accumulated a non-finite affine contact torque");
            }
            for (std::size_t axis = 0; axis < 3; ++axis) {
                double& force_value = affine_contact_wrenches_[
                        range.output_offset * 6 + axis];
                double& torque_value = affine_contact_wrenches_[
                        range.output_offset * 6 + 3 + axis];
                force_value += force[static_cast<Eigen::Index>(axis)];
                torque_value += torque[static_cast<Eigen::Index>(axis)];
                if (!std::isfinite(force_value) ||
                    !std::isfinite(torque_value)) {
                    throw std::runtime_error(
                            "libuipc accumulated a non-finite affine contact wrench");
                }
            }
        }
    }
    AccumulateDeformableAttachmentWrenches();
}

void Session::AccumulateDeformableAttachmentWrenches() {
    if (deformable_attachment_vertices_.empty()) {
        return;
    }
    auto positions = fem_state_->vertices().find<Vector3>(
            uipc::builtin::position);
    if (positions == nullptr) {
        throw std::runtime_error(
                "libuipc FEM state has no positions for attachment wrench export");
    }
    const auto position_values = view(*positions);
    for (const DeformableAttachmentVertex& attachment :
         deformable_attachment_vertices_) {
        if (attachment.deformable_output_offset >= position_values.size() ||
            attachment.affine_output_offset >=
                    attachment_target_transforms_.size()) {
            throw std::runtime_error(
                    "libuipc deformable attachment wrench mapping is out of range");
        }
        const Matrix4x4& transform =
                attachment_target_transforms_[attachment.affine_output_offset];
        const Vector3 target = TransformPoint(
                transform, attachment.link_local_position);
        // SoftPositionConstraint contributes s*m*(x-aim) directly to the
        // incremental potential. Dividing by dt^2 recovers physical force.
        const Vector3 force_on_link =
                attachment.strength_rate * attachment.vertex_mass *
                (position_values[attachment.deformable_output_offset] - target) *
                inverse_time_step_squared_;
        const Vector3 world_center = TransformPoint(
                transform, attachment.link_local_center_of_mass);
        const Vector3 torque_on_link =
                (target - world_center).cross(force_on_link);
        if (!force_on_link.allFinite() || !torque_on_link.allFinite()) {
            throw std::runtime_error(
                    "libuipc deformable attachment produced a non-finite wrench");
        }
        for (std::size_t axis = 0; axis < 3; ++axis) {
            affine_contact_wrenches_[attachment.affine_output_offset * 6 + axis] +=
                    force_on_link[static_cast<Eigen::Index>(axis)];
            affine_contact_wrenches_[attachment.affine_output_offset * 6 + 3 + axis] +=
                    torque_on_link[static_cast<Eigen::Index>(axis)];
        }
    }
}

void Session::Refresh(bool refresh_contact_forces) {
    fem_accessor_->copy_to(*fem_state_);
    const auto positions = view(*fem_state_->vertices().find<Vector3>(uipc::builtin::position));
    const auto velocities = view(*fem_state_->vertices().find<Vector3>(uipc::builtin::velocity));
    positions_.resize(positions.size() * 3);
    velocities_.resize(velocities.size() * 3);
    for (const DeformableContactRange& range :
         deformable_contact_ranges_) {
        for (std::size_t local = 0; local < range.vertex_count; ++local) {
            const std::size_t output = range.output_offset + local;
            const std::size_t backend =
                    range.backend_vertex_offset + local;
            for (std::size_t axis = 0; axis < 3; ++axis) {
                positions_[output * 3 + axis] =
                        positions[backend][static_cast<Eigen::Index>(axis)];
                velocities_[output * 3 + axis] =
                        velocities[backend][static_cast<Eigen::Index>(axis)];
            }
        }
    }
    if (affine_accessor_ != nullptr) {
        affine_accessor_->copy_to(*affine_state_);
        const auto transforms = view(
                *affine_state_->instances().find<Matrix4x4>(uipc::builtin::transform));
        affine_transforms_.resize(transforms.size() * 16);
        for (std::size_t body = 0; body < transforms.size(); ++body) {
            for (std::size_t index = 0; index < 16; ++index) {
                affine_transforms_[body * 16 + index] =
                        transforms[body](static_cast<Eigen::Index>(index / 4),
                                         static_cast<Eigen::Index>(index % 4));
            }
        }
    }
    if (refresh_contact_forces) {
        if (affine_accessor_ != nullptr) {
            affine_accessor_->copy_to(*affine_state_);
        }
        RefreshContactForces();
    } else {
        std::ranges::fill(contact_forces_, 0.0);
        std::ranges::fill(affine_contact_wrenches_, 0.0);
    }
}

}  // namespace gobot::libuipc_solver
