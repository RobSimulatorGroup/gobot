#include "gobot/main/engine_context.hpp"
#include "gobot/scene/node_3d.hpp"
#include <cmath>

#include <utility>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/string_utils.hpp"
#include "gobot/log.hpp"
#include "gobot/main/runtime_scene_owner.hpp"
#include "gobot/physics/physics_scene_compiler.hpp"
#include "gobot/physics/ipc_scene_compiler.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/simulation/simulation_server.hpp"

namespace gobot {

EngineContext::EngineContext(ProjectSettings* project_settings,
                             SimulationServer* simulation_server)
    : project_settings_(project_settings),
      simulation_server_(simulation_server) {
}

EngineContext::~EngineContext() {
    ProjectSettings::Scope project_scope(project_settings_);
    scene_play_lock_count_ = 0;
    if (scene_binding_callback_) scene_binding_callback_(nullptr, scene_epoch_);
    ClearDebugArrows();
    ClearWorld();
    scene_command_stack_.Clear();
    ClearOwnedScene();
}

bool EngineContext::SetProjectPath(const std::string& project_path) {
    if (IsScenePlayActive()) {
        SetLastError("Cannot change project path while a scene play session is active.");
        LOG_WARN("{}", last_error_);
        return false;
    }
    if (project_settings_ == nullptr) {
        SetLastError("ProjectSettings service is not available.");
        return false;
    }

    if (!project_settings_->SetProjectPath(project_path)) {
        SetLastError("Failed to set Gobot project path '" + project_path + "'.");
        return false;
    }

    last_error_.clear();
    return true;
}

const std::string& EngineContext::GetProjectPath() const {
    static const std::string empty;
    return project_settings_ == nullptr ? empty : project_settings_->GetProjectPath();
}

bool EngineContext::LoadScene(const std::string& scene_path) {
    if (IsScenePlayActive()) {
        SetLastError("Cannot load scene while a scene play session is active.");
        return false;
    }
    ProjectSettings::Scope project_scope(project_settings_);
    if (load_scene_callback_) {
        if (!load_scene_callback_(scene_path)) {
            SetLastError("Failed to load scene through active runtime context from '" + scene_path + "'.");
            return false;
        }
        last_error_.clear();
        return true;
    }

    Ref<Resource> resource =
            ResourceLoader::Load(scene_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore);
    Ref<PackedScene> packed_scene = dynamic_pointer_cast<PackedScene>(resource);
    if (!packed_scene.IsValid()) {
        SetLastError("Failed to load PackedScene from '" + scene_path + "'.");
        return false;
    }

    Node* scene_root = packed_scene->Instantiate();
    if (scene_root == nullptr) {
        SetLastError("Failed to instantiate PackedScene from '" + scene_path + "'.");
        return false;
    }

    const std::string normalized_scene_path = NormalizeResourcePath(scene_path);
    SetSceneRoot(scene_root, true, normalized_scene_path.empty() ? scene_path : normalized_scene_path);
    last_error_.clear();
    return true;
}

void EngineContext::SetSceneRoot(Node* scene_root, bool take_ownership, const std::string& scene_path) {
    if (IsScenePlayActive()) {
        SetLastError("Cannot replace scene root while a scene play session is active.");
        LOG_WARN("{}", last_error_);
        return;
    }
    if (scene_root_ == scene_root) {
        owns_scene_root_ = take_ownership;
        if (owns_scene_root_) {
            AttachOwnedSceneToRuntimeTree();
        } else {
            runtime_scene_owner_.reset();
        }
        scene_path_ = scene_path;
        scene_source_path_ = ResolveSceneSourcePath(scene_path_);
        ClearWorld();
        scene_command_stack_.Clear();
        scene_command_stack_.MarkClean();
        AdvanceSceneEpoch();
        if (scene_binding_callback_) scene_binding_callback_(scene_root_, scene_epoch_);
        return;
    }

    ClearWorld();
    ClearOwnedScene();
    scene_command_stack_.Clear();
    scene_command_stack_.MarkClean();
    AdvanceSceneEpoch();
    scene_root_ = scene_root;
    owns_scene_root_ = take_ownership;
    if (owns_scene_root_) {
        AttachOwnedSceneToRuntimeTree();
    }
    scene_path_ = scene_path;
    scene_source_path_ = ResolveSceneSourcePath(scene_path_);
    if (scene_binding_callback_) scene_binding_callback_(scene_root_, scene_epoch_);
}

Node* EngineContext::GetSceneRoot() const {
    return scene_root_;
}

const std::string& EngineContext::GetScenePath() const {
    return scene_path_;
}

const std::string& EngineContext::GetSceneSourcePath() const {
    return scene_source_path_;
}

void EngineContext::SetScenePath(const std::string& scene_path) {
    scene_path_ = scene_path;
    scene_source_path_ = ResolveSceneSourcePath(scene_path_);
}

std::string EngineContext::ResolveSceneSourcePath(const std::string& scene_path) const {
    if (scene_path.empty()) {
        return {};
    }
    ProjectSettings::Scope project_scope(project_settings_);
    return ResolveAbsoluteResourcePath(scene_path);
}

bool EngineContext::SyncMovedScenePath(const std::string& from_path,
                                       const std::string& to_path,
                                       bool is_directory) {
    ProjectSettings::Scope project_scope(project_settings_);
    if (!scene_source_path_.empty()) {
        const std::string resolved_from = ResolveAbsoluteResourcePath(from_path);
        const std::string resolved_to = ResolveAbsoluteResourcePath(to_path);
        if (!resolved_from.empty() && !resolved_to.empty()) {
            std::string rewritten_source;
            if (!RenameResourceFileCommand::RewriteMovedPath(
                        scene_source_path_, resolved_from, resolved_to, is_directory, &rewritten_source)) {
                return false;
            }
            scene_source_path_ = std::move(rewritten_source);
            std::string rewritten_path;
            if (RenameResourceFileCommand::RewriteMovedPath(
                        scene_path_, from_path, to_path, is_directory, &rewritten_path)) {
                scene_path_ = std::move(rewritten_path);
            } else {
                scene_path_ = NormalizeResourcePath(scene_source_path_);
            }
            return true;
        }
    }
    std::string rewritten;
    if (!RenameResourceFileCommand::RewriteMovedPath(
                scene_path_, from_path, to_path, is_directory, &rewritten)) {
        return false;
    }
    scene_path_ = std::move(rewritten);
    scene_source_path_ = ResolveAbsoluteResourcePath(scene_path_);
    return true;
}

std::uint64_t EngineContext::GetSceneEpoch() const {
    return scene_epoch_;
}

bool EngineContext::HasScene() const {
    return scene_root_ != nullptr;
}

void EngineContext::ClearScene() {
    if (IsScenePlayActive()) {
        SetLastError("Cannot clear scene while a scene play session is active.");
        LOG_WARN("{}", last_error_);
        return;
    }
    ClearWorld();
    ClearDebugArrows();
    ClearOwnedScene();
    scene_command_stack_.Clear();
    scene_command_stack_.MarkClean();
    AdvanceSceneEpoch();
    scene_root_ = nullptr;
    owns_scene_root_ = false;
    scene_path_.clear();
    scene_source_path_.clear();
    if (scene_binding_callback_) scene_binding_callback_(nullptr, scene_epoch_);
}

PhysicsBackendType EngineContext::GetBackendType() const {
    return simulation_server_ == nullptr ? PhysicsBackendType::Null : simulation_server_->GetBackendType();
}

bool EngineContext::SetBackendType(PhysicsBackendType backend_type) {
    if (IsScenePlayActive()) {
        SetLastError("Cannot change physics backend while a scene play session is active.");
        LOG_WARN("{}", last_error_);
        return false;
    }
    if (simulation_server_ == nullptr) {
        SetLastError("SimulationServer service is not available.");
        return false;
    }
    simulation_server_->SetBackendType(backend_type);
    last_error_.clear();
    return true;
}

bool EngineContext::BuildWorld() {
    if (IsScenePlayActive()) {
        SetLastError("Cannot build physics world while a scene play session is active.");
        LOG_WARN("{}", last_error_);
        return false;
    }
    if (simulation_server_ == nullptr) {
        SetLastError("SimulationServer service is not available.");
        return false;
    }
    if (scene_root_ == nullptr) {
        SetLastError("Cannot build physics world without a loaded scene.");
        return false;
    }

    if (!simulation_server_->BuildWorldFromScene(scene_root_)) {
        SetLastError(simulation_server_->GetLastError());
        return false;
    }

    last_error_.clear();
    return true;
}

bool EngineContext::RebuildWorld(bool preserve_state) {
    if (IsScenePlayActive()) {
        SetLastError("Cannot rebuild physics world while a scene play session is active.");
        LOG_WARN("{}", last_error_);
        return false;
    }
    if (simulation_server_ == nullptr) {
        SetLastError("SimulationServer service is not available.");
        return false;
    }
    if (scene_root_ == nullptr) {
        SetLastError("Cannot rebuild physics world without a loaded scene.");
        return false;
    }

    if (!simulation_server_->RebuildWorldFromScene(scene_root_, preserve_state)) {
        SetLastError(simulation_server_->GetLastError());
        return false;
    }

    last_error_.clear();
    return true;
}

bool EngineContext::CompilePhysicsSceneSnapshot(const Node* scene_root,
                                                PhysicsSceneSnapshot* snapshot) {
    if (scene_root == nullptr || snapshot == nullptr) {
        SetLastError("Physics snapshot compilation requires a scene and an output.");
        return false;
    }
    CompiledPhysicsScene compiled;
    std::string error;
    if (!PhysicsSceneCompiler::Compile(scene_root, &compiled, &error)) {
        SetLastError(std::move(error));
        return false;
    }
    *snapshot = std::move(compiled.snapshot);
    last_error_.clear();
    return true;
}

bool EngineContext::CompileSceneArtifact(PhysicsBackendType backend_type,
                                         PhysicsSceneArtifact* artifact) {
    return CompileSceneArtifact(scene_root_, backend_type, artifact);
}

bool EngineContext::CompileSceneArtifact(const Node* scene_root,
                                         PhysicsBackendType backend_type,
                                         PhysicsSceneArtifact* artifact) {
    return CompileSceneArtifacts(scene_root, backend_type, artifact);
}

bool EngineContext::CompileSceneArtifacts(PhysicsBackendType backend_type,
                                          PhysicsSceneArtifact* physics,
                                          IpcSceneArtifact* ipc) {
    return CompileSceneArtifacts(scene_root_, backend_type, physics, ipc);
}

bool EngineContext::CompileSceneArtifacts(const Node* scene_root,
                                          PhysicsBackendType backend_type,
                                          PhysicsSceneArtifact* physics,
                                          IpcSceneArtifact* ipc) {
    if (physics == nullptr) {
        SetLastError("Cannot compile a physics artifact into a null output.");
        return false;
    }
    return CompileSnapshotArtifacts(scene_root, backend_type, physics, ipc);
}

bool EngineContext::CompileIpcSceneArtifact(IpcSceneArtifact* artifact) {
    return CompileIpcSceneArtifact(scene_root_, artifact);
}

bool EngineContext::CompileIpcSceneArtifact(const Node* scene_root,
                                            IpcSceneArtifact* artifact) {
    if (artifact == nullptr) {
        SetLastError("Cannot compile an IPC artifact into a null output.");
        return false;
    }
    return CompileSnapshotArtifacts(scene_root, PhysicsBackendType::Null, nullptr, artifact);
}

bool EngineContext::CompileSnapshotArtifacts(const Node* scene_root,
                                             PhysicsBackendType backend_type,
                                             PhysicsSceneArtifact* physics,
                                             IpcSceneArtifact* ipc) {
    if (scene_root == nullptr) {
        SetLastError("Cannot compile an artifact without a loaded scene.");
        return false;
    }
    if (physics != nullptr && simulation_server_ == nullptr) {
        SetLastError("Physics compilation services are not available.");
        return false;
    }
    CompiledPhysicsScene compiled_scene;
    std::string error;
    if (!PhysicsSceneCompiler::Compile(scene_root, &compiled_scene, &error)) {
        SetLastError(std::move(error));
        return false;
    }
    // Publish both outputs only after every requested compiler succeeds.
    PhysicsSceneArtifact physics_result;
    IpcSceneArtifact ipc_result;
    if (ipc != nullptr && !IpcSceneCompiler::Compile(compiled_scene.snapshot, &ipc_result, &error)) {
        SetLastError(std::move(error));
        return false;
    }
    if (physics != nullptr) {
        const PhysicsWorldSettings effective_settings =
                simulation_server_->ResolveEffectiveSettingsForSnapshot(compiled_scene.snapshot);
        if (!PhysicsServer::CompileSceneArtifact(
                    backend_type, std::move(compiled_scene.snapshot),
                    effective_settings, &physics_result, &error)) {
            SetLastError(std::move(error));
            return false;
        }
    }
    if (physics != nullptr) *physics = std::move(physics_result);
    if (ipc != nullptr) *ipc = std::move(ipc_result);
    last_error_.clear();
    return true;
}

void EngineContext::ClearWorld() {
    if (IsScenePlayActive()) {
        SetLastError("Cannot clear physics world while a scene play session is active.");
        LOG_WARN("{}", last_error_);
        return;
    }
    ClearDebugArrows();
    if (simulation_server_ != nullptr) {
        simulation_server_->ClearWorld();
    }
}

bool EngineContext::HasWorld() const {
    return simulation_server_ != nullptr && simulation_server_->HasWorld();
}

bool EngineContext::ResetSimulation() {
    if (simulation_server_ == nullptr) {
        SetLastError("SimulationServer service is not available.");
        return false;
    }
    if (IsScenePlayActive() &&
        scene_root_ != nullptr &&
        simulation_server_->GetSceneRoot() == scene_root_) {
        SetLastError("Cannot reset a physics world bound to the edited scene while a scene play session is active.");
        LOG_WARN("{}", last_error_);
        return false;
    }

    if (!simulation_server_->Reset()) {
        SetLastError(simulation_server_->GetLastError());
        return false;
    }

    last_error_.clear();
    return true;
}

bool EngineContext::StepOnce() {
    if (simulation_server_ == nullptr) {
        SetLastError("SimulationServer service is not available.");
        return false;
    }
    if (IsScenePlayActive() &&
        scene_root_ != nullptr &&
        simulation_server_->GetSceneRoot() == scene_root_) {
        SetLastError("Cannot step a physics world bound to the edited scene while a scene play session is active.");
        LOG_WARN("{}", last_error_);
        return false;
    }

    if (!simulation_server_->StepOnce()) {
        SetLastError(simulation_server_->GetLastError());
        return false;
    }

    last_error_.clear();
    return true;
}

bool EngineContext::StepTicks(std::uint64_t ticks) {
    for (std::uint64_t tick = 0; tick < ticks; ++tick) {
        if (!StepOnce()) {
            return false;
        }
    }
    return true;
}

RealType EngineContext::GetFixedTimeStep() const {
    return simulation_server_ == nullptr ? RealType{0.0} : simulation_server_->GetFixedTimeStep();
}

bool EngineContext::SetFixedTimeStep(RealType fixed_time_step) {
    if (simulation_server_ == nullptr) {
        SetLastError("SimulationServer service is not available.");
        return false;
    }
    simulation_server_->SetFixedTimeStep(fixed_time_step);
    if (!simulation_server_->GetLastError().empty()) {
        SetLastError(simulation_server_->GetLastError());
        return false;
    }
    last_error_.clear();
    return true;
}

int EngineContext::GetMaxSubSteps() const {
    return simulation_server_ == nullptr ? 0 : simulation_server_->GetMaxSubSteps();
}

bool EngineContext::SetMaxSubSteps(int max_sub_steps) {
    if (simulation_server_ == nullptr) {
        SetLastError("SimulationServer service is not available.");
        return false;
    }
    simulation_server_->SetMaxSubSteps(max_sub_steps);
    if (!simulation_server_->GetLastError().empty()) {
        SetLastError(simulation_server_->GetLastError());
        return false;
    }
    last_error_.clear();
    return true;
}

RealType EngineContext::GetSimulationTime() const {
    return simulation_server_ == nullptr ? RealType{0.0} : simulation_server_->GetSimulationTime();
}

std::uint64_t EngineContext::GetFrameCount() const {
    return simulation_server_ == nullptr ? 0 : simulation_server_->GetFrameCount();
}

void EngineContext::SetDebugArrows(std::vector<DebugArrow> arrows) {
    debug_arrows_ = std::move(arrows);
}

const std::vector<DebugArrow>& EngineContext::GetDebugArrows() const {
    return debug_arrows_;
}

void EngineContext::ClearDebugArrows() {
    debug_arrows_.clear();
}

Vector3 EngineContext::GetGravity() const {
    return simulation_server_ == nullptr ? Vector3{0.0, 0.0, -9.81}
                                         : simulation_server_->GetEffectivePhysicsSettings().gravity;
}

bool EngineContext::SetGravity(const Vector3& gravity) {
    if (simulation_server_ == nullptr) {
        SetLastError("SimulationServer service is not available.");
        return false;
    }
    simulation_server_->SetGravity(gravity);
    if (!simulation_server_->GetLastError().empty()) {
        SetLastError(simulation_server_->GetLastError());
        return false;
    }
    last_error_.clear();
    return true;
}

PhysicsWorldSettings EngineContext::GetEffectivePhysicsSettings() const {
    return simulation_server_ == nullptr ? PhysicsWorldSettings{}
                                         : simulation_server_->GetEffectivePhysicsSettings();
}

void EngineContext::ClearPhysicsSettingsOverrides() {
    if (simulation_server_ != nullptr) {
        simulation_server_->ClearPhysicsWorldSettingsOverrides();
    }
}

SimulationServer* EngineContext::GetSimulationServer() const {
    return simulation_server_;
}

const std::string& EngineContext::GetLastError() const {
    return last_error_;
}

void EngineContext::SetSceneChangedCallback(SceneChangedCallback callback) {
    scene_changed_callback_ = std::move(callback);
}

void EngineContext::SetLoadSceneCallback(LoadSceneCallback callback) {
    load_scene_callback_ = std::move(callback);
}

void EngineContext::SetSceneBindingCallback(SceneBindingCallback callback) {
    scene_binding_callback_ = std::move(callback);
}

void EngineContext::SetResourcePathMovedCallback(ResourcePathMovedCallback callback) {
    resource_path_moved_callback_ = std::move(callback);
}

void EngineContext::NotifySceneChanged() {
    NotifySceneMutated();
}

void EngineContext::NotifySceneMutated() {
    if (scene_changed_callback_) {
        scene_changed_callback_();
    }
}

bool EngineContext::ExecuteSceneCommand(std::unique_ptr<SceneCommand> command) {
    if (IsScenePlayActive()) {
        LOG_WARN("Cannot execute scene command while a scene play session is active.");
        return false;
    }
    ProjectSettings::Scope project_scope(project_settings_);
    if (auto* rename_command = dynamic_cast<RenameResourceFileCommand*>(command.get())) {
        auto existing_callback = rename_command->GetPathMovedCallback();
        rename_command->SetPathMovedCallback(
                [this, existing = std::move(existing_callback)](const std::string& from_path,
                                                                const std::string& to_path,
                                                                bool is_directory) {
                    SyncMovedScenePath(from_path, to_path, is_directory);
                    if (resource_path_moved_callback_) {
                        resource_path_moved_callback_(from_path, to_path, is_directory);
                    }
                    if (existing) {
                        existing(from_path, to_path, is_directory);
                    }
                });
    }
    const bool ok = scene_command_stack_.Execute(std::move(command));
    if (ok || scene_command_stack_.DidLastOperationMutateScene()) {
        NotifySceneMutated();
    }
    return ok;
}

bool EngineContext::UndoSceneCommand() {
    if (IsScenePlayActive()) {
        LOG_WARN("Cannot undo scene command while a scene play session is active.");
        return false;
    }
    ProjectSettings::Scope project_scope(project_settings_);
    const bool ok = scene_command_stack_.Undo();
    if (ok || scene_command_stack_.DidLastOperationMutateScene()) {
        NotifySceneMutated();
    }
    return ok;
}

bool EngineContext::RedoSceneCommand() {
    if (IsScenePlayActive()) {
        LOG_WARN("Cannot redo scene command while a scene play session is active.");
        return false;
    }
    ProjectSettings::Scope project_scope(project_settings_);
    const bool ok = scene_command_stack_.Redo();
    if (ok || scene_command_stack_.DidLastOperationMutateScene()) {
        NotifySceneMutated();
    }
    return ok;
}

bool EngineContext::BeginSceneTransaction(const std::string& name) {
    if (IsScenePlayActive()) {
        LOG_WARN("Cannot begin scene transaction '{}' while a scene play session is active.", name);
        return false;
    }
    return scene_command_stack_.BeginTransaction(name);
}

bool EngineContext::CommitSceneTransaction(bool allow_merge, std::uint64_t merge_group_id) {
    if (IsScenePlayActive()) {
        LOG_WARN("Cannot commit scene transaction while a scene play session is active.");
        return false;
    }
    if (!scene_command_stack_.CommitTransaction(allow_merge, merge_group_id)) {
        return false;
    }
    NotifySceneMutated();
    return true;
}

bool EngineContext::CancelSceneTransaction() {
    if (IsScenePlayActive()) {
        LOG_WARN("Cannot cancel scene transaction while a scene play session is active.");
        return false;
    }
    ProjectSettings::Scope project_scope(project_settings_);
    const bool ok = scene_command_stack_.CancelTransaction();
    if (ok || scene_command_stack_.DidLastOperationMutateScene()) {
        NotifySceneMutated();
    }
    return ok;
}

bool EngineContext::AbortSceneTransaction() {
    if (IsScenePlayActive()) {
        LOG_WARN("Cannot abort scene transaction while a scene play session is active.");
        return false;
    }
    ProjectSettings::Scope project_scope(project_settings_);
    const bool ok = scene_command_stack_.AbortTransaction();
    if (ok || scene_command_stack_.DidLastOperationMutateScene()) {
        NotifySceneMutated();
    }
    return ok;
}

bool EngineContext::IsInSceneTransaction() const {
    return scene_command_stack_.IsInTransaction();
}

std::uint64_t EngineContext::GetSceneCommandStackId() const {
    return scene_command_stack_.GetStackId();
}

std::uint64_t EngineContext::GetActiveSceneTransactionId() const {
    return scene_command_stack_.GetActiveTransactionId();
}

void EngineContext::SetSceneCommandHistoryLimit(std::size_t max_history_size) {
    ProjectSettings::Scope project_scope(project_settings_);
    scene_command_stack_.SetMaxHistorySize(max_history_size);
}

std::size_t EngineContext::GetSceneCommandHistoryLimit() const {
    return scene_command_stack_.GetMaxHistorySize();
}

bool EngineContext::CanUndoSceneCommand() const {
    return !IsScenePlayActive() && scene_command_stack_.CanUndo();
}

bool EngineContext::CanRedoSceneCommand() const {
    return !IsScenePlayActive() && scene_command_stack_.CanRedo();
}

bool EngineContext::IsSceneDirty() const {
    return scene_command_stack_.IsDirty();
}

std::size_t EngineContext::GetSceneCommandVersion() const {
    return scene_command_stack_.GetVersion();
}

std::string EngineContext::GetUndoSceneCommandName() const {
    return scene_command_stack_.GetUndoName();
}

std::string EngineContext::GetRedoSceneCommandName() const {
    return scene_command_stack_.GetRedoName();
}

void EngineContext::CollectCommandReferencedPackedScenes(
        std::vector<Ref<PackedScene>>* out_scenes) const {
    scene_command_stack_.CollectReferencedPackedScenes(out_scenes);
}

void EngineContext::MarkSceneClean() {
    scene_command_stack_.MarkClean();
    NotifySceneMutated();
}

void EngineContext::MarkSceneDirtyBaseline() {
    scene_command_stack_.MarkDirtyBaseline();
    NotifySceneMutated();
}

void EngineContext::AcquireScenePlayLock() {
    ++scene_play_lock_count_;
}

void EngineContext::ReleaseScenePlayLock() {
    if (scene_play_lock_count_ > 0) {
        --scene_play_lock_count_;
    }
}

bool EngineContext::IsScenePlayActive() const {
    return scene_play_lock_count_ > 0;
}

void EngineContext::ClearOwnedScene() {
    runtime_scene_owner_.reset();
    if (scene_root_ != nullptr && owns_scene_root_) {
        Object::Delete(scene_root_);
    }
    scene_root_ = nullptr;
    owns_scene_root_ = false;
}

void EngineContext::AttachOwnedSceneToRuntimeTree() {
    if (scene_root_ == nullptr || !owns_scene_root_ || scene_root_->IsInsideTree()) {
        return;
    }

    if (!runtime_scene_owner_) {
        runtime_scene_owner_ = std::make_unique<RuntimeSceneOwner>();
    }
    runtime_scene_owner_->Attach(scene_root_);
}

bool EngineContext::RegisterRuntimePoseTarget(Node3D* node, const Vector3& lower, const Vector3& upper) {
    if (!node || !lower.allFinite() || !upper.allFinite() || (lower.array()>upper.array()).any()) return false;
    const auto belongs_to=[&](const Node* root) {
        if (!root) return false;
        for(Node* ancestor=node;ancestor;ancestor=ancestor->GetParent()) if(ancestor==root) return true;
        return false;
    };
    const Node* runtime_root=simulation_server_ && simulation_server_->HasExternalSession()
            ? simulation_server_->GetSceneRoot() : nullptr;
    if (!belongs_to(scene_root_) && !belongs_to(runtime_root)) return false;
    runtime_pose_targets_.insert_or_assign(node->GetInstanceId(), RuntimePoseTarget{lower, upper, std::nullopt});
    return true;
}

bool EngineContext::HasRuntimePoseTarget(ObjectID node) const { return runtime_pose_targets_.contains(node); }

std::optional<Affine3> EngineContext::GetRuntimePoseTarget(ObjectID node) const {
    const auto found=runtime_pose_targets_.find(node);
    return found==runtime_pose_targets_.end() ? std::nullopt : found->second.transform;
}

bool EngineContext::SetRuntimePoseTarget(ObjectID node, const Affine3& transform) {
    const auto found=runtime_pose_targets_.find(node);
    if (found==runtime_pose_targets_.end() || !transform.matrix().allFinite() ||
        !(transform.linear().transpose()*transform.linear()).isApprox(Matrix3::Identity(),1e-4) ||
        std::abs(transform.linear().determinant()-1)>1e-4 ||
        !transform.matrix().row(3).isApprox(Vector4{0,0,0,1}.transpose(),1e-6)) return false;
    Affine3 clamped=transform;
    clamped.translation()=transform.translation().cwiseMax(found->second.lower).cwiseMin(found->second.upper);
    found->second.transform=clamped;
    return true;
}

void EngineContext::ClearRuntimePoseTarget(ObjectID node) {
    if (auto found=runtime_pose_targets_.find(node); found!=runtime_pose_targets_.end()) found->second.transform.reset();
}

void EngineContext::ClearRuntimePoseTargets() { runtime_pose_targets_.clear(); }

void EngineContext::AdvanceSceneEpoch() {
    runtime_pose_targets_.clear();
    ++scene_epoch_;
    if (scene_epoch_ == 0) {
        scene_epoch_ = 1;
    }
}

void EngineContext::SetLastError(std::string error) {
    last_error_ = std::move(error);
}

} // namespace gobot
