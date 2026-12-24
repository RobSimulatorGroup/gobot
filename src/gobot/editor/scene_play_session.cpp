/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/scene_play_session.hpp"

#include "gobot/core/io/python_script.hpp"
#include "gobot/core/io/resource.hpp"
#include "gobot/core/object.hpp"
#include "gobot/log.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/physics/physics_server.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/scene_tree.hpp"
#include "gobot/simulation/simulation_server.hpp"

namespace gobot {

ScenePlaySession::~ScenePlaySession() {
    Stop();
}

Node* ScenePlaySession::GetRuntimeRoot() const {
    if (runtime_root_id_ == ObjectID{}) {
        return nullptr;
    }
    return Object::PointerCastTo<Node>(ObjectDB::GetInstance(runtime_root_id_));
}

SceneTree* ScenePlaySession::GetRuntimeTree() const {
    if (runtime_tree_id_ == ObjectID{}) {
        return nullptr;
    }
    return Object::PointerCastTo<SceneTree>(ObjectDB::GetInstance(runtime_tree_id_));
}

bool ScenePlaySession::OwnsRuntimeResource(const Resource* resource) const {
    return running_ && resource != nullptr && runtime_resource_ids_.contains(resource->GetInstanceId());
}

void ScenePlaySession::RegisterRuntimeResource(const Resource* resource) {
    if (running_ && resource != nullptr) {
        runtime_resource_ids_.insert(resource->GetInstanceId());
    }
}

namespace {

std::uint64_t NextRuntimeSceneEpoch() {
    static std::uint64_t epoch = 1'000'000;
    ++epoch;
    if (epoch == 0) {
        epoch = 1'000'000;
    }
    return epoch;
}

python::PythonScriptRunner::OutputCallback MakeScriptOutputCallback(
        const char* phase,
        const Node& node,
        const ScenePlaySession::ScriptOutputCallback& callback) {
    const std::string node_name = node.GetName();
    const std::string phase_name = phase;
    const std::string source = "Python node script " + phase_name + " on '" + node_name + "'";
    return [phase_name, node_name, source, callback](const std::string& message, bool is_stderr) {
        if (is_stderr) {
            LOG_WARN("Python node script {} stderr on '{}':\n{}", phase_name, node_name, message);
        } else {
            LOG_INFO("Python node script {} on '{}':\n{}", phase_name, node_name, message);
        }
        if (callback) {
            callback(message, is_stderr, is_stderr ? source + " stderr" : source);
        }
    };
}

void IsolateRuntimeMutableResources(Node* node, std::unordered_set<ObjectID>& runtime_resource_ids) {
    if (node == nullptr) {
        return;
    }

    const Type node_type = Object::GetDerivedTypeByInstance(Instance(node));
    for (const auto& prop : node_type.get_properties()) {
        if (prop.is_readonly()) {
            continue;
        }
        PropertyInfo property_info;
        if (const Variant meta = prop.get_metadata(PROPERTY_INFO_KEY); meta.is_valid()) {
            property_info = meta.get_value<PropertyInfo>();
        }
        USING_ENUM_BITWISE_OPERATORS;
        // Never write back non-overridable alias properties (such as MeshInstance3D::mesh_material),
        // which mutate underlying shared meshes and would overwrite per-surface materials.
        if (!static_cast<bool>(property_info.usage & PropertyUsageFlags::Storage) ||
            !property_info.instance_overridable) {
            continue;
        }

        const Type prop_type = prop.get_type();
        if (!prop_type.is_valid() || prop_type.get_wrapper_holder_type() != WrapperHolderType::Ref) {
            continue;
        }

        const std::string prop_name = prop.get_name().to_string();
        if (prop_name == "script" || prop_name == "scene_instance") {
            continue;
        }

        const Variant current = node->Get(prop_name);
        if (!current.is_valid() || !current.can_convert<Ref<Resource>>()) {
            continue;
        }
        const Ref<Resource> resource = current.convert<Ref<Resource>>();
        if (!resource.IsValid()) {
            continue;
        }

        Ref<Resource> cloned = resource->IsolateForRuntimeScene(&runtime_resource_ids);
        if (!cloned.IsValid()) {
            continue;
        }
        Variant cloned_var(cloned);
        if (cloned_var.get_type() != prop_type && !cloned_var.convert(prop_type)) {
            continue;
        }
        node->Set(prop_name, std::move(cloned_var));
    }

    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        IsolateRuntimeMutableResources(node->GetChild(static_cast<int>(i)), runtime_resource_ids);
    }
}

void CollectSubtreeObjectIds(const Node* node, std::vector<ObjectID>& out_ids) {
    if (node == nullptr) {
        return;
    }
    out_ids.push_back(node->GetInstanceId());
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        CollectSubtreeObjectIds(node->GetChild(static_cast<int>(i)), out_ids);
    }
}

struct BoolResetGuard {
    bool& flag;
    ~BoolResetGuard() { flag = false; }
};

} // namespace

bool ScenePlaySession::Start(Node* edited_scene_root,
                             EngineContext* context,
                             ScenePlayStartOptions options) {
    if (running_) {
        return true;
    }
    if (starting_ || stopping_ || dispatch_depth_ > 0) {
        last_error_ = "Cannot start scene play session while another play lifecycle operation is active.";
        LOG_ERROR("{}", last_error_);
        return false;
    }

    starting_ = true;
    BoolResetGuard starting_guard{starting_};

    ++session_generation_;
    pending_stop_ = false;
    pending_reset_ = false;
    pending_reset_edited_root_id_ = ObjectID{};
    pending_reset_context_ = nullptr;
    pending_reset_options_ = {};
    active_start_options_ = options;
    last_error_.clear();
    edited_scene_root_ = edited_scene_root;
    context_ = context;

    if (edited_scene_root_ == nullptr) {
        last_error_ = "Cannot start scene play session: scene root is null.";
        LOG_ERROR("{}", last_error_);
        context_ = nullptr;
        active_start_options_ = {};
        return false;
    }

    if (!CreateRuntimeScene(edited_scene_root_)) {
        edited_scene_root_ = nullptr;
        context_ = nullptr;
        active_start_options_ = {};
        return false;
    }
    if (pending_stop_ || pending_reset_) {
        TeardownSession(false);
        return false;
    }

    AcquireContextPlayLock();
    if (context_ != nullptr && context_->GetSimulationServer() != nullptr) {
        SimulationServer* sim = context_->GetSimulationServer();
        saved_imperative_physics_settings_ = sim->GetImperativePhysicsWorldSettings();
        saved_imperative_override_mask_ = sim->GetPhysicsSettingsOverrideMask();
        saved_physics_settings_state_ = true;
    }
    python::PythonScriptRunner::SetSceneScriptContext(context_);
    python::PythonScriptRunner::SetSceneScriptRoot(runtime_root_, runtime_scene_epoch_);

    if (active_start_options_.run_node_scripts) {
        if (!AttachNodeScriptsRecursive(runtime_root_) || pending_stop_ || pending_reset_) {
            if (pending_reset_ && last_error_.empty()) {
                last_error_ = "Cannot reset scene play session while starting.";
                LOG_ERROR("{}", last_error_);
            }
            TeardownSession(false);
            return false;
        }
    }

    if (!ApplyDeclaredPlayBackend() || pending_stop_ || pending_reset_) {
        if (pending_reset_ && last_error_.empty()) {
            last_error_ = "Cannot reset scene play session while starting.";
            LOG_ERROR("{}", last_error_);
        }
        TeardownSession(false);
        return false;
    }

    bool ready_ok = true;
    if (active_start_options_.run_node_scripts) {
        ++dispatch_depth_;
        ready_ok = NotifyScripts(NotificationType::Ready, 0.0);
        --dispatch_depth_;
    }
    if (!ready_ok || pending_stop_ || pending_reset_) {
        if (pending_reset_ && last_error_.empty()) {
            last_error_ = "Cannot reset scene play session while starting.";
            LOG_ERROR("{}", last_error_);
        }
        TeardownSession(true);
        return false;
    }

    running_ = true;
    LOG_INFO("Scene play session started with {} active script(s).", script_nodes_.size());
    return true;
}

void ScenePlaySession::Stop() {
    if (stopping_) {
        return;
    }
    if (dispatch_depth_ > 0 || starting_) {
        pending_stop_ = true;
        pending_reset_ = false;
        pending_reset_edited_root_id_ = ObjectID{};
        pending_reset_context_ = nullptr;
        pending_reset_options_ = {};
        running_ = false;
        return;
    }

    const bool had_active_state = running_ || !script_nodes_.empty();
    TeardownSession(had_active_state);
    if (had_active_state) {
        LOG_INFO("Scene play session stopped.");
    }
}

ScenePlayResetResult ScenePlaySession::ResetWithStatus(Node* edited_scene_root, EngineContext* context) {
    if (stopping_) {
        last_error_ = "Cannot reset scene play session while stopping.";
        LOG_ERROR("{}", last_error_);
        return ScenePlayResetResult::Failed;
    }
    if (starting_) {
        pending_reset_ = true;
        pending_stop_ = false;
        pending_reset_edited_root_id_ = ObjectID{};
        pending_reset_context_ = nullptr;
        pending_reset_options_ = {};
        running_ = false;
        return ScenePlayResetResult::Failed;
    }
    if (dispatch_depth_ > 0) {
        pending_reset_ = true;
        pending_stop_ = false;
        pending_reset_edited_root_id_ =
                edited_scene_root != nullptr ? edited_scene_root->GetInstanceId() : ObjectID{};
        pending_reset_context_ = context;
        pending_reset_options_ = active_start_options_;
        running_ = false;
        return ScenePlayResetResult::Deferred;
    }
    const ScenePlayStartOptions saved_options = active_start_options_;
    Stop();
    return Start(edited_scene_root, context, saved_options)
                   ? ScenePlayResetResult::Completed
                   : ScenePlayResetResult::Failed;
}

bool ScenePlaySession::Reset(Node* edited_scene_root, EngineContext* context) {
    return ResetWithStatus(edited_scene_root, context) != ScenePlayResetResult::Failed;
}

void ScenePlaySession::TeardownSession(bool call_exit_tree) {
    if (stopping_) {
        return;
    }
    stopping_ = true;
    BoolResetGuard stopping_guard{stopping_};

    ++session_generation_;
    running_ = false;
    pending_stop_ = false;
    pending_reset_ = false;
    pending_reset_edited_root_id_ = ObjectID{};
    pending_reset_context_ = nullptr;
    pending_reset_options_ = {};

    runtime_root_ = GetRuntimeRoot();
    runtime_tree_ = GetRuntimeTree();

    ClearAttachedScripts(call_exit_tree);
    runtime_root_ = GetRuntimeRoot();

    if (context_ != nullptr && context_->GetSimulationServer() != nullptr &&
        runtime_root_ != nullptr &&
        context_->GetSimulationServer()->GetSceneRoot() == runtime_root_) {
        context_->GetSimulationServer()->ClearWorld();
    }

    if (context_ != nullptr) {
        python::PythonScriptRunner::SetSceneScriptRoot(context_->GetSceneRoot(), context_->GetSceneEpoch());
    } else {
        python::PythonScriptRunner::SetSceneScriptRoot(nullptr, 0);
    }

    ReleaseContextPlayLock();
    if (saved_physics_settings_state_) {
        if (context_ != nullptr && context_->GetSimulationServer() != nullptr) {
            context_->GetSimulationServer()->RestoreImperativePhysicsSettingsState(
                    saved_imperative_physics_settings_,
                    saved_imperative_override_mask_);
        }
        saved_physics_settings_state_ = false;
    }
    RestoreDeclaredPlayBackend();
    if (before_runtime_destroy_callback_) {
        before_runtime_destroy_callback_();
    }
    DestroyRuntimeScene();
    edited_scene_root_ = nullptr;
    context_ = nullptr;
    runtime_scene_epoch_ = 0;
    active_start_options_ = {};
}

void ScenePlaySession::FlushPendingLifecycleAction() {
    if (dispatch_depth_ > 0 || starting_ || stopping_) {
        return;
    }
    if (pending_reset_) {
        const ObjectID target_root_id = pending_reset_edited_root_id_;
        EngineContext* target_context = pending_reset_context_;
        const ScenePlayStartOptions target_options = pending_reset_options_;
        pending_reset_ = false;
        pending_stop_ = false;
        pending_reset_edited_root_id_ = ObjectID{};
        pending_reset_context_ = nullptr;
        pending_reset_options_ = {};

        TeardownSession(true);
        Node* target_root = target_root_id == ObjectID{}
                                    ? nullptr
                                    : Object::PointerCastTo<Node>(ObjectDB::GetInstance(target_root_id));
        Start(target_root, target_context, target_options);
        return;
    }
    if (pending_stop_) {
        pending_stop_ = false;
        TeardownSession(true);
        LOG_INFO("Scene play session stopped.");
    }
}

void ScenePlaySession::NotifyProcess(double delta_time) {
    if (!running_ || pending_stop_ || pending_reset_ || stopping_) {
        return;
    }

    struct DispatchScope {
        ScenePlaySession& session;
        DispatchScope(ScenePlaySession& s) : session(s) { ++session.dispatch_depth_; }
        ~DispatchScope() {
            --session.dispatch_depth_;
            session.FlushPendingLifecycleAction();
        }
    };
    DispatchScope scope(*this);
    const std::uint64_t start_gen = session_generation_;

    if (SceneTree* runtime_tree = GetRuntimeTree(); runtime_tree != nullptr) {
        runtime_tree->Process(delta_time);
    }
    if (!running_ || pending_stop_ || pending_reset_ || session_generation_ != start_gen) {
        return;
    }
    if (active_start_options_.run_node_scripts) {
        NotifyScripts(NotificationType::Process, delta_time);
    }
}

void ScenePlaySession::NotifyPhysicsProcess(double delta_time) {
    if (!running_ || pending_stop_ || pending_reset_ || stopping_) {
        return;
    }

    struct DispatchScope {
        ScenePlaySession& session;
        DispatchScope(ScenePlaySession& s) : session(s) { ++session.dispatch_depth_; }
        ~DispatchScope() {
            --session.dispatch_depth_;
            session.FlushPendingLifecycleAction();
        }
    };
    DispatchScope scope(*this);
    const std::uint64_t start_gen = session_generation_;

    if (SceneTree* runtime_tree = GetRuntimeTree(); runtime_tree != nullptr) {
        runtime_tree->PhysicsProcess(delta_time);
    }
    if (!running_ || pending_stop_ || pending_reset_ || session_generation_ != start_gen) {
        return;
    }
    if (active_start_options_.run_node_scripts) {
        NotifyScripts(NotificationType::PhysicsProcess, delta_time);
    }
}

bool ScenePlaySession::CreateRuntimeScene(Node* edited_scene_root) {
    Ref<PackedScene> packed_scene = MakeRef<PackedScene>();
    if (!packed_scene->Pack(edited_scene_root, PackedScene::PackMode::ExpandInstances)) {
        last_error_ = "Cannot start scene play session: failed to pack edited scene.";
        LOG_ERROR("{}", last_error_);
        return false;
    }

    runtime_root_ = packed_scene->Instantiate();
    if (runtime_root_ == nullptr) {
        last_error_ = "Cannot start scene play session: failed to instantiate runtime scene.";
        LOG_ERROR("{}", last_error_);
        return false;
    }
    runtime_resource_ids_.clear();
    IsolateRuntimeMutableResources(runtime_root_, runtime_resource_ids_);
    runtime_root_id_ = runtime_root_->GetInstanceId();
    owned_runtime_node_ids_.clear();
    CollectSubtreeObjectIds(runtime_root_, owned_runtime_node_ids_);

    if (!AttachRuntimeSceneToTree()) {
        DestroyRuntimeScene();
        return false;
    }

    runtime_scene_epoch_ = NextRuntimeSceneEpoch();
    return true;
}

bool ScenePlaySession::AttachRuntimeSceneToTree() {
    if (runtime_root_ == nullptr) {
        last_error_ = "Cannot start scene play session: runtime scene is null.";
        LOG_ERROR("{}", last_error_);
        return false;
    }

    runtime_tree_ = Object::New<SceneTree>();
    if (runtime_tree_ == nullptr) {
        last_error_ = "Cannot start scene play session: failed to create runtime SceneTree.";
        LOG_ERROR("{}", last_error_);
        return false;
    }
    runtime_tree_id_ = runtime_tree_->GetInstanceId();
    runtime_tree_->Initialize();

    Node* tree_root = runtime_tree_->GetRoot();
    if (tree_root == nullptr) {
        last_error_ = "Cannot start scene play session: runtime SceneTree root is null.";
        LOG_ERROR("{}", last_error_);
        return false;
    }

    tree_root->AddChild(runtime_root_, false);
    if (!runtime_root_->IsInsideTree() || runtime_root_->GetTreeOrNull() != runtime_tree_) {
        last_error_ = "Cannot start scene play session: failed to attach runtime scene to runtime SceneTree.";
        LOG_ERROR("{}", last_error_);
        return false;
    }
    return true;
}

void ScenePlaySession::DestroyRuntimeScene() {
    runtime_resource_ids_.clear();
    if (context_) context_->ClearRuntimePoseTargets();

    runtime_tree_ = GetRuntimeTree();
    if (runtime_tree_ != nullptr) {
        runtime_tree_->Finalize();
        Object::Delete(runtime_tree_);
    }

    // Reclaim any cloned runtime nodes detached from runtime_tree_ before teardown.
    auto collect_remaining = [&]() {
        if (runtime_root_id_ != ObjectID{}) {
            if (auto* root_orphan = Object::PointerCastTo<Node>(ObjectDB::GetInstance(runtime_root_id_))) {
                if (root_orphan->GetParent() != nullptr) {
                    root_orphan->GetParent()->RemoveChild(root_orphan);
                }
                Object::Delete(root_orphan);
            }
        }
        for (ObjectID id : owned_runtime_node_ids_) {
            if (auto* orphan = Object::PointerCastTo<Node>(ObjectDB::GetInstance(id))) {
                if (orphan->GetParent() == nullptr) {
                    Object::Delete(orphan);
                }
            }
        }
        for (ObjectID id : owned_runtime_node_ids_) {
            if (auto* orphan = Object::PointerCastTo<Node>(ObjectDB::GetInstance(id))) {
                if (orphan->GetParent() != nullptr) {
                    orphan->GetParent()->RemoveChild(orphan);
                }
                Object::Delete(orphan);
            }
        }
    };
    collect_remaining();

    owned_runtime_node_ids_.clear();
    runtime_root_ = nullptr;
    runtime_tree_ = nullptr;
    runtime_root_id_ = ObjectID{};
    runtime_tree_id_ = ObjectID{};
}

bool ScenePlaySession::AttachNodeScript(Node* node) {
    if (node == nullptr) {
        return true;
    }

    Ref<PythonScript> script = node->GetScript();
    if (!script.IsValid()) {
        return true;
    }

    LOG_INFO("Attaching Python node script '{}' to node '{}'.", script->GetPath(), node->GetName());
    python::PythonExecutionResult result = python::PythonScriptRunner::AttachSceneScript(
            node, script, MakeScriptOutputCallback("attach", *node, script_output_callback_));
    if (!result.ok) {
        last_error_ = "Python node script attach failed on '" + node->GetName() + "': " + result.error;
        LOG_ERROR("{}", last_error_);
        return false;
    }

    script_nodes_.push_back(node->GetInstanceId());
    return true;
}

bool ScenePlaySession::AttachNodeScriptsRecursive(Node* node) {
    if (node == nullptr) {
        return true;
    }

    if (!AttachNodeScript(node)) {
        return false;
    }

    const std::size_t child_count = node->GetChildCount();
    for (std::size_t child_index = 0; child_index < child_count; ++child_index) {
        if (!AttachNodeScriptsRecursive(node->GetChild(static_cast<int>(child_index)))) {
            return false;
        }
    }
    return true;
}

bool ScenePlaySession::NotifyScripts(NotificationType notification, double delta_time) {
    runtime_root_ = GetRuntimeRoot();
    runtime_tree_ = GetRuntimeTree();
    if (context_ != nullptr) {
        python::PythonScriptRunner::SetSceneScriptContext(context_);
    }
    python::PythonScriptRunner::SetSceneScriptRoot(runtime_root_, runtime_scene_epoch_);

    const std::uint64_t start_gen = session_generation_;
    const std::vector<ObjectID> snapshot = script_nodes_;
    std::vector<ObjectID> remaining_nodes;
    remaining_nodes.reserve(snapshot.size());
    bool ok = true;

    for (ObjectID node_id : snapshot) {
        if (pending_stop_ || pending_reset_ || session_generation_ != start_gen) {
            break;
        }

        Node* node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(node_id));
        if (node == nullptr) {
            python::PythonScriptRunner::DetachSceneScript(node_id);
            ok = false;
            continue;
        }

        SceneTree* active_runtime_tree = GetRuntimeTree();
        if (active_runtime_tree == nullptr || !node->IsInsideTree() ||
            node->GetTreeOrNull() != active_runtime_tree) {
            if (notification != NotificationType::Ready && notification != NotificationType::ExitTree) {
                python::PythonExecutionResult exit_result =
                        python::PythonScriptRunner::NotifySceneScript(
                                node,
                                NotificationType::ExitTree,
                                0.0,
                                MakeScriptOutputCallback(
                                        "exit after detach", *node, script_output_callback_));
                if (!exit_result.ok) {
                    Node* post_exit_node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(node_id));
                    LOG_ERROR("Python node script detach cleanup failed on '{}': {}",
                              post_exit_node != nullptr ? post_exit_node->GetName() : "<deleted>",
                              exit_result.error);
                }
            }
            python::PythonScriptRunner::DetachSceneScript(node_id);
            if (pending_stop_ || pending_reset_ || session_generation_ != start_gen) {
                break;
            }
            continue;
        }

        const std::string node_name = node->GetName();
        python::PythonExecutionResult result =
                python::PythonScriptRunner::NotifySceneScript(
                        node,
                        notification,
                        delta_time,
                        MakeScriptOutputCallback("notification", *node, script_output_callback_));

        if (!result.ok) {
            Node* post_node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(node_id));
            const std::string& safe_name = post_node != nullptr ? post_node->GetName() : node_name;
            last_error_ = "Python node script failed on '" + safe_name + "': " + result.error;
            LOG_ERROR("{}", last_error_);
            ok = false;
            if (pending_stop_ || pending_reset_ || session_generation_ != start_gen) {
                break;
            }
            if (post_node != nullptr && notification != NotificationType::ExitTree) {
                python::PythonExecutionResult exit_result =
                        python::PythonScriptRunner::NotifySceneScript(
                                post_node,
                                NotificationType::ExitTree,
                                0.0,
                                MakeScriptOutputCallback(
                                        "exit after failure", *post_node, script_output_callback_));
                if (!exit_result.ok) {
                    Node* post_exit_node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(node_id));
                    LOG_ERROR("Python node script cleanup failed on '{}': {}",
                              post_exit_node != nullptr ? post_exit_node->GetName() : safe_name,
                              exit_result.error);
                }
            }
            python::PythonScriptRunner::DetachSceneScript(node_id);
            continue;
        }

        if (pending_stop_ || pending_reset_ || session_generation_ != start_gen) {
            break;
        }

        Node* post_node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(node_id));
        if (post_node == nullptr) {
            python::PythonScriptRunner::DetachSceneScript(node_id);
            continue;
        }

        active_runtime_tree = GetRuntimeTree();
        if (active_runtime_tree == nullptr || !post_node->IsInsideTree() ||
            post_node->GetTreeOrNull() != active_runtime_tree) {
            if (notification != NotificationType::ExitTree) {
                python::PythonExecutionResult exit_result =
                        python::PythonScriptRunner::NotifySceneScript(
                                post_node,
                                NotificationType::ExitTree,
                                0.0,
                                MakeScriptOutputCallback(
                                        "exit after detach", *post_node, script_output_callback_));
                if (!exit_result.ok) {
                    Node* post_exit_node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(node_id));
                    LOG_ERROR("Python node script detach cleanup failed on '{}': {}",
                              post_exit_node != nullptr ? post_exit_node->GetName() : node_name,
                              exit_result.error);
                }
            }
            python::PythonScriptRunner::DetachSceneScript(node_id);
            if (pending_stop_ || pending_reset_ || session_generation_ != start_gen) {
                break;
            }
            continue;
        }

        remaining_nodes.push_back(node_id);
    }

    if (!pending_stop_ && !pending_reset_ && session_generation_ == start_gen) {
        script_nodes_ = std::move(remaining_nodes);
    }
    return ok;
}

void ScenePlaySession::ClearAttachedScripts(bool call_exit_tree) {
    runtime_root_ = GetRuntimeRoot();
    if (context_ != nullptr) {
        python::PythonScriptRunner::SetSceneScriptContext(context_);
    }
    python::PythonScriptRunner::SetSceneScriptRoot(runtime_root_, runtime_scene_epoch_);
    std::vector<ObjectID> nodes = std::move(script_nodes_);
    script_nodes_.clear();

    for (ObjectID node_id : nodes) {
        Node* node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(node_id));
        if (node == nullptr) {
            python::PythonScriptRunner::DetachSceneScript(node_id);
            continue;
        }

        const std::string node_name = node->GetName();
        if (call_exit_tree) {
            python::PythonExecutionResult result =
                    python::PythonScriptRunner::NotifySceneScript(
                            node,
                            NotificationType::ExitTree,
                            0.0,
                            MakeScriptOutputCallback("exit", *node, script_output_callback_));
            if (!result.ok) {
                Node* post_node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(node_id));
                LOG_ERROR("Python node script exit failed on '{}': {}",
                          post_node != nullptr ? post_node->GetName() : node_name,
                          result.error);
            }
        }
        python::PythonScriptRunner::DetachSceneScript(node_id);
    }
}

void ScenePlaySession::AcquireContextPlayLock() {
    if (context_ != nullptr && !context_play_locked_) {
        context_->AcquireScenePlayLock();
        context_play_locked_ = true;
    }
}

void ScenePlaySession::ReleaseContextPlayLock() {
    if (context_ != nullptr && context_play_locked_) {
        context_->ReleaseScenePlayLock();
        context_play_locked_ = false;
    }
}

bool ScenePlaySession::ApplyDeclaredPlayBackend() {
    restored_backend_type_.reset();
    std::optional<PhysicsBackendType> declared_backend;
    std::string declared_node_name;
    const bool from_start_options = active_start_options_.override_backend.has_value();

    if (from_start_options) {
        declared_backend = active_start_options_.override_backend;
    } else if (active_start_options_.run_node_scripts) {
        for (ObjectID node_id : script_nodes_) {
            Node* node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(node_id));
            if (node == nullptr) {
                continue;
            }
            std::optional<PhysicsBackendType> node_backend;
            python::PythonExecutionResult result =
                    python::PythonScriptRunner::GetSceneScriptPlayBackend(node, &node_backend);
            if (!result.ok) {
                last_error_ = "Python node script play_backend query failed on '" + node->GetName() +
                              "': " + result.error;
                LOG_ERROR("{}", last_error_);
                return false;
            }
            if (!node_backend.has_value()) {
                continue;
            }
            if (declared_backend.has_value() && *declared_backend != *node_backend) {
                last_error_ = "Conflicting script play_backend declarations between '" +
                              declared_node_name + "' and '" + node->GetName() + "'.";
                LOG_ERROR("{}", last_error_);
                return false;
            }
            if (!declared_backend.has_value()) {
                declared_backend = node_backend;
                declared_node_name = node->GetName();
            }
        }
    }

    if (!declared_backend.has_value() || context_ == nullptr ||
        context_->GetSimulationServer() == nullptr) {
        return true;
    }

    if (!PhysicsServer::IsBackendAvailable(*declared_backend)) {
        last_error_ = from_start_options
                              ? "Requested play override_backend is not available."
                              : "Declared script play_backend on '" + declared_node_name +
                                        "' is not available.";
        LOG_ERROR("{}", last_error_);
        return false;
    }

    SimulationServer* simulation = context_->GetSimulationServer();
    if (simulation->GetBackendType() == *declared_backend) {
        return true;
    }
    if (simulation->IsWorkerRetiring()) {
        last_error_ = from_start_options
                              ? "Cannot switch to play override_backend while previous physics worker is still stopping."
                              : "Cannot switch to declared script play_backend while previous physics worker is still stopping.";
        LOG_ERROR("{}", last_error_);
        return false;
    }

    restored_backend_type_ = simulation->GetBackendType();
    simulation->SetBackendType(*declared_backend);
    return true;
}

void ScenePlaySession::RestoreDeclaredPlayBackend() {
    if (!restored_backend_type_.has_value()) {
        return;
    }
    const PhysicsBackendType previous_backend = *restored_backend_type_;
    restored_backend_type_.reset();
    if (context_ != nullptr && context_->GetSimulationServer() != nullptr &&
        (!context_->IsScenePlayActive() || !context_->GetSimulationServer()->HasActiveSession())) {
        context_->GetSimulationServer()->SetBackendType(previous_backend);
    }
}

} // namespace gobot
