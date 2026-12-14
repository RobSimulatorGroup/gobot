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

} // namespace

bool ScenePlaySession::Start(Node* edited_scene_root, EngineContext* context) {
    if (running_) {
        return true;
    }

    last_error_.clear();
    edited_scene_root_ = edited_scene_root;
    context_ = context;

    if (edited_scene_root_ == nullptr) {
        last_error_ = "Cannot start scene play session: scene root is null.";
        LOG_ERROR("{}", last_error_);
        return false;
    }

    if (!CreateRuntimeScene(edited_scene_root_)) {
        edited_scene_root_ = nullptr;
        context_ = nullptr;
        return false;
    }

    AcquireContextPlayLock();
    python::PythonScriptRunner::SetSceneScriptContext(context_);
    python::PythonScriptRunner::SetSceneScriptRoot(runtime_root_, runtime_scene_epoch_);

    if (!AttachNodeScriptsRecursive(runtime_root_)) {
        ClearAttachedScripts(false);
        if (context_ != nullptr && context_->GetSimulationServer() != nullptr &&
            runtime_root_ != nullptr &&
            context_->GetSimulationServer()->GetSceneRoot() == runtime_root_) {
            context_->GetSimulationServer()->ClearWorld();
        }
        ReleaseContextPlayLock();
        RestoreDeclaredPlayBackend();
        DestroyRuntimeScene();
        runtime_scene_epoch_ = 0;
        edited_scene_root_ = nullptr;
        context_ = nullptr;
        return false;
    }

    if (!ApplyDeclaredPlayBackend()) {
        ClearAttachedScripts(false);
        if (context_ != nullptr && context_->GetSimulationServer() != nullptr &&
            runtime_root_ != nullptr &&
            context_->GetSimulationServer()->GetSceneRoot() == runtime_root_) {
            context_->GetSimulationServer()->ClearWorld();
        }
        ReleaseContextPlayLock();
        RestoreDeclaredPlayBackend();
        DestroyRuntimeScene();
        runtime_scene_epoch_ = 0;
        edited_scene_root_ = nullptr;
        context_ = nullptr;
        return false;
    }

    if (!NotifyScripts(NotificationType::Ready, 0.0)) {
        ClearAttachedScripts(true);
        if (context_ != nullptr && context_->GetSimulationServer() != nullptr &&
            runtime_root_ != nullptr &&
            context_->GetSimulationServer()->GetSceneRoot() == runtime_root_) {
            context_->GetSimulationServer()->ClearWorld();
        }
        ReleaseContextPlayLock();
        RestoreDeclaredPlayBackend();
        DestroyRuntimeScene();
        runtime_scene_epoch_ = 0;
        edited_scene_root_ = nullptr;
        context_ = nullptr;
        return false;
    }
    running_ = true;
    LOG_INFO("Scene play session started with {} active script(s).", script_nodes_.size());
    return true;
}

void ScenePlaySession::Stop() {
    runtime_root_ = GetRuntimeRoot();
    runtime_holder_ = runtime_holder_id_ == ObjectID{}
                              ? nullptr
                              : Object::PointerCastTo<Node>(ObjectDB::GetInstance(runtime_holder_id_));

    if (!running_ && script_nodes_.empty()) {
        if (context_ != nullptr && context_->GetSimulationServer() != nullptr &&
            runtime_root_ != nullptr &&
            context_->GetSimulationServer()->GetSceneRoot() == runtime_root_) {
            context_->GetSimulationServer()->ClearWorld();
        }
        ReleaseContextPlayLock();
        RestoreDeclaredPlayBackend();
        DestroyRuntimeScene();
        edited_scene_root_ = nullptr;
        context_ = nullptr;
        runtime_scene_epoch_ = 0;
        return;
    }

    ClearAttachedScripts(true);
    if (context_ != nullptr && context_->GetSimulationServer() != nullptr &&
        runtime_root_ != nullptr &&
        context_->GetSimulationServer()->GetSceneRoot() == runtime_root_) {
        context_->GetSimulationServer()->ClearWorld();
    }
    running_ = false;
    ReleaseContextPlayLock();
    RestoreDeclaredPlayBackend();
    DestroyRuntimeScene();
    edited_scene_root_ = nullptr;
    context_ = nullptr;
    runtime_scene_epoch_ = 0;
    LOG_INFO("Scene play session stopped.");
}

bool ScenePlaySession::Reset(Node* edited_scene_root, EngineContext* context) {
    Stop();
    return Start(edited_scene_root, context);
}

void ScenePlaySession::NotifyProcess(double delta_time) {
    if (!running_) {
        return;
    }
    NotifyScripts(NotificationType::Process, delta_time);
}

void ScenePlaySession::NotifyPhysicsProcess(double delta_time) {
    if (!running_) {
        return;
    }
    NotifyScripts(NotificationType::PhysicsProcess, delta_time);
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

    if (!AttachRuntimeSceneToTree(edited_scene_root)) {
        DestroyRuntimeScene();
        return false;
    }

    runtime_scene_epoch_ = NextRuntimeSceneEpoch();
    return true;
}

bool ScenePlaySession::AttachRuntimeSceneToTree(Node* edited_scene_root) {
    if (runtime_root_ == nullptr) {
        last_error_ = "Cannot start scene play session: runtime scene is null.";
        LOG_ERROR("{}", last_error_);
        return false;
    }

    if (edited_scene_root == nullptr || edited_scene_root->GetParent() == nullptr) {
        return true;
    }

    runtime_holder_ = Object::New<Node>();
    runtime_holder_id_ = runtime_holder_->GetInstanceId();
    runtime_holder_->SetName("__ScenePlaySessionRuntime");
    edited_scene_root->GetParent()->AddChild(runtime_holder_, false);
    runtime_holder_->AddChild(runtime_root_, false);
    return runtime_root_->IsInsideTree();
}

void ScenePlaySession::DestroyRuntimeScene() {
    runtime_resource_ids_.clear();
    if (context_) context_->ClearRuntimePoseTargets();
    runtime_holder_ = runtime_holder_id_ == ObjectID{}
                              ? nullptr
                              : Object::PointerCastTo<Node>(ObjectDB::GetInstance(runtime_holder_id_));
    runtime_root_ = runtime_root_id_ == ObjectID{}
                            ? nullptr
                            : Object::PointerCastTo<Node>(ObjectDB::GetInstance(runtime_root_id_));

    if (runtime_holder_ != nullptr) {
        if (runtime_holder_->GetParent() != nullptr) {
            runtime_holder_->GetParent()->RemoveChild(runtime_holder_);
        }
        Object::Delete(runtime_holder_);
        runtime_holder_ = nullptr;
        runtime_holder_id_ = ObjectID{};
        runtime_root_ = nullptr;
        runtime_root_id_ = ObjectID{};
        return;
    }

    if (runtime_root_ != nullptr) {
        if (runtime_root_->GetParent() != nullptr) {
            runtime_root_->GetParent()->RemoveChild(runtime_root_);
        }
        Object::Delete(runtime_root_);
    }
    runtime_root_ = nullptr;
    runtime_holder_ = nullptr;
    runtime_root_id_ = ObjectID{};
    runtime_holder_id_ = ObjectID{};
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
    python::PythonScriptRunner::SetSceneScriptRoot(runtime_root_, runtime_scene_epoch_);

    std::vector<ObjectID> remaining_nodes;
    remaining_nodes.reserve(script_nodes_.size());
    bool ok = true;

    for (ObjectID node_id : script_nodes_) {
        Node* node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(node_id));
        if (node == nullptr) {
            python::PythonScriptRunner::DetachSceneScript(node_id);
            ok = false;
            continue;
        }

        python::PythonExecutionResult result =
                python::PythonScriptRunner::NotifySceneScript(
                        node,
                        notification,
                        delta_time,
                        MakeScriptOutputCallback("notification", *node, script_output_callback_));
        if (!result.ok) {
            last_error_ = "Python node script failed on '" + node->GetName() + "': " + result.error;
            LOG_ERROR("{}", last_error_);
            if (notification != NotificationType::ExitTree) {
                python::PythonExecutionResult exit_result =
                        python::PythonScriptRunner::NotifySceneScript(
                                node,
                                NotificationType::ExitTree,
                                0.0,
                                MakeScriptOutputCallback(
                                        "exit after failure", *node, script_output_callback_));
                if (!exit_result.ok) {
                    LOG_ERROR("Python node script cleanup failed on '{}': {}",
                              node->GetName(),
                              exit_result.error);
                }
            }
            python::PythonScriptRunner::DetachSceneScript(node);
            ok = false;
            continue;
        }

        remaining_nodes.push_back(node_id);
    }

    script_nodes_ = std::move(remaining_nodes);
    return ok;
}

void ScenePlaySession::ClearAttachedScripts(bool call_exit_tree) {
    runtime_root_ = GetRuntimeRoot();
    python::PythonScriptRunner::SetSceneScriptRoot(runtime_root_, runtime_scene_epoch_);
    for (ObjectID node_id : script_nodes_) {
        Node* node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(node_id));
        if (node == nullptr) {
            python::PythonScriptRunner::DetachSceneScript(node_id);
            continue;
        }

        if (call_exit_tree) {
            python::PythonExecutionResult result =
                    python::PythonScriptRunner::NotifySceneScript(
                            node,
                            NotificationType::ExitTree,
                            0.0,
                            MakeScriptOutputCallback("exit", *node, script_output_callback_));
            if (!result.ok) {
                LOG_ERROR("Python node script exit failed on '{}': {}", node->GetName(), result.error);
            }
        }
        python::PythonScriptRunner::DetachSceneScript(node);
    }
    script_nodes_.clear();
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

    if (!declared_backend.has_value() || context_ == nullptr ||
        context_->GetSimulationServer() == nullptr) {
        return true;
    }

    if (!PhysicsServer::IsBackendAvailable(*declared_backend)) {
        last_error_ = "Declared script play_backend on '" + declared_node_name +
                      "' is not available.";
        LOG_ERROR("{}", last_error_);
        return false;
    }

    SimulationServer* simulation = context_->GetSimulationServer();
    if (simulation->GetBackendType() == *declared_backend) {
        return true;
    }
    if (simulation->IsWorkerRetiring()) {
        last_error_ = "Cannot switch to declared script play_backend while previous physics worker is still stopping.";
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
        !context_->IsScenePlayActive()) {
        context_->GetSimulationServer()->SetBackendType(previous_backend);
    }
}

} // namespace gobot
