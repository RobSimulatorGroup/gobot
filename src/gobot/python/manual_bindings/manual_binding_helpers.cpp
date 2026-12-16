#include "manual_bindings_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace gobot::python {

namespace {

class PythonAddChildCommand final : public AddChildNodeCommand {
public:
    PythonAddChildCommand(Node* parent, Node* child, bool readable_name,
                          const std::shared_ptr<PyNodeHandleState>& state)
            : AddChildNodeCommand(parent->GetInstanceId(), child->GetInstanceId(), readable_name),
              previous_owner_(state->ownership == PyNodeOwnership::DetachedOwned ? state : nullptr) {}

    bool Rollback() override {
        if (!AddChildNodeCommand::Rollback()) {
            return false;
        }
        if (auto state = previous_owner_.lock()) {
            auto* child = Object::PointerCastTo<Node>(ObjectDB::GetInstance(state->id));
            if (child) {
                state->detached_owner = child->RetainWhileDetached();
                state->ownership = PyNodeOwnership::DetachedOwned;
            }
        }
        return true;
    }

private:
    std::weak_ptr<PyNodeHandleState> previous_owner_;
};

[[noreturn]] void ThrowReferenceError(const std::string& message) {
    PyErr_SetString(PyExc_ReferenceError, message.c_str());
    throw py::error_already_set();
}

class ScopedActiveAppContext {
public:
    explicit ScopedActiveAppContext(EngineContext* context) {
        previous_context_ = GetActiveAppContextOrNull();
        if (context != nullptr && context != previous_context_) {
            SetActiveAppContext(context);
            changed_ = true;
        }
    }

    ~ScopedActiveAppContext() {
        if (changed_) {
            SetActiveAppContext(previous_context_);
        }
    }

private:
    EngineContext* previous_context_{nullptr};
    bool changed_{false};
};

} // namespace

std::uint64_t ActiveSceneEpoch() {
    const std::uint64_t scene_script_epoch = PythonScriptRunner::GetExecutingSceneScriptEpoch();
    if (scene_script_epoch != 0) {
        return scene_script_epoch;
    }
    return GetActiveAppContext().GetSceneEpoch();
}

EngineContext* ActiveSceneContext() {
    if (PythonScriptRunner::GetExecutingSceneScriptEpoch() != 0) {
        return GetActiveAppContextOrNull();
    }
    return &GetActiveAppContext();
}

Node* ActiveSceneRoot() {
    if (Node* scene_script_root = PythonScriptRunner::GetExecutingSceneScriptRoot()) {
        return scene_script_root;
    }
    return GetActiveAppContext().GetSceneRoot();
}

std::uint64_t SceneEpochForContext(EngineContext* context) {
    const std::uint64_t scene_script_epoch = PythonScriptRunner::GetExecutingSceneScriptEpoch();
    if (scene_script_epoch != 0 && context == GetActiveAppContextOrNull()) {
        return scene_script_epoch;
    }
    if (context != nullptr) {
        return context->GetSceneEpoch();
    }
    return ActiveSceneEpoch();
}

Node* SceneRootForContext(EngineContext& context) {
    if (PythonScriptRunner::GetExecutingSceneScriptEpoch() != 0 &&
        &context == GetActiveAppContextOrNull()) {
        if (Node* scene_script_root = PythonScriptRunner::GetExecutingSceneScriptRoot()) {
            return scene_script_root;
        }
    }
    return context.GetSceneRoot();
}

bool IsSceneScriptRuntimeMutation() {
    return PythonScriptRunner::IsExecutingSceneScript();
}

bool IsNodeInSubtree(const Node* root, const Node* node) {
    return root != nullptr && node != nullptr && (node == root || root->IsAncestorOf(node));
}

bool IsNodeAccessibleInActivePlayScript(const Node* node) {
    if (!IsSceneScriptRuntimeMutation()) {
        return true;
    }
    if (node == nullptr) {
        return false;
    }
    Node* script_root = PythonScriptRunner::GetExecutingSceneScriptRoot();
    if (script_root == nullptr) {
        return true;
    }
    if (IsNodeInSubtree(script_root, node)) {
        return true;
    }
    // Allow temporary detached nodes created by the script before attaching to the runtime tree,
    // while blocking all nodes in the live SceneTree outside script_root and any edited scene tree.
    return !node->IsInsideTree() && FindAppContextForSceneRoot(node) == nullptr;
}

std::string NodeTypeName(const PyNodeHandle& handle) {
    return std::string(handle.Resolve()->GetClassStringName());
}

py::list GetNodeChildren(PyNodeHandle& handle) {
    Node* node = handle.Resolve();
    py::list children;
    for (std::size_t index = 0; index < node->GetChildCount(); ++index) {
        children.append(MakeTypedNodeObject(node->GetChild(static_cast<int>(index)),
                                            PyNodeOwnership::Borrowed,
                                            handle.state ? handle.state->context : nullptr,
                                            handle.state ? handle.state->scene_epoch : 0));
    }
    return children;
}

py::object GetNodeChild(PyNodeHandle& handle, int index) {
    Node* child = handle.Resolve()->GetChild(index);
    if (child == nullptr) {
        throw py::index_error("Gobot node child index is out of range");
    }
    return MakeTypedNodeObject(child,
                               PyNodeOwnership::Borrowed,
                               handle.state ? handle.state->context : nullptr,
                               handle.state ? handle.state->scene_epoch : 0);
}

py::object FindNode(PyNodeHandle& handle, const std::string& path) {
    Node* base = handle.Resolve();
    Node* node = base->GetNodeOrNull(NodePath(path));
    if (node == nullptr) {
        return py::none();
    }
    if (IsSceneScriptRuntimeMutation()) {
        Node* script_root = PythonScriptRunner::GetExecutingSceneScriptRoot();
        if (script_root != nullptr) {
            if (IsNodeInSubtree(script_root, base)) {
                if (!IsNodeInSubtree(script_root, node)) {
                    return py::none();
                }
            } else if (!IsNodeAccessibleInActivePlayScript(node)) {
                return py::none();
            }
        }
    }
    return MakeTypedNodeObject(node,
                               PyNodeOwnership::Borrowed,
                               handle.state ? handle.state->context : nullptr,
                               handle.state ? handle.state->scene_epoch : 0);
}

py::object NodeGetProperty(const PyNodeHandle& handle, const std::string& name) {
    const Node* node = handle.Resolve();
    Variant value = node->Get(name);
    if (!value.is_valid()) {
        throw py::key_error("unknown Gobot property '" + name + "'");
    }
    return VariantToPython(value);
}

void NodeSetProperty(PyNodeHandle& handle, const std::string& name, const py::handle& value) {
    Node* node = handle.Resolve();
    ScopedActiveAppContext scoped_context(handle.state ? handle.state->context : nullptr);
    const Property property = node->GetType().get_property(name);
    if (!property.is_valid()) {
        throw py::key_error("unknown Gobot property '" + name + "'");
    }
    // Scripts are authored resource references. Loading a script here does not
    // execute it; PackedScene stores the reference through the normal saver.
    Variant variant_value;
    if (name == "script" && property.get_type() == Type::get<Ref<PythonScript>>()) {
        variant_value = Variant(value.is_none() ? Ref<PythonScript>{}
                                               : LoadPythonScriptResource(py::cast<std::string>(value)));
    } else {
        variant_value = PythonToVariantForType(value, property.get_type());
    }
    if (IsSceneScriptRuntimeMutation()) {
        if (!IsNodeAccessibleInActivePlayScript(node)) {
            throw std::runtime_error("cannot mutate a node outside the active play session runtime scene");
        }
        if (!node->Set(name, variant_value)) {
            throw std::runtime_error("failed to set Gobot runtime node property '" + name + "'");
        }
    } else {
        ExecuteSetNodeProperty(node, name, std::move(variant_value));
    }
    handle.RefreshSnapshot(node);
}

py::object NodeAddChild(PyNodeHandle& handle, PyNodeHandle& child_handle, bool force_readable_name) {
    Node* node = handle.Resolve();
    Node* child = child_handle.Resolve();
    ScopedActiveAppContext scoped_context(handle.state ? handle.state->context : nullptr);
    if (IsSceneScriptRuntimeMutation()) {
        if (!IsNodeAccessibleInActivePlayScript(node) || !IsNodeAccessibleInActivePlayScript(child)) {
            throw std::runtime_error("cannot attach nodes outside the active play session runtime scene");
        }
        if (Node* script_root = PythonScriptRunner::GetExecutingSceneScriptRoot();
            script_root != nullptr && child == script_root) {
            throw std::invalid_argument("cannot reparent the active play session scene root");
        }
        node->AddChild(child, force_readable_name);
        if (child->GetParent() != node) {
            throw std::runtime_error("failed to attach Gobot node");
        }
    } else {
        ExecuteSceneMutation("add_child", [&]() {
            return std::make_unique<PythonAddChildCommand>(node, child, force_readable_name, child_handle.state);
        });
    }
    EngineContext* target_context = handle.state ? handle.state->context : nullptr;
    const std::uint64_t target_epoch = handle.state ? handle.state->scene_epoch : 0;
    child_handle.TransferToTree(target_context, target_epoch);
    child_handle.RefreshSnapshot(child);
    return MakeTypedNodeObject(child,
                               PyNodeOwnership::Borrowed,
                               target_context,
                               target_epoch);
}

namespace {

std::mutex& IndependentScenePathsMutex() {
    static std::mutex mutex;
    return mutex;
}

std::unordered_map<std::uint64_t, std::string>& IndependentScenePaths() {
    static std::unordered_map<std::uint64_t, std::string> paths;
    return paths;
}

const Node* ResolveOwnershipSceneRoot(const PyNodeHandle& handle, const Node* node) {
    if (node == nullptr) {
        return nullptr;
    }
    if (handle.state && handle.state->context != nullptr && IsAppContextLive(handle.state->context)) {
        const Node* ctx_root = SceneRootForContext(*handle.state->context);
        if (ctx_root != nullptr && IsNodeInSubtree(ctx_root, node)) {
            return ctx_root;
        }
    }
    if (EngineContext* owner = FindAppContextForSceneRoot(node); owner != nullptr) {
        const Node* owner_root = SceneRootForContext(*owner);
        if (owner_root != nullptr && IsNodeInSubtree(owner_root, node)) {
            return owner_root;
        }
    }
    return nullptr;
}

} // namespace

void RegisterIndependentScenePath(ObjectID root_id, std::string scene_path) {
    if (!root_id.IsValid() || scene_path.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(IndependentScenePathsMutex());
    IndependentScenePaths()[static_cast<std::uint64_t>(root_id)] = std::move(scene_path);
}

void UnregisterIndependentScenePath(ObjectID root_id) {
    if (!root_id.IsValid()) {
        return;
    }
    std::lock_guard<std::mutex> lock(IndependentScenePathsMutex());
    IndependentScenePaths().erase(static_cast<std::uint64_t>(root_id));
}

std::string FindScenePathForNode(const Node* node, const EngineContext* preferred_context) {
    if (node == nullptr) {
        return {};
    }
    if (preferred_context != nullptr) {
        const Node* ctx_root = preferred_context->GetSceneRoot();
        if (ctx_root != nullptr && IsNodeInSubtree(ctx_root, node)) {
            if (!preferred_context->GetSceneSourcePath().empty()) {
                return preferred_context->GetSceneSourcePath();
            }
            if (!preferred_context->GetScenePath().empty()) {
                return preferred_context->GetScenePath();
            }
        }
    }
    if (EngineContext* owner = FindAppContextForSceneRoot(node); owner != nullptr) {
        const Node* owner_root = owner->GetSceneRoot();
        if (owner_root != nullptr && IsNodeInSubtree(owner_root, node)) {
            if (!owner->GetSceneSourcePath().empty()) {
                return owner->GetSceneSourcePath();
            }
            if (!owner->GetScenePath().empty()) {
                return owner->GetScenePath();
            }
        }
    }
    const Node* top = node;
    while (top->GetParent() != nullptr) {
        top = top->GetParent();
    }
    std::lock_guard<std::mutex> lock(IndependentScenePathsMutex());
    const auto it = IndependentScenePaths().find(static_cast<std::uint64_t>(top->GetInstanceId()));
    return it != IndependentScenePaths().end() ? it->second : std::string();
}

py::object NodeAddSceneInstance(PyNodeHandle& handle,
                                const std::string& scene_path,
                                bool force_readable_name) {
    Node* node = handle.Resolve();
    EngineContext* target_context = handle.state ? handle.state->context : nullptr;
    ScopedActiveAppContext scoped_context(target_context);
    EngineContext& active_ctx = GetActiveAppContext();
    if (IsSceneScriptRuntimeMutation() || active_ctx.IsScenePlayActive()) {
        throw std::runtime_error("cannot add a scene instance while a scene play session is active");
    }

    ProjectSettings::Scope project_scope(active_ctx.GetProjectSettings());
    Ref<Resource> resource =
            ResourceLoader::Load(scene_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse);
    Ref<PackedScene> packed_scene = dynamic_pointer_cast<PackedScene>(resource);
    if (!packed_scene.IsValid()) {
        throw std::runtime_error("failed to load PackedScene from '" + scene_path + "'");
    }
    if (packed_scene->GetPath().empty()) {
        packed_scene->SetPath(NormalizeResourcePath(scene_path), false);
    }

    const std::string owner_scene_path = FindScenePathForNode(node, &active_ctx);
    if (!owner_scene_path.empty()) {
        std::string cycle_chain;
        if (PackedScene::WouldCreateSceneDependencyCycle(
                    owner_scene_path, packed_scene, &cycle_chain)) {
            throw std::runtime_error(
                    "cannot add scene instance '" + scene_path + "': cyclic scene dependency (" +
                    cycle_chain + ")");
        }
    }

    auto command_result = std::make_shared<SceneCommandNodeResult>();
    auto command = std::make_unique<AddPackedSceneChildCommand>(
            node->GetInstanceId(), packed_scene, force_readable_name, true, command_result);
    if (!active_ctx.ExecuteSceneCommand(std::move(command))) {
        throw std::runtime_error("failed to attach scene instance '" + scene_path + "'");
    }

    Node* added = Object::PointerCastTo<Node>(ObjectDB::GetInstance(command_result->node_id));
    if (added == nullptr) {
        throw std::runtime_error("attached scene instance node could not be resolved");
    }
    const std::uint64_t target_epoch = handle.state ? handle.state->scene_epoch : 0;
    return MakeTypedNodeObject(added, PyNodeOwnership::Borrowed, target_context, target_epoch);
}

bool NodeIsSceneInstance(const PyNodeHandle& handle) {
    return handle.Resolve()->GetSceneInstance().IsValid();
}

std::string NodeGetSceneInstancePath(const PyNodeHandle& handle) {
    const Ref<PackedScene> scene = handle.Resolve()->GetSceneInstance();
    return scene.IsValid() ? scene->GetPath() : std::string();
}

bool NodeIsInherited(const PyNodeHandle& handle) {
    const Node* node = handle.Resolve();
    return Node::IsInheritedSceneInstanceNode(node, ResolveOwnershipSceneRoot(handle, node));
}

bool NodeIsLocalChild(const PyNodeHandle& handle) {
    const Node* node = handle.Resolve();
    return Node::IsLocalChildInsideSceneInstance(node, ResolveOwnershipSceneRoot(handle, node));
}

py::list NodeGetUnresolvedAttachments(const PyNodeHandle& handle) {
    const Node* node = handle.Resolve();
    py::list result;
    const Node* scene_root = ResolveOwnershipSceneRoot(handle, node);
    if (!node->GetSceneInstance().IsValid() || Node::IsInheritedSceneInstanceNode(node, scene_root)) {
        return result;
    }
    for (const auto& entry : node->GetUnresolvedInstanceAttachments()) {
        py::dict item;
        item["id"] = entry.id;
        item["parent_subpath"] = static_cast<std::string>(entry.parent_subpath);
        item["node_name"] = entry.node_name;
        item["node_type"] = entry.node_type;
        item["reason"] = entry.reason == UnresolvedAttachmentReason::MissingParent
                ? "missing_parent"
                : "name_conflict";
        item["subtree_node_count"] =
                (entry.subtree.IsValid() && entry.subtree->GetState().IsValid())
                        ? entry.subtree->GetState()->GetNodeCount()
                        : static_cast<std::size_t>(0);
        result.append(std::move(item));
    }
    return result;
}

void NodeDeleteUnresolvedAttachment(PyNodeHandle& handle, std::uint64_t attachment_id) {
    Node* node = handle.Resolve();
    ScopedActiveAppContext scoped_context(handle.state ? handle.state->context : nullptr);
    EngineContext& active_ctx = GetActiveAppContext();
    if (IsSceneScriptRuntimeMutation() || active_ctx.IsScenePlayActive()) {
        throw std::runtime_error("cannot modify unresolved attachments while a scene play session is active");
    }
    if (attachment_id == 0) {
        throw py::value_error("attachment_id must be a positive integer");
    }
    ExecuteSceneMutation("delete_unresolved_attachment", [&]() {
        return std::make_unique<DeleteUnresolvedAttachmentCommand>(node->GetInstanceId(), attachment_id);
    });
}

void NodeFlattenSceneInstance(PyNodeHandle& handle) {
    Node* node = handle.Resolve();
    EngineContext* owner_context = FindAppContextForSceneRoot(node);
    const bool play_active =
            IsSceneScriptRuntimeMutation() ||
            (owner_context != nullptr && owner_context->IsScenePlayActive()) ||
            (owner_context == nullptr && GetActiveAppContextOrNull() != nullptr &&
             GetActiveAppContextOrNull()->IsScenePlayActive());
    if (play_active) {
        throw std::runtime_error("cannot flatten scene instances while a scene play session is active");
    }
    const Node* scene_root = ResolveOwnershipSceneRoot(handle, node);
    std::string reason;
    if (!Node::CanFlattenSceneInstance(node, scene_root, &reason)) {
        throw std::runtime_error("cannot flatten scene instance '" + node->GetName() + "': " + reason);
    }
    if (owner_context != nullptr) {
        ScopedActiveAppContext scoped_context(owner_context);
        ExecuteSceneMutation("flatten_scene_instance", [&]() {
            return std::make_unique<FlattenSceneInstanceCommand>(node->GetInstanceId());
        });
        return;
    }
    FlattenSceneInstanceCommand command(node->GetInstanceId());
    if (!command.Do()) {
        throw std::runtime_error("failed to execute Gobot scene command");
    }
}

py::object NodeReattachUnresolvedAttachment(PyNodeHandle& handle,
                                            std::uint64_t attachment_id,
                                            const std::string& parent_subpath,
                                            const std::string& name) {
    Node* node = handle.Resolve();
    EngineContext* target_context = handle.state ? handle.state->context : nullptr;
    ScopedActiveAppContext scoped_context(target_context);
    EngineContext& active_ctx = GetActiveAppContext();
    if (IsSceneScriptRuntimeMutation() || active_ctx.IsScenePlayActive()) {
        throw std::runtime_error("cannot modify unresolved attachments while a scene play session is active");
    }
    if (attachment_id == 0) {
        throw py::value_error("attachment_id must be a positive integer");
    }
    // Validate the raw string BEFORE NodePath construction so paths like "Wrist//Tip" are rejected.
    if (!PackedScene::NormalizeLocalAttachmentParentSubpath(parent_subpath, nullptr)) {
        throw py::value_error("invalid local attachment parent_subpath '" + parent_subpath + "'");
    }

    auto command_result = std::make_shared<SceneCommandNodeResult>();
    auto command = std::make_unique<ReattachUnresolvedAttachmentCommand>(
            node->GetInstanceId(), attachment_id, parent_subpath, name, command_result);
    if (!active_ctx.ExecuteSceneCommand(std::move(command))) {
        throw std::runtime_error("failed to reattach unresolved local attachment");
    }

    Node* reattached = Object::PointerCastTo<Node>(ObjectDB::GetInstance(command_result->node_id));
    if (reattached == nullptr) {
        throw std::runtime_error("reattached local attachment node could not be resolved");
    }
    const std::uint64_t target_epoch = handle.state ? handle.state->scene_epoch : 0;
    return MakeTypedNodeObject(reattached, PyNodeOwnership::Borrowed, target_context, target_epoch);
}

py::object NodeRemoveChild(PyNodeHandle& handle, PyNodeHandle& child_handle, bool delete_child) {
    Node* node = handle.Resolve();
    Node* child = child_handle.Resolve();
    ScopedActiveAppContext scoped_context(handle.state ? handle.state->context : nullptr);
    if (IsSceneScriptRuntimeMutation()) {
        if (!IsNodeAccessibleInActivePlayScript(node) || !IsNodeAccessibleInActivePlayScript(child)) {
            throw std::runtime_error("cannot remove nodes outside the active play session runtime scene");
        }
        if (Node* script_root = PythonScriptRunner::GetExecutingSceneScriptRoot();
            script_root != nullptr && child == script_root) {
            throw std::invalid_argument("cannot remove the active play session scene root");
        }
    }
    if (child->GetParent() != node) {
        throw std::invalid_argument("Gobot node '" + child->GetName() + "' is not a child of '" +
                                    node->GetName() + "'");
    }

    if (delete_child) {
        if (IsSceneScriptRuntimeMutation()) {
            node->RemoveChild(child);
            Object::Delete(child);
        } else {
            ExecuteSceneMutation("remove_child_delete", [&]() {
                return std::make_unique<RemoveChildNodeCommand>(node->GetInstanceId(), child->GetInstanceId(), true);
            });
        }
        child_handle.Invalidate();
        return py::none();
    }

    std::shared_ptr<PyNodeHandleState> detached_state = child_handle.state;
    if (IsSceneScriptRuntimeMutation()) {
        node->RemoveChild(child);
    } else {
        ExecuteSceneMutation("remove_child_detach", [&]() {
            return std::make_unique<RemoveChildNodeCommand>(node->GetInstanceId(), child->GetInstanceId(), false);
        });
    }
    child_handle.TransferToDetachedOwned(child);
    return py::cast(PyNodeHandle(detached_state, ExpectedTypeForNode(child)));
}

void NodeReparent(PyNodeHandle& handle, PyNodeHandle& parent_handle) {
    Node* node = handle.Resolve();
    Node* parent = parent_handle.Resolve();
    EngineContext* target_context =
            parent_handle.state && parent_handle.state->context != nullptr
                    ? parent_handle.state->context
                    : (handle.state ? handle.state->context : nullptr);
    const std::uint64_t target_epoch =
            parent_handle.state && parent_handle.state->context != nullptr
                    ? parent_handle.state->scene_epoch
                    : (handle.state ? handle.state->scene_epoch : 0);
    ScopedActiveAppContext scoped_context(target_context);
    if (IsSceneScriptRuntimeMutation()) {
        if (!IsNodeAccessibleInActivePlayScript(node) || !IsNodeAccessibleInActivePlayScript(parent)) {
            throw std::runtime_error("cannot reparent nodes outside the active play session runtime scene");
        }
        if (Node* script_root = PythonScriptRunner::GetExecutingSceneScriptRoot();
            script_root != nullptr && node == script_root) {
            throw std::invalid_argument("cannot reparent the active play session scene root");
        }
        node->Reparent(parent);
        if (node->GetParent() != parent) {
            throw std::runtime_error("failed to reparent Gobot node");
        }
    } else {
        ExecuteSceneMutation("reparent", [&]() {
            return std::make_unique<ReparentNodeCommand>(node->GetInstanceId(), parent->GetInstanceId());
        });
    }
    handle.TransferToTree(target_context, target_epoch);
    handle.RefreshSnapshot(node);
}

py::object NodeGetParent(PyNodeHandle& handle) {
    Node* node = handle.Resolve();
    if (IsSceneScriptRuntimeMutation()) {
        Node* script_root = PythonScriptRunner::GetExecutingSceneScriptRoot();
        if (script_root != nullptr && node == script_root) {
            return py::none();
        }
    }
    Node* parent = node->GetParent();
    if (parent == nullptr) {
        return py::none();
    }
    if (IsSceneScriptRuntimeMutation() && !IsNodeAccessibleInActivePlayScript(parent)) {
        return py::none();
    }
    return MakeTypedNodeObject(parent,
                               PyNodeOwnership::Borrowed,
                               handle.state ? handle.state->context : nullptr,
                               handle.state ? handle.state->scene_epoch : 0);
}

py::list NodeGetPropertyNames(const PyNodeHandle& handle) {
    const Node* node = handle.Resolve();
    py::list names;
    for (const Property& property : node->GetType().get_properties()) {
        names.append(py::str(property.get_name().data()));
    }
    return names;
}

std::string NodeGetName(const PyNodeHandle& handle) {
    return handle.Resolve()->GetName();
}

void NodeSetName(PyNodeHandle& handle, const std::string& name) {
    Node* node = handle.Resolve();
    ScopedActiveAppContext scoped_context(handle.state ? handle.state->context : nullptr);
    if (IsSceneScriptRuntimeMutation()) {
        if (!IsNodeAccessibleInActivePlayScript(node)) {
            throw std::runtime_error("cannot rename a node outside the active play session runtime scene");
        }
        node->SetName(name);
    } else {
        ExecuteSceneMutation("rename_node", [&]() {
            return std::make_unique<RenameNodeCommand>(node->GetInstanceId(), name);
        });
    }
    handle.RefreshSnapshot(node);
}

std::string NodeGetPath(const PyNodeHandle& handle) {
    Node* node = handle.Resolve();
    if (node->IsInsideTree()) {
        return node->GetPath().operator std::string();
    }
    return node->GetName();
}

std::uint64_t NodeGetId(const PyNodeHandle& handle) {
    return handle.state ? static_cast<std::uint64_t>(handle.state->id) : 0;
}

bool NodeIsValid(const PyNodeHandle& handle) {
    try {
        return handle.Resolve() != nullptr;
    } catch (const py::error_already_set& error) {
        if (!error.matches(PyExc_ReferenceError)) {
            throw;
        }
        return false;
    }
}

py::dict NodeToDict(const PyNodeHandle& handle) {
    const Node* node = handle.Resolve();
    py::dict result;
    result["id"] = NodeGetId(handle);
    result["name"] = node->GetName();
    result["path"] = NodeGetPath(handle);
    result["type"] = std::string(node->GetClassStringName());
    py::dict properties;
    for (const Property& property : node->GetType().get_properties()) {
        Variant value = property.get_value(node);
        if (value.is_valid()) {
            properties[py::str(property.get_name().data())] = VariantToPython(value);
        }
    }
    result["properties"] = properties;
    return result;
}

Node* CreateNode(const std::string& type_name, const std::string& name) {
    Node* node = NodeCreationRegistry::CreateNode(type_name);
    if (node == nullptr) {
        throw std::invalid_argument("unknown Gobot node type '" + type_name + "'");
    }
    if (!name.empty()) {
        node->SetName(name);
    }
    return node;
}

EngineContext& EnsureRuntimeContext() {
    return GetActiveAppContext();
}

Node* PyNodeHandle::Resolve() const {
    if (!state || state->id.IsNull()) {
        ThrowReferenceError("Gobot node handle is invalid");
    }
    Node* node = TryResolve();
    if (IsSceneScriptRuntimeMutation() && node != nullptr && !IsNodeAccessibleInActivePlayScript(node)) {
        ThrowReferenceError("Gobot node handle '" + state->name_snapshot +
                            "' is outside the active play session runtime scene");
    }
    // Independent Python handles can outlive a reparent, its undo, or its redo.
    // Resolve the current scene before checking the cached owner's lifetime.
    if (EngineContext* owner = FindAppContextForSceneRoot(node); owner && owner != state->context) {
        state->context = owner;
        state->scene_epoch = SceneEpochForContext(owner);
    }
    if (state->context != nullptr && !IsAppContextLive(state->context)) {
        ThrowReferenceError("Gobot node handle '" + state->name_snapshot +
                            "' belongs to a destroyed app context");
    }

    if (state->ownership != PyNodeOwnership::DetachedOwned &&
        state->scene_epoch != 0 &&
        state->context != nullptr &&
        state->scene_epoch != SceneEpochForContext(state->context)) {
        ThrowReferenceError("Gobot node handle '" + state->name_snapshot +
                            "' is from an inactive scene epoch");
    }

    if (node == nullptr) {
        ThrowReferenceError("Gobot node handle '" + state->name_snapshot +
                            "' id=" + std::to_string(static_cast<std::uint64_t>(state->id)) +
                            " no longer resolves to a live node");
    }
    return node;
}

void PyNodeHandle::TransferToDetachedOwned(Node* node) {
    if (!state) {
        state = MakeState(node, ActiveSceneContext(), ActiveSceneEpoch(), PyNodeOwnership::DetachedOwned);
        return;
    }
    state->id = node != nullptr ? node->GetInstanceId() : ObjectID();
    state->context = ActiveSceneContext();
    state->scene_epoch = ActiveSceneEpoch();
    state->ownership = PyNodeOwnership::DetachedOwned;
    state->detached_owner = node ? node->RetainWhileDetached() : nullptr;
    RefreshSnapshot(node);
}

std::string ExpectedTypeForNode(Node* node) {
    return node == nullptr ? "Node" : std::string(node->GetClassStringName());
}

EngineContext* ResolveHandleContext(EngineContext* context) {
    return context != nullptr ? context : ActiveSceneContext();
}

std::uint64_t ResolveHandleEpoch(EngineContext* context, std::uint64_t epoch) {
    if (epoch != 0) {
        return epoch;
    }
    return SceneEpochForContext(ResolveHandleContext(context));
}

PyNodeHandle MakeNodeHandle(Node* node,
                            PyNodeOwnership ownership,
                            EngineContext* context,
                            std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyNodeHandle(node, ExpectedTypeForNode(node), resolved_context, ResolveHandleEpoch(resolved_context, epoch), ownership);
}

PyNode3DHandle MakeNode3DHandle(Node3D* node,
                                PyNodeOwnership ownership,
                                EngineContext* context,
                                std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyNode3DHandle(node, ExpectedTypeForNode(node), resolved_context, ResolveHandleEpoch(resolved_context, epoch), ownership);
}

PyRobot3DHandle MakeRobot3DHandle(Robot3D* node,
                                  PyNodeOwnership ownership,
                                  EngineContext* context,
                                  std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyRobot3DHandle(node, "Robot3D", resolved_context, ResolveHandleEpoch(resolved_context, epoch), ownership);
}

PyLink3DHandle MakeLink3DHandle(Link3D* node,
                                PyNodeOwnership ownership,
                                EngineContext* context,
                                std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyLink3DHandle(node, "Link3D", resolved_context, ResolveHandleEpoch(resolved_context, epoch), ownership);
}

PyRigidBody3DHandle MakeRigidBody3DHandle(RigidBody3D* node,
                                           PyNodeOwnership ownership,
                                           EngineContext* context,
                                           std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyRigidBody3DHandle(
            node, "RigidBody3D", resolved_context,
            ResolveHandleEpoch(resolved_context, epoch), ownership);
}

PyJoint3DHandle MakeJoint3DHandle(Joint3D* node,
                                  PyNodeOwnership ownership,
                                  EngineContext* context,
                                  std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyJoint3DHandle(node, "Joint3D", resolved_context, ResolveHandleEpoch(resolved_context, epoch), ownership);
}

PyCollisionShape3DHandle MakeCollisionShape3DHandle(CollisionShape3D* node,
                                                    PyNodeOwnership ownership,
                                                    EngineContext* context,
                                                    std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyCollisionShape3DHandle(node, "CollisionShape3D", resolved_context, ResolveHandleEpoch(resolved_context, epoch), ownership);
}

PyMeshInstance3DHandle MakeMeshInstance3DHandle(MeshInstance3D* node,
                                                PyNodeOwnership ownership,
                                                EngineContext* context,
                                                std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyMeshInstance3DHandle(node, "MeshInstance3D", resolved_context, ResolveHandleEpoch(resolved_context, epoch), ownership);
}

PyTerrain3DHandle MakeTerrain3DHandle(Terrain3D* node,
                                      PyNodeOwnership ownership,
                                      EngineContext* context,
                                      std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyTerrain3DHandle(node, "Terrain3D", resolved_context, ResolveHandleEpoch(resolved_context, epoch), ownership);
}

PySensor3DHandle MakeSensor3DHandle(Sensor3D* node,
                                    PyNodeOwnership ownership,
                                    EngineContext* context,
                                    std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PySensor3DHandle(node, "Sensor3D", resolved_context, ResolveHandleEpoch(resolved_context, epoch), ownership);
}

PyIMUSensor3DHandle MakeIMUSensor3DHandle(IMUSensor3D* node,
                                          PyNodeOwnership ownership,
                                          EngineContext* context,
                                          std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyIMUSensor3DHandle(node, "IMUSensor3D", resolved_context, ResolveHandleEpoch(resolved_context, epoch), ownership);
}

PyAngularMomentumSensor3DHandle MakeAngularMomentumSensor3DHandle(AngularMomentumSensor3D* node,
                                                                  PyNodeOwnership ownership,
                                                                  EngineContext* context,
                                                                  std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyAngularMomentumSensor3DHandle(
            node,
            "AngularMomentumSensor3D",
            resolved_context,
            ResolveHandleEpoch(resolved_context, epoch),
            ownership);
}

PyContactSensor3DHandle MakeContactSensor3DHandle(ContactSensor3D* node,
                                                  PyNodeOwnership ownership,
                                                  EngineContext* context,
                                                  std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyContactSensor3DHandle(node, "ContactSensor3D", resolved_context, ResolveHandleEpoch(resolved_context, epoch), ownership);
}

PyRayCastSensor3DHandle MakeRayCastSensor3DHandle(RayCastSensor3D* node,
                                                  PyNodeOwnership ownership,
                                                  EngineContext* context,
                                                  std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyRayCastSensor3DHandle(node, "RayCastSensor3D", resolved_context, ResolveHandleEpoch(resolved_context, epoch), ownership);
}

PyTerrainHeightSensor3DHandle MakeTerrainHeightSensor3DHandle(
        TerrainHeightSensor3D* node,
        PyNodeOwnership ownership,
        EngineContext* context,
        std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyTerrainHeightSensor3DHandle(node, "TerrainHeightSensor3D", resolved_context, ResolveHandleEpoch(resolved_context, epoch), ownership);
}

PyHeightScanner3DHandle MakeHeightScanner3DHandle(
        HeightScanner3D* node,
        PyNodeOwnership ownership,
        EngineContext* context,
        std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyHeightScanner3DHandle(node, "HeightScanner3D", resolved_context, ResolveHandleEpoch(resolved_context, epoch), ownership);
}

PyVelocityCommandDebug3DHandle MakeVelocityCommandDebug3DHandle(
        VelocityCommandDebug3D* node,
        PyNodeOwnership ownership,
        EngineContext* context,
        std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyVelocityCommandDebug3DHandle(
            node,
            "VelocityCommandDebug3D",
            resolved_context,
            ResolveHandleEpoch(resolved_context, epoch),
            ownership);
}

PyPhysicsCouplingHandle MakePhysicsCouplingHandle(
        PhysicsCoupling* node,
        PyNodeOwnership ownership,
        EngineContext* context,
        std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyPhysicsCouplingHandle(
            node, "PhysicsCoupling", resolved_context,
            ResolveHandleEpoch(resolved_context, epoch), ownership);
}

PyDeformableAttachment3DHandle MakeDeformableAttachment3DHandle(
        DeformableAttachment3D* node,
        PyNodeOwnership ownership,
        EngineContext* context,
        std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyDeformableAttachment3DHandle(
            node, "DeformableAttachment3D", resolved_context,
            ResolveHandleEpoch(resolved_context, epoch), ownership);
}

PyDeformableBody3DHandle MakeDeformableBody3DHandle(
        DeformableBody3D* node,
        PyNodeOwnership ownership,
        EngineContext* context,
        std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyDeformableBody3DHandle(
            node, "DeformableBody3D", resolved_context,
            ResolveHandleEpoch(resolved_context, epoch), ownership);
}

PyTactileSensor3DHandle MakeTactileSensor3DHandle(
        TactileSensor3D* node,
        PyNodeOwnership ownership,
        EngineContext* context,
        std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyTactileSensor3DHandle(
            node, "TactileSensor3D", resolved_context,
            ResolveHandleEpoch(resolved_context, epoch), ownership);
}

PyNodeHandle MakeTypedNodeHandle(Node* node,
                                 PyNodeOwnership ownership,
                                 EngineContext* context,
                                 std::uint64_t epoch) {
    if (auto* attachment = Object::PointerCastTo<DeformableAttachment3D>(node)) {
        return MakeDeformableAttachment3DHandle(
                attachment, ownership, context, epoch);
    }
    if (auto* coupling = Object::PointerCastTo<PhysicsCoupling>(node)) {
        return MakePhysicsCouplingHandle(coupling, ownership, context, epoch);
    }
    if (auto* velocity_debug = Object::PointerCastTo<VelocityCommandDebug3D>(node)) {
        return MakeVelocityCommandDebug3DHandle(velocity_debug, ownership, context, epoch);
    }
    if (auto* deformable = Object::PointerCastTo<DeformableBody3D>(node)) {
        return MakeDeformableBody3DHandle(deformable, ownership, context, epoch);
    }
    if (auto* tactile = Object::PointerCastTo<TactileSensor3D>(node)) {
        return MakeTactileSensor3DHandle(tactile, ownership, context, epoch);
    }
    if (auto* mesh_instance = Object::PointerCastTo<MeshInstance3D>(node)) {
        return MakeMeshInstance3DHandle(mesh_instance, ownership, context, epoch);
    }
    if (auto* terrain = Object::PointerCastTo<Terrain3D>(node)) {
        return MakeTerrain3DHandle(terrain, ownership, context, epoch);
    }
    if (auto* contact_sensor = Object::PointerCastTo<ContactSensor3D>(node)) {
        return MakeContactSensor3DHandle(contact_sensor, ownership, context, epoch);
    }
    if (auto* height_scanner = Object::PointerCastTo<HeightScanner3D>(node)) {
        return MakeHeightScanner3DHandle(height_scanner, ownership, context, epoch);
    }
    if (auto* terrain_height_sensor = Object::PointerCastTo<TerrainHeightSensor3D>(node)) {
        return MakeTerrainHeightSensor3DHandle(terrain_height_sensor, ownership, context, epoch);
    }
    if (auto* raycast_sensor = Object::PointerCastTo<RayCastSensor3D>(node)) {
        return MakeRayCastSensor3DHandle(raycast_sensor, ownership, context, epoch);
    }
    if (auto* angular_momentum_sensor = Object::PointerCastTo<AngularMomentumSensor3D>(node)) {
        return MakeAngularMomentumSensor3DHandle(angular_momentum_sensor, ownership, context, epoch);
    }
    if (auto* imu_sensor = Object::PointerCastTo<IMUSensor3D>(node)) {
        return MakeIMUSensor3DHandle(imu_sensor, ownership, context, epoch);
    }
    if (auto* sensor = Object::PointerCastTo<Sensor3D>(node)) {
        return MakeSensor3DHandle(sensor, ownership, context, epoch);
    }
    if (auto* collision_shape = Object::PointerCastTo<CollisionShape3D>(node)) {
        return MakeCollisionShape3DHandle(collision_shape, ownership, context, epoch);
    }
    if (auto* joint = Object::PointerCastTo<Joint3D>(node)) {
        return MakeJoint3DHandle(joint, ownership, context, epoch);
    }
    if (auto* rigid_body = Object::PointerCastTo<RigidBody3D>(node)) {
        return MakeRigidBody3DHandle(rigid_body, ownership, context, epoch);
    }
    if (auto* link = Object::PointerCastTo<Link3D>(node)) {
        return MakeLink3DHandle(link, ownership, context, epoch);
    }
    if (auto* robot = Object::PointerCastTo<Robot3D>(node)) {
        return MakeRobot3DHandle(robot, ownership, context, epoch);
    }
    if (auto* node_3d = Object::PointerCastTo<Node3D>(node)) {
        return MakeNode3DHandle(node_3d, ownership, context, epoch);
    }
    return MakeNodeHandle(node, ownership, context, epoch);
}

py::object MakeTypedNodeObject(Node* node,
                               PyNodeOwnership ownership,
                               EngineContext* context,
                               std::uint64_t epoch) {
    if (auto* attachment = Object::PointerCastTo<DeformableAttachment3D>(node)) {
        return py::cast(MakeDeformableAttachment3DHandle(
                attachment, ownership, context, epoch));
    }
    if (auto* coupling = Object::PointerCastTo<PhysicsCoupling>(node)) {
        return py::cast(MakePhysicsCouplingHandle(coupling, ownership, context, epoch));
    }
    if (auto* velocity_debug = Object::PointerCastTo<VelocityCommandDebug3D>(node)) {
        return py::cast(MakeVelocityCommandDebug3DHandle(velocity_debug, ownership, context, epoch));
    }
    if (auto* deformable = Object::PointerCastTo<DeformableBody3D>(node)) {
        return py::cast(MakeDeformableBody3DHandle(deformable, ownership, context, epoch));
    }
    if (auto* tactile = Object::PointerCastTo<TactileSensor3D>(node)) {
        return py::cast(MakeTactileSensor3DHandle(tactile, ownership, context, epoch));
    }
    if (auto* mesh_instance = Object::PointerCastTo<MeshInstance3D>(node)) {
        return py::cast(MakeMeshInstance3DHandle(mesh_instance, ownership, context, epoch));
    }
    if (auto* terrain = Object::PointerCastTo<Terrain3D>(node)) {
        return py::cast(MakeTerrain3DHandle(terrain, ownership, context, epoch));
    }
    if (auto* contact_sensor = Object::PointerCastTo<ContactSensor3D>(node)) {
        return py::cast(MakeContactSensor3DHandle(contact_sensor, ownership, context, epoch));
    }
    if (auto* height_scanner = Object::PointerCastTo<HeightScanner3D>(node)) {
        return py::cast(MakeHeightScanner3DHandle(height_scanner, ownership, context, epoch));
    }
    if (auto* terrain_height_sensor = Object::PointerCastTo<TerrainHeightSensor3D>(node)) {
        return py::cast(MakeTerrainHeightSensor3DHandle(terrain_height_sensor, ownership, context, epoch));
    }
    if (auto* raycast_sensor = Object::PointerCastTo<RayCastSensor3D>(node)) {
        return py::cast(MakeRayCastSensor3DHandle(raycast_sensor, ownership, context, epoch));
    }
    if (auto* angular_momentum_sensor = Object::PointerCastTo<AngularMomentumSensor3D>(node)) {
        return py::cast(MakeAngularMomentumSensor3DHandle(angular_momentum_sensor, ownership, context, epoch));
    }
    if (auto* imu_sensor = Object::PointerCastTo<IMUSensor3D>(node)) {
        return py::cast(MakeIMUSensor3DHandle(imu_sensor, ownership, context, epoch));
    }
    if (auto* sensor = Object::PointerCastTo<Sensor3D>(node)) {
        return py::cast(MakeSensor3DHandle(sensor, ownership, context, epoch));
    }
    if (auto* collision_shape = Object::PointerCastTo<CollisionShape3D>(node)) {
        return py::cast(MakeCollisionShape3DHandle(collision_shape, ownership, context, epoch));
    }
    if (auto* joint = Object::PointerCastTo<Joint3D>(node)) {
        return py::cast(MakeJoint3DHandle(joint, ownership, context, epoch));
    }
    if (auto* rigid_body = Object::PointerCastTo<RigidBody3D>(node)) {
        return py::cast(MakeRigidBody3DHandle(
                rigid_body, ownership, context, epoch));
    }
    if (auto* link = Object::PointerCastTo<Link3D>(node)) {
        return py::cast(MakeLink3DHandle(link, ownership, context, epoch));
    }
    if (auto* robot = Object::PointerCastTo<Robot3D>(node)) {
        return py::cast(MakeRobot3DHandle(robot, ownership, context, epoch));
    }
    if (auto* node_3d = Object::PointerCastTo<Node3D>(node)) {
        return py::cast(MakeNode3DHandle(node_3d, ownership, context, epoch));
    }
    return py::cast(MakeNodeHandle(node, ownership, context, epoch));
}

void ExecuteSetNodeProperty(Node* node, const std::string& property_name, Variant value) {
    if (node == nullptr) {
        throw std::invalid_argument("cannot set property on a null Gobot node");
    }
    ScopedActiveAppContext scoped_context(ContextForNode(node));
    if (IsSceneScriptRuntimeMutation()) {
        if (!IsNodeAccessibleInActivePlayScript(node)) {
            throw std::runtime_error("cannot mutate a node outside the active play session runtime scene");
        }
        if (!node->Set(property_name, std::move(value))) {
            throw std::runtime_error("failed to set Gobot runtime node property '" + property_name + "'");
        }
        return;
    }
    ExecuteSceneMutation("set_property", [&]() {
        return std::make_unique<SetNodePropertyCommand>(node->GetInstanceId(), property_name, std::move(value));
    });
}

void ExecuteSetNode3DTransform(Node3D* node,
                               Affine3 transform,
                               bool global,
                               EngineContext* preferred_context) {
    if (node == nullptr) {
        throw std::invalid_argument("cannot set transform on a null Gobot Node3D");
    }
    EngineContext* target_context = FindAppContextForSceneRoot(node);
    if (target_context == nullptr) {
        target_context = preferred_context != nullptr ? preferred_context : GetActiveAppContextOrNull();
    }
    ScopedActiveAppContext scoped_context(target_context);
    if (IsSceneScriptRuntimeMutation()) {
        if (!IsNodeAccessibleInActivePlayScript(node)) {
            throw std::runtime_error("cannot transform a node outside the active play session runtime scene");
        }
        if (global) {
            node->SetGlobalTransform(transform);
        } else {
            node->SetTransform(transform);
        }
        return;
    }
    ExecuteSceneMutation(global ? "set_global_transform" : "set_transform", [&]() {
        return std::make_unique<SetNode3DTransformCommand>(
                node->GetInstanceId(),
                std::move(transform),
                global);
    });
}

EngineContext* ContextForNode(const Node* node) {
    if (EngineContext* context = FindAppContextForSceneRoot(node)) {
        return context;
    }
    return GetActiveAppContextOrNull();
}

} // namespace gobot::python
