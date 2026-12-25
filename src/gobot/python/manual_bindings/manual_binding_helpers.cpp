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

namespace {

py::object SafeRepairVariantToPython(const Variant& value) {
    if (!value.is_valid()) {
        return py::none();
    }
    try {
        return VariantToPython(value);
    } catch (...) {
        bool ok = false;
        const std::string text = value.to_string(&ok);
        return ok ? py::object(py::str(text)) : py::none();
    }
}

const char* OverrideStatusToString(PropertyOverrideStatus status) noexcept {
    switch (status) {
        case PropertyOverrideStatus::Applied:
            return "applied";
        case PropertyOverrideStatus::Unresolved:
            return "unresolved";
        case PropertyOverrideStatus::Rejected:
            return "rejected";
    }
    return "unresolved";
}

const char* AttachmentReasonToString(UnresolvedAttachmentReason reason) noexcept {
    return reason == UnresolvedAttachmentReason::MissingParent ? "missing_parent" : "name_conflict";
}

py::dict OverrideCandidateToPython(const OverrideRebindCandidate& cand) {
    py::dict d;
    d["node_id"] = static_cast<std::uint64_t>(cand.node_id);
    d["target"] = static_cast<std::string>(cand.target_path);
    d["node_name"] = cand.node_name;
    d["node_type"] = cand.node_type;
    d["property"] = cand.property;
    d["semantic_label"] = cand.semantic_label;
    d["exact_property_match"] = cand.exact_property_match;
    d["confidence"] = RepairMatchConfidenceToString(cand.confidence);
    d["match_reason"] = RepairMatchReasonToString(cand.match_reason);
    d["edit_locked"] = cand.edit_locked;
    d["edit_lock_reason"] = cand.edit_lock_reason;
    d["slot_occupied"] = cand.slot_occupied;
    d["value_would_change"] = cand.value_would_change;
    d["original_value"] = SafeRepairVariantToPython(cand.original_value);
    d["expected_effective_value"] = SafeRepairVariantToPython(cand.expected_effective_value);
    return d;
}

py::dict AttachmentCandidateToPython(const AttachmentReattachCandidate& cand) {
    py::dict d;
    d["node_id"] = static_cast<std::uint64_t>(cand.node_id);
    d["parent_subpath"] = static_cast<std::string>(cand.parent_subpath);
    d["node_name"] = cand.node_name;
    d["node_type"] = cand.node_type;
    d["semantic_label"] = cand.semantic_label;
    d["confidence"] = RepairMatchConfidenceToString(cand.confidence);
    d["match_reason"] = RepairMatchReasonToString(cand.match_reason);
    d["edit_locked"] = cand.edit_locked;
    d["edit_lock_reason"] = cand.edit_lock_reason;
    d["name_occupied"] = cand.name_occupied;
    return d;
}

bool ValidateAndNormalizeRawOverrideTarget(const std::string& raw_target, NodePath* out_normalized) {
    NodePath normalized;
    if (!PackedScene::NormalizeLocalAttachmentParentSubpath(raw_target, &normalized)) {
        return false;
    }
    return PackedScene::NormalizeOverrideTarget(normalized, out_normalized);
}

std::size_t CountNonAppliedOverridesForPython(const Node* instance_root) {
    if (instance_root == nullptr) {
        return 0;
    }
    std::size_t count = 0;
    for (const auto& entry : instance_root->GetPropertyOverrides()) {
        if (entry.status != PropertyOverrideStatus::Applied) {
            ++count;
        }
    }
    return count;
}

bool IsRepairPlayModeActive(EngineContext* owner_context) {
    return IsSceneScriptRuntimeMutation() ||
           (owner_context != nullptr && owner_context->IsScenePlayActive()) ||
           (owner_context == nullptr && GetActiveAppContextOrNull() != nullptr &&
            GetActiveAppContextOrNull()->IsScenePlayActive());
}

} // namespace

py::dict NodeInspectOverrideRepair(const PyNodeHandle& handle) {
    const Node* node = handle.Resolve();
    const Node* scene_root = ResolveOwnershipSceneRoot(handle, node);

    py::dict out;
    py::list safe_overrides;
    py::list safe_attachments;
    py::list manual_overrides;
    py::list manual_attachments;

    if (!node->GetSceneInstance().IsValid() || Node::IsInheritedSceneInstanceNode(node, scene_root)) {
        out["valid"] = false;
        out["instance_id"] = static_cast<std::uint64_t>(node->GetInstanceId());
        out["safe_count"] = static_cast<std::size_t>(0);
        out["manual_count"] = static_cast<std::size_t>(0);
        out["safe_overrides"] = std::move(safe_overrides);
        out["safe_attachments"] = std::move(safe_attachments);
        out["manual_overrides"] = std::move(manual_overrides);
        out["manual_attachments"] = std::move(manual_attachments);
        return out;
    }

    const OverrideRepairPlan plan = BuildOverrideRepairPlan(node);
    for (const auto& action : plan.safe_overrides) {
        py::dict d;
        d["old_target"] = static_cast<std::string>(action.source_record.target);
        d["old_property"] = action.source_record.property;
        d["new_target"] = static_cast<std::string>(action.new_target_path);
        d["new_property"] = action.new_property;
        d["target_node_id"] = static_cast<std::uint64_t>(action.target_node_id);
        d["target_node_type"] = action.target_node_type;
        d["confidence"] = RepairMatchConfidenceToString(action.confidence);
        d["match_reason"] = RepairMatchReasonToString(action.match_reason);
        d["value_would_change"] = false;
        d["original_value"] = SafeRepairVariantToPython(action.original_value);
        d["expected_effective_value"] = SafeRepairVariantToPython(action.expected_effective_value);
        safe_overrides.append(std::move(d));
    }
    for (const auto& action : plan.safe_attachments) {
        py::dict d;
        d["attachment_id"] = action.attachment_id;
        d["old_parent_subpath"] = static_cast<std::string>(action.old_parent_subpath);
        d["node_name"] = action.node_name;
        d["node_type"] = action.node_type;
        d["reason"] = AttachmentReasonToString(action.reason);
        d["new_parent_node_id"] = static_cast<std::uint64_t>(action.new_parent_node_id);
        d["new_parent_subpath"] = static_cast<std::string>(action.new_parent_subpath);
        d["effective_node_name"] = action.effective_node_name;
        d["confidence"] = RepairMatchConfidenceToString(action.confidence);
        d["match_reason"] = RepairMatchReasonToString(action.match_reason);
        safe_attachments.append(std::move(d));
    }
    for (const auto& item : plan.manual_overrides) {
        py::dict d;
        d["old_target"] = static_cast<std::string>(item.source_record.target);
        d["old_property"] = item.source_record.property;
        d["status"] = OverrideStatusToString(item.source_record.status);
        d["unresolved_cause"] = UnresolvedOverrideCauseToString(item.unresolved_cause);
        d["block_reason"] = RepairBlockReasonToString(item.block_reason);
        d["detail"] = item.detail;
        d["tied_candidate_count"] = item.tied_candidate_count;
        if (item.suggested_candidate.has_value()) {
            d["suggested_candidate"] = OverrideCandidateToPython(*item.suggested_candidate);
        } else {
            d["suggested_candidate"] = py::none();
        }
        py::list cands;
        for (const auto& c : item.candidates) {
            cands.append(OverrideCandidateToPython(c));
        }
        d["candidates"] = std::move(cands);
        manual_overrides.append(std::move(d));
    }
    for (const auto& item : plan.manual_attachments) {
        py::dict d;
        d["attachment_id"] = item.attachment_id;
        d["old_parent_subpath"] = static_cast<std::string>(item.old_parent_subpath);
        d["node_name"] = item.node_name;
        d["node_type"] = item.node_type;
        d["reason"] = AttachmentReasonToString(item.reason);
        d["effective_node_name"] = item.effective_node_name;
        d["block_reason"] = RepairBlockReasonToString(item.block_reason);
        d["detail"] = item.detail;
        d["tied_candidate_count"] = item.tied_candidate_count;
        if (item.suggested_candidate.has_value()) {
            d["suggested_candidate"] = AttachmentCandidateToPython(*item.suggested_candidate);
        } else {
            d["suggested_candidate"] = py::none();
        }
        py::list cands;
        for (const auto& c : item.candidates) {
            cands.append(AttachmentCandidateToPython(c));
        }
        d["candidates"] = std::move(cands);
        manual_attachments.append(std::move(d));
    }

    out["valid"] = plan.valid;
    out["instance_id"] = static_cast<std::uint64_t>(plan.instance_id);
    out["safe_count"] = plan.SafeActionCount();
    out["manual_count"] = plan.ManualItemCount();
    out["safe_overrides"] = std::move(safe_overrides);
    out["safe_attachments"] = std::move(safe_attachments);
    out["manual_overrides"] = std::move(manual_overrides);
    out["manual_attachments"] = std::move(manual_attachments);
    return out;
}

py::dict NodeApplySafeOverrideRepairs(PyNodeHandle& handle) {
    Node* node = handle.Resolve();
    EngineContext* owner_context = FindAppContextForSceneRoot(node);
    if (IsRepairPlayModeActive(owner_context)) {
        throw std::runtime_error("cannot apply override repairs while a scene play session is active");
    }
    const Node* scene_root = ResolveOwnershipSceneRoot(handle, node);
    if (!node->GetSceneInstance().IsValid() || Node::IsInheritedSceneInstanceNode(node, scene_root)) {
        throw std::runtime_error(
                "cannot apply override repairs on '" + node->GetName() +
                "': node is not an owning scene instance root");
    }

    // Always build a fresh plan immediately before execution.
    const OverrideRepairPlan plan = BuildOverrideRepairPlan(node);
    OverrideRepairApplyResult apply_result;
    apply_result.remaining_overrides = CountNonAppliedOverridesForPython(node);
    apply_result.remaining_attachments = node->GetUnresolvedInstanceAttachments().size();

    if (!plan.HasSafeActions()) {
        apply_result.status = OverrideRepairApplyStatus::NothingToApply;
    } else {
        auto shared_result = std::make_shared<OverrideRepairApplyResult>();
        auto command = std::make_unique<ApplyOverrideRepairPlanCommand>(plan, shared_result);
        if (owner_context != nullptr) {
            ScopedActiveAppContext scoped_context(owner_context);
            // Never touch `command` after ExecuteSceneCommand(): zero-history stacks destroy it synchronously.
            (void)owner_context->ExecuteSceneCommand(std::move(command));
        } else {
            (void)command->Do();
        }
        apply_result = *shared_result;
    }

    py::dict out;
    out["status"] = OverrideRepairApplyStatusToString(apply_result.status);
    out["applied_overrides"] = apply_result.applied_overrides;
    out["applied_attachments"] = apply_result.applied_attachments;
    out["remaining_overrides"] = apply_result.remaining_overrides;
    out["remaining_attachments"] = apply_result.remaining_attachments;
    out["changed"] = apply_result.changed;
    py::list reattached_ids;
    for (const ObjectID id : apply_result.reattached_node_ids) {
        reattached_ids.append(static_cast<std::uint64_t>(id));
    }
    out["reattached_node_ids"] = std::move(reattached_ids);
    out["error"] = apply_result.error;
    return out;
}

void NodeRebindPropertyOverride(PyNodeHandle& handle,
                                const std::string& old_target,
                                const std::string& old_property,
                                const std::string& new_target,
                                const std::string& new_property) {
    Node* node = handle.Resolve();
    EngineContext* owner_context = FindAppContextForSceneRoot(node);
    if (IsRepairPlayModeActive(owner_context)) {
        throw std::runtime_error("cannot rebind property overrides while a scene play session is active");
    }
    const Node* scene_root = ResolveOwnershipSceneRoot(handle, node);
    if (!node->GetSceneInstance().IsValid() || Node::IsInheritedSceneInstanceNode(node, scene_root)) {
        throw std::runtime_error(
                "cannot rebind property override on '" + node->GetName() +
                "': node is not an owning scene instance root");
    }
    if (old_property.empty()) {
        throw py::value_error("old_property must be a non-empty string");
    }
    const std::string resolved_new_property = new_property.empty() ? old_property : new_property;
    NodePath normalized_old;
    if (!ValidateAndNormalizeRawOverrideTarget(old_target, &normalized_old)) {
        throw py::value_error("invalid override old_target path '" + old_target + "'");
    }
    NodePath normalized_new;
    if (!ValidateAndNormalizeRawOverrideTarget(new_target, &normalized_new)) {
        throw py::value_error("invalid override new_target path '" + new_target + "'");
    }

    auto command = std::make_unique<RebindPropertyOverrideCommand>(
            node->GetInstanceId(),
            std::move(normalized_old),
            old_property,
            std::move(normalized_new),
            resolved_new_property);
    bool ok = false;
    if (owner_context != nullptr) {
        ScopedActiveAppContext scoped_context(owner_context);
        ok = owner_context->ExecuteSceneCommand(std::move(command));
    } else {
        ok = command->Do();
    }
    if (!ok) {
        throw std::runtime_error(
                "failed to rebind property override '" + old_target + "." + old_property +
                "' to '" + new_target + "." + resolved_new_property + "'");
    }
}

void NodeDeletePropertyOverride(PyNodeHandle& handle,
                                const std::string& target,
                                const std::string& property) {
    Node* node = handle.Resolve();
    EngineContext* owner_context = FindAppContextForSceneRoot(node);
    if (IsRepairPlayModeActive(owner_context)) {
        throw std::runtime_error("cannot delete property overrides while a scene play session is active");
    }
    const Node* scene_root = ResolveOwnershipSceneRoot(handle, node);
    if (!node->GetSceneInstance().IsValid() || Node::IsInheritedSceneInstanceNode(node, scene_root)) {
        throw std::runtime_error(
                "cannot delete property override on '" + node->GetName() +
                "': node is not an owning scene instance root");
    }
    if (property.empty()) {
        throw py::value_error("property must be a non-empty string");
    }
    NodePath normalized_target;
    if (!ValidateAndNormalizeRawOverrideTarget(target, &normalized_target)) {
        throw py::value_error("invalid override target path '" + target + "'");
    }

    auto command = std::make_unique<ClearPropertyOverrideCommand>(
            node->GetInstanceId(), std::move(normalized_target), property);
    bool ok = false;
    if (owner_context != nullptr) {
        ScopedActiveAppContext scoped_context(owner_context);
        ok = owner_context->ExecuteSceneCommand(std::move(command));
    } else {
        ok = command->Do();
    }
    if (!ok) {
        throw std::runtime_error(
                "failed to delete property override '" + target + "." + property + "'");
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

void NodeAddToGroup(PyNodeHandle& handle, const py::str& group_obj, bool persistent) {
    Node* node = handle.Resolve();
    const std::string group = py::cast<std::string>(group_obj);
    if (!Node::IsValidGroupName(group)) {
        throw py::value_error("invalid Gobot group name: '" + group + "'");
    }

    if (IsSceneScriptRuntimeMutation()) {
        if (!IsNodeAccessibleInActivePlayScript(node)) {
            throw std::runtime_error("cannot mutate a node outside the active play session runtime scene");
        }
        if (!node->AddToGroup(group, persistent)) {
            throw std::runtime_error("failed to add runtime node to group '" + group + "'");
        }
        return;
    }

    EngineContext* owner_context = FindAppContextForSceneRoot(node);
    if (owner_context != nullptr && owner_context->IsScenePlayActive()) {
        throw std::runtime_error("cannot modify edited scene groups while a scene play session is active");
    }

    if (!persistent) {
        if (!node->AddToGroup(group, false)) {
            throw std::runtime_error("failed to add node to runtime group '" + group + "'");
        }
        return;
    }

    if (node->IsInPersistentGroup(group)) {
        return;
    }

    if (owner_context != nullptr) {
        ScopedActiveAppContext scoped_context(owner_context);
        ExecuteSceneMutation("add_to_group", [&]() {
            return MakeAddNodeToGroupCommand(node, group);
        });
        return;
    }

    auto command = MakeAddNodeToGroupCommand(node, group);
    if (command != nullptr && !command->Do()) {
        throw std::runtime_error("failed to add node to persistent group '" + group + "'");
    }
}

bool NodeRemoveFromGroup(PyNodeHandle& handle, const py::str& group_obj) {
    Node* node = handle.Resolve();
    const std::string group = py::cast<std::string>(group_obj);

    if (IsSceneScriptRuntimeMutation()) {
        if (!IsNodeAccessibleInActivePlayScript(node)) {
            throw std::runtime_error("cannot mutate a node outside the active play session runtime scene");
        }
        return node->RemoveFromGroup(group);
    }

    EngineContext* owner_context = FindAppContextForSceneRoot(node);
    if (owner_context != nullptr && owner_context->IsScenePlayActive()) {
        throw std::runtime_error("cannot modify edited scene groups while a scene play session is active");
    }

    const bool had_persistent = node->IsInPersistentGroup(group);
    const bool had_runtime = node->IsInRuntimeGroup(group);
    if (!had_persistent && !had_runtime) {
        return false;
    }

    if (had_persistent) {
        if (owner_context != nullptr) {
            ScopedActiveAppContext scoped_context(owner_context);
            ExecuteSceneMutation("remove_from_group", [&]() {
                return MakeRemoveNodeFromGroupCommand(node, group);
            });
        } else {
            auto command = MakeRemoveNodeFromGroupCommand(node, group);
            if (command != nullptr && !command->Do()) {
                throw std::runtime_error("failed to remove node from persistent group '" + group + "'");
            }
        }
        if (had_runtime) {
            node->RemoveFromGroup(group);
        }
        return true;
    }

    return node->RemoveFromGroup(group);
}

bool NodeIsInGroup(const PyNodeHandle& handle, const py::str& group_obj) {
    const Node* node = handle.Resolve();
    const std::string group = py::cast<std::string>(group_obj);
    return node->IsInGroup(group);
}

std::vector<std::string> NodeGetGroups(const PyNodeHandle& handle) {
    return handle.Resolve()->GetGroups();
}

std::vector<std::string> NodeGetPersistentGroups(const PyNodeHandle& handle) {
    return handle.Resolve()->GetPersistentGroups();
}

py::list NodeFindNodesInGroup(const PyNodeHandle& handle, const py::str& group_obj) {
    const Node* base = handle.Resolve();
    const std::string group = py::cast<std::string>(group_obj);
    py::list results;
    if (IsSceneScriptRuntimeMutation() && !IsNodeAccessibleInActivePlayScript(base)) {
        return results;
    }
    EngineContext* context = handle.state ? handle.state->context : nullptr;
    const std::uint64_t epoch = handle.state ? handle.state->scene_epoch : 0;
    for (Node* node : base->FindNodesInGroup(group)) {
        if (IsSceneScriptRuntimeMutation() && !IsNodeAccessibleInActivePlayScript(node)) {
            continue;
        }
        results.append(MakeTypedNodeObject(node, PyNodeOwnership::Borrowed, context, epoch));
    }
    return results;
}

py::list NodeFindNodesByType(
        const PyNodeHandle& handle,
        const py::str& type_name_obj,
        bool include_derived) {
    const Node* base = handle.Resolve();
    const std::string type_name = py::cast<std::string>(type_name_obj);
    py::list results;
    if (IsSceneScriptRuntimeMutation() && !IsNodeAccessibleInActivePlayScript(base)) {
        return results;
    }
    const NodeTypeMatchMode match_mode =
            include_derived ? NodeTypeMatchMode::IncludeDerived : NodeTypeMatchMode::ExactOnly;
    EngineContext* context = handle.state ? handle.state->context : nullptr;
    const std::uint64_t epoch = handle.state ? handle.state->scene_epoch : 0;
    for (Node* node : base->FindNodesByType(type_name, match_mode)) {
        if (IsSceneScriptRuntimeMutation() && !IsNodeAccessibleInActivePlayScript(node)) {
            continue;
        }
        results.append(MakeTypedNodeObject(node, PyNodeOwnership::Borrowed, context, epoch));
    }
    return results;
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

PyCamera3DHandle MakeCamera3DHandle(Camera3D* node,
                                    PyNodeOwnership ownership,
                                    EngineContext* context,
                                    std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyCamera3DHandle(node, "Camera3D", resolved_context, ResolveHandleEpoch(resolved_context, epoch), ownership);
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

PyPhysicsSettingsHandle MakePhysicsSettingsHandle(
        PhysicsSettings* node,
        PyNodeOwnership ownership,
        EngineContext* context,
        std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyPhysicsSettingsHandle(
            node, "PhysicsSettings", resolved_context,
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

PyAttachmentPad3DHandle MakeAttachmentPad3DHandle(
        AttachmentPad3D* node,
        PyNodeOwnership ownership,
        EngineContext* context,
        std::uint64_t epoch) {
    EngineContext* resolved_context = ResolveHandleContext(context);
    return PyAttachmentPad3DHandle(
            node, "AttachmentPad3D", resolved_context,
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
    if (auto* pad = Object::PointerCastTo<AttachmentPad3D>(node)) {
        return MakeAttachmentPad3DHandle(pad, ownership, context, epoch);
    }
    if (auto* coupling = Object::PointerCastTo<PhysicsCoupling>(node)) {
        return MakePhysicsCouplingHandle(coupling, ownership, context, epoch);
    }
    if (auto* settings = Object::PointerCastTo<PhysicsSettings>(node)) {
        return MakePhysicsSettingsHandle(settings, ownership, context, epoch);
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
    if (auto* camera = Object::PointerCastTo<Camera3D>(node)) {
        return MakeCamera3DHandle(camera, ownership, context, epoch);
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
    if (auto* pad = Object::PointerCastTo<AttachmentPad3D>(node)) {
        return py::cast(MakeAttachmentPad3DHandle(pad, ownership, context, epoch));
    }
    if (auto* coupling = Object::PointerCastTo<PhysicsCoupling>(node)) {
        return py::cast(MakePhysicsCouplingHandle(coupling, ownership, context, epoch));
    }
    if (auto* settings = Object::PointerCastTo<PhysicsSettings>(node)) {
        return py::cast(MakePhysicsSettingsHandle(settings, ownership, context, epoch));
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
    if (auto* camera = Object::PointerCastTo<Camera3D>(node)) {
        return py::cast(MakeCamera3DHandle(camera, ownership, context, epoch));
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
