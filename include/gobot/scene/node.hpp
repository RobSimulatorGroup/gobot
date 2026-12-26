/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 22-11-6
 * This file is modified by Zikun Yu, 23-1-20
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "gobot/core/object.hpp"
#include "gobot/core/io/python_script.hpp"
#include "gobot/scene/scene_query_types.hpp"
#include "gobot/scene/scene_tree.hpp"
#include "gobot/scene/node_path.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/error_macros.hpp"

namespace gobot {

class NodePath;
class SceneTree;
class DetachedNodeOwner;

enum class PropertySerializationAction {
    Default,
    Override,
    Skip
};

struct SceneInstanceOverrideTarget {
    Node* instance_root = nullptr;
    NodePath target_path;

    [[nodiscard]] bool IsValid() const {
        return instance_root != nullptr && !target_path.IsEmpty();
    }
};

struct FlattenSceneInstancePreview {
    std::size_t flattened_node_count = 0;
    std::size_t flattened_nested_instance_count = 0;
    std::size_t preserved_local_child_count = 0;
    std::size_t preserved_local_instance_count = 0;
    std::size_t discarded_unresolved_overrides = 0;
    std::size_t discarded_rejected_overrides = 0;
    std::size_t discarded_unresolved_attachments = 0;

    [[nodiscard]] bool HasDiscardedWarnings() const {
        return discarded_unresolved_overrides > 0 ||
               discarded_rejected_overrides > 0 ||
               discarded_unresolved_attachments > 0;
    }
};

struct GOBOT_EXPORT NodePropertyUndoState {
    virtual ~NodePropertyUndoState() = default;
};

class GOBOT_EXPORT Node : public Object {
    GOBCLASS(Node, Object)
/**
 * @brief Node as a building block, can be assigned as the child of another node,
 *  resulting in a tree arrangement. A given node can contain any number of nodes
 *  as children with the requirement that all siblings should have unique names.
 */

public:
    Node() = default;

    ~Node() override;

    /** Shares ownership of a detached node. The last owner releases it if it still has no parent. */
    [[nodiscard]] std::shared_ptr<DetachedNodeOwner> RetainWhileDetached();

    /** RemoveChild returns ownership to the caller until attachment or RetainWhileDetached. */
    [[nodiscard]] bool IsDetachedOwnedByCaller() const { return detached_owned_by_caller_; }

    /** True while this node or an ancestor is tombstoned in the undo history after a delete command. */
    [[nodiscard]] bool IsDeletedInUndo() const;

    /**
     * @brief This name is unique among the siblings (other child node from the same
     *  parent). When set to an existing name, the node will be automatically renamed.
     *  Note: Auto-generated names might include "@" character, which is reserved for
     *  unique names when using AddChild. When setting the name manually, any "@"
     *  will be removed.
     *
     * @return the name of the node.
     */
    const std::string& GetName() const;

    /**
     * @brief See GetName.
     *
     * @param p_name[String]: Given name.
     */
    void SetName(const std::string &p_name);

    void SetSemanticLabel(const std::string& semantic_label);

    [[nodiscard]] const std::string& GetSemanticLabel() const;

    static constexpr std::size_t kMaxStableIdLength = 256;

    [[nodiscard]] static bool IsValidStableId(std::string_view stable_id);

    void SetStableId(const std::string& stable_id);

    [[nodiscard]] const std::string& GetStableId() const;

    // Preserves resolved InstanceScoped stable keys on in-memory expanded runtime
    // clones (e.g. ScenePlaySession / PackMode::ExpandInstances) without mutating
    // user-authored local stable_id validation rules or on-disk .jscn format.
    void SetResolvedStableKeyOverride(std::string stable_key);

    [[nodiscard]] const std::string& GetResolvedStableKeyOverride() const noexcept {
        return resolved_stable_key_override_;
    }

    [[nodiscard]] std::uint32_t GetInheritedInstanceDepth() const noexcept {
        return inherited_instance_depth_;
    }

    static constexpr std::size_t kMaxGroupNameLength = 256;

    [[nodiscard]] static bool IsValidGroupName(std::string_view group);

    static bool CanonicalizeGroupNames(
            const std::vector<std::string>& input,
            std::vector<std::string>* out_canonical,
            std::string* out_error = nullptr);

    bool AddToGroup(std::string_view group, bool persistent = false);

    bool RemoveFromGroup(std::string_view group);

    [[nodiscard]] bool IsInGroup(std::string_view group) const;

    [[nodiscard]] bool IsInPersistentGroup(std::string_view group) const;

    [[nodiscard]] bool IsInRuntimeGroup(std::string_view group) const;

    [[nodiscard]] std::vector<std::string> GetGroups() const;

    [[nodiscard]] std::vector<std::string> GetPersistentGroups() const;

    [[nodiscard]] std::vector<NodeGroupInfo> GetGroupInfos() const;

    bool SetPersistentGroups(const std::vector<std::string>& groups);

    [[nodiscard]] std::vector<Node*> FindNodesInGroup(std::string_view group) const;

    [[nodiscard]] std::vector<Node*> FindNodesByType(
            const Type& type,
            NodeTypeMatchMode match_mode = NodeTypeMatchMode::IncludeDerived) const;

    [[nodiscard]] std::vector<Node*> FindNodesByType(
            std::string_view type_name,
            NodeTypeMatchMode match_mode = NodeTypeMatchMode::IncludeDerived) const;

    template <typename T>
    [[nodiscard]] std::vector<T*> FindNodesByType(
            NodeTypeMatchMode match_mode = NodeTypeMatchMode::IncludeDerived) const {
        static_assert(std::is_base_of_v<Node, T>, "T must derive from Node");
        const std::vector<Node*> raw = FindNodesByType(Type::get<T>(), match_mode);
        std::vector<T*> typed;
        typed.reserve(raw.size());
        for (Node* node : raw) {
            if (auto* casted = Object::PointerCastTo<T>(node)) {
                typed.push_back(casted);
            }
        }
        return typed;
    }

    /**
     * @brief Adds a child node. Nodes can have any number of children, but every child
     *  must have a unique name in a branch. Child nodes are automatically deleted when
     *  the parent node is deleted, so an entire scene can be removed by deleting its
     *  topmost node (root).
     *
     *  If force_readable_name is true, it improves the readability of the added node.
     *  If not named, the node is renamed to its type, and if it shares name with a
     *  sibling, a number is suffixed more appropriately. This operation is very slow.
     *  As such, it is recommended leaving this to false, which assigns a dummy name
     *  featuring @ in both situations.
     *
     *  Note: If the child node already has a parent, the function will fail. Use RemoveChild
     *  first to remove the node from its current parent. If you need the child node to be
     *  added below a specific node in the list of children, use AddSibling instead of
     *  this method.
     *
     * @param child[Node*]: Child node pointer.
     * @param force_readable_name[bool]: Generate a human readable name for child node.
     */
    void AddChild(Node *child, bool force_readable_name = false);

    /**
     * @brief Adds a sibling to current node's parent, at the same level as that node,
     *  right below it.
     *
     *  If force_readable_name is true, it improves the readability of the added node.
     *  If not named, the node is renamed to its type, and if it shares name with a
     *  sibling, a number is suffixed more appropriately. This operation is very slow.
     *  As such, it is recommended leaving this to false, which assigns a dummy name
     *  featuring @ in both situations.
     *
     *  Use AddChild instead of this method if you don't need the child node to be added
     *  below a specific node in the list of children.
     *
     * @param sibling[Node*]: Sibling node pointer.
     * @param force_readable_name[bool]: Generate a human readable name for child node.
     */
    void AddSibling(Node *sibling, bool force_readable_name = false);

    /**
     * @biref See AddChild.
     *
     * @param child[Node*]: Child node pointer.
     */
    void RemoveChild(Node *child);

    /**
     * @brief Removes a child node from its parent's list of children. The node is NOT
     *  deleted and must be deleted manually.
     *
     * @return the number of child nodes.
     */
    std::size_t GetChildCount() const;

    /**
     * @brief See AddChild. This method is often used for iterating all children of a node.
     *  To query the index of a node, see GetIterator or GetIndex.
     *
     * @param index[int]: Index of child in the children list.
     *
     * @return a child node by its index (See GetChildCount).
     */
    Node* GetChild(int index) const;

    /**
     * @brief See NodePath.
     *
     * @param path[NodePath]: Path points to the node.
     *
     * @return true if the node that the path points to exists.
     */
    bool HasNode(const NodePath& path) const;

    /**
     * @brief Fetches a node. The node path can be either a relative path (from the current node)
     *  or an absolute path (in the scene tree) to a node. If the path does not exist, nullptr is
     *  returned and an error is logged. Attempts to access methods on the return value will result
     *  in an "Attempts to call <method> on a null instance." error.
     *  Note: Fetching absolute paths only works when the node is inside the scene tree (See IsInsideTree).
     *
     * @param path[NodePath]: Path points to the node.
     *
     * @return the node pointer that the path points to if it exists, otherwise nullptr with an error logged.
     */
    Node* GetNode(const NodePath &path) const;

    /**
     * @brief See GetNode. Dose not log an error if path does not point to a valid node.
     *
     * @param path[NodePath]: Path points to the node.
     *
     * @return the node pointer that the path points to if it exists, otherwise nullptr.
     */
    Node* GetNodeOrNull(const NodePath &path) const;

    /**
     * @brief The node sets the given parent node in replace of the original parent which is required.
     *
     * @param parent[Node*]: New parent node pointer.
     */
    virtual void Reparent(Node *parent);

    /**
     * @brief See GetNode.
     *
     * @return the parent node of the current node, or null if the node lacks a parent.
     */
    Node* GetParent() const;

    /**
     * @brief See SceneTree.
     *
     * @return pointer to the scene tree that the node attached to.
     */
    FORCE_INLINE SceneTree* GetTree() const {
        ERR_FAIL_COND_V(!tree_, nullptr);
        return tree_;
    }

    [[nodiscard]] FORCE_INLINE SceneTree* GetTreeOrNull() const {
        return tree_;
    }

    /**
     * @brief The node is inside a tree that is notified EnterTree (See SetTree), and outside the tree that is
     *  notified ExitTree.
     *
     * @return true if it is inside a tree, otherwise false.
     */
    FORCE_INLINE bool IsInsideTree() const { return inside_tree_; }

    /**
     * @brief Ancestor of a node locates at higher layer in the same tree and can be traced in the ascending order.
     *
     * @param node[Node*]: Pointer to a node
     *
     * @return true if this node is an ancestor of the given node, otherwise false.
     */
    bool IsAncestorOf(const Node *node) const;

    /**
     * @brief This only works if the current node is inside the tree (See IsInsideTree).
     *
     * @return the absolute path of the current node.
     */
    NodePath GetPath() const;

    /**
     * @brief This only works if both nodes are in the same tree.

     * @param node[Node*]: Pointer to a node that path points to.
     *
     * @return the relative path from this node to the specified node.
     */
    NodePath GetPathTo(const Node *node) const;

    /**
     * @brief Common parent exists for two sibling nodes.
     *
     * @param node[Node*]: Pointer to a node that could be a sibling.
     *
     * @return pinter to the sibling node if common parent exists, otherwise nullptr.
     */
    Node* FindCommonParentWith(const Node* node) const;

    /**
     * @brief Move a child to another position among the children list by index. This works only if
     *  the given child is one of the children.
     *
     * @param child[Node*]: Pointer to a child node in the same tree.
     * @param index[int]: Index of the moving child.
     */
    void MoveChild(Node *child, int index);

    /**
     * @brief Get the STL iterator of the node in the children list.
     *
     * @return std::vector<Node*>::iterator.
     */
    std::vector<Node *>::iterator GetIterator() const;

    /**
     * @brief Get the position of the node in the children list.
     *
     * @return a position.
     */
    int GetIndex() const;

    /**
     * @brief Similar to PrintTree, this prints the tree to stdout. This version displays a more graphical
     *  representation similar to what is displayed in the scene inspector. It is useful for inspecting
     *  larger trees.
     */
    void PrintTreePretty();

    /**
     * @brief Print the tree to stdout. Used mainly for debugging purposes. This version displays the path
     *  relative to the current node, and is good for copy/pasting into the GetNode function.
     */
    void PrintTree();


    /* PROCESSING */
    void SetProcess(bool process);
    double GetProcessDeltaTime() const;
    bool IsProcessing() const;

    void SetPhysicsProcess(bool process);
    double GetPhysicsProcessDeltaTime() const;
    bool IsPhysicsProcessing() const;

    void SetSceneInstance(const Ref<PackedScene>& scene);
    Ref<PackedScene> GetSceneInstance() const;
    [[nodiscard]] bool IsInheritedFromSceneInstance() const;
    bool IsChildNameAvailable(const Node* child, const std::string& name) const;
    static std::string NormalizeSerializedNodeName(const std::string& raw_name);
    static std::string ResolveFastUniqueChildName(
            const std::string& candidate_name,
            const std::unordered_set<std::string>& existing_names,
            std::size_t child_count);

    static Node* FindOutermostSceneInstance(Node* node, const Node* scene_root = nullptr);
    static const Node* FindOutermostSceneInstance(const Node* node, const Node* scene_root = nullptr);
    static Node* FindOwningSceneInstance(Node* node, const Node* scene_root = nullptr);
    static const Node* FindOwningSceneInstance(const Node* node, const Node* scene_root = nullptr);
    static Node* FindEnclosingSceneInstance(Node* node, const Node* scene_root = nullptr);
    static const Node* FindEnclosingSceneInstance(const Node* node, const Node* scene_root = nullptr);
    static bool IsInsideSceneInstance(const Node* node, const Node* scene_root = nullptr);
    static bool IsInheritedSceneInstanceNode(const Node* node, const Node* scene_root = nullptr);
    static bool IsLocalChildInsideSceneInstance(const Node* node, const Node* scene_root = nullptr);
    static bool CanFlattenSceneInstance(const Node* node,
                                        const Node* scene_root = nullptr,
                                        std::string* out_reason = nullptr);
    static FlattenSceneInstancePreview InspectFlattenSceneInstance(const Node* instance_root);
    static SceneInstanceOverrideTarget ResolvePropertyOverrideTarget(
            Node* node,
            const Node* scene_root = nullptr);
    Node* ResolveOwnedOverrideTarget(const NodePath& target) const;

    bool SetPropertyOverride(const NodePath& target, const std::string& property, const Variant& value);
    bool ClearPropertyOverride(const NodePath& target, const std::string& property);
    [[nodiscard]] bool HasPropertyOverride(const NodePath& target, const std::string& property) const;
    bool TryGetPropertyOverride(
            const NodePath& target,
            const std::string& property,
            Variant* out_value) const;
    bool TryGetPropertyOverrideRecord(
            const NodePath& target,
            const std::string& property,
            PropertyOverride* out_record) const;
    [[nodiscard]] Variant GetInheritedProperty(
            const NodePath& target,
            const std::string& property) const;
    bool TryGetInheritedProperty(
            const NodePath& target,
            const std::string& property,
            Variant* out_value) const;
    [[nodiscard]] const std::vector<PropertyOverride>& GetPropertyOverrides() const;
    void ClearAllPropertyOverrides();

    [[nodiscard]] const std::vector<UnresolvedInstanceAttachment>& GetUnresolvedInstanceAttachments() const;
    bool TryGetUnresolvedInstanceAttachment(
            std::uint64_t attachment_id,
            UnresolvedInstanceAttachment* out_attachment) const;
    std::uint64_t AddUnresolvedInstanceAttachment(UnresolvedInstanceAttachment attachment);
    bool RemoveUnresolvedInstanceAttachment(
            std::uint64_t attachment_id,
            UnresolvedInstanceAttachment* out_removed = nullptr,
            std::size_t* out_index = nullptr);
    bool InsertUnresolvedInstanceAttachment(
            std::size_t index,
            UnresolvedInstanceAttachment attachment);
    void ClearUnresolvedInstanceAttachments();

    void SetScript(const Ref<PythonScript>& script);
    Ref<PythonScript> GetScript() const;

    virtual PropertySerializationAction ResolveSerializedProperty(
            const std::string& property_name,
            Variant* out_value) const;

    virtual PropertySerializationAction ResolveChildSerializedProperty(
            const Node* child,
            const std::string& property_name,
            Variant* out_value) const;

    bool ValidatePropertyValue(
            const std::string& property_name,
            const Variant& value,
            Variant* out_accepted_value = nullptr) const override;

    static bool ApplyValidatedPropertyValue(
            Object* target_object,
            const std::string& property,
            const Variant& value,
            Variant* out_effective_value = nullptr);

    [[nodiscard]] static bool ArePropertyValuesEquivalent(
            const Variant& lhs,
            const Variant& rhs);

    virtual void CollectDependentProperties(
            const std::string& property_name,
            std::vector<std::string>* out_dependents) const;

    virtual bool CanEditProperty(
            const std::string& property_name,
            std::string* out_reason = nullptr) const;

    virtual bool CanEditChildProperty(
            const Node* child,
            const std::string& property_name,
            std::string* out_reason = nullptr) const;

    virtual bool CanEditChildren(
            const Node* child = nullptr,
            std::string* out_reason = nullptr) const;

    [[nodiscard]] virtual std::unique_ptr<NodePropertyUndoState> CapturePropertyUndoState(
            const std::string& property_name) const;

    virtual void RestorePropertyUndoState(
            const std::string& property_name,
            const NodePropertyUndoState& state);

    virtual void OnSceneInstantiated();

    virtual void OnBeforeBulkPropertyRestore();

    virtual void OnAfterBulkPropertyRestore();

    virtual void OnPropertyRestoredAsUnauthoredDefault(const std::string& property_name);

    static void NotifySubtreeBeforeBulkPropertyRestore(Node* root);

    static void NotifySubtreeAfterBulkPropertyRestore(Node* root);

protected:
    void NotificationCallBack(NotificationType notification);

    virtual void AddChildNotify(Node *child);
    virtual void RemoveChildNotify(Node *child);
    virtual void MoveChildNotify(Node *child);

    void AddChildNoCheck(Node *child, const std::string& name);
    void SetNameNoCheck(const std::string& name);

private:
    Node *parent_ = nullptr;
    std::weak_ptr<DetachedNodeOwner> detached_owner_;
    std::vector<Node *> children_;

    std::string name_;
    std::string semantic_label_;
    std::string stable_id_;
    std::string resolved_stable_key_override_;
    SceneTree *tree_ = nullptr;
    SceneTree *root_owner_tree_ = nullptr;
    bool inside_tree_ = false;
    bool detached_owned_by_caller_ = false;
    bool deleted_in_undo_ = false;
    bool indexed_in_tree_ = false;
    mutable std::uint32_t tree_order_in_ = 0;
    mutable std::uint32_t tree_order_out_ = 0;
    mutable NodePath path_cache_;
    std::uint32_t inherited_instance_depth_ = 0;
    struct GroupStorage {
        std::vector<NodeGroupInfo> entries;
    };
    std::unique_ptr<GroupStorage> groups_;
    Ref<PackedScene> scene_instance_;
    std::unique_ptr<std::vector<PropertyOverride>> scene_instance_overrides_;
    std::unique_ptr<std::vector<UnresolvedInstanceAttachment>> scene_instance_unresolved_attachments_;
    Ref<PythonScript> script_;

    void BindInstantiatedSceneInstance(const Ref<PackedScene>& scene);
    static void IncrementDescendantInheritedDepth(Node* root);
    static void DecrementOwnedInheritedDepth(Node* root, std::uint32_t base_depth);

    static bool ApplyValidatedOverrideValue(
            Node* target_node,
            const std::string& property,
            const Variant& value,
            Variant* out_effective_value = nullptr);

    void StorePropertyOverrideRecord(
            const NodePath& normalized_target,
            const std::string& property,
            Variant value,
            std::optional<Json> raw_json = std::nullopt,
            PropertyOverrideStatus status = PropertyOverrideStatus::Applied);

    bool RestorePropertyOverrideRecord(const PropertyOverride& record);
    bool InsertPropertyOverrideRecordAt(std::size_t index, const PropertyOverride& record);
    void ReplacePropertyOverrideRecordsExact(std::vector<PropertyOverride> records);
    void ReplaceUnresolvedInstanceAttachmentsExact(std::vector<UnresolvedInstanceAttachment> attachments);

    void ReplaceSceneInstancePreservingOverrides(const Ref<PackedScene>& scene);

    struct FlattenNodeSnapshot {
        ObjectID node_id{};
        ObjectID parent_id{};
        std::string node_name;
        std::uint32_t inherited_instance_depth{0};
        Ref<PackedScene> scene_instance;
        std::vector<PropertyOverride> overrides;
        std::vector<UnresolvedInstanceAttachment> unresolved_attachments;
    };

    bool CaptureFlattenSnapshots(std::vector<FlattenNodeSnapshot>* out_snapshots) const;
    void ClearSceneInstanceForFlatten();
    void RestoreFlattenNodeSnapshot(const FlattenNodeSnapshot& snapshot);

    struct PendingPropertyRestore {
        Node* target_node = nullptr;
        std::string property;
        Variant value;
        PropertyInfo info;
        bool restored_from_unauthored_default{false};
    };

    void ReapplyTargetProperties(
            const NodePath& normalized_target,
            Node* target_node,
            const std::vector<std::string>& explicit_properties,
            const std::vector<std::string>& trigger_properties,
            std::vector<PendingPropertyRestore>* out_collected_restores) const;

    void PrintTreePretty(const std::string &prefix, bool last);
    void PrintTree(const Node *node);

    bool IsValidExactName(const std::string& exact_name, bool allow_empty) const;
    bool RestoreExactName(const std::string& exact_name);
    bool AttachChild(Node* child, bool force_readable_name, const std::string& exact_name);
    bool ReparentInternal(Node* parent, const std::string& exact_name);

    void SetDeletedInUndo(bool deleted) { deleted_in_undo_ = deleted; }

    void RemoveChildInternal(Node* child, bool allow_deleted_in_undo);

    friend class SceneTree;
    friend class PackedScene;
    friend class ResourceFormatLoaderSceneInstance;
    friend class RenameNodeCommand;
    friend class SetObjectPropertyCommand;
    friend class SetNodePropertyCommand;
    friend class ClearPropertyOverrideCommand;
    friend class RebindPropertyOverrideCommand;
    friend class DeleteUnresolvedAttachmentCommand;
    friend class ReattachUnresolvedAttachmentCommand;
    friend class AddChildNodeCommand;
    friend class RemoveChildNodeCommand;
    friend class AddPackedSceneChildCommand;
    friend class ReplaceSceneInstanceCommand;
    friend class ReplaceBranchWithSceneInstanceCommand;
    friend class ReparentNodeCommand;
    friend class SetNode3DTransformCommand;
    friend class RenameResourceFileCommand;
    friend class FlattenSceneInstanceCommand;
    friend class ApplyOverrideRepairPlanCommand;

    void SetTree(SceneTree *tree);

    void ValidateChildName(Node* child, bool force_human_readable);

    std::string ValidateNodeName(const std::string &p_name) const;

    const std::vector<std::string> invalid_node_name_characters{".", ":", "@", "/", "\\", " "};

    void GenerateSerialChildName(const Node* child, std::string &name) const;

    void PropagateNotification(NotificationType p_notification);
    void PropagateReverseNotification(NotificationType p_notification);
    void PropagateReady();
    void PropagateEnterTree();
    void PropagateExitTree();
    void PropagateAfterExitTree();
};

} // End of namespace gobot
