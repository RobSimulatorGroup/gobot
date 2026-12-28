#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "gobot/core/object.hpp"
#include "gobot/core/math/geometry.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/resources/packed_scene.hpp"

namespace gobot {

class DetachedNodeOwner;
struct NodePropertyUndoState;

struct GOBOT_EXPORT SceneCommandNodeResult {
    ObjectID node_id{};
};

class GOBOT_EXPORT SceneCommand {
public:
    virtual ~SceneCommand() = default;

    virtual bool Do() = 0;
    virtual bool Undo() = 0;
    virtual std::string GetName() const = 0;
    [[nodiscard]] virtual bool CanMergeWith(const SceneCommand& next) const;
    virtual bool MergeWith(const SceneCommand& next);
    virtual bool AffectsSceneDirtyState() const;
    // Cancelling an uncommitted edit may also return ownership to its caller.
    virtual bool Rollback() { return Undo(); }
    // True when the most recent failed Do()/Undo()/Rollback() left partial scene changes.
    [[nodiscard]] virtual bool DidLastFailureMutateScene() const { return false; }
    // Collect PackedScene references retained by this command (for shared-resource protection).
    virtual void CollectReferencedPackedScenes(std::vector<Ref<PackedScene>>* out_scenes) const;
};

class GOBOT_EXPORT CompoundSceneCommand : public SceneCommand {
public:
    CompoundSceneCommand(std::string name,
                         std::vector<std::unique_ptr<SceneCommand>> commands,
                         bool allow_merge = false,
                         std::uint64_t merge_group_id = 0);

    bool Do() override;
    bool Undo() override;
    bool Rollback() override;
    [[nodiscard]] bool DidLastFailureMutateScene() const override;
    std::string GetName() const override;
    [[nodiscard]] bool CanMergeWith(const SceneCommand& next) const override;
    bool MergeWith(const SceneCommand& next) override;
    bool AffectsSceneDirtyState() const override;
    void CollectReferencedPackedScenes(std::vector<Ref<PackedScene>>* out_scenes) const override;

private:
    friend class SceneCommandStack;
    void MarkExecuted();

    std::string name_;
    std::vector<std::unique_ptr<SceneCommand>> commands_;
    std::optional<std::size_t> applied_count_;
    bool last_failure_mutated_scene_{false};
    bool allow_merge_{false};
    std::uint64_t merge_group_id_{0};
};

class GOBOT_EXPORT SceneCommandStack {
public:
    static constexpr std::size_t kDefaultMaxHistorySize = 256;

    bool Execute(std::unique_ptr<SceneCommand> command);
    bool Undo();
    bool Redo();

    void Clear();
    void MarkClean();
    void MarkDirtyBaseline();
    void SetMaxHistorySize(std::size_t max_history_size);
    [[nodiscard]] std::size_t GetMaxHistorySize() const;
    bool BeginTransaction(std::string name);
    bool CommitTransaction(bool allow_merge = false, std::uint64_t merge_group_id = 0);
    bool CancelTransaction();
    bool AbortTransaction();
    [[nodiscard]] bool IsInTransaction() const;
    [[nodiscard]] bool IsCancellingTransaction() const;
    [[nodiscard]] std::uint64_t GetStackId() const;
    [[nodiscard]] std::uint64_t GetActiveTransactionId() const;
    [[nodiscard]] bool DidLastOperationMutateScene() const;

    [[nodiscard]] bool CanUndo() const;
    [[nodiscard]] bool CanRedo() const;
    [[nodiscard]] bool IsDirty() const;
    [[nodiscard]] std::size_t GetVersion() const;
    [[nodiscard]] std::string GetUndoName() const;
    [[nodiscard]] std::string GetRedoName() const;
    void CollectReferencedPackedScenes(std::vector<Ref<PackedScene>>* out_scenes) const;

private:
    struct HistoryEntry {
        std::unique_ptr<SceneCommand> command;
        std::size_t scene_revision;
    };
    bool PushExecutedCommand(std::unique_ptr<SceneCommand> command, std::size_t scene_revision);
    void TrimHistoryToMaxSize();
    void MarkCurrentRevisionMutated();
    [[nodiscard]] std::size_t CurrentSceneRevision() const;

    static std::uint64_t AllocateStackId();
    static std::uint64_t AllocateTransactionId();

    std::uint64_t stack_id_{AllocateStackId()};
    std::vector<HistoryEntry> commands_;
    std::size_t index_{0};
    std::size_t base_revision_{0};
    std::size_t saved_revision_{0};
    std::size_t transaction_start_revision_{0};
    std::size_t transaction_revision_{0};
    std::size_t version_{0};
    std::size_t max_history_size_{kDefaultMaxHistorySize};
    std::vector<HistoryEntry> transaction_commands_;
    std::string transaction_name_;
    bool transaction_cancelling_{false};
    std::uint64_t active_transaction_id_{0};
    bool last_operation_mutated_scene_{false};
    bool unsaved_untracked_changes_{false};
};

class GOBOT_EXPORT RenameNodeCommand : public SceneCommand {
public:
    RenameNodeCommand(ObjectID node_id, std::string new_name);

    bool Do() override;
    bool Undo() override;
    std::string GetName() const override;
    bool MergeWith(const SceneCommand& next) override;

private:
    ObjectID node_id_;
    std::string old_name_;
    std::string new_name_;
    std::string redo_name_;
    bool captured_old_name_{false};
};

class GOBOT_EXPORT SetObjectPropertyCommand : public SceneCommand {
public:
    SetObjectPropertyCommand(ObjectID object_id,
                             std::string property_name,
                             Variant new_value,
                             bool allow_merge = true,
                             std::uint64_t merge_group_id = 0);
    ~SetObjectPropertyCommand() override;

    bool Do() override;
    bool Undo() override;
    std::string GetName() const override;
    [[nodiscard]] bool CanMergeWith(const SceneCommand& next) const override;
    bool MergeWith(const SceneCommand& next) override;

private:
    ObjectID object_id_;
    std::string property_name_;
    Variant old_value_;
    Variant new_value_;
    bool allow_merge_{true};
    std::uint64_t merge_group_id_{0};
    bool captured_old_value_{false};
    bool use_override_{false};
    ObjectID override_instance_id_{};
    NodePath override_target_path_;
    std::optional<PropertyOverride> previous_override_;
    std::shared_ptr<const NodePropertyUndoState> undo_state_;
    std::shared_ptr<const NodePropertyUndoState> after_undo_state_;
    std::optional<std::string> redo_name_;
};

class GOBOT_EXPORT SetNodePropertyCommand : public SceneCommand {
public:
    SetNodePropertyCommand(ObjectID node_id,
                           std::string property_name,
                           Variant new_value,
                           bool allow_merge = true,
                           std::string display_name = {});
    ~SetNodePropertyCommand() override;

    bool Do() override;
    bool Undo() override;
    std::string GetName() const override;
    [[nodiscard]] bool CanMergeWith(const SceneCommand& next) const override;
    bool MergeWith(const SceneCommand& next) override;

private:
    ObjectID node_id_;
    std::string property_name_;
    Variant old_value_;
    Variant new_value_;
    bool allow_merge_{true};
    std::string display_name_;
    bool captured_old_value_{false};
    bool use_override_{false};
    ObjectID override_instance_id_{};
    NodePath override_target_path_;
    std::optional<PropertyOverride> previous_override_;
    std::shared_ptr<const NodePropertyUndoState> undo_state_;
    std::shared_ptr<const NodePropertyUndoState> after_undo_state_;
    std::optional<std::string> redo_name_;
};

class GOBOT_EXPORT ClearPropertyOverrideCommand : public SceneCommand {
public:
    ClearPropertyOverrideCommand(ObjectID instance_id, NodePath target_path, std::string property_name);
    ~ClearPropertyOverrideCommand() override;

    bool Do() override;
    bool Undo() override;
    std::string GetName() const override;

private:
    ObjectID instance_id_;
    NodePath target_path_;
    std::string property_name_;
    std::optional<PropertyOverride> previous_override_;
    std::shared_ptr<const NodePropertyUndoState> undo_state_;
    std::shared_ptr<const NodePropertyUndoState> after_undo_state_;
};

class GOBOT_EXPORT RebindPropertyOverrideCommand : public SceneCommand {
public:
    RebindPropertyOverrideCommand(ObjectID instance_id,
                                  NodePath old_target_path,
                                  std::string old_property_name,
                                  NodePath new_target_path,
                                  std::string new_property_name);
    ~RebindPropertyOverrideCommand() override;

    bool Do() override;
    bool Undo() override;
    std::string GetName() const override;

private:
    ObjectID instance_id_;
    NodePath old_target_path_;
    std::string old_property_name_;
    NodePath new_target_path_;
    std::string new_property_name_;
    std::optional<PropertyOverride> previous_old_override_;
    std::optional<PropertyOverride> previous_new_override_;
    std::shared_ptr<const NodePropertyUndoState> old_target_undo_state_;
    std::shared_ptr<const NodePropertyUndoState> new_target_undo_state_;
    std::shared_ptr<const NodePropertyUndoState> after_new_target_undo_state_;
};

class GOBOT_EXPORT DeleteUnresolvedAttachmentCommand : public SceneCommand {
public:
    DeleteUnresolvedAttachmentCommand(ObjectID instance_id, std::uint64_t attachment_id);

    bool Do() override;
    bool Undo() override;
    std::string GetName() const override;
    void CollectReferencedPackedScenes(std::vector<Ref<PackedScene>>* out_scenes) const override;

private:
    ObjectID instance_id_;
    std::uint64_t attachment_id_{0};
    std::optional<UnresolvedInstanceAttachment> removed_attachment_;
    std::size_t removed_index_{0};
};

class GOBOT_EXPORT ReattachUnresolvedAttachmentCommand : public SceneCommand {
public:
    ReattachUnresolvedAttachmentCommand(ObjectID instance_id,
                                        std::uint64_t attachment_id,
                                        std::string raw_parent_subpath,
                                        std::string target_name = {},
                                        std::shared_ptr<SceneCommandNodeResult> result = nullptr);
    ReattachUnresolvedAttachmentCommand(ObjectID instance_id,
                                        std::uint64_t attachment_id,
                                        NodePath new_parent_subpath,
                                        std::string target_name = {},
                                        std::shared_ptr<SceneCommandNodeResult> result = nullptr);

    bool Do() override;
    bool Undo() override;
    std::string GetName() const override;
    [[nodiscard]] ObjectID GetReattachedNodeId() const;
    void CollectReferencedPackedScenes(std::vector<Ref<PackedScene>>* out_scenes) const override;

private:
    ObjectID instance_id_;
    std::uint64_t attachment_id_{0};
    std::optional<std::string> raw_parent_subpath_;
    NodePath new_parent_subpath_;
    std::string target_name_;
    ObjectID reattached_node_id_{};
    ObjectID attached_parent_id_{};
    std::string attached_name_;
    std::size_t attached_index_{0};
    std::optional<UnresolvedInstanceAttachment> removed_attachment_;
    std::size_t removed_index_{0};
    std::shared_ptr<DetachedNodeOwner> detached_owner_;
    std::shared_ptr<SceneCommandNodeResult> result_;
};

class GOBOT_EXPORT AddChildNodeCommand : public SceneCommand {
public:
    AddChildNodeCommand(ObjectID parent_id, ObjectID child_id, bool force_readable_name);

    bool Do() override;
    bool Undo() override;
    bool Rollback() override;
    std::string GetName() const override;
    void CollectReferencedPackedScenes(std::vector<Ref<PackedScene>>* out_scenes) const override;

private:
    Node* DetachChild();

    ObjectID parent_id_;
    ObjectID child_id_;
    bool force_readable_name_{false};
    bool return_to_caller_on_rollback_{false};
    bool captured_initial_state_{false};
    std::optional<std::size_t> target_index_;
    std::string initial_detached_name_;
    std::string attached_name_;
    std::shared_ptr<DetachedNodeOwner> detached_owner_;
};

class GOBOT_EXPORT RemoveChildNodeCommand : public SceneCommand {
public:
    RemoveChildNodeCommand(ObjectID parent_id, ObjectID child_id, bool delete_child);

    bool Do() override;
    bool Undo() override;
    std::string GetName() const override;
    void CollectReferencedPackedScenes(std::vector<Ref<PackedScene>>* out_scenes) const override;

private:
    ObjectID parent_id_;
    ObjectID child_id_;
    ObjectID detached_child_id_;
    std::shared_ptr<DetachedNodeOwner> detached_owner_;
    std::size_t original_index_{0};
    std::string original_name_;
    bool captured_original_state_{false};
    bool delete_child_{false};
};

class GOBOT_EXPORT AddPackedSceneChildCommand : public SceneCommand {
public:
    AddPackedSceneChildCommand(ObjectID parent_id,
                               Ref<PackedScene> packed_scene,
                               bool force_readable_name,
                               bool mark_scene_instance,
                               std::shared_ptr<SceneCommandNodeResult> result = nullptr);

    bool Do() override;
    bool Undo() override;
    std::string GetName() const override;
    [[nodiscard]] ObjectID GetChildId() const;
    void CollectReferencedPackedScenes(std::vector<Ref<PackedScene>>* out_scenes) const override;

private:
    ObjectID parent_id_;
    ObjectID child_id_;
    Ref<PackedScene> packed_scene_;
    bool force_readable_name_{false};
    bool mark_scene_instance_{false};
    std::optional<std::size_t> target_index_;
    std::string attached_name_;
    std::shared_ptr<DetachedNodeOwner> detached_owner_;
    std::shared_ptr<SceneCommandNodeResult> result_;
};

struct GOBOT_EXPORT ReplaceSceneInstanceReport {
    ObjectID old_node_id{};
    ObjectID new_node_id{};
    std::string old_scene_path;
    std::string new_scene_path;
    std::size_t preserved_override_count{0};
    std::vector<std::string> dropped_incompatible_overrides;
    std::size_t detached_local_child_count{0};
};

class GOBOT_EXPORT ReplaceSceneInstanceCommand : public SceneCommand {
public:
    ReplaceSceneInstanceCommand(ObjectID old_instance_id,
                                Ref<PackedScene> new_packed_scene,
                                bool preserve_root_transform = true,
                                bool preserve_compatible_overrides = true,
                                std::shared_ptr<ReplaceSceneInstanceReport> report = nullptr);

    bool Do() override;
    bool Undo() override;
    std::string GetName() const override;
    [[nodiscard]] ObjectID GetNewNodeId() const { return new_node_id_; }
    void CollectReferencedPackedScenes(std::vector<Ref<PackedScene>>* out_scenes) const override;

private:
    ObjectID old_instance_id_{};
    ObjectID parent_id_{};
    ObjectID new_node_id_{};
    Ref<PackedScene> new_packed_scene_;
    bool preserve_root_transform_{true};
    bool preserve_compatible_overrides_{true};
    bool captured_original_state_{false};
    std::size_t original_index_{0};
    std::string original_name_;
    std::string new_attached_name_;
    std::shared_ptr<DetachedNodeOwner> detached_old_owner_;
    std::shared_ptr<DetachedNodeOwner> detached_new_owner_;
    std::shared_ptr<ReplaceSceneInstanceReport> report_;
};

class GOBOT_EXPORT ReplaceBranchWithSceneInstanceCommand : public SceneCommand {
public:
    struct InitialOverride {
        NodePath target;
        std::string property;
        Variant value;
    };

    ReplaceBranchWithSceneInstanceCommand(
            ObjectID branch_root_id,
            Ref<PackedScene> new_packed_scene,
            bool preserve_root_transform = true,
            std::vector<InitialOverride> initial_overrides = {},
            std::shared_ptr<ReplaceSceneInstanceReport> report = nullptr);

    bool Do() override;
    bool Undo() override;
    std::string GetName() const override;
    [[nodiscard]] ObjectID GetNewNodeId() const { return new_node_id_; }
    void CollectReferencedPackedScenes(std::vector<Ref<PackedScene>>* out_scenes) const override;

private:
    ObjectID branch_root_id_{};
    ObjectID parent_id_{};
    ObjectID new_node_id_{};
    Ref<PackedScene> new_packed_scene_;
    bool preserve_root_transform_{true};
    std::vector<InitialOverride> initial_overrides_;
    bool captured_original_state_{false};
    std::size_t original_index_{0};
    std::string original_name_;
    std::string new_attached_name_;
    std::shared_ptr<DetachedNodeOwner> detached_old_owner_;
    std::shared_ptr<DetachedNodeOwner> detached_new_owner_;
    std::shared_ptr<ReplaceSceneInstanceReport> report_;
};

class GOBOT_EXPORT ReparentNodeCommand : public SceneCommand {
public:
    ReparentNodeCommand(ObjectID node_id, ObjectID new_parent_id);

    bool Do() override;
    bool Undo() override;
    std::string GetName() const override;

private:
    ObjectID node_id_;
    ObjectID old_parent_id_;
    ObjectID new_parent_id_;
    std::size_t old_index_{0};
    std::string old_name_;
    std::string new_name_;
    bool captured_old_parent_{false};
};

class GOBOT_EXPORT SetNode3DTransformCommand : public SceneCommand {
public:
    SetNode3DTransformCommand(ObjectID node_id, Affine3 new_transform, bool global);

    bool Do() override;
    bool Undo() override;
    std::string GetName() const override;
    bool MergeWith(const SceneCommand& next) override;

private:
    ObjectID node_id_;
    Affine3 target_transform_{Affine3::Identity()};
    Affine3 old_local_transform_{Affine3::Identity()};
    bool global_{false};
    bool captured_old_transform_{false};
    bool local_linear_changed_{false};
    ObjectID override_instance_id_{};
    NodePath override_target_path_;
    std::array<Vector3, 3> old_local_components_{
            Vector3::Zero(),
            Vector3::Zero(),
            Vector3::Ones()};
    std::array<Vector3, 3> new_local_components_{
            Vector3::Zero(),
            Vector3::Zero(),
            Vector3::Ones()};
    std::array<std::optional<PropertyOverride>, 3> previous_overrides_;
    std::array<bool, 3> authored_override_{false, false, false};
};

class GOBOT_EXPORT RenameResourceFileCommand : public SceneCommand {
public:
    using PathMovedCallback = std::function<void(const std::string& from_path,
                                                 const std::string& to_path,
                                                 bool is_directory)>;

    RenameResourceFileCommand(std::string old_path, std::string new_path);
    RenameResourceFileCommand(std::string old_path, std::string new_path, ObjectID scene_root_id);

    bool Do() override;
    bool Undo() override;
    std::string GetName() const override;
    bool AffectsSceneDirtyState() const override;

    void SetPathMovedCallback(PathMovedCallback callback);
    [[nodiscard]] const PathMovedCallback& GetPathMovedCallback() const { return on_path_moved_; }

    static bool RewriteMovedPath(const std::string& candidate,
                                 const std::string& from_path,
                                 const std::string& to_path,
                                 bool is_directory,
                                 std::string* rewritten);

private:
    bool Rename(const std::string& from_path, const std::string& to_path, const char* phase);
    void UpdateOpenSceneReferences(const std::string& from_path,
                                   const std::string& to_path,
                                   bool is_directory) const;
    void UpdateProjectSceneFileReferences(const std::string& from_path,
                                          const std::string& to_path,
                                          bool is_directory) const;

    std::string old_path_;
    std::string new_path_;
    ObjectID scene_root_id_{};
    PathMovedCallback on_path_moved_;
};

class GOBOT_EXPORT FlattenSceneInstanceCommand : public SceneCommand {
public:
    explicit FlattenSceneInstanceCommand(ObjectID instance_id);

    bool Do() override;
    bool Undo() override;
    std::string GetName() const override;
    void CollectReferencedPackedScenes(std::vector<Ref<PackedScene>>* out_scenes) const override;

private:
    ObjectID instance_id_;
    bool captured_{false};
    std::vector<Node::FlattenNodeSnapshot> snapshots_;
};

class GOBOT_EXPORT ModifyNodeGroupCommand : public SceneCommand {
public:
    enum class Operation {
        Add,
        Remove,
    };

    ModifyNodeGroupCommand(ObjectID node_id,
                           Operation operation,
                           std::string group,
                           std::string display_name = {});
    ~ModifyNodeGroupCommand() override;

    bool Do() override;
    bool Undo() override;
    bool Rollback() override;
    std::string GetName() const override;
    [[nodiscard]] bool CanMergeWith(const SceneCommand& next) const override;
    bool MergeWith(const SceneCommand& next) override;
    bool AffectsSceneDirtyState() const override;
    [[nodiscard]] bool DidLastFailureMutateScene() const override;
    void CollectReferencedPackedScenes(std::vector<Ref<PackedScene>>* out_scenes) const override;

private:
    ObjectID node_id_;
    Operation operation_{Operation::Add};
    std::string group_;
    std::string display_name_;
    bool executed_{false};
    bool is_noop_{false};
    std::unique_ptr<SetNodePropertyCommand> inner_command_;
};

GOBOT_EXPORT std::unique_ptr<SceneCommand> MakeAddNodeToGroupCommand(
        const Node* node,
        std::string_view group);

GOBOT_EXPORT std::unique_ptr<SceneCommand> MakeRemoveNodeFromGroupCommand(
        const Node* node,
        std::string_view group);

} // namespace gobot
