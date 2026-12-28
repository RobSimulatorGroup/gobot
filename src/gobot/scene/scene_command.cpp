#include "gobot/scene/scene_command.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <type_traits>
#include <unordered_set>
#include <utility>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/resource.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/string_utils.hpp"
#include "gobot/core/types.hpp"
#include "gobot/log.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/resources/array_mesh.hpp"
#include "gobot/scene/resources/packed_scene.hpp"

namespace gobot {
namespace {

Object* ResolveObject(ObjectID id, const std::string& command_name, const std::string& role) {
    auto* object = ObjectDB::GetInstance(id);
    if (object == nullptr) {
        LOG_ERROR("{} failed: {} object id {} is no longer valid.",
                  command_name,
                  role,
                  static_cast<std::uint64_t>(id));
        return nullptr;
    }
    if (auto* node = Object::PointerCastTo<Node>(object); node != nullptr && node->IsDeletedInUndo()) {
        LOG_ERROR("{} failed: {} node id {} is deleted in undo history.",
                  command_name,
                  role,
                  static_cast<std::uint64_t>(id));
        return nullptr;
    }
    return object;
}

Node* ResolveNode(ObjectID id,
                  const std::string& command_name,
                  const std::string& role,
                  bool allow_deleted_in_undo = false) {
    auto* node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(id));
    if (node == nullptr) {
        LOG_ERROR("{} failed: {} node id {} is no longer valid.",
                  command_name,
                  role,
                  static_cast<std::uint64_t>(id));
        return nullptr;
    }
    if (!allow_deleted_in_undo && node->IsDeletedInUndo()) {
        LOG_ERROR("{} failed: {} node id {} is deleted in undo history.",
                  command_name,
                  role,
                  static_cast<std::uint64_t>(id));
        return nullptr;
    }
    return node;
}

bool ComputeValidatedLocalTransformFromGlobal(
        const Affine3& parent_global,
        const Affine3& target_global,
        Affine3* out_local) {
    if (out_local == nullptr ||
        !parent_global.matrix().allFinite() ||
        !target_global.matrix().allFinite()) {
        return false;
    }

    const Eigen::Matrix3d linear_d = parent_global.linear().template cast<double>();
    const Eigen::Vector3d parent_trans_d = parent_global.translation().template cast<double>();
    const Eigen::Matrix3d target_linear_d = target_global.linear().template cast<double>();
    const Eigen::Vector3d target_trans_d = target_global.translation().template cast<double>();
    if (!linear_d.allFinite() || !parent_trans_d.allFinite() ||
        !target_linear_d.allFinite() || !target_trans_d.allFinite()) {
        return false;
    }

    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(linear_d);
    const Eigen::Vector3d singular_values = svd.singularValues();
    if (!singular_values.allFinite()) {
        return false;
    }

    const double max_sv = singular_values[0];
    const double min_sv = singular_values[2];
    const double min_normal = static_cast<double>(std::numeric_limits<RealType>::min());
    const double rel_tol = static_cast<double>(std::numeric_limits<RealType>::epsilon()) * 256.0;
    if (max_sv <= min_normal || min_sv <= max_sv * rel_tol) {
        return false;
    }

    const Eigen::Matrix3d linear_inv_d = linear_d.inverse();
    if (!linear_inv_d.allFinite()) {
        return false;
    }

    const double max_residual = std::min(1e-2, rel_tol * 1024.0);
    const Eigen::Matrix3d residual_d = linear_d * linear_inv_d - Eigen::Matrix3d::Identity();
    if (!residual_d.allFinite() || residual_d.lpNorm<Eigen::Infinity>() > max_residual) {
        return false;
    }
    const Eigen::Matrix3d narrowed_inv_d =
            linear_inv_d.template cast<RealType>().template cast<double>();
    const Eigen::Matrix3d residual_narrowed = linear_d * narrowed_inv_d - Eigen::Matrix3d::Identity();
    if (!narrowed_inv_d.allFinite() ||
        !residual_narrowed.allFinite() ||
        residual_narrowed.lpNorm<Eigen::Infinity>() > max_residual) {
        return false;
    }

    // Compute local linear part and relative translation in double precision before narrowing
    // so large parent world offsets do not suffer float32 catastrophic cancellation.
    const Eigen::Matrix3d local_linear_d = linear_inv_d * target_linear_d;
    const Eigen::Vector3d local_trans_d = linear_inv_d * (target_trans_d - parent_trans_d);
    if (!local_linear_d.allFinite() || !local_trans_d.allFinite()) {
        return false;
    }

    Affine3 candidate = Affine3::Identity();
    candidate.linear() = local_linear_d.template cast<RealType>();
    candidate.translation() = local_trans_d.template cast<RealType>();
    if (!candidate.matrix().allFinite()) {
        return false;
    }

    *out_local = candidate;
    return true;
}

bool ShouldRouteNodePropertyThroughOverride(
        Node* node,
        const std::string& property_name,
        SceneInstanceOverrideTarget* out_target) {
    if (out_target != nullptr) {
        *out_target = {};
    }
    if (node == nullptr || property_name.empty() || property_name == "name") {
        return false;
    }

    const SceneInstanceOverrideTarget resolved = Node::ResolvePropertyOverrideTarget(node);
    if (!resolved.IsValid()) {
        return false;
    }

    const Type node_type = Object::GetDerivedTypeByInstance(Instance(node));
    const Property reflected = node_type.get_property(property_name);
    if (!reflected.is_valid() || reflected.is_readonly()) {
        return false;
    }

    PropertyInfo info;
    if (const Variant metadata = reflected.get_metadata(PROPERTY_INFO_KEY); metadata.is_valid()) {
        info = metadata.get_value<PropertyInfo>();
    }
    USING_ENUM_BITWISE_OPERATORS;
    if (!static_cast<bool>(info.usage & PropertyUsageFlags::Storage)) {
        return false;
    }

    if (out_target != nullptr) {
        *out_target = resolved;
    }
    return true;
}

constexpr std::array<const char*, 3> kTransformOverrideProperties = {
        "position",
        "rotation_degrees",
        "scale"
};

RealType TransformOverrideDeltaEpsilon(std::size_t component_index, bool exact_local_position) {
    if (component_index == 0) {
        if (exact_local_position) {
            return static_cast<RealType>(0.0);
        }
        return std::is_same_v<RealType, double>
                       ? static_cast<RealType>(1e-11)
                       : static_cast<RealType>(1e-6);
    }
    if (component_index == 1) {
        return std::is_same_v<RealType, double>
                       ? static_cast<RealType>(1e-10)
                       : static_cast<RealType>(1e-4);
    }
    return std::is_same_v<RealType, double>
                   ? static_cast<RealType>(1e-11)
                   : static_cast<RealType>(1e-6);
}

std::array<Vector3, 3> ReadNode3DLocalTransformComponents(const Node3D* node) {
    return {
            node->GetPosition(),
            node->GetEulerDegree(),
            node->GetScale()
    };
}

void ResolveTransformRotationAndScale(
        const Affine3& target,
        const Node3D& node,
        std::array<Vector3, 3>& components) {
    const Vector3 previous_scale = components[2];
    Affine3 previous_rotation = Affine3::Identity();
    previous_rotation.SetEulerAngle(node.GetEuler(), node.GetEulerOrder());

    constexpr RealType roundoff = std::numeric_limits<RealType>::epsilon() * 4;
    Vector3 projected_scale;
    bool axes_aligned = true;
    int sign_reversals = 0;
    for (int axis = 0; axis < 3; ++axis) {
        const Eigen::Vector3d basis = previous_rotation.linear().col(axis).cast<double>();
        const Eigen::Vector3d column = target.linear().col(axis).cast<double>();
        projected_scale[axis] = static_cast<RealType>(column.dot(basis) / basis.squaredNorm());
        axes_aligned &= (column - basis * projected_scale[axis]).norm() <= roundoff * column.norm();
        if (projected_scale[axis] != 0 && previous_scale[axis] != 0 &&
            std::signbit(projected_scale[axis]) != std::signbit(previous_scale[axis])) {
            ++sign_reversals;
        }
    }

    if (axes_aligned && sign_reversals <= 1) {
        components[2] = projected_scale;
    } else {
        const auto rotation = target.ExtractRotationMatrix();
        const auto scale = target.GetScale();
        const std::array<Vector3, 4> proper_axis_flips = {
                Vector3(1, 1, 1), Vector3(1, -1, -1), Vector3(-1, 1, -1), Vector3(-1, -1, 1)};
        Vector3 best_flip = Vector3::Ones();
        int fewest_reversals = 4;
        RealType best_alignment = -std::numeric_limits<RealType>::infinity();
        for (const Vector3& flip : proper_axis_flips) {
            int reversals = 0;
            RealType alignment = 0;
            for (int axis = 0; axis < 3; ++axis) {
                const RealType signed_scale = scale[axis] * flip[axis];
                if (signed_scale != 0 && previous_scale[axis] != 0 &&
                    std::signbit(signed_scale) != std::signbit(previous_scale[axis])) {
                    ++reversals;
                }
                alignment += flip[axis] * rotation.col(axis).dot(previous_rotation.linear().col(axis));
            }
            if (reversals < fewest_reversals || (reversals == fewest_reversals && alignment > best_alignment)) {
                fewest_reversals = reversals;
                best_alignment = alignment;
                best_flip = flip;
            }
        }

        Affine3 resolved_rotation = Affine3::Identity();
        resolved_rotation.linear() = rotation * best_flip.asDiagonal();
        const Vector3 euler = resolved_rotation.GetEulerAngle(node.GetEulerOrder());
        components[1] = Vector3(RAD_TO_DEG(euler[0]), RAD_TO_DEG(euler[1]), RAD_TO_DEG(euler[2]));
        components[2] = scale.cwiseProduct(best_flip);
    }

    for (int axis = 0; axis < 3; ++axis) {
        const RealType current = components[2][axis];
        const RealType previous = previous_scale[axis];
        if (std::abs(current - previous) <= roundoff * std::max(std::abs(current), std::abs(previous))) {
            components[2][axis] = previous;
        }
    }
}

void RestoreNode3DLocalTransform(
        Node3D& node, const Affine3& transform, const std::array<Vector3, 3>& components) {
    node.SetPosition(components[0]);
    node.SetEulerDegree(components[1]);
    node.SetScale(components[2]);
    if (!node.GetTransform().linear().isApprox(transform.linear(), static_cast<RealType>(1e-5))) {
        node.SetTransform(transform);
    }
}

void CollectPackedScenesInNodeTree(const Node* node, std::vector<Ref<PackedScene>>* out_scenes) {
    if (node == nullptr || out_scenes == nullptr) {
        return;
    }
    if (const Ref<PackedScene> inst = node->GetSceneInstance(); inst.IsValid()) {
        out_scenes->push_back(inst);
    }
    for (const auto& att : node->GetUnresolvedInstanceAttachments()) {
        if (att.subtree.IsValid()) {
            out_scenes->push_back(att.subtree);
        }
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        CollectPackedScenesInNodeTree(node->GetChild(static_cast<int>(i)), out_scenes);
    }
}

} // namespace

CompoundSceneCommand::CompoundSceneCommand(std::string name,
                                           std::vector<std::unique_ptr<SceneCommand>> commands,
                                           bool allow_merge,
                                           std::uint64_t merge_group_id)
    : name_(std::move(name)),
      commands_(std::move(commands)),
      allow_merge_(allow_merge),
      merge_group_id_(merge_group_id) {
}

void CompoundSceneCommand::MarkExecuted() {
    applied_count_ = commands_.size();
    last_failure_mutated_scene_ = false;
}

bool CompoundSceneCommand::Do() {
    last_failure_mutated_scene_ = false;
    const bool is_replay = applied_count_.has_value();
    const std::size_t initial_applied = applied_count_.value_or(0);
    std::size_t executed = initial_applied;
    for (; executed < commands_.size(); ++executed) {
        SceneCommand* sub = commands_[executed].get();
        if (sub == nullptr || !sub->Do()) {
            const bool failed_sub_mutated =
                    sub != nullptr && sub->DidLastFailureMutateScene();
            std::size_t rollback_index = executed;
            while (rollback_index > initial_applied) {
                --rollback_index;
                SceneCommand* to_rollback = commands_[rollback_index].get();
                if (to_rollback != nullptr) {
                    const bool rolled_back = is_replay
                            ? to_rollback->Undo()
                            : to_rollback->Rollback();
                    if (!rolled_back) {
                        applied_count_ = to_rollback->DidLastFailureMutateScene()
                                ? rollback_index
                                : rollback_index + 1;
                        last_failure_mutated_scene_ = true;
                        return false;
                    }
                }
            }
            if (is_replay) {
                applied_count_ = initial_applied;
            } else {
                applied_count_.reset();
            }
            // During replay (Redo), external scene edits may have occurred since the
            // command was recorded, so any partial execution followed by best-effort
            // rollback conservatively marks the scene as mutated/dirty.
            last_failure_mutated_scene_ =
                    failed_sub_mutated || (is_replay && executed > initial_applied);
            return false;
        }
    }
    applied_count_ = commands_.size();
    return true;
}

bool CompoundSceneCommand::Undo() {
    last_failure_mutated_scene_ = false;
    const std::size_t initial_applied = applied_count_.value_or(commands_.size());
    std::size_t remaining = initial_applied;
    while (remaining > 0) {
        SceneCommand* sub = commands_[remaining - 1].get();
        if (sub != nullptr && !sub->Undo()) {
            const bool failed_sub_mutated = sub->DidLastFailureMutateScene();
            // Best-effort forward re-application of already-undone steps, tracking the
            // exact cursor so a retry never double-undoes. Any partial progress before
            // failure conservatively marks the scene as mutated/dirty.
            std::size_t restored = remaining;
            while (restored < initial_applied) {
                SceneCommand* to_redo = commands_[restored].get();
                if (to_redo != nullptr && !to_redo->Do()) {
                    if (to_redo->DidLastFailureMutateScene()) {
                        ++restored;
                    }
                    break;
                }
                ++restored;
            }
            applied_count_ = restored;
            last_failure_mutated_scene_ = failed_sub_mutated || (remaining < initial_applied);
            return false;
        }
        --remaining;
    }
    applied_count_ = 0;
    return true;
}

bool CompoundSceneCommand::Rollback() {
    last_failure_mutated_scene_ = false;
    const std::size_t initial_applied = applied_count_.value_or(commands_.size());
    std::size_t remaining = initial_applied;
    while (remaining > 0) {
        SceneCommand* sub = commands_[remaining - 1].get();
        if (sub != nullptr && !sub->Rollback()) {
            applied_count_ = remaining;
            last_failure_mutated_scene_ =
                    (remaining != initial_applied) || sub->DidLastFailureMutateScene();
            return false;
        }
        --remaining;
    }
    applied_count_ = 0;
    return true;
}

bool CompoundSceneCommand::DidLastFailureMutateScene() const {
    return last_failure_mutated_scene_;
}

std::string CompoundSceneCommand::GetName() const {
    return name_;
}

bool CompoundSceneCommand::CanMergeWith(const SceneCommand& next) const {
    if (!allow_merge_) {
        return false;
    }
    if (applied_count_.has_value() && *applied_count_ != commands_.size()) {
        return false;
    }
    const auto* other = dynamic_cast<const CompoundSceneCommand*>(&next);
    if (other == nullptr ||
        !other->allow_merge_ ||
        other->commands_.size() != commands_.size() ||
        commands_.empty()) {
        return false;
    }
    if (merge_group_id_ != 0 || other->merge_group_id_ != 0) {
        if (merge_group_id_ != other->merge_group_id_) {
            return false;
        }
    }
    for (std::size_t i = 0; i < commands_.size(); ++i) {
        if (commands_[i] == nullptr ||
            other->commands_[i] == nullptr ||
            !commands_[i]->CanMergeWith(*other->commands_[i])) {
            return false;
        }
    }
    return true;
}

bool CompoundSceneCommand::MergeWith(const SceneCommand& next) {
    if (!CanMergeWith(next)) {
        return false;
    }
    const auto* other = dynamic_cast<const CompoundSceneCommand*>(&next);
    for (std::size_t i = 0; i < commands_.size(); ++i) {
        if (!commands_[i]->MergeWith(*other->commands_[i])) {
            return false;
        }
    }
    return true;
}

bool CompoundSceneCommand::AffectsSceneDirtyState() const {
    for (const auto& command : commands_) {
        if (command != nullptr && command->AffectsSceneDirtyState()) {
            return true;
        }
    }
    return false;
}

void CompoundSceneCommand::CollectReferencedPackedScenes(std::vector<Ref<PackedScene>>* out_scenes) const {
    if (out_scenes == nullptr) {
        return;
    }
    for (const auto& command : commands_) {
        if (command != nullptr) {
            command->CollectReferencedPackedScenes(out_scenes);
        }
    }
}

void SceneCommand::CollectReferencedPackedScenes(std::vector<Ref<PackedScene>>*) const {
}

bool SceneCommand::CanMergeWith(const SceneCommand&) const {
    return false;
}

bool SceneCommand::MergeWith(const SceneCommand&) {
    return false;
}

bool SceneCommand::AffectsSceneDirtyState() const {
    return true;
}

std::uint64_t SceneCommandStack::AllocateStackId() {
    static std::atomic<std::uint64_t> next_stack_id{1};
    return next_stack_id.fetch_add(1, std::memory_order_relaxed);
}

std::uint64_t SceneCommandStack::AllocateTransactionId() {
    static std::atomic<std::uint64_t> next_transaction_id{1};
    return next_transaction_id.fetch_add(1, std::memory_order_relaxed);
}

bool SceneCommandStack::Execute(std::unique_ptr<SceneCommand> command) {
    last_operation_mutated_scene_ = false;
    if (!command) {
        return false;
    }
    if (transaction_cancelling_) {
        LOG_ERROR("Cannot execute scene command '{}' while cancelling transaction '{}'; retry CancelTransaction() or call AbortTransaction().",
                  command->GetName(),
                  transaction_name_);
        return false;
    }

    if (!command->Do()) {
        if (command->DidLastFailureMutateScene()) {
            last_operation_mutated_scene_ = true;
            if (command->AffectsSceneDirtyState()) {
                unsaved_untracked_changes_ = true;
                MarkCurrentRevisionMutated();
            }
        }
        return false;
    }
    last_operation_mutated_scene_ = true;

    // Dirty edits get a fresh identity, including edits merged into an existing command.
    const std::size_t revision = command->AffectsSceneDirtyState() ? version_ + 1 : CurrentSceneRevision();
    if (IsInTransaction()) {
        transaction_revision_ = revision;
        if (!transaction_commands_.empty() &&
            transaction_commands_.back().command->MergeWith(*command)) {
            transaction_commands_.back().scene_revision = revision;
            ++version_;
            return true;
        }
        transaction_commands_.push_back({std::move(command), revision});
        ++version_;
        return true;
    }

    return PushExecutedCommand(std::move(command), revision);
}

bool SceneCommandStack::PushExecutedCommand(std::unique_ptr<SceneCommand> command, std::size_t scene_revision) {
    if (index_ < commands_.size()) {
        commands_.erase(commands_.begin() + static_cast<std::ptrdiff_t>(index_), commands_.end());
    }

    const bool crosses_clean_boundary =
            CurrentSceneRevision() == saved_revision_ && command->AffectsSceneDirtyState();
    if (index_ > 0 && !crosses_clean_boundary && commands_[index_ - 1].command->MergeWith(*command)) {
        commands_[index_ - 1].scene_revision = scene_revision;
        ++version_;
        return true;
    }

    commands_.push_back({std::move(command), scene_revision});
    index_ = commands_.size();
    TrimHistoryToMaxSize();
    ++version_;
    return true;
}

void SceneCommandStack::TrimHistoryToMaxSize() {
    if (max_history_size_ == 0) {
        if (!commands_.empty()) {
            base_revision_ = index_ == 0 ? base_revision_ : commands_[index_ - 1].scene_revision;
            commands_.clear();
            index_ = 0;
        }
        return;
    }
    if (index_ > max_history_size_) {
        const std::size_t excess_undo = index_ - max_history_size_;
        base_revision_ = commands_[excess_undo - 1].scene_revision;
        commands_.erase(commands_.begin(),
                        commands_.begin() + static_cast<std::ptrdiff_t>(excess_undo));
        index_ -= excess_undo;
    }
    if (commands_.size() > max_history_size_) {
        commands_.erase(commands_.begin() + static_cast<std::ptrdiff_t>(max_history_size_),
                        commands_.end());
    }
}

void SceneCommandStack::MarkCurrentRevisionMutated() {
    ++version_;
    if (IsInTransaction()) {
        transaction_revision_ = version_;
    } else if (index_ > 0) {
        commands_[index_ - 1].scene_revision = version_;
    } else {
        base_revision_ = version_;
    }
}

bool SceneCommandStack::Undo() {
    last_operation_mutated_scene_ = false;
    if (!CanUndo()) {
        return false;
    }

    SceneCommand* command = commands_[index_ - 1].command.get();
    if (!command->Undo()) {
        if (command->DidLastFailureMutateScene()) {
            last_operation_mutated_scene_ = true;
            if (command->AffectsSceneDirtyState()) {
                unsaved_untracked_changes_ = true;
                MarkCurrentRevisionMutated();
            }
        }
        return false;
    }

    --index_;
    ++version_;
    last_operation_mutated_scene_ = true;
    return true;
}

bool SceneCommandStack::Redo() {
    last_operation_mutated_scene_ = false;
    if (!CanRedo()) {
        return false;
    }

    SceneCommand* command = commands_[index_].command.get();
    if (!command->Do()) {
        if (command->DidLastFailureMutateScene()) {
            last_operation_mutated_scene_ = true;
            if (command->AffectsSceneDirtyState()) {
                unsaved_untracked_changes_ = true;
                MarkCurrentRevisionMutated();
            }
        }
        return false;
    }

    ++index_;
    ++version_;
    last_operation_mutated_scene_ = true;
    return true;
}

void SceneCommandStack::Clear() {
    commands_.clear();
    transaction_commands_.clear();
    transaction_name_.clear();
    index_ = 0;
    base_revision_ = 0;
    saved_revision_ = 0;
    transaction_start_revision_ = 0;
    transaction_revision_ = 0;
    transaction_cancelling_ = false;
    active_transaction_id_ = 0;
    last_operation_mutated_scene_ = false;
    unsaved_untracked_changes_ = false;
    ++version_;
}

void SceneCommandStack::MarkClean() {
    saved_revision_ = CurrentSceneRevision();
    unsaved_untracked_changes_ = false;
    ++version_;
}

void SceneCommandStack::MarkDirtyBaseline() {
    Clear();
    unsaved_untracked_changes_ = true;
}

void SceneCommandStack::SetMaxHistorySize(std::size_t max_history_size) {
    max_history_size_ = max_history_size;
    TrimHistoryToMaxSize();
}

std::size_t SceneCommandStack::GetMaxHistorySize() const {
    return max_history_size_;
}

bool SceneCommandStack::BeginTransaction(std::string name) {
    if (IsInTransaction()) {
        LOG_ERROR("Cannot begin scene transaction '{}': transaction '{}' is already active.",
                  name,
                  transaction_name_);
        return false;
    }

    transaction_start_revision_ = CurrentSceneRevision();
    transaction_revision_ = transaction_start_revision_;
    transaction_name_ = name.empty() ? "Scene Transaction" : std::move(name);
    transaction_commands_.clear();
    transaction_cancelling_ = false;
    active_transaction_id_ = AllocateTransactionId();
    return true;
}

bool SceneCommandStack::CommitTransaction(bool allow_merge, std::uint64_t merge_group_id) {
    if (!IsInTransaction()) {
        return false;
    }
    if (transaction_cancelling_) {
        LOG_ERROR("Cannot commit scene transaction '{}' after a failed cancel; retry CancelTransaction() or call AbortTransaction().",
                  transaction_name_);
        return false;
    }

    std::vector<HistoryEntry> entries = std::move(transaction_commands_);
    std::string name = std::move(transaction_name_);
    transaction_commands_.clear();
    transaction_name_.clear();
    transaction_cancelling_ = false;
    active_transaction_id_ = 0;

    if (entries.empty()) {
        ++version_;
        return true;
    }

    std::vector<std::unique_ptr<SceneCommand>> commands;
    commands.reserve(entries.size());
    for (auto& entry : entries) {
        commands.push_back(std::move(entry.command));
    }

    auto compound = std::make_unique<CompoundSceneCommand>(
            std::move(name),
            std::move(commands),
            allow_merge,
            merge_group_id);
    compound->MarkExecuted();
    return PushExecutedCommand(std::move(compound), transaction_revision_);
}

bool SceneCommandStack::CancelTransaction() {
    last_operation_mutated_scene_ = false;
    if (!IsInTransaction()) {
        return false;
    }

    bool mutated_any = false;
    while (!transaction_commands_.empty()) {
        SceneCommand* command = transaction_commands_.back().command.get();
        if (!command->Rollback()) {
            // Commands keep enough state to retry Rollback() after a partial failure, so a
            // later successful retry restores the pre-transaction revision. If the caller
            // gives up instead, AbortTransaction() marks the remaining changes as untracked.
            transaction_cancelling_ = true;
            const bool failed_cmd_mutated = command->DidLastFailureMutateScene();
            mutated_any = mutated_any || failed_cmd_mutated;
            last_operation_mutated_scene_ = mutated_any;
            if (failed_cmd_mutated && command->AffectsSceneDirtyState()) {
                MarkCurrentRevisionMutated();
            } else if (mutated_any) {
                transaction_revision_ = transaction_commands_.back().scene_revision;
                ++version_;
            }
            return false;
        }
        mutated_any = true;
        transaction_commands_.pop_back();
        transaction_revision_ = transaction_commands_.empty()
                ? transaction_start_revision_
                : transaction_commands_.back().scene_revision;
    }

    transaction_name_.clear();
    transaction_cancelling_ = false;
    active_transaction_id_ = 0;
    last_operation_mutated_scene_ = mutated_any;
    ++version_;
    return true;
}

bool SceneCommandStack::AbortTransaction() {
    last_operation_mutated_scene_ = false;
    if (!IsInTransaction()) {
        return false;
    }

    if (!transaction_commands_.empty()) {
        LOG_WARN("Aborting scene transaction '{}': {} applied command(s) are kept in the scene without undo history.",
                 transaction_name_,
                 transaction_commands_.size());
    }
    const bool had_dirty_changes =
            transaction_cancelling_ ||
            transaction_revision_ != transaction_start_revision_ ||
            std::any_of(transaction_commands_.begin(),
                        transaction_commands_.end(),
                        [](const HistoryEntry& entry) {
                            return entry.command != nullptr && entry.command->AffectsSceneDirtyState();
                        });
    transaction_commands_.clear();
    transaction_name_.clear();
    transaction_cancelling_ = false;
    active_transaction_id_ = 0;
    if (had_dirty_changes) {
        unsaved_untracked_changes_ = true;
        MarkCurrentRevisionMutated();
        last_operation_mutated_scene_ = true;
    } else {
        ++version_;
    }
    return true;
}

bool SceneCommandStack::IsInTransaction() const {
    return !transaction_name_.empty();
}

bool SceneCommandStack::IsCancellingTransaction() const {
    return IsInTransaction() && transaction_cancelling_;
}

std::uint64_t SceneCommandStack::GetStackId() const {
    return stack_id_;
}

std::uint64_t SceneCommandStack::GetActiveTransactionId() const {
    return IsInTransaction() ? active_transaction_id_ : 0;
}

bool SceneCommandStack::DidLastOperationMutateScene() const {
    return last_operation_mutated_scene_;
}

bool SceneCommandStack::CanUndo() const {
    return !IsInTransaction() && index_ > 0;
}

bool SceneCommandStack::CanRedo() const {
    return !IsInTransaction() && index_ < commands_.size();
}

std::size_t SceneCommandStack::CurrentSceneRevision() const {
    if (IsInTransaction()) {
        return transaction_revision_;
    }
    return index_ == 0 ? base_revision_ : commands_[index_ - 1].scene_revision;
}

bool SceneCommandStack::IsDirty() const {
    return unsaved_untracked_changes_ || CurrentSceneRevision() != saved_revision_;
}

std::size_t SceneCommandStack::GetVersion() const {
    return version_;
}

std::string SceneCommandStack::GetUndoName() const {
    return CanUndo() ? commands_[index_ - 1].command->GetName() : std::string();
}

std::string SceneCommandStack::GetRedoName() const {
    return CanRedo() ? commands_[index_].command->GetName() : std::string();
}

void SceneCommandStack::CollectReferencedPackedScenes(std::vector<Ref<PackedScene>>* out_scenes) const {
    if (out_scenes == nullptr) {
        return;
    }
    for (const auto& entry : commands_) {
        if (entry.command != nullptr) {
            entry.command->CollectReferencedPackedScenes(out_scenes);
        }
    }
    for (const auto& entry : transaction_commands_) {
        if (entry.command != nullptr) {
            entry.command->CollectReferencedPackedScenes(out_scenes);
        }
    }
}

RenameNodeCommand::RenameNodeCommand(ObjectID node_id, std::string new_name)
    : node_id_(node_id),
      new_name_(std::move(new_name)) {
}

bool RenameNodeCommand::Do() {
    Node* node = ResolveNode(node_id_, GetName(), "target");
    if (node == nullptr) {
        return false;
    }
    if (Node::IsInheritedSceneInstanceNode(node)) {
        const Node* owner = Node::FindOwningSceneInstance(node);
        LOG_ERROR("{} failed: cannot rename inherited node '{}' inside scene instance '{}'.",
                  GetName(),
                  node->GetName(),
                  owner != nullptr ? owner->GetName() : std::string());
        return false;
    }
    if (!captured_old_name_) {
        old_name_ = node->GetName();
        node->SetName(new_name_);
        redo_name_ = node->GetName();
        captured_old_name_ = true;
        return true;
    }
    if (!node->RestoreExactName(redo_name_)) {
        LOG_ERROR("{} redo failed: cannot restore exact name '{}' on node '{}'.",
                  GetName(),
                  redo_name_,
                  node->GetName());
        return false;
    }
    return true;
}

bool RenameNodeCommand::Undo() {
    Node* node = ResolveNode(node_id_, GetName(), "target");
    if (node == nullptr || !captured_old_name_) {
        return false;
    }
    if (Node::IsInheritedSceneInstanceNode(node)) {
        const Node* owner = Node::FindOwningSceneInstance(node);
        LOG_ERROR("{} undo failed: cannot rename inherited node '{}' inside scene instance '{}'.",
                  GetName(),
                  node->GetName(),
                  owner != nullptr ? owner->GetName() : std::string());
        return false;
    }
    if (!node->RestoreExactName(old_name_)) {
        LOG_ERROR("{} undo failed: cannot restore exact name '{}' on node '{}'.",
                  GetName(),
                  old_name_,
                  node->GetName());
        return false;
    }
    return true;
}

std::string RenameNodeCommand::GetName() const {
    return "Rename Node";
}

bool RenameNodeCommand::MergeWith(const SceneCommand& next) {
    const auto* rename = dynamic_cast<const RenameNodeCommand*>(&next);
    if (rename == nullptr || rename->node_id_ != node_id_) {
        return false;
    }
    new_name_ = rename->new_name_;
    redo_name_ = rename->redo_name_;
    return true;
}

SetObjectPropertyCommand::SetObjectPropertyCommand(ObjectID object_id,
                                                   std::string property_name,
                                                   Variant new_value,
                                                   bool allow_merge,
                                                   std::uint64_t merge_group_id)
    : object_id_(object_id),
      property_name_(std::move(property_name)),
      new_value_(std::move(new_value)),
      allow_merge_(allow_merge),
      merge_group_id_(merge_group_id) {
}

SetObjectPropertyCommand::~SetObjectPropertyCommand() = default;

bool SetObjectPropertyCommand::Do() {
    Object* object = ResolveObject(object_id_, GetName(), "target");
    if (object == nullptr) {
        return false;
    }

    if (Node* node = Object::PointerCastTo<Node>(object); node != nullptr) {
        if (property_name_ == "name" && Node::IsInheritedSceneInstanceNode(node)) {
            const Node* owner = Node::FindOwningSceneInstance(node);
            LOG_ERROR("{} failed: cannot rename inherited node '{}' inside scene instance '{}'.",
                      GetName(),
                      node->GetName(),
                      owner != nullptr ? owner->GetName() : std::string());
            return false;
        }
        std::string edit_error;
        if (!node->CanEditProperty(property_name_, &edit_error)) {
            LOG_ERROR("{} failed: {}", GetName(), edit_error);
            return false;
        }
    }

    const bool initial_capture = !captured_old_value_;
    if (initial_capture) {
        old_value_ = object->Get(property_name_);
        if (!old_value_.is_valid()) {
            LOG_ERROR("{} failed: property '{}' does not exist on object '{}'.",
                      GetName(),
                      property_name_,
                      object->GetClassStringName());
            return false;
        }

        if (Node* node = Object::PointerCastTo<Node>(object); node != nullptr) {
            undo_state_ = node->CapturePropertyUndoState(property_name_);
            SceneInstanceOverrideTarget resolved;
            if (ShouldRouteNodePropertyThroughOverride(node, property_name_, &resolved)) {
                use_override_ = true;
                override_instance_id_ = resolved.instance_root->GetInstanceId();
                override_target_path_ = resolved.target_path;
                PropertyOverride existing;
                if (resolved.instance_root->TryGetPropertyOverrideRecord(
                        override_target_path_,
                        property_name_,
                        &existing)) {
                    previous_override_ = std::move(existing);
                } else {
                    previous_override_.reset();
                }
            }
        }
    }

    auto reset_initial_capture = [&]() {
        if (initial_capture) {
            old_value_ = Variant();
            use_override_ = false;
            override_instance_id_ = ObjectID();
            override_target_path_ = NodePath();
            previous_override_.reset();
            undo_state_.reset();
            after_undo_state_.reset();
            redo_name_.reset();
        }
    };

    if (use_override_) {
        Node* instance_root = ResolveNode(override_instance_id_, GetName(), "scene instance");
        if (instance_root == nullptr) {
            reset_initial_capture();
            return false;
        }
        if (!instance_root->SetPropertyOverride(override_target_path_, property_name_, new_value_)) {
            LOG_ERROR("{} failed: cannot set property override '{}' on target '{}' in scene instance '{}'.",
                      GetName(),
                      property_name_,
                      override_target_path_,
                      instance_root->GetName());
            reset_initial_capture();
            return false;
        }
        if (Node* node = Object::PointerCastTo<Node>(object); node != nullptr) {
            if (initial_capture) {
                after_undo_state_ = node->CapturePropertyUndoState(property_name_);
            } else if (after_undo_state_) {
                node->RestorePropertyUndoState(property_name_, *after_undo_state_);
            }
        }
        captured_old_value_ = true;
        return true;
    }

    if (Node* node = Object::PointerCastTo<Node>(object);
        node != nullptr && property_name_ == "name" && !initial_capture && redo_name_.has_value()) {
        if (!node->RestoreExactName(*redo_name_)) {
            LOG_ERROR("{} redo failed: cannot restore exact name '{}' on node '{}'.",
                      GetName(),
                      *redo_name_,
                      node->GetName());
            return false;
        }
    } else if (!Node::ApplyValidatedPropertyValue(object, property_name_, new_value_)) {
        if (Node* node = Object::PointerCastTo<Node>(object); node != nullptr && undo_state_) {
            node->RestorePropertyUndoState(property_name_, *undo_state_);
        }
        LOG_ERROR("{} failed: cannot set property '{}' on object '{}'.",
                  GetName(),
                  property_name_,
                  object->GetClassStringName());
        reset_initial_capture();
        return false;
    }
    if (Node* node = Object::PointerCastTo<Node>(object); node != nullptr) {
        if (initial_capture && property_name_ == "name") {
            redo_name_ = node->GetName();
        }
        if (initial_capture) {
            after_undo_state_ = node->CapturePropertyUndoState(property_name_);
        } else if (after_undo_state_) {
            node->RestorePropertyUndoState(property_name_, *after_undo_state_);
        }
    }
    captured_old_value_ = true;
    return true;
}

bool SetObjectPropertyCommand::Undo() {
    Object* object = ResolveObject(object_id_, GetName(), "target");
    if (object == nullptr || !captured_old_value_) {
        return false;
    }

    if (use_override_) {
        Node* instance_root = ResolveNode(override_instance_id_, GetName(), "scene instance");
        if (instance_root == nullptr) {
            return false;
        }
        if (previous_override_.has_value()) {
            if (!instance_root->RestorePropertyOverrideRecord(*previous_override_)) {
                LOG_ERROR("{} undo failed: cannot restore property override '{}' on target '{}' in scene instance '{}'.",
                          GetName(),
                          property_name_,
                          override_target_path_,
                          instance_root->GetName());
                return false;
            }
        } else if (!instance_root->ClearPropertyOverride(override_target_path_, property_name_)) {
            LOG_ERROR("{} undo failed: cannot clear property override '{}' on target '{}' in scene instance '{}'.",
                      GetName(),
                      property_name_,
                      override_target_path_,
                      instance_root->GetName());
            return false;
        }
        if (undo_state_) {
            if (Node* node = Object::PointerCastTo<Node>(object); node != nullptr) {
                node->RestorePropertyUndoState(property_name_, *undo_state_);
            }
        }
        return true;
    }

    if (Node* node = Object::PointerCastTo<Node>(object);
        node != nullptr && property_name_ == "name" && old_value_.is_type<std::string>()) {
        if (!node->RestoreExactName(old_value_.get_value<std::string>())) {
            LOG_ERROR("{} undo failed: cannot restore exact name '{}' on node '{}'.",
                      GetName(),
                      old_value_.get_value<std::string>(),
                      node->GetName());
            return false;
        }
    } else if (!object->Set(property_name_, old_value_)) {
        LOG_ERROR("{} undo failed: cannot restore property '{}' on object '{}'.",
                  GetName(),
                  property_name_,
                  object->GetClassStringName());
        return false;
    }
    if (undo_state_) {
        if (Node* node = Object::PointerCastTo<Node>(object); node != nullptr) {
            node->RestorePropertyUndoState(property_name_, *undo_state_);
        }
    }
    return true;
}

std::string SetObjectPropertyCommand::GetName() const {
    return "Set Object Property";
}

bool SetObjectPropertyCommand::CanMergeWith(const SceneCommand& next) const {
    if (!allow_merge_) {
        return false;
    }
    const auto* set_property = dynamic_cast<const SetObjectPropertyCommand*>(&next);
    if (set_property == nullptr ||
        !set_property->allow_merge_ ||
        set_property->object_id_ != object_id_ ||
        set_property->property_name_ != property_name_ ||
        set_property->use_override_ != use_override_ ||
        set_property->override_instance_id_ != override_instance_id_ ||
        set_property->override_target_path_ != override_target_path_) {
        return false;
    }
    if (merge_group_id_ != 0 || set_property->merge_group_id_ != 0) {
        if (merge_group_id_ != set_property->merge_group_id_) {
            return false;
        }
    }
    return true;
}

bool SetObjectPropertyCommand::MergeWith(const SceneCommand& next) {
    if (!CanMergeWith(next)) {
        return false;
    }
    const auto* set_property = dynamic_cast<const SetObjectPropertyCommand*>(&next);
    new_value_ = set_property->new_value_;
    after_undo_state_ = set_property->after_undo_state_;
    redo_name_ = set_property->redo_name_;
    return true;
}

SetNodePropertyCommand::SetNodePropertyCommand(ObjectID node_id,
                                               std::string property_name,
                                               Variant new_value,
                                               bool allow_merge,
                                               std::string display_name)
    : node_id_(node_id),
      property_name_(std::move(property_name)),
      new_value_(std::move(new_value)),
      allow_merge_(allow_merge),
      display_name_(std::move(display_name)) {
}

SetNodePropertyCommand::~SetNodePropertyCommand() = default;

bool SetNodePropertyCommand::Do() {
    Node* node = ResolveNode(node_id_, GetName(), "target");
    if (node == nullptr) {
        return false;
    }
    if (property_name_ == "name" && Node::IsInheritedSceneInstanceNode(node)) {
        const Node* owner = Node::FindOwningSceneInstance(node);
        LOG_ERROR("{} failed: cannot rename inherited node '{}' inside scene instance '{}'.",
                  GetName(),
                  node->GetName(),
                  owner != nullptr ? owner->GetName() : std::string());
        return false;
    }
    std::string edit_error;
    if (!node->CanEditProperty(property_name_, &edit_error)) {
        LOG_ERROR("{} failed: {}", GetName(), edit_error);
        return false;
    }
    const bool initial_capture = !captured_old_value_;
    if (initial_capture) {
        old_value_ = node->Get(property_name_);
        if (!old_value_.is_valid()) {
            LOG_ERROR("{} failed: property '{}' does not exist on node '{}'.",
                      GetName(),
                      property_name_,
                      node->GetName());
            return false;
        }

        undo_state_ = node->CapturePropertyUndoState(property_name_);
        SceneInstanceOverrideTarget resolved;
        if (ShouldRouteNodePropertyThroughOverride(node, property_name_, &resolved)) {
            use_override_ = true;
            override_instance_id_ = resolved.instance_root->GetInstanceId();
            override_target_path_ = resolved.target_path;
            PropertyOverride existing;
            if (resolved.instance_root->TryGetPropertyOverrideRecord(
                    override_target_path_,
                    property_name_,
                    &existing)) {
                previous_override_ = std::move(existing);
            } else {
                previous_override_.reset();
            }
        }
    }

    auto reset_initial_capture = [&]() {
        if (initial_capture) {
            old_value_ = Variant();
            use_override_ = false;
            override_instance_id_ = ObjectID();
            override_target_path_ = NodePath();
            previous_override_.reset();
            undo_state_.reset();
            after_undo_state_.reset();
            redo_name_.reset();
        }
    };

    if (use_override_) {
        Node* instance_root = ResolveNode(override_instance_id_, GetName(), "scene instance");
        if (instance_root == nullptr) {
            reset_initial_capture();
            return false;
        }
        if (!instance_root->SetPropertyOverride(override_target_path_, property_name_, new_value_)) {
            LOG_ERROR("{} failed: cannot set property override '{}' on target '{}' in scene instance '{}'.",
                      GetName(),
                      property_name_,
                      override_target_path_,
                      instance_root->GetName());
            reset_initial_capture();
            return false;
        }
        if (initial_capture) {
            after_undo_state_ = node->CapturePropertyUndoState(property_name_);
        } else if (after_undo_state_) {
            node->RestorePropertyUndoState(property_name_, *after_undo_state_);
        }
        captured_old_value_ = true;
        return true;
    }

    if (property_name_ == "name" && !initial_capture && redo_name_.has_value()) {
        if (!node->RestoreExactName(*redo_name_)) {
            LOG_ERROR("{} redo failed: cannot restore exact name '{}' on node '{}'.",
                      GetName(),
                      *redo_name_,
                      node->GetName());
            return false;
        }
    } else if (!Node::ApplyValidatedPropertyValue(node, property_name_, new_value_)) {
        if (undo_state_) {
            node->RestorePropertyUndoState(property_name_, *undo_state_);
        }
        LOG_ERROR("{} failed: cannot set property '{}' on node '{}'.",
                  GetName(),
                  property_name_,
                  node->GetName());
        reset_initial_capture();
        return false;
    }
    if (initial_capture && property_name_ == "name") {
        redo_name_ = node->GetName();
    }
    if (initial_capture) {
        after_undo_state_ = node->CapturePropertyUndoState(property_name_);
    } else if (after_undo_state_) {
        node->RestorePropertyUndoState(property_name_, *after_undo_state_);
    }
    captured_old_value_ = true;
    return true;
}

bool SetNodePropertyCommand::Undo() {
    Node* node = ResolveNode(node_id_, GetName(), "target");
    if (node == nullptr || !captured_old_value_) {
        return false;
    }

    if (use_override_) {
        Node* instance_root = ResolveNode(override_instance_id_, GetName(), "scene instance");
        if (instance_root == nullptr) {
            return false;
        }
        if (previous_override_.has_value()) {
            if (!instance_root->RestorePropertyOverrideRecord(*previous_override_)) {
                LOG_ERROR("{} undo failed: cannot restore property override '{}' on target '{}' in scene instance '{}'.",
                          GetName(),
                          property_name_,
                          override_target_path_,
                          instance_root->GetName());
                return false;
            }
        } else if (!instance_root->ClearPropertyOverride(override_target_path_, property_name_)) {
            LOG_ERROR("{} undo failed: cannot clear property override '{}' on target '{}' in scene instance '{}'.",
                      GetName(),
                      property_name_,
                      override_target_path_,
                      instance_root->GetName());
            return false;
        }
        if (undo_state_) {
            node->RestorePropertyUndoState(property_name_, *undo_state_);
        }
        return true;
    }

    if (property_name_ == "name" && old_value_.is_type<std::string>()) {
        if (!node->RestoreExactName(old_value_.get_value<std::string>())) {
            LOG_ERROR("{} undo failed: cannot restore exact name '{}' on node '{}'.",
                      GetName(),
                      old_value_.get_value<std::string>(),
                      node->GetName());
            return false;
        }
    } else if (!node->Set(property_name_, old_value_)) {
        LOG_ERROR("{} undo failed: cannot restore property '{}' on node '{}'.",
                  GetName(),
                  property_name_,
                  node->GetName());
        return false;
    }
    if (undo_state_) {
        node->RestorePropertyUndoState(property_name_, *undo_state_);
    }
    return true;
}

std::string SetNodePropertyCommand::GetName() const {
    return display_name_.empty() ? "Set Node Property" : display_name_;
}

bool SetNodePropertyCommand::CanMergeWith(const SceneCommand& next) const {
    if (!allow_merge_) {
        return false;
    }
    const auto* set_property = dynamic_cast<const SetNodePropertyCommand*>(&next);
    if (set_property == nullptr ||
        !set_property->allow_merge_ ||
        set_property->node_id_ != node_id_ ||
        set_property->property_name_ != property_name_ ||
        set_property->use_override_ != use_override_ ||
        set_property->override_instance_id_ != override_instance_id_ ||
        set_property->override_target_path_ != override_target_path_) {
        return false;
    }
    return true;
}

bool SetNodePropertyCommand::MergeWith(const SceneCommand& next) {
    if (!CanMergeWith(next)) {
        return false;
    }
    const auto* set_property = dynamic_cast<const SetNodePropertyCommand*>(&next);
    new_value_ = set_property->new_value_;
    after_undo_state_ = set_property->after_undo_state_;
    redo_name_ = set_property->redo_name_;
    return true;
}

ModifyNodeGroupCommand::ModifyNodeGroupCommand(ObjectID node_id,
                                               Operation operation,
                                               std::string group,
                                               std::string display_name)
    : node_id_(node_id),
      operation_(operation),
      group_(std::move(group)),
      display_name_(std::move(display_name)) {
}

ModifyNodeGroupCommand::~ModifyNodeGroupCommand() = default;

bool ModifyNodeGroupCommand::Do() {
    if (executed_) {
        if (is_noop_) {
            return ResolveNode(node_id_, GetName(), "target") != nullptr;
        }
        return inner_command_ != nullptr && inner_command_->Do();
    }

    Node* node = ResolveNode(node_id_, GetName(), "target");
    if (node == nullptr) {
        return false;
    }
    if (!Node::IsValidGroupName(group_)) {
        LOG_ERROR("{} failed: invalid group name '{}'.", GetName(), group_);
        return false;
    }
    std::string edit_error;
    if (!node->CanEditProperty("groups", &edit_error)) {
        LOG_ERROR("{} failed: {}", GetName(), edit_error);
        return false;
    }

    std::vector<std::string> target_groups = node->GetPersistentGroups();
    if (operation_ == Operation::Add) {
        if (node->IsInPersistentGroup(group_)) {
            executed_ = true;
            is_noop_ = true;
            return true;
        }
        target_groups.push_back(group_);
        std::vector<std::string> canonical;
        if (!Node::CanonicalizeGroupNames(target_groups, &canonical, nullptr)) {
            LOG_ERROR("{} failed: unable to canonicalize groups on node '{}'.",
                      GetName(),
                      node->GetName());
            return false;
        }
        target_groups = std::move(canonical);
    } else {
        if (!node->IsInPersistentGroup(group_)) {
            executed_ = true;
            is_noop_ = true;
            return true;
        }
        target_groups.erase(
                std::remove(target_groups.begin(), target_groups.end(), group_),
                target_groups.end());
    }

    auto delegate = std::make_unique<SetNodePropertyCommand>(
            node_id_,
            "groups",
            Variant(std::move(target_groups)),
            /*allow_merge=*/false,
            GetName());
    if (!delegate->Do()) {
        return false;
    }
    inner_command_ = std::move(delegate);
    executed_ = true;
    is_noop_ = false;
    return true;
}

bool ModifyNodeGroupCommand::Undo() {
    if (!executed_) {
        return false;
    }
    if (is_noop_) {
        return ResolveNode(node_id_, GetName(), "target") != nullptr;
    }
    return inner_command_ != nullptr && inner_command_->Undo();
}

bool ModifyNodeGroupCommand::Rollback() {
    if (!executed_) {
        return false;
    }
    if (!Undo()) {
        return false;
    }
    executed_ = false;
    is_noop_ = false;
    inner_command_.reset();
    return true;
}

std::string ModifyNodeGroupCommand::GetName() const {
    if (!display_name_.empty()) {
        return display_name_;
    }
    return operation_ == Operation::Add
                   ? fmt::format("Add Group '{}'", group_)
                   : fmt::format("Remove Group '{}'", group_);
}

bool ModifyNodeGroupCommand::CanMergeWith(const SceneCommand& next) const {
    (void)next;
    return false;
}

bool ModifyNodeGroupCommand::MergeWith(const SceneCommand& next) {
    (void)next;
    return false;
}

bool ModifyNodeGroupCommand::AffectsSceneDirtyState() const {
    return !is_noop_;
}

bool ModifyNodeGroupCommand::DidLastFailureMutateScene() const {
    return inner_command_ != nullptr && inner_command_->DidLastFailureMutateScene();
}

void ModifyNodeGroupCommand::CollectReferencedPackedScenes(
        std::vector<Ref<PackedScene>>* out_scenes) const {
    if (inner_command_ != nullptr) {
        inner_command_->CollectReferencedPackedScenes(out_scenes);
    }
}

std::unique_ptr<SceneCommand> MakeAddNodeToGroupCommand(
        const Node* node,
        std::string_view group) {
    if (node == nullptr || node->IsDeletedInUndo() || !Node::IsValidGroupName(group)) {
        return nullptr;
    }
    if (node->IsInPersistentGroup(group)) {
        return nullptr;
    }
    return std::make_unique<ModifyNodeGroupCommand>(
            node->GetInstanceId(),
            ModifyNodeGroupCommand::Operation::Add,
            std::string(group));
}

std::unique_ptr<SceneCommand> MakeRemoveNodeFromGroupCommand(
        const Node* node,
        std::string_view group) {
    if (node == nullptr || node->IsDeletedInUndo() || !Node::IsValidGroupName(group) ||
        !node->IsInPersistentGroup(group)) {
        return nullptr;
    }
    return std::make_unique<ModifyNodeGroupCommand>(
            node->GetInstanceId(),
            ModifyNodeGroupCommand::Operation::Remove,
            std::string(group));
}

ClearPropertyOverrideCommand::ClearPropertyOverrideCommand(
        ObjectID instance_id,
        NodePath target_path,
        std::string property_name)
    : instance_id_(instance_id),
      target_path_(std::move(target_path)),
      property_name_(std::move(property_name)) {
}

ClearPropertyOverrideCommand::~ClearPropertyOverrideCommand() = default;

bool ClearPropertyOverrideCommand::Do() {
    Node* instance_root = ResolveNode(instance_id_, GetName(), "scene instance");
    if (instance_root == nullptr || property_name_.empty()) {
        return false;
    }

    NodePath normalized_target;
    if (!PackedScene::NormalizeOverrideTarget(target_path_, &normalized_target)) {
        LOG_ERROR("{} failed: invalid target path '{}'.", GetName(), target_path_);
        return false;
    }
    target_path_ = std::move(normalized_target);

    const bool initial_capture = !previous_override_.has_value();
    if (initial_capture) {
        PropertyOverride existing;
        if (!instance_root->TryGetPropertyOverrideRecord(target_path_, property_name_, &existing)) {
            return false;
        }
        previous_override_ = std::move(existing);
        if (Node* target_node = instance_root->ResolveOwnedOverrideTarget(target_path_); target_node != nullptr) {
            undo_state_ = target_node->CapturePropertyUndoState(property_name_);
        }
    }

    if (!instance_root->ClearPropertyOverride(target_path_, property_name_)) {
        LOG_ERROR("{} failed: cannot clear property override '{}' on target '{}' in scene instance '{}'.",
                  GetName(),
                  property_name_,
                  target_path_,
                  instance_root->GetName());
        if (initial_capture) {
            previous_override_.reset();
            undo_state_.reset();
            after_undo_state_.reset();
        }
        return false;
    }
    if (Node* target_node = instance_root->ResolveOwnedOverrideTarget(target_path_); target_node != nullptr) {
        if (initial_capture) {
            after_undo_state_ = target_node->CapturePropertyUndoState(property_name_);
        } else if (after_undo_state_) {
            target_node->RestorePropertyUndoState(property_name_, *after_undo_state_);
        }
    }
    return true;
}

bool ClearPropertyOverrideCommand::Undo() {
    Node* instance_root = ResolveNode(instance_id_, GetName(), "scene instance");
    if (instance_root == nullptr || !previous_override_.has_value()) {
        return false;
    }

    if (!instance_root->RestorePropertyOverrideRecord(*previous_override_)) {
        LOG_ERROR("{} undo failed: cannot restore property override '{}' on target '{}' in scene instance '{}'.",
                  GetName(),
                  property_name_,
                  target_path_,
                  instance_root->GetName());
        return false;
    }
    if (undo_state_) {
        if (Node* target_node = instance_root->ResolveOwnedOverrideTarget(target_path_); target_node != nullptr) {
            target_node->RestorePropertyUndoState(property_name_, *undo_state_);
        }
    }
    return true;
}

std::string ClearPropertyOverrideCommand::GetName() const {
    return "Revert Property Override";
}

RebindPropertyOverrideCommand::RebindPropertyOverrideCommand(
        ObjectID instance_id,
        NodePath old_target_path,
        std::string old_property_name,
        NodePath new_target_path,
        std::string new_property_name)
    : instance_id_(instance_id),
      old_target_path_(std::move(old_target_path)),
      old_property_name_(std::move(old_property_name)),
      new_target_path_(std::move(new_target_path)),
      new_property_name_(std::move(new_property_name)) {
}

RebindPropertyOverrideCommand::~RebindPropertyOverrideCommand() = default;

bool RebindPropertyOverrideCommand::Do() {
    Node* instance_root = ResolveNode(instance_id_, GetName(), "scene instance");
    if (instance_root == nullptr ||
        !instance_root->GetSceneInstance().IsValid() ||
        old_property_name_.empty() ||
        new_property_name_.empty()) {
        return false;
    }

    if (Node::IsInheritedSceneInstanceNode(instance_root)) {
        LOG_ERROR("{} failed: inherited scene instance '{}' does not own overrides.", GetName(), instance_root->GetName());
        return false;
    }

    NodePath normalized_old;
    NodePath normalized_new;
    if (!PackedScene::NormalizeOverrideTarget(old_target_path_, &normalized_old) ||
        !PackedScene::NormalizeOverrideTarget(new_target_path_, &normalized_new)) {
        LOG_ERROR("{} failed: invalid target path.", GetName());
        return false;
    }
    old_target_path_ = std::move(normalized_old);
    new_target_path_ = std::move(normalized_new);

    Node* new_target_node = instance_root->ResolveOwnedOverrideTarget(new_target_path_);
    if (new_target_node == nullptr) {
        LOG_ERROR("{} failed: destination target '{}' does not exist or is not owned by '{}'.",
                  GetName(),
                  new_target_path_,
                  instance_root->GetName());
        return false;
    }

    {
        std::string edit_error;
        if (!new_target_node->CanEditProperty(new_property_name_, &edit_error)) {
            LOG_ERROR("{} failed: {}", GetName(), edit_error);
            return false;
        }
    }

    const bool same_slot = (old_target_path_ == new_target_path_ && old_property_name_ == new_property_name_);
    const bool initial_capture = !previous_old_override_.has_value();

    PropertyOverride source_record;
    if (initial_capture) {
        if (!instance_root->TryGetPropertyOverrideRecord(old_target_path_, old_property_name_, &source_record)) {
            LOG_ERROR("{} failed: source override '{}.{}' not found.",
                      GetName(),
                      old_target_path_,
                      old_property_name_);
            return false;
        }
        if (same_slot && source_record.status == PropertyOverrideStatus::Applied) {
            return false;
        }
    } else {
        source_record = *previous_old_override_;
    }

    Variant resolved_value;
    std::string resolve_error;
    if (!PackedScene::ResolvePropertyOverrideValueForTarget(
                new_target_node,
                new_property_name_,
                source_record,
                &resolved_value,
                &resolve_error)) {
        LOG_ERROR("{} failed: {}", GetName(), resolve_error);
        return false;
    }

    Node* old_target_node = instance_root->ResolveOwnedOverrideTarget(old_target_path_);
    if (initial_capture) {
        previous_old_override_ = source_record;
        if (!same_slot) {
            PropertyOverride existing_new;
            if (instance_root->TryGetPropertyOverrideRecord(new_target_path_, new_property_name_, &existing_new)) {
                previous_new_override_ = std::move(existing_new);
            }
        }
        if (old_target_node != nullptr && old_target_node != new_target_node) {
            old_target_undo_state_ = old_target_node->CapturePropertyUndoState(old_property_name_);
        }
        new_target_undo_state_ = new_target_node->CapturePropertyUndoState(new_property_name_);
    }

    if (!instance_root->ClearPropertyOverride(old_target_path_, old_property_name_)) {
        LOG_ERROR("{} failed: cannot clear source override '{}.{}'.",
                  GetName(),
                  old_target_path_,
                  old_property_name_);
        if (initial_capture) {
            previous_old_override_.reset();
            previous_new_override_.reset();
            old_target_undo_state_.reset();
            new_target_undo_state_.reset();
        }
        return false;
    }

    if (!instance_root->SetPropertyOverride(new_target_path_, new_property_name_, resolved_value)) {
        LOG_ERROR("{} failed: destination '{}.{}' rejected override value.",
                  GetName(),
                  new_target_path_,
                  new_property_name_);
        // Atomic rollback to the exact pre-command state.
        if (!same_slot) {
            if (previous_new_override_.has_value()) {
                instance_root->RestorePropertyOverrideRecord(*previous_new_override_);
            } else {
                instance_root->ClearPropertyOverride(new_target_path_, new_property_name_);
            }
        }
        if (new_target_undo_state_) {
            new_target_node->RestorePropertyUndoState(new_property_name_, *new_target_undo_state_);
        }
        instance_root->RestorePropertyOverrideRecord(*previous_old_override_);
        if (old_target_undo_state_ && old_target_node != nullptr) {
            old_target_node->RestorePropertyUndoState(old_property_name_, *old_target_undo_state_);
        }
        if (initial_capture) {
            previous_old_override_.reset();
            previous_new_override_.reset();
            old_target_undo_state_.reset();
            new_target_undo_state_.reset();
            after_new_target_undo_state_.reset();
        }
        return false;
    }

    if (initial_capture) {
        after_new_target_undo_state_ = new_target_node->CapturePropertyUndoState(new_property_name_);
    } else if (after_new_target_undo_state_) {
        new_target_node->RestorePropertyUndoState(new_property_name_, *after_new_target_undo_state_);
    }
    return true;
}

bool RebindPropertyOverrideCommand::Undo() {
    Node* instance_root = ResolveNode(instance_id_, GetName(), "scene instance");
    if (instance_root == nullptr || !previous_old_override_.has_value()) {
        return false;
    }

    const bool same_slot = (old_target_path_ == new_target_path_ && old_property_name_ == new_property_name_);
    if (!same_slot) {
        if (previous_new_override_.has_value()) {
            if (!instance_root->RestorePropertyOverrideRecord(*previous_new_override_)) {
                return false;
            }
        } else if (!instance_root->ClearPropertyOverride(new_target_path_, new_property_name_)) {
            return false;
        }
    }

    if (new_target_undo_state_) {
        if (Node* new_target_node = instance_root->ResolveOwnedOverrideTarget(new_target_path_); new_target_node != nullptr) {
            new_target_node->RestorePropertyUndoState(new_property_name_, *new_target_undo_state_);
        }
    }

    if (!instance_root->RestorePropertyOverrideRecord(*previous_old_override_)) {
        return false;
    }
    if (old_target_undo_state_) {
        if (Node* old_target_node = instance_root->ResolveOwnedOverrideTarget(old_target_path_); old_target_node != nullptr) {
            old_target_node->RestorePropertyUndoState(old_property_name_, *old_target_undo_state_);
        }
    }
    return true;
}

std::string RebindPropertyOverrideCommand::GetName() const {
    return "Rebind Property Override";
}

namespace {

bool IsValidAttachmentExactName(const std::string& name) {
    if (name.empty()) {
        return false;
    }
    for (const char ch : name) {
        if (ch == '.' || ch == ':' || ch == '/' || ch == '\\' || ch == ' ') {
            return false;
        }
    }
    return true;
}

} // namespace

DeleteUnresolvedAttachmentCommand::DeleteUnresolvedAttachmentCommand(
        ObjectID instance_id,
        std::uint64_t attachment_id)
    : instance_id_(instance_id),
      attachment_id_(attachment_id) {
}

bool DeleteUnresolvedAttachmentCommand::Do() {
    Node* instance_root = ResolveNode(instance_id_, GetName(), "scene instance");
    if (instance_root == nullptr || !instance_root->GetSceneInstance().IsValid() || attachment_id_ == 0) {
        return false;
    }
    if (Node::IsInheritedSceneInstanceNode(instance_root)) {
        const Node* owner = Node::FindOwningSceneInstance(instance_root);
        LOG_ERROR("{} failed: inherited scene instance '{}' does not own unresolved attachments (owned by '{}').",
                  GetName(),
                  instance_root->GetName(),
                  owner != nullptr ? owner->GetName() : std::string());
        return false;
    }

    UnresolvedInstanceAttachment removed;
    std::size_t index = 0;
    if (!instance_root->RemoveUnresolvedInstanceAttachment(attachment_id_, &removed, &index)) {
        LOG_ERROR("{} failed: unresolved attachment id {} not found on scene instance '{}'.",
                  GetName(),
                  attachment_id_,
                  instance_root->GetName());
        return false;
    }
    removed_attachment_ = std::move(removed);
    removed_index_ = index;
    return true;
}

bool DeleteUnresolvedAttachmentCommand::Undo() {
    Node* instance_root = ResolveNode(instance_id_, GetName(), "scene instance");
    if (instance_root == nullptr ||
        !instance_root->GetSceneInstance().IsValid() ||
        !removed_attachment_.has_value()) {
        return false;
    }
    if (Node::IsInheritedSceneInstanceNode(instance_root)) {
        LOG_ERROR("{} undo failed: inherited scene instance '{}' does not own unresolved attachments.",
                  GetName(),
                  instance_root->GetName());
        return false;
    }
    if (!instance_root->InsertUnresolvedInstanceAttachment(removed_index_, *removed_attachment_)) {
        LOG_ERROR("{} undo failed: cannot restore unresolved attachment id {} on '{}'.",
                  GetName(),
                  removed_attachment_->id,
                  instance_root->GetName());
        return false;
    }
    return true;
}

std::string DeleteUnresolvedAttachmentCommand::GetName() const {
    return "Delete Unresolved Attachment";
}

void DeleteUnresolvedAttachmentCommand::CollectReferencedPackedScenes(
        std::vector<Ref<PackedScene>>* out_scenes) const {
    if (out_scenes != nullptr &&
        removed_attachment_.has_value() &&
        removed_attachment_->subtree.IsValid()) {
        out_scenes->push_back(removed_attachment_->subtree);
    }
}

ReattachUnresolvedAttachmentCommand::ReattachUnresolvedAttachmentCommand(
        ObjectID instance_id,
        std::uint64_t attachment_id,
        std::string raw_parent_subpath,
        std::string target_name,
        std::shared_ptr<SceneCommandNodeResult> result)
    : instance_id_(instance_id),
      attachment_id_(attachment_id),
      raw_parent_subpath_(std::move(raw_parent_subpath)),
      target_name_(std::move(target_name)),
      result_(std::move(result)) {
}

ReattachUnresolvedAttachmentCommand::ReattachUnresolvedAttachmentCommand(
        ObjectID instance_id,
        std::uint64_t attachment_id,
        NodePath new_parent_subpath,
        std::string target_name,
        std::shared_ptr<SceneCommandNodeResult> result)
    : instance_id_(instance_id),
      attachment_id_(attachment_id),
      new_parent_subpath_(std::move(new_parent_subpath)),
      target_name_(std::move(target_name)),
      result_(std::move(result)) {
}

bool ReattachUnresolvedAttachmentCommand::Do() {
    Node* instance_root = ResolveNode(instance_id_, GetName(), "scene instance");
    if (instance_root == nullptr || !instance_root->GetSceneInstance().IsValid() || attachment_id_ == 0) {
        return false;
    }
    if (Node::IsInheritedSceneInstanceNode(instance_root)) {
        const Node* owner = Node::FindOwningSceneInstance(instance_root);
        LOG_ERROR("{} failed: inherited scene instance '{}' does not own unresolved attachments (owned by '{}').",
                  GetName(),
                  instance_root->GetName(),
                  owner != nullptr ? owner->GetName() : std::string());
        return false;
    }

    if (!reattached_node_id_.IsValid()) {
        NodePath normalized_subpath;
        const bool valid_subpath = raw_parent_subpath_.has_value()
                ? PackedScene::NormalizeLocalAttachmentParentSubpath(*raw_parent_subpath_, &normalized_subpath)
                : PackedScene::NormalizeLocalAttachmentParentSubpath(new_parent_subpath_, &normalized_subpath);
        if (!valid_subpath) {
            LOG_ERROR("{} failed: invalid target parent_subpath '{}'.",
                      GetName(),
                      raw_parent_subpath_.has_value()
                              ? *raw_parent_subpath_
                              : static_cast<std::string>(new_parent_subpath_));
            return false;
        }

        UnresolvedInstanceAttachment record;
        if (!instance_root->TryGetUnresolvedInstanceAttachment(attachment_id_, &record) ||
            !record.subtree.IsValid()) {
            LOG_ERROR("{} failed: unresolved attachment id {} not found or missing subtree on '{}'.",
                      GetName(),
                      attachment_id_,
                      instance_root->GetName());
            return false;
        }

        Node* attach_parent = instance_root->ResolveOwnedOverrideTarget(normalized_subpath);
        if (attach_parent == nullptr) {
            LOG_ERROR("{} failed: destination mount path '{}' does not exist or is not owned by '{}'.",
                      GetName(),
                      normalized_subpath,
                      instance_root->GetName());
            return false;
        }

        const std::string effective_name = target_name_.empty()
                ? Node::NormalizeSerializedNodeName(record.node_name)
                : target_name_;
        if (!IsValidAttachmentExactName(effective_name)) {
            LOG_ERROR("{} failed: invalid target node name '{}'.", GetName(), effective_name);
            return false;
        }
        if (!attach_parent->IsChildNameAvailable(nullptr, effective_name)) {
            LOG_ERROR("{} failed: mount target '{}' already has a child named '{}'.",
                      GetName(),
                      normalized_subpath,
                      effective_name);
            return false;
        }

        std::vector<Node*> pending_instantiated;
        Node* root_node = record.subtree->InstantiateDeferred(&pending_instantiated);
        if (root_node == nullptr) {
            LOG_ERROR("{} failed: could not instantiate unresolved attachment subtree '{}'.",
                      GetName(),
                      record.node_name);
            return false;
        }

        auto cleanup_new_root = [&]() {
            if (root_node != nullptr) {
                Object::Delete(root_node);
                root_node = nullptr;
            }
        };

        if (root_node->IsInheritedFromSceneInstance() ||
            root_node == attach_parent ||
            root_node->GetParent() != nullptr ||
            root_node->IsAncestorOf(attach_parent)) {
            LOG_ERROR("{} failed: instantiated attachment root '{}' cannot be mounted under '{}'.",
                      GetName(),
                      root_node->GetName(),
                      attach_parent->GetName());
            cleanup_new_root();
            return false;
        }

        {
            std::string edit_error;
            if (!attach_parent->CanEditChildren(root_node, &edit_error)) {
                LOG_ERROR("{} failed: {}", GetName(), edit_error);
                cleanup_new_root();
                return false;
            }
        }

        UnresolvedInstanceAttachment removed_record;
        std::size_t removed_idx = 0;
        if (!instance_root->RemoveUnresolvedInstanceAttachment(attachment_id_, &removed_record, &removed_idx)) {
            cleanup_new_root();
            return false;
        }

        if (!attach_parent->AttachChild(root_node, false, effective_name) ||
            root_node->GetParent() != attach_parent) {
            instance_root->InsertUnresolvedInstanceAttachment(removed_idx, std::move(removed_record));
            cleanup_new_root();
            return false;
        }

        new_parent_subpath_ = std::move(normalized_subpath);
        raw_parent_subpath_.reset();
        removed_attachment_ = std::move(removed_record);
        removed_index_ = removed_idx;
        reattached_node_id_ = root_node->GetInstanceId();
        if (result_ != nullptr) {
            result_->node_id = reattached_node_id_;
        }
        attached_parent_id_ = attach_parent->GetInstanceId();
        attached_name_ = root_node->GetName();
        attached_index_ = static_cast<std::size_t>(root_node->GetIndex());
        detached_owner_.reset();

        PackedScene::DispatchSceneInstantiated(pending_instantiated);
        return true;
    }

    // Redo path: resurrect the exact same ObjectID without re-firing OnSceneInstantiated().
    Node* attach_parent = instance_root->ResolveOwnedOverrideTarget(new_parent_subpath_);
    if (attach_parent == nullptr || attach_parent->GetInstanceId() != attached_parent_id_) {
        LOG_ERROR("{} redo failed: mount target '{}' is no longer available on '{}'.",
                  GetName(),
                  new_parent_subpath_,
                  instance_root->GetName());
        return false;
    }
    if (!instance_root->TryGetUnresolvedInstanceAttachment(attachment_id_, nullptr)) {
        LOG_ERROR("{} redo failed: unresolved attachment id {} is missing on '{}'.",
                  GetName(),
                  attachment_id_,
                  instance_root->GetName());
        return false;
    }
    Node* reattached_node = ResolveNode(reattached_node_id_, GetName(), "reattached child", true);
    if (reattached_node == nullptr ||
        reattached_node->GetParent() != nullptr ||
        !reattached_node->IsDeletedInUndo() ||
        !detached_owner_ ||
        reattached_node->IsInheritedFromSceneInstance()) {
        LOG_ERROR("{} redo failed: reattached node is no longer held by undo history.", GetName());
        return false;
    }
    if (reattached_node == attach_parent || reattached_node->IsAncestorOf(attach_parent)) {
        LOG_ERROR("{} redo failed: reattaching '{}' under '{}' would form a cycle.",
                  GetName(),
                  reattached_node->GetName(),
                  attach_parent->GetName());
        return false;
    }
    {
        std::string edit_error;
        if (!attach_parent->CanEditChildren(reattached_node, &edit_error)) {
            LOG_ERROR("{} redo failed: {}", GetName(), edit_error);
            return false;
        }
    }
    if (!attach_parent->IsChildNameAvailable(reattached_node, attached_name_)) {
        LOG_ERROR("{} redo failed: mount target '{}' already has a child named '{}'.",
                  GetName(),
                  new_parent_subpath_,
                  attached_name_);
        return false;
    }

    UnresolvedInstanceAttachment removed_record;
    std::size_t removed_idx = 0;
    if (!instance_root->RemoveUnresolvedInstanceAttachment(attachment_id_, &removed_record, &removed_idx)) {
        return false;
    }

    reattached_node->SetDeletedInUndo(false);
    if (!attach_parent->AttachChild(reattached_node, false, attached_name_) ||
        reattached_node->GetParent() != attach_parent) {
        reattached_node->SetDeletedInUndo(true);
        instance_root->InsertUnresolvedInstanceAttachment(removed_idx, std::move(removed_record));
        return false;
    }
    if (attach_parent->GetChildCount() > 0) {
        const std::size_t clamped_index = std::min(attached_index_, attach_parent->GetChildCount() - 1);
        attach_parent->MoveChild(reattached_node, static_cast<int>(clamped_index));
    }
    removed_attachment_ = std::move(removed_record);
    removed_index_ = removed_idx;
    detached_owner_.reset();
    if (result_ != nullptr) {
        result_->node_id = reattached_node_id_;
    }
    return true;
}

bool ReattachUnresolvedAttachmentCommand::Undo() {
    Node* instance_root = ResolveNode(instance_id_, GetName(), "scene instance");
    Node* attach_parent = ResolveNode(attached_parent_id_, GetName(), "mount parent");
    Node* reattached_node = ResolveNode(reattached_node_id_, GetName(), "reattached child");
    if (instance_root == nullptr ||
        attach_parent == nullptr ||
        reattached_node == nullptr ||
        !instance_root->GetSceneInstance().IsValid() ||
        !removed_attachment_.has_value()) {
        return false;
    }
    if (Node::IsInheritedSceneInstanceNode(instance_root) ||
        Node::IsInheritedSceneInstanceNode(reattached_node)) {
        LOG_ERROR("{} undo failed: invalid scene instance ownership on '{}'.",
                  GetName(),
                  reattached_node->GetName());
        return false;
    }
    if (reattached_node->GetParent() != attach_parent) {
        LOG_ERROR("{} undo failed: node '{}' is no longer parented to '{}'.",
                  GetName(),
                  reattached_node->GetName(),
                  attach_parent->GetName());
        return false;
    }
    if (instance_root->TryGetUnresolvedInstanceAttachment(removed_attachment_->id, nullptr)) {
        LOG_ERROR("{} undo failed: unresolved attachment id {} already exists on '{}'.",
                  GetName(),
                  removed_attachment_->id,
                  instance_root->GetName());
        return false;
    }
    {
        std::string edit_error;
        if (!attach_parent->CanEditChildren(reattached_node, &edit_error)) {
            LOG_ERROR("{} undo failed: {}", GetName(), edit_error);
            return false;
        }
    }

    attached_index_ = static_cast<std::size_t>(reattached_node->GetIndex());
    attach_parent->RemoveChild(reattached_node);
    detached_owner_ = reattached_node->RetainWhileDetached();
    reattached_node->SetDeletedInUndo(true);

    if (!instance_root->InsertUnresolvedInstanceAttachment(removed_index_, *removed_attachment_)) {
        reattached_node->SetDeletedInUndo(false);
        attach_parent->AttachChild(reattached_node, false, attached_name_);
        if (attach_parent->GetChildCount() > 0) {
            const std::size_t clamped_index = std::min(attached_index_, attach_parent->GetChildCount() - 1);
            attach_parent->MoveChild(reattached_node, static_cast<int>(clamped_index));
        }
        detached_owner_.reset();
        return false;
    }
    return true;
}

std::string ReattachUnresolvedAttachmentCommand::GetName() const {
    return "Reattach Unresolved Attachment";
}

ObjectID ReattachUnresolvedAttachmentCommand::GetReattachedNodeId() const {
    return reattached_node_id_;
}

void ReattachUnresolvedAttachmentCommand::CollectReferencedPackedScenes(
        std::vector<Ref<PackedScene>>* out_scenes) const {
    if (out_scenes == nullptr) {
        return;
    }
    if (removed_attachment_.has_value() && removed_attachment_->subtree.IsValid()) {
        out_scenes->push_back(removed_attachment_->subtree);
    }
    if (detached_owner_ != nullptr) {
        if (auto* detached = Object::PointerCastTo<Node>(ObjectDB::GetInstance(reattached_node_id_))) {
            CollectPackedScenesInNodeTree(detached, out_scenes);
        }
    }
}

AddChildNodeCommand::AddChildNodeCommand(ObjectID parent_id, ObjectID child_id, bool force_readable_name)
    : parent_id_(parent_id),
      child_id_(child_id),
      force_readable_name_(force_readable_name) {
}

bool AddChildNodeCommand::Do() {
    Node* parent = ResolveNode(parent_id_, GetName(), "parent");
    Node* child = ResolveNode(child_id_, GetName(), "child");
    if (parent == nullptr || child == nullptr) {
        return false;
    }
    if (child == parent) {
        LOG_ERROR("{} failed: cannot add node '{}' as a child of itself.",
                  GetName(),
                  child->GetName());
        return false;
    }
    if (child->IsInheritedFromSceneInstance()) {
        LOG_ERROR("{} failed: cannot attach inherited scene-instance node '{}' as a new child.",
                  GetName(),
                  child->GetName());
        return false;
    }
    {
        std::string edit_error;
        if (!parent->CanEditChildren(child, &edit_error)) {
            LOG_ERROR("{} failed: {}", GetName(), edit_error);
            return false;
        }
    }
    if (child->GetParent() != nullptr) {
        LOG_ERROR("{} failed: child '{}' already has parent '{}'.",
                  GetName(),
                  child->GetName(),
                  child->GetParent()->GetName());
        return false;
    }
    if (child->IsAncestorOf(parent)) {
        LOG_ERROR("{} failed: cannot add ancestor '{}' as child of '{}'.",
                  GetName(),
                  child->GetName(),
                  parent->GetName());
        return false;
    }
    if (!captured_initial_state_) {
        return_to_caller_on_rollback_ = child->IsDetachedOwnedByCaller();
        initial_detached_name_ = child->GetName();
        if (!parent->AttachChild(child, force_readable_name_, {}) || child->GetParent() != parent) {
            return false;
        }
        attached_name_ = child->GetName();
        target_index_ = static_cast<std::size_t>(child->GetIndex());
        captured_initial_state_ = true;
    } else {
        if (!parent->AttachChild(child, false, attached_name_) || child->GetParent() != parent) {
            return false;
        }
        if (target_index_.has_value() && parent->GetChildCount() > 0) {
            const std::size_t clamped_index = std::min(*target_index_, parent->GetChildCount() - 1);
            parent->MoveChild(child, static_cast<int>(clamped_index));
        }
    }
    detached_owner_.reset();
    return true;
}

Node* AddChildNodeCommand::DetachChild() {
    Node* parent = ResolveNode(parent_id_, GetName(), "parent");
    Node* child = ResolveNode(child_id_, GetName(), "child");
    if (parent == nullptr || child == nullptr) {
        return nullptr;
    }
    if (child->GetParent() != parent) {
        LOG_ERROR("{} undo failed: child '{}' is no longer parented to '{}'.",
                  GetName(),
                  child->GetName(),
                  parent->GetName());
        return nullptr;
    }
    if (Node::IsInheritedSceneInstanceNode(child)) {
        const Node* owner = Node::FindOwningSceneInstance(child);
        LOG_ERROR("{} undo failed: cannot detach inherited child '{}' inside scene instance '{}'.",
                  GetName(),
                  child->GetName(),
                  owner != nullptr ? owner->GetName() : std::string());
        return nullptr;
    }
    {
        std::string edit_error;
        if (!parent->CanEditChildren(child, &edit_error)) {
            LOG_ERROR("{} undo failed: {}", GetName(), edit_error);
            return nullptr;
        }
    }
    target_index_ = static_cast<std::size_t>(child->GetIndex());
    parent->RemoveChild(child);
    return child;
}

bool AddChildNodeCommand::Undo() {
    Node* child = DetachChild();
    if (child == nullptr) {
        return false;
    }
    detached_owner_ = child->RetainWhileDetached();
    return true;
}

bool AddChildNodeCommand::Rollback() {
    if (!return_to_caller_on_rollback_) {
        return Undo();
    }
    Node* child = DetachChild();
    if (child == nullptr) {
        return false;
    }
    child->RestoreExactName(initial_detached_name_);
    return true;
}

std::string AddChildNodeCommand::GetName() const {
    return "Add Child Node";
}

void AddChildNodeCommand::CollectReferencedPackedScenes(
        std::vector<Ref<PackedScene>>* out_scenes) const {
    if (out_scenes == nullptr || detached_owner_ == nullptr) {
        return;
    }
    if (auto* detached = Object::PointerCastTo<Node>(ObjectDB::GetInstance(child_id_))) {
        CollectPackedScenesInNodeTree(detached, out_scenes);
    }
}

RemoveChildNodeCommand::RemoveChildNodeCommand(ObjectID parent_id, ObjectID child_id, bool delete_child)
    : parent_id_(parent_id),
      child_id_(child_id),
      detached_child_id_(delete_child ? ObjectID() : child_id),
      delete_child_(delete_child) {
}

bool RemoveChildNodeCommand::Do() {
    Node* parent = ResolveNode(parent_id_, GetName(), "parent");
    Node* child = ResolveNode(delete_child_ ? child_id_ : detached_child_id_, GetName(), "child");
    if (parent == nullptr || child == nullptr) {
        return false;
    }
    if (child->GetParent() != parent) {
        LOG_ERROR("{} failed: child '{}' is not parented to '{}'.",
                  GetName(),
                  child->GetName(),
                  parent->GetName());
        return false;
    }
    if (Node::IsInheritedSceneInstanceNode(child)) {
        const Node* owner = Node::FindOwningSceneInstance(child);
        LOG_ERROR("{} failed: cannot remove inherited child '{}' inside scene instance '{}'.",
                  GetName(),
                  child->GetName(),
                  owner != nullptr ? owner->GetName() : std::string());
        return false;
    }
    {
        std::string edit_error;
        if (!parent->CanEditChildren(child, &edit_error)) {
            LOG_ERROR("{} failed: {}", GetName(), edit_error);
            return false;
        }
    }

    original_index_ = static_cast<std::size_t>(child->GetIndex());
    original_name_ = child->GetName();
    captured_original_state_ = true;

    if (delete_child_) {
        // RemoveChild hands ownership back to caller; RetainWhileDetached AFTER RemoveChild
        // transfers ownership to this command so clearing/evicting undo history frees the subtree.
        parent->RemoveChild(child);
        detached_owner_ = child->RetainWhileDetached();
        child->SetDeletedInUndo(true);
    } else {
        // Keep this instance available for Undo even if a later add leaves the history.
        // Acquire the token before RemoveChild hands ownership to the caller.
        detached_owner_ = child->RetainWhileDetached();
        parent->RemoveChild(child);
        detached_child_id_ = child->GetInstanceId();
    }
    return true;
}

bool RemoveChildNodeCommand::Undo() {
    Node* parent = ResolveNode(parent_id_, GetName(), "parent");
    if (parent == nullptr || !captured_original_state_) {
        return false;
    }

    Node* child = ResolveNode(delete_child_ ? child_id_ : detached_child_id_,
                              GetName(),
                              "child",
                              delete_child_);
    if (child == nullptr || child->GetParent() != nullptr || child->IsInheritedFromSceneInstance()) {
        return false;
    }
    if (delete_child_ && (!child->IsDeletedInUndo() || !detached_owner_)) {
        LOG_ERROR("{} undo failed: deleted child '{}' is no longer owned by undo history.",
                  GetName(),
                  child->GetName());
        return false;
    }
    if (child == parent || child->IsAncestorOf(parent)) {
        LOG_ERROR("{} undo failed: restoring '{}' under '{}' would form a cycle.",
                  GetName(),
                  child->GetName(),
                  parent->GetName());
        return false;
    }
    {
        std::string edit_error;
        if (!parent->CanEditChildren(child, &edit_error)) {
            LOG_ERROR("{} undo failed: {}", GetName(), edit_error);
            return false;
        }
    }
    if (!parent->IsChildNameAvailable(child, original_name_)) {
        LOG_ERROR("{} undo failed: parent '{}' already has a child named '{}'.",
                  GetName(),
                  parent->GetName(),
                  original_name_);
        return false;
    }

    if (delete_child_) {
        child->SetDeletedInUndo(false);
    }
    if (!parent->AttachChild(child, false, original_name_) || child->GetParent() != parent) {
        if (delete_child_) {
            child->SetDeletedInUndo(true);
        }
        return false;
    }
    if (parent->GetChildCount() > 0) {
        const std::size_t clamped_index = std::min(original_index_, parent->GetChildCount() - 1);
        parent->MoveChild(child, static_cast<int>(clamped_index));
    }
    detached_owner_.reset();
    return true;
}

std::string RemoveChildNodeCommand::GetName() const {
    return delete_child_ ? "Delete Child Node" : "Detach Child Node";
}

void RemoveChildNodeCommand::CollectReferencedPackedScenes(
        std::vector<Ref<PackedScene>>* out_scenes) const {
    if (out_scenes == nullptr || detached_owner_ == nullptr) {
        return;
    }
    if (auto* detached = Object::PointerCastTo<Node>(ObjectDB::GetInstance(detached_child_id_))) {
        CollectPackedScenesInNodeTree(detached, out_scenes);
    }
}

AddPackedSceneChildCommand::AddPackedSceneChildCommand(ObjectID parent_id,
                                                       Ref<PackedScene> packed_scene,
                                                       bool force_readable_name,
                                                       bool mark_scene_instance,
                                                       std::shared_ptr<SceneCommandNodeResult> result)
    : parent_id_(parent_id),
      packed_scene_(std::move(packed_scene)),
      force_readable_name_(force_readable_name),
      mark_scene_instance_(mark_scene_instance),
      result_(std::move(result)) {
}

bool AddPackedSceneChildCommand::Do() {
    Node* parent = ResolveNode(parent_id_, GetName(), "parent");
    if (parent == nullptr || !packed_scene_.IsValid()) {
        return false;
    }
    Node* child = nullptr;
    bool instantiated_now = false;
    std::vector<Node*> pending_instantiated;
    if (child_id_.IsValid()) {
        child = ResolveNode(child_id_, GetName(), "child");
    } else {
        child = packed_scene_->InstantiateDeferred(&pending_instantiated);
        if (child == nullptr) {
            LOG_ERROR("{} failed: cannot instantiate packed scene child.", GetName());
            return false;
        }
        instantiated_now = true;
        if (mark_scene_instance_) {
            child->SetSceneInstance(packed_scene_);
        }
    }

    auto cleanup_new_child = [&]() {
        if (instantiated_now && child != nullptr) {
            Object::Delete(child);
            child = nullptr;
        }
    };

    if (child == nullptr || child == parent || child->GetParent() != nullptr ||
        child->IsAncestorOf(parent) || child->IsInheritedFromSceneInstance()) {
        LOG_ERROR("{} failed: child is unavailable, already parented, or forms a cycle.", GetName());
        cleanup_new_child();
        return false;
    }

    {
        std::string edit_error;
        if (!parent->CanEditChildren(child, &edit_error)) {
            LOG_ERROR("{} failed: {}", GetName(), edit_error);
            cleanup_new_child();
            return false;
        }
    }

    if (instantiated_now) {
        if (!parent->AttachChild(child, force_readable_name_, {}) || child->GetParent() != parent) {
            cleanup_new_child();
            return false;
        }
        child_id_ = child->GetInstanceId();
        attached_name_ = child->GetName();
        target_index_ = static_cast<std::size_t>(child->GetIndex());
        if (result_ != nullptr) {
            result_->node_id = child_id_;
        }
        PackedScene::DispatchSceneInstantiated(pending_instantiated);
    } else {
        if (!parent->AttachChild(child, false, attached_name_) || child->GetParent() != parent) {
            return false;
        }
        if (target_index_.has_value() && parent->GetChildCount() > 0) {
            const std::size_t clamped_index = std::min(*target_index_, parent->GetChildCount() - 1);
            parent->MoveChild(child, static_cast<int>(clamped_index));
        }
        if (result_ != nullptr) {
            result_->node_id = child_id_;
        }
    }
    detached_owner_.reset();
    return true;
}

bool AddPackedSceneChildCommand::Undo() {
    Node* parent = ResolveNode(parent_id_, GetName(), "parent");
    Node* child = ResolveNode(child_id_, GetName(), "child");
    if (parent == nullptr || child == nullptr || child->GetParent() != parent) {
        return false;
    }
    if (Node::IsInheritedSceneInstanceNode(child)) {
        const Node* owner = Node::FindOwningSceneInstance(child);
        LOG_ERROR("{} undo failed: cannot detach inherited child '{}' inside scene instance '{}'.",
                  GetName(),
                  child->GetName(),
                  owner != nullptr ? owner->GetName() : std::string());
        return false;
    }
    {
        std::string edit_error;
        if (!parent->CanEditChildren(child, &edit_error)) {
            LOG_ERROR("{} undo failed: {}", GetName(), edit_error);
            return false;
        }
    }
    target_index_ = static_cast<std::size_t>(child->GetIndex());
    parent->RemoveChild(child);
    detached_owner_ = child->RetainWhileDetached();
    return true;
}

std::string AddPackedSceneChildCommand::GetName() const {
    return "Add Packed Scene Child";
}

ObjectID AddPackedSceneChildCommand::GetChildId() const {
    return child_id_;
}

void AddPackedSceneChildCommand::CollectReferencedPackedScenes(
        std::vector<Ref<PackedScene>>* out_scenes) const {
    if (out_scenes == nullptr) {
        return;
    }
    if (packed_scene_.IsValid()) {
        out_scenes->push_back(packed_scene_);
    }
    if (detached_owner_ != nullptr) {
        if (auto* detached = Object::PointerCastTo<Node>(ObjectDB::GetInstance(child_id_))) {
            CollectPackedScenesInNodeTree(detached, out_scenes);
        }
    }
}

namespace {

std::size_t CountLocalChildrenInSceneInstance(const Node* node, const Node* instance_root) {
    if (node == nullptr || instance_root == nullptr) {
        return 0;
    }
    std::size_t count = 0;
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        const Node* child = node->GetChild(static_cast<int>(i));
        if (child == nullptr) {
            continue;
        }
        if (!child->IsInheritedFromSceneInstance()) {
            ++count;
            continue;
        }
        count += CountLocalChildrenInSceneInstance(child, instance_root);
    }
    return count;
}

bool IsRootTransformOverrideProperty(const PropertyOverride& entry) {
    if (static_cast<std::string>(entry.target) != ".") {
        return false;
    }
    for (const char* prop : kTransformOverrideProperties) {
        if (entry.property == prop) {
            return true;
        }
    }
    return false;
}

} // namespace

ReplaceSceneInstanceCommand::ReplaceSceneInstanceCommand(
        ObjectID old_instance_id,
        Ref<PackedScene> new_packed_scene,
        bool preserve_root_transform,
        bool preserve_compatible_overrides,
        std::shared_ptr<ReplaceSceneInstanceReport> report)
    : old_instance_id_(old_instance_id),
      new_packed_scene_(std::move(new_packed_scene)),
      preserve_root_transform_(preserve_root_transform),
      preserve_compatible_overrides_(preserve_compatible_overrides),
      report_(std::move(report)) {
}

bool ReplaceSceneInstanceCommand::Do() {
    if (!new_packed_scene_.IsValid()) {
        LOG_ERROR("{} failed: replacement PackedScene is invalid.", GetName());
        return false;
    }

    Node* old_node = ResolveNode(old_instance_id_, GetName(), "old instance");
    if (old_node == nullptr) {
        return false;
    }
    Node* parent = captured_original_state_
            ? ResolveNode(parent_id_, GetName(), "parent")
            : old_node->GetParent();
    if (parent == nullptr || old_node->GetParent() != parent) {
        LOG_ERROR("{} failed: target instance '{}' has no valid parent.", GetName(), old_node->GetName());
        return false;
    }
    if (!old_node->GetSceneInstance().IsValid() || Node::IsInheritedSceneInstanceNode(old_node)) {
        LOG_ERROR("{} failed: '{}' is not an editable outermost scene instance root.",
                  GetName(),
                  old_node->GetName());
        return false;
    }
    {
        std::string edit_error;
        if (!parent->CanEditChildren(old_node, &edit_error)) {
            LOG_ERROR("{} failed: {}", GetName(), edit_error);
            return false;
        }
    }

    Node* new_node = nullptr;
    bool instantiated_now = false;
    std::vector<Node*> pending_instantiated;
    if (new_node_id_.IsValid()) {
        new_node = ResolveNode(new_node_id_, GetName(), "replacement instance", true);
        if (new_node == nullptr || new_node->GetParent() != nullptr || !detached_new_owner_) {
            LOG_ERROR("{} redo failed: replacement instance is no longer owned by undo history.", GetName());
            return false;
        }
    } else {
        new_node = new_packed_scene_->InstantiateDeferred(&pending_instantiated);
        if (new_node == nullptr) {
            LOG_ERROR("{} failed: cannot instantiate replacement packed scene.", GetName());
            return false;
        }
        instantiated_now = true;
        new_node->SetSceneInstance(new_packed_scene_);
    }

    auto cleanup_new_node = [&]() {
        if (instantiated_now && new_node != nullptr) {
            Object::Delete(new_node);
            new_node = nullptr;
        }
    };

    if (new_node == parent || new_node->IsAncestorOf(parent) || new_node->IsInheritedFromSceneInstance()) {
        LOG_ERROR("{} failed: replacement instance cannot be attached to '{}'.", GetName(), parent->GetName());
        cleanup_new_node();
        return false;
    }
    {
        std::string edit_error;
        if (!parent->CanEditChildren(new_node, &edit_error)) {
            LOG_ERROR("{} failed: {}", GetName(), edit_error);
            cleanup_new_node();
            return false;
        }
    }

    if (!captured_original_state_) {
        parent_id_ = parent->GetInstanceId();
        original_index_ = static_cast<std::size_t>(old_node->GetIndex());
        original_name_ = old_node->GetName();
        captured_original_state_ = true;
    }

    ReplaceSceneInstanceReport local_report;
    local_report.old_node_id = old_instance_id_;
    local_report.old_scene_path = old_node->GetSceneInstance()->GetPath();
    local_report.new_scene_path = new_packed_scene_->GetPath();
    local_report.detached_local_child_count = CountLocalChildrenInSceneInstance(old_node, old_node);

    if (instantiated_now) {
        if (preserve_root_transform_) {
            auto* old_3d = Object::PointerCastTo<Node3D>(old_node);
            auto* new_3d = Object::PointerCastTo<Node3D>(new_node);
            if (old_3d != nullptr && new_3d != nullptr) {
                const std::array<Vector3, 3> old_components = ReadNode3DLocalTransformComponents(old_3d);
                const std::array<Vector3, 3> new_components = ReadNode3DLocalTransformComponents(new_3d);
                for (std::size_t i = 0; i < kTransformOverrideProperties.size(); ++i) {
                    if ((old_components[i] - new_components[i]).norm() >
                        TransformOverrideDeltaEpsilon(i, true)) {
                        if (new_node->SetPropertyOverride(
                                    NodePath("."),
                                    kTransformOverrideProperties[i],
                                    Variant(old_components[i]))) {
                            ++local_report.preserved_override_count;
                        }
                    }
                }
            }
        }

        if (preserve_compatible_overrides_) {
            for (const PropertyOverride& entry : old_node->GetPropertyOverrides()) {
                if (preserve_root_transform_ && IsRootTransformOverrideProperty(entry)) {
                    continue;
                }
                if (entry.status != PropertyOverrideStatus::Applied) {
                    local_report.dropped_incompatible_overrides.push_back(
                            static_cast<std::string>(entry.target) + ":" + entry.property);
                    continue;
                }
                Node* target_in_new = new_node->GetNodeOrNull(entry.target);
                Variant resolved_value;
                if (target_in_new != nullptr &&
                    PackedScene::ResolvePropertyOverrideValueForTarget(
                            target_in_new, entry.property, entry, &resolved_value, nullptr) &&
                    new_node->SetPropertyOverride(entry.target, entry.property, resolved_value)) {
                    ++local_report.preserved_override_count;
                } else {
                    local_report.dropped_incompatible_overrides.push_back(
                            static_cast<std::string>(entry.target) + ":" + entry.property);
                }
            }
        } else {
            for (const PropertyOverride& entry : old_node->GetPropertyOverrides()) {
                if (preserve_root_transform_ && IsRootTransformOverrideProperty(entry)) {
                    continue;
                }
                local_report.dropped_incompatible_overrides.push_back(
                        static_cast<std::string>(entry.target) + ":" + entry.property);
            }
        }
    }

    // Detach old instance first so the replacement can cleanly take its slot & readable name.
    parent->RemoveChild(old_node);
    detached_old_owner_ = old_node->RetainWhileDetached();
    old_node->SetDeletedInUndo(true);

    bool attached = false;
    if (instantiated_now) {
        attached = parent->AttachChild(new_node, /*force_readable_name=*/true, {}) &&
                   new_node->GetParent() == parent;
    } else {
        new_node->SetDeletedInUndo(false);
        attached = parent->AttachChild(new_node, false, new_attached_name_) &&
                   new_node->GetParent() == parent;
        if (!attached) {
            new_node->SetDeletedInUndo(true);
        }
    }

    if (!attached) {
        old_node->SetDeletedInUndo(false);
        if (parent->AttachChild(old_node, false, original_name_) && old_node->GetParent() == parent &&
            parent->GetChildCount() > 0) {
            const std::size_t clamped = std::min(original_index_, parent->GetChildCount() - 1);
            parent->MoveChild(old_node, static_cast<int>(clamped));
        }
        detached_old_owner_.reset();
        cleanup_new_node();
        return false;
    }

    if (parent->GetChildCount() > 0) {
        const std::size_t clamped_index = std::min(original_index_, parent->GetChildCount() - 1);
        parent->MoveChild(new_node, static_cast<int>(clamped_index));
    }

    if (instantiated_now) {
        new_node_id_ = new_node->GetInstanceId();
        new_attached_name_ = new_node->GetName();
        PackedScene::DispatchSceneInstantiated(pending_instantiated);
    } else {
        detached_new_owner_.reset();
    }

    local_report.new_node_id = new_node_id_;
    if (report_ != nullptr) {
        *report_ = std::move(local_report);
    }
    return true;
}

bool ReplaceSceneInstanceCommand::Undo() {
    if (!captured_original_state_) {
        return false;
    }
    Node* parent = ResolveNode(parent_id_, GetName(), "parent");
    Node* new_node = ResolveNode(new_node_id_, GetName(), "replacement instance");
    Node* old_node = ResolveNode(old_instance_id_, GetName(), "old instance", true);
    if (parent == nullptr || new_node == nullptr || old_node == nullptr) {
        return false;
    }
    if (new_node->GetParent() != parent || old_node->GetParent() != nullptr ||
        !old_node->IsDeletedInUndo() || !detached_old_owner_) {
        LOG_ERROR("{} undo failed: instance ownership state is inconsistent.", GetName());
        return false;
    }
    {
        std::string edit_error;
        if (!parent->CanEditChildren(new_node, &edit_error) ||
            !parent->CanEditChildren(old_node, &edit_error)) {
            LOG_ERROR("{} undo failed: {}", GetName(), edit_error);
            return false;
        }
    }

    parent->RemoveChild(new_node);
    detached_new_owner_ = new_node->RetainWhileDetached();
    new_node->SetDeletedInUndo(true);

    old_node->SetDeletedInUndo(false);
    if (!parent->AttachChild(old_node, false, original_name_) || old_node->GetParent() != parent) {
        old_node->SetDeletedInUndo(true);
        new_node->SetDeletedInUndo(false);
        if (parent->AttachChild(new_node, false, new_attached_name_) && new_node->GetParent() == parent &&
            parent->GetChildCount() > 0) {
            const std::size_t clamped = std::min(original_index_, parent->GetChildCount() - 1);
            parent->MoveChild(new_node, static_cast<int>(clamped));
        }
        detached_new_owner_.reset();
        return false;
    }

    if (parent->GetChildCount() > 0) {
        const std::size_t clamped_index = std::min(original_index_, parent->GetChildCount() - 1);
        parent->MoveChild(old_node, static_cast<int>(clamped_index));
    }
    detached_old_owner_.reset();
    return true;
}

std::string ReplaceSceneInstanceCommand::GetName() const {
    return "Replace Scene Instance";
}

void ReplaceSceneInstanceCommand::CollectReferencedPackedScenes(
        std::vector<Ref<PackedScene>>* out_scenes) const {
    if (out_scenes == nullptr) {
        return;
    }
    if (new_packed_scene_.IsValid()) {
        out_scenes->push_back(new_packed_scene_);
    }
    if (detached_old_owner_ != nullptr) {
        if (auto* detached_old = Object::PointerCastTo<Node>(ObjectDB::GetInstance(old_instance_id_))) {
            CollectPackedScenesInNodeTree(detached_old, out_scenes);
        }
    }
    if (detached_new_owner_ != nullptr) {
        if (auto* detached_new = Object::PointerCastTo<Node>(ObjectDB::GetInstance(new_node_id_))) {
            CollectPackedScenesInNodeTree(detached_new, out_scenes);
        }
    }
}

ReplaceBranchWithSceneInstanceCommand::ReplaceBranchWithSceneInstanceCommand(
        ObjectID branch_root_id,
        Ref<PackedScene> new_packed_scene,
        bool preserve_root_transform,
        std::vector<InitialOverride> initial_overrides,
        std::shared_ptr<ReplaceSceneInstanceReport> report)
    : branch_root_id_(branch_root_id),
      new_packed_scene_(std::move(new_packed_scene)),
      preserve_root_transform_(preserve_root_transform),
      initial_overrides_(std::move(initial_overrides)),
      report_(std::move(report)) {
}

bool ReplaceBranchWithSceneInstanceCommand::Do() {
    if (!new_packed_scene_.IsValid()) {
        LOG_ERROR("{} failed: extracted PackedScene is invalid.", GetName());
        return false;
    }

    Node* old_node = ResolveNode(branch_root_id_, GetName(), "branch root");
    if (old_node == nullptr) {
        return false;
    }
    Node* parent = captured_original_state_
            ? ResolveNode(parent_id_, GetName(), "parent")
            : old_node->GetParent();
    if (parent == nullptr || old_node->GetParent() != parent) {
        LOG_ERROR("{} failed: target branch '{}' has no valid parent.", GetName(), old_node->GetName());
        return false;
    }
    if (Node::IsInheritedSceneInstanceNode(old_node)) {
        LOG_ERROR("{} failed: '{}' is an inherited read-only node inside a scene instance.",
                  GetName(),
                  old_node->GetName());
        return false;
    }
    {
        std::string edit_error;
        if (!parent->CanEditChildren(old_node, &edit_error)) {
            LOG_ERROR("{} failed: {}", GetName(), edit_error);
            return false;
        }
    }

    Node* new_node = nullptr;
    bool instantiated_now = false;
    std::vector<Node*> pending_instantiated;
    if (new_node_id_.IsValid()) {
        new_node = ResolveNode(new_node_id_, GetName(), "extracted scene instance", true);
        if (new_node == nullptr || new_node->GetParent() != nullptr || !detached_new_owner_) {
            LOG_ERROR("{} redo failed: extracted scene instance is no longer owned by undo history.", GetName());
            return false;
        }
    } else {
        new_node = new_packed_scene_->InstantiateDeferred(&pending_instantiated);
        if (new_node == nullptr) {
            LOG_ERROR("{} failed: cannot instantiate extracted packed scene.", GetName());
            return false;
        }
        instantiated_now = true;
        new_node->SetSceneInstance(new_packed_scene_);
    }

    auto cleanup_new_node = [&]() {
        if (instantiated_now && new_node != nullptr) {
            Object::Delete(new_node);
            new_node = nullptr;
        }
    };

    if (new_node == parent || new_node->IsAncestorOf(parent) || new_node->IsInheritedFromSceneInstance()) {
        LOG_ERROR("{} failed: extracted scene instance cannot be attached to '{}'.", GetName(), parent->GetName());
        cleanup_new_node();
        return false;
    }
    {
        std::string edit_error;
        if (!parent->CanEditChildren(new_node, &edit_error)) {
            LOG_ERROR("{} failed: {}", GetName(), edit_error);
            cleanup_new_node();
            return false;
        }
    }

    if (!captured_original_state_) {
        parent_id_ = parent->GetInstanceId();
        original_index_ = static_cast<std::size_t>(old_node->GetIndex());
        original_name_ = old_node->GetName();
        captured_original_state_ = true;
    }

    ReplaceSceneInstanceReport local_report;
    local_report.old_node_id = branch_root_id_;
    if (old_node->GetSceneInstance().IsValid()) {
        local_report.old_scene_path = old_node->GetSceneInstance()->GetPath();
    }
    local_report.new_scene_path = new_packed_scene_->GetPath();

    if (instantiated_now) {
        if (preserve_root_transform_) {
            auto* old_3d = Object::PointerCastTo<Node3D>(old_node);
            auto* new_3d = Object::PointerCastTo<Node3D>(new_node);
            if (old_3d != nullptr && new_3d != nullptr) {
                const std::array<Vector3, 3> old_components = ReadNode3DLocalTransformComponents(old_3d);
                const std::array<Vector3, 3> new_components = ReadNode3DLocalTransformComponents(new_3d);
                for (std::size_t i = 0; i < kTransformOverrideProperties.size(); ++i) {
                    if ((old_components[i] - new_components[i]).norm() >
                        TransformOverrideDeltaEpsilon(i, true)) {
                        if (new_node->SetPropertyOverride(
                                    NodePath("."),
                                    kTransformOverrideProperties[i],
                                    Variant(old_components[i]))) {
                            ++local_report.preserved_override_count;
                        }
                    }
                }
            }
        }

        for (const InitialOverride& ov : initial_overrides_) {
            if (ov.property.empty() || !ov.value.is_valid()) {
                continue;
            }
            if (new_node->SetPropertyOverride(ov.target, ov.property, ov.value)) {
                ++local_report.preserved_override_count;
            } else {
                local_report.dropped_incompatible_overrides.push_back(
                        static_cast<std::string>(ov.target) + ":" + ov.property);
            }
        }
    }

    parent->RemoveChild(old_node);
    detached_old_owner_ = old_node->RetainWhileDetached();
    old_node->SetDeletedInUndo(true);

    bool attached = false;
    if (instantiated_now) {
        attached = parent->AttachChild(new_node, /*force_readable_name=*/false, original_name_) &&
                   new_node->GetParent() == parent;
    } else {
        new_node->SetDeletedInUndo(false);
        attached = parent->AttachChild(new_node, false, new_attached_name_) &&
                   new_node->GetParent() == parent;
        if (!attached) {
            new_node->SetDeletedInUndo(true);
        }
    }

    if (!attached) {
        old_node->SetDeletedInUndo(false);
        if (parent->AttachChild(old_node, false, original_name_) && old_node->GetParent() == parent &&
            parent->GetChildCount() > 0) {
            const std::size_t clamped = std::min(original_index_, parent->GetChildCount() - 1);
            parent->MoveChild(old_node, static_cast<int>(clamped));
        }
        detached_old_owner_.reset();
        cleanup_new_node();
        return false;
    }

    if (parent->GetChildCount() > 0) {
        const std::size_t clamped_index = std::min(original_index_, parent->GetChildCount() - 1);
        parent->MoveChild(new_node, static_cast<int>(clamped_index));
    }

    if (instantiated_now) {
        new_node_id_ = new_node->GetInstanceId();
        new_attached_name_ = new_node->GetName();
        PackedScene::DispatchSceneInstantiated(pending_instantiated);
    } else {
        detached_new_owner_.reset();
    }

    local_report.new_node_id = new_node_id_;
    if (report_ != nullptr) {
        *report_ = std::move(local_report);
    }
    return true;
}

bool ReplaceBranchWithSceneInstanceCommand::Undo() {
    if (!captured_original_state_) {
        return false;
    }
    Node* parent = ResolveNode(parent_id_, GetName(), "parent");
    Node* new_node = ResolveNode(new_node_id_, GetName(), "extracted scene instance");
    Node* old_node = ResolveNode(branch_root_id_, GetName(), "branch root", true);
    if (parent == nullptr || new_node == nullptr || old_node == nullptr) {
        return false;
    }
    if (new_node->GetParent() != parent || old_node->GetParent() != nullptr ||
        !old_node->IsDeletedInUndo() || !detached_old_owner_) {
        LOG_ERROR("{} undo failed: branch ownership state is inconsistent.", GetName());
        return false;
    }
    {
        std::string edit_error;
        if (!parent->CanEditChildren(new_node, &edit_error) ||
            !parent->CanEditChildren(old_node, &edit_error)) {
            LOG_ERROR("{} undo failed: {}", GetName(), edit_error);
            return false;
        }
    }

    parent->RemoveChild(new_node);
    detached_new_owner_ = new_node->RetainWhileDetached();
    new_node->SetDeletedInUndo(true);

    old_node->SetDeletedInUndo(false);
    if (!parent->AttachChild(old_node, false, original_name_) || old_node->GetParent() != parent) {
        old_node->SetDeletedInUndo(true);
        new_node->SetDeletedInUndo(false);
        if (parent->AttachChild(new_node, false, new_attached_name_) && new_node->GetParent() == parent &&
            parent->GetChildCount() > 0) {
            const std::size_t clamped = std::min(original_index_, parent->GetChildCount() - 1);
            parent->MoveChild(new_node, static_cast<int>(clamped));
        }
        detached_new_owner_.reset();
        return false;
    }

    if (parent->GetChildCount() > 0) {
        const std::size_t clamped_index = std::min(original_index_, parent->GetChildCount() - 1);
        parent->MoveChild(old_node, static_cast<int>(clamped_index));
    }
    detached_old_owner_.reset();
    return true;
}

std::string ReplaceBranchWithSceneInstanceCommand::GetName() const {
    return "Save Branch as Scene";
}

void ReplaceBranchWithSceneInstanceCommand::CollectReferencedPackedScenes(
        std::vector<Ref<PackedScene>>* out_scenes) const {
    if (out_scenes == nullptr) {
        return;
    }
    if (new_packed_scene_.IsValid()) {
        out_scenes->push_back(new_packed_scene_);
    }
    if (detached_old_owner_ != nullptr) {
        if (auto* detached_old = Object::PointerCastTo<Node>(ObjectDB::GetInstance(branch_root_id_))) {
            CollectPackedScenesInNodeTree(detached_old, out_scenes);
        }
    }
    if (detached_new_owner_ != nullptr) {
        if (auto* detached_new = Object::PointerCastTo<Node>(ObjectDB::GetInstance(new_node_id_))) {
            CollectPackedScenesInNodeTree(detached_new, out_scenes);
        }
    }
}

ReparentNodeCommand::ReparentNodeCommand(ObjectID node_id, ObjectID new_parent_id)
    : node_id_(node_id),
      new_parent_id_(new_parent_id) {
}

bool ReparentNodeCommand::Do() {
    Node* node = ResolveNode(node_id_, GetName(), "target");
    Node* new_parent = ResolveNode(new_parent_id_, GetName(), "new parent");
    if (node == nullptr || new_parent == nullptr) {
        return false;
    }

    if (new_parent == node) {
        LOG_ERROR("{} failed: cannot reparent node '{}' to itself.", GetName(), node->GetName());
        return false;
    }
    if (node->IsAncestorOf(new_parent)) {
        LOG_ERROR("{} failed: cannot reparent node '{}' to its descendant '{}'.",
                  GetName(),
                  node->GetName(),
                  new_parent->GetName());
        return false;
    }
    if (Node::IsInheritedSceneInstanceNode(node)) {
        const Node* owner = Node::FindOwningSceneInstance(node);
        LOG_ERROR("{} failed: cannot reparent inherited node '{}' inside scene instance '{}'.",
                  GetName(),
                  node->GetName(),
                  owner != nullptr ? owner->GetName() : std::string());
        return false;
    }
    if (Node* current_parent = node->GetParent(); current_parent != nullptr) {
        std::string edit_error;
        if (!current_parent->CanEditChildren(node, &edit_error)) {
            LOG_ERROR("{} failed: {}", GetName(), edit_error);
            return false;
        }
    }
    {
        std::string edit_error;
        if (!new_parent->CanEditChildren(node, &edit_error)) {
            LOG_ERROR("{} failed: {}", GetName(), edit_error);
            return false;
        }
    }

    if (!captured_old_parent_) {
        Node* old_parent = node->GetParent();
        if (old_parent == nullptr) {
            LOG_ERROR("{} failed: target node '{}' has no parent.", GetName(), node->GetName());
            return false;
        }
        old_parent_id_ = old_parent->GetInstanceId();
        old_index_ = static_cast<std::size_t>(node->GetIndex());
        old_name_ = node->GetName();
        if (old_parent != new_parent && !node->ReparentInternal(new_parent, {})) {
            return false;
        }
        new_name_ = node->GetName();
        captured_old_parent_ = true;
        return node->GetParent() == new_parent;
    }

    if (node->GetParent() == new_parent) {
        return node->RestoreExactName(new_name_);
    }
    return node->ReparentInternal(new_parent, new_name_) && node->GetParent() == new_parent;
}

bool ReparentNodeCommand::Undo() {
    Node* node = ResolveNode(node_id_, GetName(), "target");
    Node* old_parent = ResolveNode(old_parent_id_, GetName(), "old parent");
    if (node == nullptr || old_parent == nullptr || !captured_old_parent_) {
        return false;
    }
    if (Node::IsInheritedSceneInstanceNode(node)) {
        const Node* owner = Node::FindOwningSceneInstance(node);
        LOG_ERROR("{} undo failed: cannot reparent inherited node '{}' inside scene instance '{}'.",
                  GetName(),
                  node->GetName(),
                  owner != nullptr ? owner->GetName() : std::string());
        return false;
    }
    if (Node* current_parent = node->GetParent(); current_parent != nullptr) {
        std::string edit_error;
        if (!current_parent->CanEditChildren(node, &edit_error)) {
            LOG_ERROR("{} undo failed: {}", GetName(), edit_error);
            return false;
        }
    }
    {
        std::string edit_error;
        if (!old_parent->CanEditChildren(node, &edit_error)) {
            LOG_ERROR("{} undo failed: {}", GetName(), edit_error);
            return false;
        }
    }
    if (node->GetParent() != old_parent) {
        if (!node->ReparentInternal(old_parent, old_name_) || node->GetParent() != old_parent) {
            return false;
        }
    } else if (!node->RestoreExactName(old_name_)) {
        return false;
    }
    if (old_parent->GetChildCount() > 0) {
        const std::size_t clamped_index = std::min(old_index_, old_parent->GetChildCount() - 1);
        old_parent->MoveChild(node, static_cast<int>(clamped_index));
    }
    return true;
}

std::string ReparentNodeCommand::GetName() const {
    return "Reparent Node";
}

SetNode3DTransformCommand::SetNode3DTransformCommand(ObjectID node_id, Affine3 new_transform, bool global)
    : node_id_(node_id),
      target_transform_(std::move(new_transform)),
      global_(global) {
}

bool SetNode3DTransformCommand::Do() {
    auto* node = Object::PointerCastTo<Node3D>(ResolveNode(node_id_, GetName(), "target"));
    if (node == nullptr) {
        return false;
    }
    for (const char* prop_name : kTransformOverrideProperties) {
        std::string edit_error;
        if (!node->CanEditProperty(prop_name, &edit_error)) {
            LOG_ERROR("{} failed: {}", GetName(), edit_error);
            return false;
        }
    }

    const bool first_execution = !captured_old_transform_;
    const Affine3 before_local_transform = node->GetTransform();
    const std::array<Vector3, 3> before_local_components = ReadNode3DLocalTransformComponents(node);

    Affine3 target_local = target_transform_;
    bool linear_changed = local_linear_changed_;
    auto target_local_components = new_local_components_;
    auto authored = authored_override_;
    ObjectID override_instance_id = override_instance_id_;
    NodePath override_target_path = override_target_path_;

    if (first_execution) {
        if (!target_transform_.matrix().allFinite()) {
            LOG_ERROR("{} failed: transform contains non-finite values.", GetName());
            return false;
        }

        const Affine3 before_input_transform =
                (global_ && node->IsInsideTree()) ? node->GetGlobalTransform() : before_local_transform;
        if (global_) {
            if (Node3D* parent_3d = node->GetParentNode3D(); parent_3d != nullptr) {
                const Affine3 parent_global = parent_3d->IsInsideTree()
                        ? parent_3d->GetGlobalTransform()
                        : Affine3::Identity();
                if (!ComputeValidatedLocalTransformFromGlobal(parent_global, target_transform_, &target_local)) {
                    LOG_ERROR("{} failed: parent global transform is non-finite, singular or ill-conditioned.",
                              GetName());
                    return false;
                }
            }
        }

        if (target_transform_.translation() == before_input_transform.translation()) {
            target_local.translation() = before_local_components[0];
        }
        linear_changed = target_transform_.linear() != before_input_transform.linear() &&
                         target_local.linear() != before_local_transform.linear();
        if (!linear_changed) {
            target_local.linear() = before_local_transform.linear();
        }
        if (!target_local.matrix().allFinite()) {
            LOG_ERROR("{} failed: computed local transform contains non-finite values.", GetName());
            return false;
        }

        const SceneInstanceOverrideTarget resolved = Node::ResolvePropertyOverrideTarget(node);
        if (resolved.IsValid()) {
            override_instance_id = resolved.instance_root->GetInstanceId();
            override_target_path = resolved.target_path;
            target_local_components = before_local_components;
            target_local_components[0] = target_local.translation();
            if (linear_changed) {
                ResolveTransformRotationAndScale(target_local, *node, target_local_components);
            }
            const bool exact_local_position = !global_ || node->GetParent() == nullptr;
            for (std::size_t index = 0; index < target_local_components.size(); ++index) {
                if (!target_local_components[index].allFinite()) {
                    LOG_ERROR("{} failed: decomposed local transform contains non-finite values.", GetName());
                    return false;
                }
                authored[index] =
                        (target_local_components[index] - before_local_components[index]).norm() >
                        TransformOverrideDeltaEpsilon(index, exact_local_position);
            }
        }
    }

    std::array<std::optional<PropertyOverride>, 3> before_overrides;
    if (override_instance_id.IsValid()) {
        Node* instance_root = ResolveNode(override_instance_id, GetName(), "scene instance");
        if (instance_root == nullptr) {
            return false;
        }
        for (std::size_t index = 0; index < authored.size(); ++index) {
            if (!authored[index]) {
                continue;
            }
            PropertyOverride existing;
            if (instance_root->TryGetPropertyOverrideRecord(
                    override_target_path, kTransformOverrideProperties[index], &existing)) {
                before_overrides[index] = std::move(existing);
            }
        }

        for (std::size_t index = 0; index < authored.size(); ++index) {
            if (!authored[index]) {
                continue;
            }
            if (instance_root->SetPropertyOverride(
                    override_target_path, kTransformOverrideProperties[index], Variant(target_local_components[index]))) {
                continue;
            }

            for (std::size_t written = 0; written < index; ++written) {
                if (!authored[written]) {
                    continue;
                }
                if (before_overrides[written]) {
                    instance_root->RestorePropertyOverrideRecord(*before_overrides[written]);
                } else {
                    instance_root->ClearPropertyOverride(
                            override_target_path, kTransformOverrideProperties[written]);
                }
            }
            RestoreNode3DLocalTransform(*node, before_local_transform, before_local_components);
            return false;
        }
    } else if (linear_changed) {
        node->SetTransform(target_local);
    } else if (target_local.translation() != before_local_components[0]) {
        node->SetPosition(target_local.translation());
    }

    if (first_execution) {
        old_local_transform_ = before_local_transform;
        target_transform_ = target_local;
        old_local_components_ = before_local_components;
        new_local_components_ = target_local_components;
        local_linear_changed_ = linear_changed;
        override_instance_id_ = override_instance_id;
        override_target_path_ = override_target_path;
        previous_overrides_ = std::move(before_overrides);
        authored_override_ = authored;
        captured_old_transform_ = true;
    }
    return true;
}

bool SetNode3DTransformCommand::Undo() {
    auto* node = Object::PointerCastTo<Node3D>(ResolveNode(node_id_, GetName(), "target"));
    if (node == nullptr || !captured_old_transform_) {
        return false;
    }

    if (override_instance_id_.IsValid()) {
        Node* instance_root = ResolveNode(override_instance_id_, GetName(), "scene instance");
        if (instance_root == nullptr) {
            return false;
        }
        for (std::size_t i = 0; i < kTransformOverrideProperties.size(); ++i) {
            if (!authored_override_[i]) {
                continue;
            }
            if (previous_overrides_[i].has_value()) {
                if (!instance_root->RestorePropertyOverrideRecord(*previous_overrides_[i])) {
                    return false;
                }
            } else {
                if (!instance_root->ClearPropertyOverride(
                        override_target_path_,
                        kTransformOverrideProperties[i])) {
                    return false;
                }
            }
        }
        return true;
    }

    if (local_linear_changed_) {
        RestoreNode3DLocalTransform(*node, old_local_transform_, old_local_components_);
    } else if (node->GetPosition() != old_local_components_[0]) {
        node->SetPosition(old_local_components_[0]);
    }
    return true;
}

std::string SetNode3DTransformCommand::GetName() const {
    return "Set Node3D Transform";
}

bool SetNode3DTransformCommand::MergeWith(const SceneCommand& next) {
    const auto* set_transform = dynamic_cast<const SetNode3DTransformCommand*>(&next);
    if (set_transform == nullptr ||
        set_transform->node_id_ != node_id_ ||
        set_transform->global_ != global_ ||
        set_transform->override_instance_id_ != override_instance_id_ ||
        set_transform->override_target_path_ != override_target_path_) {
        return false;
    }
    target_transform_ = set_transform->target_transform_;
    local_linear_changed_ = local_linear_changed_ || set_transform->local_linear_changed_;
    for (std::size_t index = 0; index < authored_override_.size(); ++index) {
        if (set_transform->authored_override_[index]) {
            if (!authored_override_[index]) {
                previous_overrides_[index] = set_transform->previous_overrides_[index];
            }
            authored_override_[index] = true;
            new_local_components_[index] = set_transform->new_local_components_[index];
        }
    }
    return true;
}

RenameResourceFileCommand::RenameResourceFileCommand(std::string old_path, std::string new_path)
    : old_path_(std::move(old_path)),
      new_path_(std::move(new_path)) {
}

RenameResourceFileCommand::RenameResourceFileCommand(std::string old_path,
                                                     std::string new_path,
                                                     ObjectID scene_root_id)
    : old_path_(std::move(old_path)),
      new_path_(std::move(new_path)),
      scene_root_id_(scene_root_id) {
}

bool RenameResourceFileCommand::Do() {
    return Rename(old_path_, new_path_, "Rename Resource File");
}

bool RenameResourceFileCommand::Undo() {
    return Rename(new_path_, old_path_, "Undo Rename Resource File");
}

std::string RenameResourceFileCommand::GetName() const {
    return "Rename Resource File";
}

bool RenameResourceFileCommand::AffectsSceneDirtyState() const {
    return false;
}

namespace {

std::string NormalizeResourcePrefix(std::string path) {
    std::replace(path.begin(), path.end(), '\\', '/');
    while (path.size() > 1 && path.back() == '/' && path != "res://") {
        path.pop_back();
    }
    return path;
}

bool RewriteResourcePathForMove(const std::string& candidate,
                                const std::string& from_path,
                                const std::string& to_path,
                                bool is_directory,
                                std::string* rewritten) {
    if (candidate.empty() || rewritten == nullptr) {
        return false;
    }
    const std::size_t sub_pos = candidate.find("::");
    const std::string base_candidate =
            sub_pos == std::string::npos ? candidate : candidate.substr(0, sub_pos);
    const std::string sub_suffix =
            sub_pos == std::string::npos ? std::string{} : candidate.substr(sub_pos);

    const std::string normalized_candidate = NormalizeResourcePrefix(base_candidate);
    const std::string normalized_from = NormalizeResourcePrefix(from_path);
    const std::string normalized_to = NormalizeResourcePrefix(to_path);
    if (normalized_candidate == normalized_from) {
        *rewritten = normalized_to + sub_suffix;
        return true;
    }
    if (is_directory &&
        normalized_candidate.size() > normalized_from.size() &&
        normalized_candidate.compare(0, normalized_from.size(), normalized_from) == 0 &&
        normalized_candidate[normalized_from.size()] == '/') {
        *rewritten = normalized_to + normalized_candidate.substr(normalized_from.size()) + sub_suffix;
        return true;
    }
    return false;
}

void UpdateVariantResourceReferences(const Variant& value,
                                     const std::string& from_path,
                                     const std::string& to_path,
                                     bool is_directory,
                                     std::unordered_set<const Resource*>& visited);

void UpdateResourceObjectReferences(Resource* resource,
                                    const std::string& from_path,
                                    const std::string& to_path,
                                    bool is_directory,
                                    std::unordered_set<const Resource*>& visited) {
    if (resource == nullptr || !visited.insert(resource).second) {
        return;
    }

    const std::string current_path = resource->GetPath();
    std::string rewritten_path;
    if (RewriteResourcePathForMove(current_path, from_path, to_path, is_directory, &rewritten_path)) {
        if (ResourceCache::GetRef(current_path).Get() == resource) {
            resource->SetPath(rewritten_path, true);
        } else if (ResourceCache::GetRef(rewritten_path).Get() != resource) {
            resource->SetPathWithoutCache(rewritten_path);
        }
    }

    if (auto* array_mesh = Object::PointerCastTo<ArrayMesh>(resource)) {
        for (const Ref<Material>& surface_material : array_mesh->GetSurfaceMaterials()) {
            if (surface_material.IsValid()) {
                UpdateResourceObjectReferences(
                        surface_material.Get(), from_path, to_path, is_directory, visited);
            }
        }
    }

    if (auto* packed_scene = Object::PointerCastTo<PackedScene>(resource)) {
        const Ref<SceneState> state = packed_scene->GetState();
        if (state.IsValid()) {
            for (std::size_t i = 0; i < state->GetNodeCount(); ++i) {
                const SceneState::NodeData* node_data = state->GetNodeData(i);
                if (node_data == nullptr) {
                    continue;
                }
                if (node_data->instance.IsValid()) {
                    UpdateResourceObjectReferences(
                            node_data->instance.Get(), from_path, to_path, is_directory, visited);
                }
                for (const auto& prop : node_data->properties) {
                    UpdateVariantResourceReferences(prop.value, from_path, to_path, is_directory, visited);
                }
                for (const auto& ov : node_data->overrides) {
                    UpdateVariantResourceReferences(ov.value, from_path, to_path, is_directory, visited);
                }
            }
        }
    }

    const Type type = resource->GetType();
    for (const auto& property : type.get_properties()) {
        if (!property.is_valid()) {
            continue;
        }
        const Variant prop_value = resource->Get(property.get_name().data());
        UpdateVariantResourceReferences(prop_value, from_path, to_path, is_directory, visited);
    }
}

void UpdateVariantResourceReferences(const Variant& value,
                                     const std::string& from_path,
                                     const std::string& to_path,
                                     bool is_directory,
                                     std::unordered_set<const Resource*>& visited) {
    if (!value.is_valid()) {
        return;
    }
    const Type type = value.get_type();
    if (type.get_wrapper_holder_type() == WrapperHolderType::Ref) {
        if (value.can_convert<Ref<Resource>>()) {
            const Ref<Resource> resource = value.convert<Ref<Resource>>();
            if (resource.IsValid()) {
                UpdateResourceObjectReferences(resource.Get(), from_path, to_path, is_directory, visited);
            }
        }
        return;
    }
    auto unwrap_element = [](const Variant& item) -> Variant {
        const Type item_type = item.get_type();
        if (item_type.is_wrapper() && item_type.get_wrapper_holder_type() != WrapperHolderType::Ref) {
            return item.extract_wrapped_value();
        }
        return item;
    };
    if (value.is_sequential_container()) {
        auto view = value.create_sequential_view();
        for (const auto& item : view) {
            UpdateVariantResourceReferences(
                    unwrap_element(item), from_path, to_path, is_directory, visited);
        }
        return;
    }
    if (value.is_associative_container()) {
        auto view = value.create_associative_view();
        for (const auto& item : view) {
            UpdateVariantResourceReferences(
                    unwrap_element(item.first), from_path, to_path, is_directory, visited);
            UpdateVariantResourceReferences(
                    unwrap_element(item.second), from_path, to_path, is_directory, visited);
        }
    }
}

bool IsPathSameOrDescendant(const std::filesystem::path& candidate,
                            const std::filesystem::path& directory) {
    std::error_code error;
    const std::filesystem::path norm_candidate = std::filesystem::weakly_canonical(candidate, error);
    const std::filesystem::path norm_dir = std::filesystem::weakly_canonical(directory, error);
    if (error) {
        return false;
    }
    const std::filesystem::path rel = norm_candidate.lexically_relative(norm_dir);
    if (rel.empty()) {
        return false;
    }
    if (rel == ".") {
        return true;
    }
    const std::string rel_str = rel.generic_string();
    return rel_str != ".." && !rel_str.starts_with("../");
}

} // namespace

bool RenameResourceFileCommand::RewriteMovedPath(const std::string& candidate,
                                                 const std::string& from_path,
                                                 const std::string& to_path,
                                                 bool is_directory,
                                                 std::string* rewritten) {
    return RewriteResourcePathForMove(candidate, from_path, to_path, is_directory, rewritten);
}

void RenameResourceFileCommand::SetPathMovedCallback(PathMovedCallback callback) {
    on_path_moved_ = std::move(callback);
}

bool RenameResourceFileCommand::Rename(const std::string& from_path,
                                       const std::string& to_path,
                                       const char* phase) {
    if (from_path.empty() || to_path.empty()) {
        LOG_ERROR("{} failed: empty resource path.", phase);
        return false;
    }
    const std::string normalized_from = NormalizeResourcePrefix(from_path);
    const std::string normalized_to = NormalizeResourcePrefix(to_path);
    if (normalized_from == normalized_to) {
        return true;
    }

    auto* settings = ProjectSettings::GetInstance();
    const std::filesystem::path from_global = settings->GlobalizePath(normalized_from);
    const std::filesystem::path to_global = settings->GlobalizePath(normalized_to);
    if (!std::filesystem::exists(from_global)) {
        LOG_ERROR("{} failed: source resource does not exist '{}'.", phase, normalized_from);
        return false;
    }
    if (std::filesystem::exists(to_global)) {
        LOG_ERROR("{} failed: target resource already exists '{}'.", phase, normalized_to);
        return false;
    }

    const std::string project_root_str = settings->GetProjectPath();
    if (!project_root_str.empty()) {
        const std::filesystem::path project_root(project_root_str);
        if (!IsPathSameOrDescendant(from_global, project_root) ||
            !IsPathSameOrDescendant(to_global, project_root)) {
            LOG_ERROR("{} failed: resource move must stay within project root ('{}' -> '{}').",
                      phase, normalized_from, normalized_to);
            return false;
        }
    }

    const bool is_directory = std::filesystem::is_directory(from_global);
    if (is_directory && IsPathSameOrDescendant(to_global, from_global)) {
        LOG_ERROR("{} failed: cannot move directory '{}' into itself or its descendant '{}'.",
                  phase, normalized_from, normalized_to);
        return false;
    }

    std::error_code error;
    if (!to_global.parent_path().empty() && !std::filesystem::exists(to_global.parent_path(), error)) {
        LOG_ERROR("{} failed: destination directory does not exist for '{}'.", phase, normalized_to);
        return false;
    }

    std::filesystem::rename(from_global, to_global, error);
    if (error) {
        LOG_ERROR("{} failed: cannot rename '{}' to '{}': {}",
                  phase,
                  normalized_from,
                  normalized_to,
                  error.message());
        return false;
    }

    std::string updated_main_scene;
    if (RewriteResourcePathForMove(settings->GetMainScenePath(),
                                   normalized_from,
                                   normalized_to,
                                   is_directory,
                                   &updated_main_scene)) {
        if (!settings->SetMainScenePath(updated_main_scene)) {
            LOG_ERROR("{} failed: cannot update project main scene '{}' to '{}'.",
                      phase,
                      settings->GetMainScenePath(),
                      updated_main_scene);
            std::filesystem::rename(to_global, from_global, error);
            return false;
        }
    }

    ResourceCache::RemapPathPrefix(normalized_from, normalized_to);

    UpdateOpenSceneReferences(normalized_from, normalized_to, is_directory);
    UpdateProjectSceneFileReferences(normalized_from, normalized_to, is_directory);
    if (on_path_moved_) {
        on_path_moved_(normalized_from, normalized_to, is_directory);
    }

    return true;
}

void RenameResourceFileCommand::UpdateOpenSceneReferences(const std::string& from_path,
                                                          const std::string& to_path,
                                                          bool is_directory) const {
    if (scene_root_id_ == ObjectID{}) {
        return;
    }

    Node* root = ResolveNode(scene_root_id_, GetName(), "scene root");
    if (root == nullptr) {
        return;
    }

    std::unordered_set<const Resource*> visited_resources;
    auto update_node = [&](Node* node, auto&& update_node_ref) -> void {
        if (node == nullptr) {
            return;
        }

        Ref<PythonScript> script = node->GetScript();
        std::string rewritten_script_path;
        if (script.IsValid() &&
            RewriteResourcePathForMove(script->GetPath(), from_path, to_path, is_directory, &rewritten_script_path)) {
            Ref<Resource> replacement = ResourceCache::GetRef(rewritten_script_path);
            Ref<PythonScript> replacement_script = dynamic_pointer_cast<PythonScript>(replacement);
            if (!replacement_script.IsValid()) {
                replacement_script = dynamic_pointer_cast<PythonScript>(
                        ResourceLoader::Load(rewritten_script_path, "PythonScript", ResourceFormatLoader::CacheMode::Reuse));
            }
            if (replacement_script.IsValid()) {
                node->SetScript(replacement_script);
            } else {
                UpdateResourceObjectReferences(script.Get(), from_path, to_path, is_directory, visited_resources);
            }
        }

        Ref<PackedScene> scene_instance = node->GetSceneInstance();
        std::string rewritten_scene_path;
        if (scene_instance.IsValid() &&
            RewriteResourcePathForMove(scene_instance->GetPath(), from_path, to_path, is_directory, &rewritten_scene_path)) {
            Ref<Resource> replacement = ResourceCache::GetRef(rewritten_scene_path);
            Ref<PackedScene> replacement_scene = dynamic_pointer_cast<PackedScene>(replacement);
            if (!replacement_scene.IsValid()) {
                replacement_scene = dynamic_pointer_cast<PackedScene>(
                        ResourceLoader::Load(rewritten_scene_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
            }
            if (replacement_scene.IsValid()) {
                node->ReplaceSceneInstancePreservingOverrides(replacement_scene);
            } else {
                UpdateResourceObjectReferences(
                        scene_instance.Get(), from_path, to_path, is_directory, visited_resources);
            }
        }

        for (const auto& property_override : node->GetPropertyOverrides()) {
            if (property_override.value.is_valid()) {
                UpdateVariantResourceReferences(
                        property_override.value, from_path, to_path, is_directory, visited_resources);
            }
        }

        for (const auto& attachment : node->GetUnresolvedInstanceAttachments()) {
            if (attachment.subtree.IsValid()) {
                UpdateResourceObjectReferences(
                        attachment.subtree.Get(), from_path, to_path, is_directory, visited_resources);
            }
        }

        const Type node_type = node->GetType();
        for (const auto& property : node_type.get_properties()) {
            if (!property.is_valid()) {
                continue;
            }
            const Variant prop_value = node->Get(property.get_name().data());
            UpdateVariantResourceReferences(prop_value, from_path, to_path, is_directory, visited_resources);
        }

        for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
            update_node_ref(node->GetChild(static_cast<int>(i)), update_node_ref);
        }
    };

    update_node(root, update_node);
}

void RenameResourceFileCommand::UpdateProjectSceneFileReferences(const std::string& from_path,
                                                                 const std::string& to_path,
                                                                 bool is_directory) const {
    auto* settings = ProjectSettings::GetInstance();
    if (settings == nullptr || settings->GetProjectPath().empty()) {
        return;
    }

    const std::filesystem::path project_root = settings->GetProjectPath();
    std::error_code error;
    if (!std::filesystem::exists(project_root, error)) {
        return;
    }

    for (std::filesystem::recursive_directory_iterator it(project_root, error), end; it != end; it.increment(error)) {
        if (error) {
            LOG_WARN("Skipping project resource reference scan entry: {}", error.message());
            error.clear();
            continue;
        }
        if (!it->is_regular_file(error)) {
            continue;
        }
        const std::string extension = ToLower(it->path().extension().string());
        if (extension != ".jscn" && extension != ".jres") {
            continue;
        }

        std::ifstream input(it->path());
        if (!input.is_open()) {
            LOG_WARN("Cannot scan scene references in '{}': failed to open file.", it->path().string());
            continue;
        }

        Json scene_json;
        try {
            input >> scene_json;
        } catch (const std::exception& e) {
            LOG_WARN("Cannot scan scene references in '{}': {}", it->path().string(), e.what());
            continue;
        }

        Json* ext_resources = scene_json.contains("__EXT_RESOURCES__") ? &scene_json["__EXT_RESOURCES__"] : nullptr;
        if (ext_resources == nullptr || !ext_resources->is_array()) {
            continue;
        }

        bool changed = false;
        const std::string scene_local_path = settings->LocalizePath(it->path().string());
        std::string old_scene_local_path = scene_local_path;
        RewriteResourcePathForMove(scene_local_path, to_path, from_path, is_directory, &old_scene_local_path);
        const std::filesystem::path old_scene_dir_global =
                std::filesystem::path(settings->GlobalizePath(old_scene_local_path)).parent_path().lexically_normal();
        const std::filesystem::path new_scene_dir_global =
                it->path().parent_path().lexically_normal();

        for (auto& ext_resource : *ext_resources) {
            if (!ext_resource.is_object() || !ext_resource.contains("__PATH__") || !ext_resource["__PATH__"].is_string()) {
                continue;
            }

            const std::string resource_path = ext_resource["__PATH__"];
            if (resource_path.find("://") == std::string::npos && IsRelativePath(resource_path)) {
                const std::filesystem::path old_target_global =
                        (old_scene_dir_global / std::filesystem::path(resource_path)).lexically_normal();
                const std::string old_target_local = settings->LocalizePath(old_target_global.string());

                std::string final_target_local = old_target_local;
                RewriteResourcePathForMove(old_target_local, from_path, to_path, is_directory, &final_target_local);

                const std::filesystem::path current_target_global =
                        (new_scene_dir_global / std::filesystem::path(resource_path)).lexically_normal();
                const std::filesystem::path final_target_global =
                        std::filesystem::path(settings->GlobalizePath(final_target_local)).lexically_normal();

                if (current_target_global != final_target_global) {
                    const std::filesystem::path updated_rel =
                            final_target_global.lexically_relative(new_scene_dir_global);
                    if (!updated_rel.empty()) {
                        ext_resource["__PATH__"] = updated_rel.generic_string();
                    } else {
                        ext_resource["__PATH__"] = final_target_local;
                    }
                    changed = true;
                }
                continue;
            }

            std::string rewritten_path;
            if (RewriteResourcePathForMove(resource_path, from_path, to_path, is_directory, &rewritten_path)) {
                ext_resource["__PATH__"] = rewritten_path;
                changed = true;
            }
        }

        if (!changed) {
            continue;
        }

        std::ofstream output(it->path(), std::ios::out | std::ios::trunc);
        if (!output.is_open()) {
            LOG_ERROR("Cannot update scene resource references in '{}'.", it->path().string());
            continue;
        }
        output << scene_json.dump(4);
        if (!output.good()) {
            LOG_ERROR("Failed to write updated scene resource references in '{}'.", it->path().string());
            continue;
        }
        LOG_INFO("Updated scene resource references in '{}': {} -> {}",
                 scene_local_path,
                 from_path,
                 to_path);
    }
}

FlattenSceneInstanceCommand::FlattenSceneInstanceCommand(ObjectID instance_id)
    : instance_id_(instance_id) {
}

bool FlattenSceneInstanceCommand::Do() {
    Node* root = ResolveNode(instance_id_, GetName(), "scene instance");
    if (root == nullptr) {
        return false;
    }

    std::string reason;
    if (!Node::CanFlattenSceneInstance(root, nullptr, &reason)) {
        LOG_ERROR("{} failed on '{}': {}", GetName(), root->GetName(), reason);
        return false;
    }

    std::vector<Node::FlattenNodeSnapshot> current_snapshots;
    if (!root->CaptureFlattenSnapshots(&current_snapshots)) {
        LOG_ERROR("{} failed: unable to capture flatten snapshot for '{}'.",
                  GetName(),
                  root->GetName());
        return false;
    }

    if (captured_) {
        if (current_snapshots.size() != snapshots_.size()) {
            LOG_ERROR("{} redo failed: owned inherited subtree size changed for '{}'.",
                      GetName(),
                      root->GetName());
            return false;
        }
        for (std::size_t i = 0; i < snapshots_.size(); ++i) {
            const auto& expected = snapshots_[i];
            const auto& actual = current_snapshots[i];
            const bool identity_ok =
                    actual.node_id == expected.node_id &&
                    actual.inherited_instance_depth == expected.inherited_instance_depth &&
                    actual.scene_instance.Get() == expected.scene_instance.Get();
            const bool topology_ok =
                    (i == 0) ||
                    (actual.parent_id == expected.parent_id && actual.node_name == expected.node_name);
            if (!identity_ok || !topology_ok) {
                LOG_ERROR("{} redo failed: owned inherited subtree topology or instance binding diverged for '{}'.",
                          GetName(),
                          root->GetName());
                return false;
            }
        }
    }

    std::vector<Node*> resolved_nodes;
    resolved_nodes.reserve(current_snapshots.size());
    for (const auto& snap : current_snapshots) {
        Node* node = ResolveNode(snap.node_id, GetName(), "flattened node");
        if (node == nullptr) {
            return false;
        }
        resolved_nodes.push_back(node);
    }

    for (Node* node : resolved_nodes) {
        node->ClearSceneInstanceForFlatten();
    }

    snapshots_ = std::move(current_snapshots);
    captured_ = true;
    return true;
}

bool FlattenSceneInstanceCommand::Undo() {
    if (!captured_ || snapshots_.empty()) {
        return false;
    }

    Node* root = ResolveNode(instance_id_, GetName(), "scene instance");
    if (root == nullptr) {
        return false;
    }
    if (root->GetInstanceId() != snapshots_[0].node_id) {
        LOG_ERROR("{} undo failed: root node identity mismatch.", GetName());
        return false;
    }
    if (root->IsInheritedFromSceneInstance() || root->GetSceneInstance().IsValid()) {
        LOG_ERROR("{} undo failed: target '{}' is already bound to a scene instance or inherited.",
                  GetName(),
                  root->GetName());
        return false;
    }

    std::vector<Node*> resolved_nodes;
    resolved_nodes.reserve(snapshots_.size());
    resolved_nodes.push_back(root);

    std::unordered_map<ObjectID, std::size_t> last_sibling_index_by_parent;
    for (std::size_t i = 1; i < snapshots_.size(); ++i) {
        const auto& snap = snapshots_[i];
        Node* node = ResolveNode(snap.node_id, GetName(), "restored inherited node");
        if (node == nullptr) {
            return false;
        }
        if (!root->IsAncestorOf(node)) {
            LOG_ERROR("{} undo failed: node '{}' is no longer inside '{}'.",
                      GetName(),
                      node->GetName(),
                      root->GetName());
            return false;
        }
        Node* parent = node->GetParent();
        if (parent == nullptr || parent->GetInstanceId() != snap.parent_id) {
            LOG_ERROR("{} undo failed: node '{}' parent topology changed.",
                      GetName(),
                      node->GetName());
            return false;
        }
        if (node->GetName() != snap.node_name) {
            LOG_ERROR("{} undo failed: node '{}' was renamed (expected '{}').",
                      GetName(),
                      node->GetName(),
                      snap.node_name);
            return false;
        }
        if (node->IsInheritedFromSceneInstance() || node->GetSceneInstance().IsValid()) {
            LOG_ERROR("{} undo failed: node '{}' already has scene instance ownership.",
                      GetName(),
                      node->GetName());
            return false;
        }
        const int child_index = node->GetIndex();
        if (child_index < 0) {
            LOG_ERROR("{} undo failed: node '{}' has invalid child index.",
                      GetName(),
                      node->GetName());
            return false;
        }
        const auto sibling_idx = static_cast<std::size_t>(child_index);
        if (const auto it = last_sibling_index_by_parent.find(snap.parent_id);
            it != last_sibling_index_by_parent.end()) {
            if (sibling_idx <= it->second) {
                LOG_ERROR("{} undo failed: sibling order changed for '{}' under parent '{}'.",
                          GetName(),
                          node->GetName(),
                          parent->GetName());
                return false;
            }
            it->second = sibling_idx;
        } else {
            last_sibling_index_by_parent.emplace(snap.parent_id, sibling_idx);
        }
        resolved_nodes.push_back(node);
    }

    for (std::size_t i = 0; i < snapshots_.size(); ++i) {
        resolved_nodes[i]->RestoreFlattenNodeSnapshot(snapshots_[i]);
    }
    return true;
}

std::string FlattenSceneInstanceCommand::GetName() const {
    return "Flatten Scene Instance";
}

void FlattenSceneInstanceCommand::CollectReferencedPackedScenes(
        std::vector<Ref<PackedScene>>* out_scenes) const {
    if (out_scenes == nullptr) {
        return;
    }
    for (const auto& snap : snapshots_) {
        if (snap.scene_instance.IsValid()) {
            out_scenes->push_back(snap.scene_instance);
        }
        for (const auto& att : snap.unresolved_attachments) {
            if (att.subtree.IsValid()) {
                out_scenes->push_back(att.subtree);
            }
        }
    }
}

} // namespace gobot
