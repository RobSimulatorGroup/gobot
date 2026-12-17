/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/scene_override_repair.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gobot/core/object.hpp"
#include "gobot/log.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/robot_3d.hpp"

namespace gobot {
namespace {

struct ThreadLocalFailureInjectionState {
    detail::OverrideRepairFailurePoint point{detail::OverrideRepairFailurePoint::None};
    std::size_t step_index{0};
    bool trigger_once{true};
    bool triggered{false};
    bool also_fail_rollback{false};
};

thread_local ThreadLocalFailureInjectionState g_failure_injection;

bool ShouldInjectFailure(detail::OverrideRepairFailurePoint point, std::size_t step_index = 0) {
    if (point == detail::OverrideRepairFailurePoint::RollbackFailure) {
        if (g_failure_injection.also_fail_rollback) {
            return true;
        }
    }
    if (g_failure_injection.point != point) {
        return false;
    }
    if (g_failure_injection.trigger_once && g_failure_injection.triggered) {
        return false;
    }
    if (point != detail::OverrideRepairFailurePoint::InitialFinalVerification &&
        point != detail::OverrideRepairFailurePoint::RollbackFailure &&
        g_failure_injection.step_index != step_index) {
        return false;
    }
    g_failure_injection.triggered = true;
    return true;
}

Node* ResolveNodeForRepair(ObjectID id, const char* context, const char* role, bool allow_deleted_in_undo = false) {
    auto* node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(id));
    if (node == nullptr) {
        LOG_ERROR("{} failed: {} id {} is no longer valid.", context, role, static_cast<std::uint64_t>(id));
        return nullptr;
    }
    if (!allow_deleted_in_undo && node->IsDeletedInUndo()) {
        LOG_ERROR("{} failed: {} id {} is currently deleted in undo history.",
                  context,
                  role,
                  static_cast<std::uint64_t>(id));
        return nullptr;
    }
    return node;
}

Variant ReadEffectiveAuthoringPropertyValue(const Node* node, const std::string& property_name) {
    if (node == nullptr || property_name.empty()) {
        return {};
    }
    Variant serialized;
    const auto action = node->ResolveSerializedProperty(property_name, &serialized);
    if (action == PropertySerializationAction::Override && serialized.is_valid()) {
        return serialized;
    }
    return node->Get(property_name);
}

bool OverrideRepairActionsEqual(const OverrideRepairAction& a, const OverrideRepairAction& b) {
    return a.source_override_index == b.source_override_index &&
           detail::PropertyOverrideRecordsEqual(a.source_record, b.source_record) &&
           a.target_node_id == b.target_node_id &&
           a.new_target_path == b.new_target_path &&
           a.new_property == b.new_property &&
           a.target_node_type == b.target_node_type &&
           a.confidence == b.confidence &&
           a.match_reason == b.match_reason &&
           a.deferred_restore == b.deferred_restore &&
           a.restore_priority == b.restore_priority &&
           Node::ArePropertyValuesEquivalent(a.original_value, b.original_value) &&
           Node::ArePropertyValuesEquivalent(a.expected_effective_value, b.expected_effective_value) &&
           a.resource_value_snapshot == b.resource_value_snapshot &&
           a.target_state_snapshot == b.target_state_snapshot;
}

bool AttachmentRepairActionsEqual(const AttachmentRepairAction& a, const AttachmentRepairAction& b) {
    return a.source_attachment_index == b.source_attachment_index &&
           a.attachment_id == b.attachment_id &&
           a.old_parent_subpath == b.old_parent_subpath &&
           a.node_name == b.node_name &&
           a.node_type == b.node_type &&
           a.reason == b.reason &&
           a.subtree.Get() == b.subtree.Get() &&
           a.subtree_fingerprint == b.subtree_fingerprint &&
           a.new_parent_node_id == b.new_parent_node_id &&
           a.new_parent_subpath == b.new_parent_subpath &&
           a.effective_node_name == b.effective_node_name &&
           a.confidence == b.confidence &&
           a.match_reason == b.match_reason &&
           a.parent_state_snapshot == b.parent_state_snapshot;
}

std::size_t CountNonAppliedOverrides(const Node* instance_root) {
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

void CollectPackedScenesInTree(const Node* node, std::vector<Ref<PackedScene>>* out_scenes) {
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
        CollectPackedScenesInTree(node->GetChild(static_cast<int>(i)), out_scenes);
    }
}

void CollectOwnedDescendantJoints(const Robot3D* robot, const Node* current, std::vector<const Joint3D*>* out_joints) {
    if (robot == nullptr || current == nullptr || out_joints == nullptr) {
        return;
    }
    if (current != robot && Object::PointerCastTo<Robot3D>(current) != nullptr) {
        return;
    }
    if (const auto* joint = Object::PointerCastTo<Joint3D>(current)) {
        out_joints->push_back(joint);
    }
    for (std::size_t i = 0; i < current->GetChildCount(); ++i) {
        CollectOwnedDescendantJoints(robot, current->GetChild(static_cast<int>(i)), out_joints);
    }
}

} // namespace

namespace detail {

ScopedOverrideRepairFailureInjection::ScopedOverrideRepairFailureInjection(
        OverrideRepairFailurePoint point,
        std::size_t target_step_index,
        bool trigger_once,
        bool also_fail_rollback)
    : prev_point_(g_failure_injection.point),
      prev_step_index_(g_failure_injection.step_index),
      prev_trigger_once_(g_failure_injection.trigger_once),
      prev_triggered_(g_failure_injection.triggered),
      prev_also_fail_rollback_(g_failure_injection.also_fail_rollback) {
    g_failure_injection.point = point;
    g_failure_injection.step_index = target_step_index;
    g_failure_injection.trigger_once = trigger_once;
    g_failure_injection.triggered = false;
    g_failure_injection.also_fail_rollback = also_fail_rollback;
}

ScopedOverrideRepairFailureInjection::~ScopedOverrideRepairFailureInjection() {
    g_failure_injection.point = prev_point_;
    g_failure_injection.step_index = prev_step_index_;
    g_failure_injection.trigger_once = prev_trigger_once_;
    g_failure_injection.triggered = prev_triggered_;
    g_failure_injection.also_fail_rollback = prev_also_fail_rollback_;
}

} // namespace detail

const char* OverrideRepairApplyStatusToString(OverrideRepairApplyStatus status) noexcept {
    switch (status) {
        case OverrideRepairApplyStatus::Applied:
            return "applied";
        case OverrideRepairApplyStatus::NothingToApply:
            return "nothing_to_apply";
        case OverrideRepairApplyStatus::StalePlan:
            return "stale_plan";
        case OverrideRepairApplyStatus::FailedRolledBack:
            return "failed_rolled_back";
        case OverrideRepairApplyStatus::FailedPartialChanges:
            return "failed_partial_changes";
    }
    return "nothing_to_apply";
}

bool IsOverrideRepairPlanFresh(
        const Node* instance_root,
        const OverrideRepairPlan& plan,
        std::string* out_reason) {
    auto fail = [&](std::string msg) {
        if (out_reason != nullptr) {
            *out_reason = std::move(msg);
        }
        return false;
    };

    if (!plan.valid) {
        return fail("Repair plan is invalid.");
    }
    if (instance_root == nullptr || instance_root->IsDeletedInUndo()) {
        return fail("Scene instance root is no longer valid.");
    }
    if (instance_root->GetInstanceId() != plan.instance_id) {
        return fail("Repair plan belongs to a different scene instance.");
    }
    if (!instance_root->GetSceneInstance().IsValid() ||
        Node::IsInheritedSceneInstanceNode(instance_root)) {
        return fail("Node is no longer an owning scene instance root.");
    }
    if (instance_root->GetSceneInstance().Get() != plan.scene_instance.Get()) {
        return fail("Scene instance asset reference changed since preview.");
    }
    if (CapturePackedSceneFingerprint(instance_root->GetSceneInstance()) != plan.scene_instance_fingerprint) {
        return fail("Scene instance PackedScene changed in place since preview.");
    }

    const OverrideRepairPlan current = BuildOverrideRepairPlan(instance_root);
    if (!current.valid) {
        return fail("Failed to rebuild current repair plan on scene instance.");
    }
    if (current.scene_instance_fingerprint != plan.scene_instance_fingerprint) {
        return fail("Scene instance fingerprint drifted since preview.");
    }
    if (current.safe_overrides.size() != plan.safe_overrides.size() ||
        current.safe_attachments.size() != plan.safe_attachments.size()) {
        return fail("Planned safe repair set changed since preview.");
    }
    for (std::size_t i = 0; i < plan.safe_overrides.size(); ++i) {
        if (!OverrideRepairActionsEqual(plan.safe_overrides[i], current.safe_overrides[i])) {
            return fail("Planned override repair #" + std::to_string(i) + " is stale.");
        }
    }
    for (std::size_t i = 0; i < plan.safe_attachments.size(); ++i) {
        if (!AttachmentRepairActionsEqual(plan.safe_attachments[i], current.safe_attachments[i])) {
            return fail("Planned attachment repair #" + std::to_string(i) + " is stale.");
        }
    }
    return true;
}

ApplyOverrideRepairPlanCommand::ApplyOverrideRepairPlanCommand(
        OverrideRepairPlan plan,
        std::shared_ptr<OverrideRepairApplyResult> result)
    : plan_(std::move(plan)),
      result_(std::move(result)) {
    if (result_ == nullptr) {
        result_ = std::make_shared<OverrideRepairApplyResult>();
    }
}

ApplyOverrideRepairPlanCommand::~ApplyOverrideRepairPlanCommand() = default;

std::string ApplyOverrideRepairPlanCommand::GetName() const {
    return "Apply Safe Override Repairs";
}

bool ApplyOverrideRepairPlanCommand::DidLastFailureMutateScene() const {
    return last_failure_mutated_scene_;
}

void ApplyOverrideRepairPlanCommand::CollectReferencedPackedScenes(
        std::vector<Ref<PackedScene>>* out_scenes) const {
    if (out_scenes == nullptr) {
        return;
    }
    if (plan_.scene_instance.IsValid()) {
        out_scenes->push_back(plan_.scene_instance);
    }
    for (const auto& att : executed_attachments_) {
        if (att.removed_attachment.subtree.IsValid()) {
            out_scenes->push_back(att.removed_attachment.subtree);
        }
        if (att.detached_owner != nullptr) {
            if (auto* detached = Object::PointerCastTo<Node>(ObjectDB::GetInstance(att.reattached_node_id))) {
                CollectPackedScenesInTree(detached, out_scenes);
            }
        }
    }
}

void ApplyOverrideRepairPlanCommand::UpdateResultCounts(
        const Node* instance_root,
        OverrideRepairApplyStatus status,
        std::string error) {
    if (result_ == nullptr) {
        return;
    }
    result_->status = status;
    result_->error = std::move(error);
    result_->remaining_overrides = CountNonAppliedOverrides(instance_root);
    result_->remaining_attachments =
            instance_root != nullptr ? instance_root->GetUnresolvedInstanceAttachments().size() : 0;
    if (status == OverrideRepairApplyStatus::Applied) {
        result_->applied_overrides = executed_overrides_.size();
        result_->applied_attachments = executed_attachments_.size();
        result_->changed = !executed_overrides_.empty() || !executed_attachments_.empty();
        result_->reattached_node_ids.clear();
        result_->reattached_node_ids.reserve(executed_attachments_.size());
        for (const auto& att : executed_attachments_) {
            result_->reattached_node_ids.push_back(att.reattached_node_id);
        }
    } else {
        result_->applied_overrides = 0;
        result_->applied_attachments = 0;
        result_->changed = false;
        result_->reattached_node_ids.clear();
    }
}

bool ApplyOverrideRepairPlanCommand::VerifyRealSceneFinalState(
        Node* instance_root,
        std::string* out_error) const {
    auto fail = [&](std::string msg) {
        if (out_error != nullptr) {
            *out_error = std::move(msg);
        }
        return false;
    };

    if (ShouldInjectFailure(detail::OverrideRepairFailurePoint::InitialFinalVerification)) {
        return fail("Injected final-state verification failure.");
    }
    if (instance_root == nullptr || instance_root->IsDeletedInUndo()) {
        return fail("Instance root is invalid after apply.");
    }

    // 1. Verify all mounted attachments are live, parented properly, and removed from unresolved list.
    for (const auto& att : executed_attachments_) {
        if (instance_root->TryGetUnresolvedInstanceAttachment(att.attachment_id, nullptr)) {
            return fail("Unresolved attachment id " + std::to_string(att.attachment_id) +
                        " still present after mount.");
        }
        Node* attach_parent = instance_root->ResolveOwnedOverrideTarget(att.new_parent_subpath);
        Node* mounted = Object::PointerCastTo<Node>(ObjectDB::GetInstance(att.reattached_node_id));
        if (attach_parent == nullptr ||
            attach_parent->GetInstanceId() != att.attached_parent_id ||
            mounted == nullptr ||
            mounted->IsDeletedInUndo() ||
            mounted->IsInheritedFromSceneInstance() ||
            mounted->GetParent() != attach_parent ||
            mounted->GetName() != att.attached_name) {
            return fail("Mounted attachment '" + att.attached_name + "' failed final hierarchy check.");
        }
    }

    // 2. Verify every applied override record and live authoring/serialized property value.
    std::unordered_set<std::string> touched_target_paths;
    std::vector<const Robot3D*> touched_robots;
    for (const auto& ov : executed_overrides_) {
        PropertyOverride live_rec;
        if (!instance_root->TryGetPropertyOverrideRecord(ov.new_target_path, ov.new_property, &live_rec) ||
            live_rec.status != PropertyOverrideStatus::Applied) {
            return fail("Repaired override '" + static_cast<std::string>(ov.new_target_path) + "." +
                        ov.new_property + "' is not Applied after execution.");
        }
        if (!Node::ArePropertyValuesEquivalent(live_rec.value, ov.original_value)) {
            return fail("Stored override value for '" + static_cast<std::string>(ov.new_target_path) + "." +
                        ov.new_property + "' drifted from its original value.");
        }

        Node* target_node = instance_root->ResolveOwnedOverrideTarget(ov.new_target_path);
        if (target_node == nullptr || target_node->GetInstanceId() != ov.target_node_id) {
            return fail("Target node '" + static_cast<std::string>(ov.new_target_path) +
                        "' identity changed during apply.");
        }

        const Variant live_authoring_value =
                ReadEffectiveAuthoringPropertyValue(target_node, ov.new_property);
        if (!live_authoring_value.is_valid() ||
            !Node::ArePropertyValuesEquivalent(live_authoring_value, ov.original_value)) {
            return fail("Final authoring value for '" + static_cast<std::string>(ov.new_target_path) + "." +
                        ov.new_property + "' diverged from intended value.");
        }

        if (const auto* joint = Object::PointerCastTo<Joint3D>(target_node)) {
            if (!std::isfinite(joint->GetMotionReferencePosition())) {
                return fail("Joint3D '" + joint->GetName() +
                            "' ended with non-finite motion_reference_position.");
            }
            if (ov.pre_joint_has_authored_motion_reference.value_or(false) &&
                ov.new_property != "motion_reference_position") {
                if (!joint->HasAuthoredMotionReference() ||
                    std::abs(joint->GetMotionReferencePosition() - *ov.pre_joint_motion_reference) > 1e-6) {
                    return fail("Joint3D '" + joint->GetName() +
                                "' authored motion_reference_position drifted during apply.");
                }
            }
        }

        if (ov.new_property == "mode") {
            if (const auto* robot = Object::PointerCastTo<Robot3D>(target_node)) {
                touched_robots.push_back(robot);
            }
        }

        touched_target_paths.insert(static_cast<std::string>(ov.new_target_path));
    }

    // 3. Verify all existing Applied overrides on every touched target node preserved their authoring values.
    for (const auto& entry : instance_root->GetPropertyOverrides()) {
        if (entry.status != PropertyOverrideStatus::Applied || !entry.value.is_valid()) {
            continue;
        }
        if (!touched_target_paths.contains(static_cast<std::string>(entry.target))) {
            continue;
        }
        Node* target_node = instance_root->ResolveOwnedOverrideTarget(entry.target);
        if (target_node == nullptr) {
            return fail("Existing applied override target '" + static_cast<std::string>(entry.target) +
                        "' disappeared during apply.");
        }
        const Variant live_val = ReadEffectiveAuthoringPropertyValue(target_node, entry.property);
        if (!live_val.is_valid() || !Node::ArePropertyValuesEquivalent(live_val, entry.value)) {
            return fail("Existing applied override '" + static_cast<std::string>(entry.target) + "." +
                        entry.property + "' was altered by repair batch.");
        }
    }

    // 4. If a Robot3D.mode was modified, verify descendant joints kept finite motion references
    //    and any existing Applied overrides on those joints remained faithful.
    for (const Robot3D* robot : touched_robots) {
        std::vector<const Joint3D*> joints;
        CollectOwnedDescendantJoints(robot, robot, &joints);
        for (const Joint3D* joint : joints) {
            if (!std::isfinite(joint->GetMotionReferencePosition())) {
                return fail("Descendant Joint3D '" + joint->GetName() +
                            "' ended with non-finite motion_reference_position.");
            }
            NodePath joint_path;
            if (PackedScene::NormalizeOverrideTarget(instance_root->GetPathTo(joint), &joint_path)) {
                for (const auto& entry : instance_root->GetPropertyOverrides()) {
                    if (entry.status == PropertyOverrideStatus::Applied &&
                        entry.target == joint_path &&
                        entry.value.is_valid()) {
                        const Variant live_val = ReadEffectiveAuthoringPropertyValue(joint, entry.property);
                        if (!live_val.is_valid() || !Node::ArePropertyValuesEquivalent(live_val, entry.value)) {
                            return fail("Descendant Joint3D applied override '" +
                                        static_cast<std::string>(joint_path) + "." + entry.property +
                                        "' diverged after Robot3D.mode change.");
                        }
                    }
                }
            }
        }
    }

    return true;
}

bool ApplyOverrideRepairPlanCommand::Do() {
    last_failure_mutated_scene_ = false;
    Node* instance_root = ResolveNodeForRepair(plan_.instance_id, GetName().c_str(), "scene instance");
    if (instance_root == nullptr) {
        UpdateResultCounts(nullptr, OverrideRepairApplyStatus::StalePlan,
                           "Scene instance root is no longer valid.");
        return false;
    }
    if (!has_executed_once_) {
        return DoInitial(instance_root);
    }
    return DoRedo(instance_root);
}

bool ApplyOverrideRepairPlanCommand::DoInitial(Node* instance_root) {
    // Stage A: Zero-mutation freshness validation & attachment pre-instantiation staging.
    std::string stale_reason;
    if (!IsOverrideRepairPlanFresh(instance_root, plan_, &stale_reason)) {
        UpdateResultCounts(instance_root, OverrideRepairApplyStatus::StalePlan, stale_reason);
        return false;
    }

    if (!plan_.HasSafeActions()) {
        UpdateResultCounts(instance_root, OverrideRepairApplyStatus::NothingToApply);
        return false;
    }

    struct StagedAttachment {
        Node* root_node{nullptr};
        Node* attach_parent{nullptr};
        AttachmentRepairAction action;
    };

    std::vector<StagedAttachment> staged_attachments;
    staged_attachments.reserve(plan_.safe_attachments.size());
    std::vector<Node*> all_pending_instantiated;

    auto cleanup_unmounted_staged = [&](std::size_t start_index) {
        for (std::size_t i = start_index; i < staged_attachments.size(); ++i) {
            if (staged_attachments[i].root_node != nullptr) {
                Object::Delete(staged_attachments[i].root_node);
                staged_attachments[i].root_node = nullptr;
            }
        }
    };

    for (const auto& att_action : plan_.safe_attachments) {
        Node* attach_parent = instance_root->ResolveOwnedOverrideTarget(att_action.new_parent_subpath);
        if (attach_parent == nullptr || attach_parent->GetInstanceId() != att_action.new_parent_node_id) {
            cleanup_unmounted_staged(0);
            UpdateResultCounts(instance_root, OverrideRepairApplyStatus::StalePlan,
                               "Mount parent is no longer available.");
            return false;
        }
        if (!attach_parent->IsChildNameAvailable(nullptr, att_action.effective_node_name)) {
            cleanup_unmounted_staged(0);
            UpdateResultCounts(instance_root, OverrideRepairApplyStatus::StalePlan,
                               "Destination mount parent already has a conflicting child name.");
            return false;
        }

        Node* root_node = att_action.subtree->InstantiateDeferred(&all_pending_instantiated);
        if (root_node == nullptr ||
            root_node->IsInheritedFromSceneInstance() ||
            root_node == attach_parent ||
            root_node->GetParent() != nullptr ||
            root_node->IsAncestorOf(attach_parent)) {
            if (root_node != nullptr) {
                Object::Delete(root_node);
            }
            cleanup_unmounted_staged(0);
            UpdateResultCounts(instance_root, OverrideRepairApplyStatus::FailedRolledBack,
                               "Failed to instantiate unresolved attachment subtree '" +
                                       att_action.node_name + "'.");
            return false;
        }

        std::string edit_error;
        if (!attach_parent->CanEditChildren(root_node, &edit_error)) {
            Object::Delete(root_node);
            cleanup_unmounted_staged(0);
            UpdateResultCounts(instance_root, OverrideRepairApplyStatus::FailedRolledBack,
                               edit_error.empty() ? "Mount parent rejected child edit." : edit_error);
            return false;
        }

        staged_attachments.push_back({root_node, attach_parent, att_action});
    }

    // Stage B: Capture pre-batch exact override & unresolved attachment snapshots.
    initial_scene_instance_id_ = instance_root->GetSceneInstance()->GetInstanceId();
    has_undo_baseline_ = false;
    undo_scene_instance_id_.reset();
    undo_scene_instance_fingerprint_.reset();
    pre_batch_overrides_ = instance_root->GetPropertyOverrides();
    pre_batch_attachments_ = instance_root->GetUnresolvedInstanceAttachments();
    executed_attachments_.clear();
    executed_overrides_.clear();
    executed_attachments_.reserve(staged_attachments.size());
    executed_overrides_.reserve(plan_.safe_overrides.size());

    std::map<ObjectID, std::vector<std::string>> touched_props_by_node;
    for (const auto& ov_action : plan_.safe_overrides) {
        touched_props_by_node[ov_action.target_node_id].push_back(ov_action.new_property);
    }

    auto rollback_initial = [&](std::size_t mounted_count,
                                std::size_t applied_override_count,
                                std::string error_message) -> bool {
        bool rollback_ok = !ShouldInjectFailure(detail::OverrideRepairFailurePoint::RollbackFailure);

        // 1. Reverse-undo applied overrides (Phase 3 -> Phase 2).
        for (std::size_t i = applied_override_count; i > 0; --i) {
            const auto& rec = executed_overrides_[i - 1];
            if (rollback_ok) {
                if (!instance_root->ClearPropertyOverride(rec.new_target_path, rec.new_property)) {
                    rollback_ok = false;
                }
                if (rec.pre_undo_state != nullptr) {
                    if (Node* target = instance_root->ResolveOwnedOverrideTarget(rec.new_target_path)) {
                        target->RestorePropertyUndoState(rec.new_property, *rec.pre_undo_state);
                    }
                }
            }
        }
        if (rollback_ok) {
            instance_root->ReplacePropertyOverrideRecordsExact(pre_batch_overrides_);
        }

        // 2. Detach & delete already-mounted attachment subtrees (zero OnSceneInstantiated() fired).
        for (std::size_t i = mounted_count; i > 0; --i) {
            const auto& att = executed_attachments_[i - 1];
            Node* mounted = Object::PointerCastTo<Node>(ObjectDB::GetInstance(att.reattached_node_id));
            Node* parent = Object::PointerCastTo<Node>(ObjectDB::GetInstance(att.attached_parent_id));
            if (rollback_ok) {
                if (mounted != nullptr && parent != nullptr && mounted->GetParent() == parent) {
                    parent->RemoveChild(mounted);
                }
                if (mounted != nullptr && mounted->GetParent() == nullptr) {
                    Object::Delete(mounted);
                } else if (mounted != nullptr) {
                    rollback_ok = false;
                }
            }
        }

        // 3. Delete any remaining unmounted staged attachment roots.
        cleanup_unmounted_staged(mounted_count);

        // 4. Restore exact pre-batch unresolved attachments list & order.
        if (rollback_ok) {
            instance_root->ReplaceUnresolvedInstanceAttachmentsExact(pre_batch_attachments_);
        }

        executed_attachments_.clear();
        executed_overrides_.clear();
        applied_ = false;
        last_failure_mutated_scene_ = !rollback_ok;
        UpdateResultCounts(
                instance_root,
                rollback_ok ? OverrideRepairApplyStatus::FailedRolledBack
                            : OverrideRepairApplyStatus::FailedPartialChanges,
                std::move(error_message));
        return false;
    };

    // Stage C - Phase 1: Mount staged attachments (OnSceneInstantiated() STILL deferred).
    struct Phase1MotionParentTransformCapture {
        bool captured{false};
        bool parent_motion_mode_enabled{false};
        JointType parent_joint_type{JointType::Fixed};
        Vector3 parent_axis{Vector3::UnitZ()};
        RealType parent_joint_position{0.0};
        RealType parent_motion_reference_position{0.0};
        Variant position;
        Variant rotation_degrees;
        Variant scale;
    };
    std::vector<Phase1MotionParentTransformCapture> phase1_root_transforms;
    phase1_root_transforms.reserve(staged_attachments.size());

    for (std::size_t i = 0; i < staged_attachments.size(); ++i) {
        auto& staged = staged_attachments[i];
        if (ShouldInjectFailure(detail::OverrideRepairFailurePoint::InitialAttachmentStep, i)) {
            return rollback_initial(
                    i, 0, "Injected attachment mount failure at step " + std::to_string(i) + ".");
        }

        UnresolvedInstanceAttachment removed_record;
        std::size_t removed_idx = 0;
        if (!instance_root->RemoveUnresolvedInstanceAttachment(
                    staged.action.attachment_id, &removed_record, &removed_idx)) {
            return rollback_initial(
                    i, 0, "Failed to remove unresolved attachment id " +
                                  std::to_string(staged.action.attachment_id) + ".");
        }

        if (!staged.attach_parent->AttachChild(staged.root_node, false, staged.action.effective_node_name) ||
            staged.root_node->GetParent() != staged.attach_parent) {
            instance_root->InsertUnresolvedInstanceAttachment(removed_idx, std::move(removed_record));
            return rollback_initial(
                    i, 0, "Failed to attach local subtree '" + staged.action.effective_node_name + "'.");
        }

        Phase1MotionParentTransformCapture p1_capture;
        if (const auto* parent_joint = Object::PointerCastTo<Joint3D>(staged.attach_parent);
            parent_joint != nullptr &&
            Object::PointerCastTo<Node3D>(staged.root_node) != nullptr) {
            p1_capture.captured = true;
            p1_capture.parent_motion_mode_enabled = parent_joint->IsMotionModeEnabled();
            p1_capture.parent_joint_type = parent_joint->GetJointType();
            p1_capture.parent_axis = parent_joint->GetAxis();
            p1_capture.parent_joint_position = parent_joint->GetJointPosition();
            p1_capture.parent_motion_reference_position = parent_joint->GetMotionReferencePosition();
            p1_capture.position = staged.root_node->Get("position");
            p1_capture.rotation_degrees = staged.root_node->Get("rotation_degrees");
            p1_capture.scale = staged.root_node->Get("scale");
        }
        phase1_root_transforms.push_back(std::move(p1_capture));

        ExecutedAttachmentRecord rec;
        rec.attachment_id = staged.action.attachment_id;
        rec.source_attachment_index = staged.action.source_attachment_index;
        rec.initial_attachment = removed_record;
        rec.initial_subtree_id = staged.action.subtree.IsValid()
                ? staged.action.subtree->GetInstanceId()
                : ObjectID{};
        rec.initial_subtree_fingerprint = staged.action.subtree_fingerprint;
        rec.initial_parent_state_snapshot = staged.action.parent_state_snapshot;
        rec.removed_attachment = std::move(removed_record);
        rec.removed_index = removed_idx;
        rec.reattached_node_id = staged.root_node->GetInstanceId();
        rec.attached_parent_id = staged.attach_parent->GetInstanceId();
        rec.new_parent_subpath = staged.action.new_parent_subpath;
        rec.attached_name = staged.root_node->GetName();
        rec.attached_index = static_cast<std::size_t>(staged.root_node->GetIndex());
        staged.root_node = nullptr; // Ownership transferred to attach_parent.
        executed_attachments_.push_back(std::move(rec));
    }

    // Stage C - Phases 2 & 3: Apply overrides in pre-sorted (deferred_restore, restore_priority) order.
    for (std::size_t i = 0; i < plan_.safe_overrides.size(); ++i) {
        const auto& ov_action = plan_.safe_overrides[i];
        if (ShouldInjectFailure(detail::OverrideRepairFailurePoint::InitialOverrideStep, i)) {
            return rollback_initial(
                    executed_attachments_.size(),
                    i,
                    "Injected override apply failure at step " + std::to_string(i) + ".");
        }

        Node* target_node = instance_root->ResolveOwnedOverrideTarget(ov_action.new_target_path);
        if (target_node == nullptr || target_node->GetInstanceId() != ov_action.target_node_id) {
            return rollback_initial(
                    executed_attachments_.size(),
                    i,
                    "Target node '" + static_cast<std::string>(ov_action.new_target_path) +
                            "' became unavailable during apply.");
        }

        PropertyOverride live_source;
        if (!instance_root->TryGetPropertyOverrideRecord(
                    ov_action.source_record.target, ov_action.source_record.property, &live_source)) {
            return rollback_initial(
                    executed_attachments_.size(),
                    i,
                    "Source override record '" + static_cast<std::string>(ov_action.source_record.target) +
                            "." + ov_action.source_record.property + "' disappeared during apply.");
        }

        ExecutedOverrideRecord rec;
        rec.source_override_index = ov_action.source_override_index;
        rec.previous_old_override = live_source;
        rec.target_node_id = target_node->GetInstanceId();
        rec.new_target_path = ov_action.new_target_path;
        rec.new_property = ov_action.new_property;
        rec.original_value = ov_action.original_value;
        rec.initial_source_resource_snapshot = CaptureVariantResourceSnapshot(live_source.value);
        rec.initial_original_resource_snapshot = ov_action.resource_value_snapshot;
        rec.snapshot_seed_properties = touched_props_by_node[ov_action.target_node_id];
        rec.initial_target_state_snapshot = ov_action.target_state_snapshot;
        rec.pre_undo_state = target_node->CapturePropertyUndoState(ov_action.new_property);
        if (const auto* joint = Object::PointerCastTo<Joint3D>(target_node)) {
            rec.pre_joint_motion_reference = joint->GetMotionReferencePosition();
            rec.pre_joint_has_authored_motion_reference = joint->HasAuthoredMotionReference();
        }

        if (!instance_root->ClearPropertyOverride(
                    ov_action.source_record.target, ov_action.source_record.property)) {
            return rollback_initial(
                    executed_attachments_.size(),
                    i,
                    "Failed to clear unresolved source override '" +
                            static_cast<std::string>(ov_action.source_record.target) + "." +
                            ov_action.source_record.property + "'.");
        }

        if (!instance_root->SetPropertyOverride(
                    ov_action.new_target_path, ov_action.new_property, ov_action.original_value)) {
            // Restore the cleared source override before rolling back prior steps.
            instance_root->RestorePropertyOverrideRecord(rec.previous_old_override);
            if (rec.pre_undo_state != nullptr) {
                target_node->RestorePropertyUndoState(ov_action.new_property, *rec.pre_undo_state);
            }
            return rollback_initial(
                    executed_attachments_.size(),
                    i,
                    "Destination '" + static_cast<std::string>(ov_action.new_target_path) + "." +
                            ov_action.new_property + "' rejected override value during apply.");
        }

        rec.post_undo_state = target_node->CapturePropertyUndoState(ov_action.new_property);
        executed_overrides_.push_back(std::move(rec));
    }

    // Stage C Final Verification on the live scene BEFORE Stage D callback dispatch.
    std::string verify_error;
    if (!VerifyRealSceneFinalState(instance_root, &verify_error)) {
        return rollback_initial(
                executed_attachments_.size(),
                executed_overrides_.size(),
                std::move(verify_error));
    }

    // Stage D: Commit & dispatch deferred OnSceneInstantiated() callbacks once.
    has_executed_once_ = true;
    applied_ = true;
    last_failure_mutated_scene_ = false;
    UpdateResultCounts(instance_root, OverrideRepairApplyStatus::Applied);
    PackedScene::DispatchSceneInstantiated(all_pending_instantiated);

    // Capture post-DoInitial attachment subtree baselines (normalized to pre-Phase-2/3 detached transform
    // if a Motion-mode Joint3D parent moved during Phase 3) so Redo catches tampering both before and after Undo.
    for (std::size_t i = 0; i < executed_attachments_.size(); ++i) {
        auto& att = executed_attachments_[i];
        Node* mounted = Object::PointerCastTo<Node>(ObjectDB::GetInstance(att.reattached_node_id));
        if (mounted == nullptr) {
            continue;
        }
        DetachedSubtreeStateSnapshot snap = detail::CaptureDetachedSubtreeStateSnapshot(mounted);
        if (i < phase1_root_transforms.size() &&
            phase1_root_transforms[i].captured &&
            !snap.nodes.empty()) {
            const auto* parent_joint =
                    Object::PointerCastTo<Joint3D>(ObjectDB::GetInstance(att.attached_parent_id));
            const auto& p1 = phase1_root_transforms[i];
            const bool parent_motion_changed =
                    parent_joint != nullptr &&
                    (parent_joint->IsMotionModeEnabled() != p1.parent_motion_mode_enabled ||
                     parent_joint->GetJointType() != p1.parent_joint_type ||
                     !parent_joint->GetAxis().isApprox(p1.parent_axis, CMP_EPSILON) ||
                     std::abs(parent_joint->GetJointPosition() - p1.parent_joint_position) > CMP_EPSILON ||
                     std::abs(parent_joint->GetMotionReferencePosition() - p1.parent_motion_reference_position) >
                             CMP_EPSILON);
            if (parent_motion_changed) {
                for (auto& [prop_name, prop_val] : snap.nodes[0].storage_properties) {
                    if (prop_name == "position" && p1.position.is_valid()) {
                        prop_val = p1.position;
                    } else if (prop_name == "rotation_degrees" && p1.rotation_degrees.is_valid()) {
                        prop_val = p1.rotation_degrees;
                    } else if (prop_name == "scale" && p1.scale.is_valid()) {
                        prop_val = p1.scale;
                    }
                }
            }
        }
        att.initial_detached_subtree_snapshot = std::move(snap);
    }
    return true;
}

bool ApplyOverrideRepairPlanCommand::DoRedo(Node* instance_root) {
    auto reject_stale_redo = [&](std::string reason) -> bool {
        UpdateResultCounts(instance_root, OverrideRepairApplyStatus::StalePlan, std::move(reason));
        return false;
    };

    if (applied_) {
        return false;
    }
    if (!instance_root->GetSceneInstance().IsValid() ||
        Node::IsInheritedSceneInstanceNode(instance_root)) {
        return reject_stale_redo("Node is no longer an owning scene instance root.");
    }
    if (instance_root->GetSceneInstance().Get() != plan_.scene_instance.Get() ||
        instance_root->GetSceneInstance()->GetInstanceId() != initial_scene_instance_id_ ||
        (undo_scene_instance_id_.has_value() &&
         instance_root->GetSceneInstance()->GetInstanceId() != *undo_scene_instance_id_)) {
        return reject_stale_redo("Scene instance asset reference changed since undo.");
    }
    const PackedSceneFingerprint live_scene_fp =
            CapturePackedSceneFingerprint(instance_root->GetSceneInstance());
    if (live_scene_fp != plan_.scene_instance_fingerprint ||
        (undo_scene_instance_fingerprint_.has_value() &&
         live_scene_fp != *undo_scene_instance_fingerprint_)) {
        return reject_stale_redo(
                "Scene instance PackedScene or an internal resource changed in place since undo.");
    }

    // Pre-check all tombstoned attachments, source records/fingerprints, and target states before mutating.
    for (const auto& att : executed_attachments_) {
        Node* attach_parent = instance_root->ResolveOwnedOverrideTarget(att.new_parent_subpath);
        if (attach_parent == nullptr || attach_parent->GetInstanceId() != att.attached_parent_id) {
            return reject_stale_redo("Attachment mount parent is no longer available for redo.");
        }
        UnresolvedInstanceAttachment live_att;
        if (!instance_root->TryGetUnresolvedInstanceAttachment(att.attachment_id, &live_att)) {
            return reject_stale_redo("Unresolved attachment record is no longer present for redo.");
        }
        if (!detail::UnresolvedInstanceAttachmentsEqual(live_att, att.initial_attachment) ||
            (att.undo_attachment.has_value() &&
             !detail::UnresolvedInstanceAttachmentsEqual(live_att, *att.undo_attachment))) {
            return reject_stale_redo("Unresolved attachment record changed since undo.");
        }
        if (!live_att.subtree.IsValid() ||
            live_att.subtree->GetInstanceId() != att.initial_subtree_id) {
            return reject_stale_redo("Unresolved attachment subtree reference changed since undo.");
        }
        const PackedSceneFingerprint live_subtree_fp = CapturePackedSceneFingerprint(live_att.subtree);
        if (live_subtree_fp != att.initial_subtree_fingerprint ||
            (att.undo_subtree_fingerprint.has_value() &&
             live_subtree_fp != *att.undo_subtree_fingerprint)) {
            return reject_stale_redo(
                    "Unresolved attachment subtree or an internal resource changed in place since undo.");
        }
        Node* node = ResolveNodeForRepair(att.reattached_node_id, GetName().c_str(), "reattached child", true);
        if (node == nullptr ||
            node->GetParent() != nullptr ||
            !node->IsDeletedInUndo() ||
            !att.detached_owner ||
            node->IsInheritedFromSceneInstance() ||
            node == attach_parent ||
            node->IsAncestorOf(attach_parent)) {
            return reject_stale_redo("Tombstoned attachment subtree is no longer valid for redo.");
        }
        const DetachedSubtreeStateSnapshot live_subtree_snap =
                detail::CaptureDetachedSubtreeStateSnapshot(node);
        if (live_subtree_snap.Empty() ||
            !att.initial_detached_subtree_snapshot.has_value() ||
            live_subtree_snap != *att.initial_detached_subtree_snapshot ||
            (att.undo_detached_subtree_snapshot.has_value() &&
             live_subtree_snap != *att.undo_detached_subtree_snapshot)) {
            return reject_stale_redo(
                    "Tombstoned attachment subtree state, resources, or topology changed since undo.");
        }
        if (!attach_parent->CanEditChildren(node) ||
            !attach_parent->IsChildNameAvailable(node, att.attached_name)) {
            return reject_stale_redo("Attachment mount parent is locked or child name is occupied for redo.");
        }
        const TargetNodeStateSnapshot live_parent_snap = detail::CaptureTargetNodeStateSnapshot(
                instance_root, attach_parent, att.new_parent_subpath, {}, true);
        if (live_parent_snap != att.initial_parent_state_snapshot ||
            (att.undo_parent_state_snapshot.has_value() &&
             live_parent_snap != *att.undo_parent_state_snapshot)) {
            return reject_stale_redo("Attachment mount parent state changed since undo.");
        }
    }

    for (const auto& ov : executed_overrides_) {
        Node* target_node = instance_root->ResolveOwnedOverrideTarget(ov.new_target_path);
        if (target_node == nullptr || target_node->GetInstanceId() != ov.target_node_id) {
            return reject_stale_redo("Override target node is no longer available for redo.");
        }
        PropertyOverride live_source;
        if (!instance_root->TryGetPropertyOverrideRecord(
                    ov.previous_old_override.target, ov.previous_old_override.property, &live_source)) {
            return reject_stale_redo("Source override record is no longer present for redo.");
        }
        if (!detail::PropertyOverrideRecordsEqual(live_source, ov.previous_old_override) ||
            (ov.undo_source_override.has_value() &&
             !detail::PropertyOverrideRecordsEqual(live_source, *ov.undo_source_override))) {
            return reject_stale_redo("Source override record value or status changed since undo.");
        }
        const auto live_source_res_snap = CaptureVariantResourceSnapshot(live_source.value);
        if (live_source_res_snap != ov.initial_source_resource_snapshot ||
            (has_undo_baseline_ && live_source_res_snap != ov.undo_source_resource_snapshot)) {
            return reject_stale_redo("Source override resource mutated in place since undo.");
        }
        const auto live_orig_res_snap = CaptureVariantResourceSnapshot(ov.original_value);
        if (live_orig_res_snap != ov.initial_original_resource_snapshot) {
            return reject_stale_redo("Resolved override resource mutated in place since undo.");
        }
        if (instance_root->TryGetPropertyOverrideRecord(ov.new_target_path, ov.new_property, nullptr)) {
            return reject_stale_redo("Destination override slot became occupied before redo.");
        }
        if (!target_node->CanEditProperty(ov.new_property)) {
            return reject_stale_redo("Override target property is locked before redo.");
        }
        const TargetNodeStateSnapshot live_target_snap = detail::CaptureTargetNodeStateSnapshot(
                instance_root, target_node, ov.new_target_path, ov.snapshot_seed_properties, true);
        if (live_target_snap != ov.initial_target_state_snapshot ||
            (ov.undo_target_state_snapshot.has_value() &&
             live_target_snap != *ov.undo_target_state_snapshot)) {
            return reject_stale_redo("Override target node state changed since undo.");
        }
    }

    auto rollback_redo = [&](std::size_t resurrected_count,
                             std::size_t redone_override_count) -> bool {
        bool rollback_ok = !ShouldInjectFailure(detail::OverrideRepairFailurePoint::RollbackFailure);

        // Reverse overrides first (Phase 3 -> Phase 2).
        for (std::size_t i = redone_override_count; i > 0; --i) {
            const auto& ov = executed_overrides_[i - 1];
            if (rollback_ok) {
                if (!instance_root->ClearPropertyOverride(ov.new_target_path, ov.new_property)) {
                    rollback_ok = false;
                }
                if (ov.pre_undo_state != nullptr) {
                    if (Node* target = instance_root->ResolveOwnedOverrideTarget(ov.new_target_path)) {
                        target->RestorePropertyUndoState(ov.new_property, *ov.pre_undo_state);
                    }
                }
            }
        }
        if (rollback_ok && redone_override_count > 0) {
            std::vector<std::size_t> indices;
            indices.reserve(redone_override_count);
            for (std::size_t i = 0; i < redone_override_count; ++i) {
                indices.push_back(i);
            }
            std::sort(indices.begin(), indices.end(), [&](std::size_t a, std::size_t b) {
                return executed_overrides_[a].source_override_index <
                       executed_overrides_[b].source_override_index;
            });
            for (const std::size_t idx : indices) {
                if (!instance_root->InsertPropertyOverrideRecordAt(
                            executed_overrides_[idx].source_override_index,
                            executed_overrides_[idx].previous_old_override)) {
                    rollback_ok = false;
                }
            }
        }

        // Re-tombstone already-resurrected attachments in reverse order.
        if (rollback_ok && resurrected_count > 0) {
            for (std::size_t i = resurrected_count; i > 0; --i) {
                auto& att = executed_attachments_[i - 1];
                Node* node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(att.reattached_node_id));
                Node* parent = Object::PointerCastTo<Node>(ObjectDB::GetInstance(att.attached_parent_id));
                if (node == nullptr || parent == nullptr || node->GetParent() != parent) {
                    rollback_ok = false;
                    break;
                }
                parent->RemoveChild(node);
                att.detached_owner = node->RetainWhileDetached();
                node->SetDeletedInUndo(true);
            }
            if (rollback_ok) {
                std::vector<std::size_t> att_indices;
                att_indices.reserve(resurrected_count);
                for (std::size_t i = 0; i < resurrected_count; ++i) {
                    att_indices.push_back(i);
                }
                std::sort(att_indices.begin(), att_indices.end(), [&](std::size_t a, std::size_t b) {
                    return executed_attachments_[a].source_attachment_index <
                           executed_attachments_[b].source_attachment_index;
                });
                for (const std::size_t idx : att_indices) {
                    auto& att = executed_attachments_[idx];
                    const std::size_t insert_pos = std::min(
                            att.source_attachment_index,
                            instance_root->GetUnresolvedInstanceAttachments().size());
                    if (!instance_root->InsertUnresolvedInstanceAttachment(
                                insert_pos, att.removed_attachment)) {
                        rollback_ok = false;
                    }
                }
            }
        }

        applied_ = false;
        last_failure_mutated_scene_ = !rollback_ok;
        UpdateResultCounts(
                instance_root,
                rollback_ok ? OverrideRepairApplyStatus::FailedRolledBack
                            : OverrideRepairApplyStatus::FailedPartialChanges,
                rollback_ok ? "Redo failed and rolled back cleanly."
                            : "Redo failed and rollback left partial changes.");
        return false;
    };

    // Phase 1: Resurrect tombstoned attachments preserving ObjectID & sibling index (no OnSceneInstantiated).
    for (std::size_t i = 0; i < executed_attachments_.size(); ++i) {
        auto& att = executed_attachments_[i];
        if (ShouldInjectFailure(detail::OverrideRepairFailurePoint::RedoAttachmentStep, i)) {
            return rollback_redo(i, 0);
        }

        Node* attach_parent = instance_root->ResolveOwnedOverrideTarget(att.new_parent_subpath);
        Node* node = ResolveNodeForRepair(att.reattached_node_id, GetName().c_str(), "reattached child", true);
        if (attach_parent == nullptr || node == nullptr) {
            return rollback_redo(i, 0);
        }

        UnresolvedInstanceAttachment removed_record;
        std::size_t removed_idx = 0;
        if (!instance_root->RemoveUnresolvedInstanceAttachment(att.attachment_id, &removed_record, &removed_idx)) {
            return rollback_redo(i, 0);
        }

        node->SetDeletedInUndo(false);
        if (!attach_parent->AttachChild(node, false, att.attached_name) ||
            node->GetParent() != attach_parent) {
            node->SetDeletedInUndo(true);
            instance_root->InsertUnresolvedInstanceAttachment(removed_idx, std::move(removed_record));
            return rollback_redo(i, 0);
        }
        if (attach_parent->GetChildCount() > 0) {
            const std::size_t clamped_index =
                    std::min(att.attached_index, attach_parent->GetChildCount() - 1);
            attach_parent->MoveChild(node, static_cast<int>(clamped_index));
        }
        att.removed_attachment = std::move(removed_record);
        att.removed_index = removed_idx;
        att.detached_owner.reset();
    }

    // Phases 2 & 3: Re-apply overrides.
    for (std::size_t i = 0; i < executed_overrides_.size(); ++i) {
        auto& ov = executed_overrides_[i];
        if (ShouldInjectFailure(detail::OverrideRepairFailurePoint::RedoOverrideStep, i)) {
            return rollback_redo(executed_attachments_.size(), i);
        }

        Node* target_node = instance_root->ResolveOwnedOverrideTarget(ov.new_target_path);
        if (target_node == nullptr) {
            return rollback_redo(executed_attachments_.size(), i);
        }
        if (!instance_root->ClearPropertyOverride(
                    ov.previous_old_override.target, ov.previous_old_override.property)) {
            return rollback_redo(executed_attachments_.size(), i);
        }
        if (!instance_root->SetPropertyOverride(ov.new_target_path, ov.new_property, ov.original_value)) {
            instance_root->InsertPropertyOverrideRecordAt(ov.source_override_index, ov.previous_old_override);
            return rollback_redo(executed_attachments_.size(), i);
        }
        if (ov.post_undo_state != nullptr) {
            target_node->RestorePropertyUndoState(ov.new_property, *ov.post_undo_state);
        }
    }

    std::string verify_error;
    if (!VerifyRealSceneFinalState(instance_root, &verify_error)) {
        return rollback_redo(executed_attachments_.size(), executed_overrides_.size());
    }

    applied_ = true;
    last_failure_mutated_scene_ = false;
    UpdateResultCounts(instance_root, OverrideRepairApplyStatus::Applied);
    return true;
}

bool ApplyOverrideRepairPlanCommand::Undo() {
    last_failure_mutated_scene_ = false;
    if (!has_executed_once_ || !applied_) {
        return false;
    }

    Node* instance_root = ResolveNodeForRepair(plan_.instance_id, GetName().c_str(), "scene instance");
    if (instance_root == nullptr ||
        !instance_root->GetSceneInstance().IsValid() ||
        Node::IsInheritedSceneInstanceNode(instance_root)) {
        return false;
    }

    // Pre-check structural invariants that do not depend on Phase 3 edit locks.
    for (const auto& att : executed_attachments_) {
        Node* attach_parent = ResolveNodeForRepair(att.attached_parent_id, GetName().c_str(), "mount parent");
        Node* mounted = ResolveNodeForRepair(att.reattached_node_id, GetName().c_str(), "reattached child");
        if (attach_parent == nullptr ||
            mounted == nullptr ||
            Node::IsInheritedSceneInstanceNode(mounted) ||
            mounted->GetParent() != attach_parent) {
            return false;
        }
        if (instance_root->TryGetUnresolvedInstanceAttachment(att.attachment_id, nullptr)) {
            return false;
        }
    }
    for (const auto& ov : executed_overrides_) {
        if (!instance_root->TryGetPropertyOverrideRecord(ov.new_target_path, ov.new_property, nullptr)) {
            return false;
        }
    }

    // Track exact progress so a mid-Undo failure can cleanly recover forward to post-Do state.
    std::vector<std::size_t> undone_override_indices;
    std::vector<std::size_t> undone_attachment_indices;
    bool restored_old_override_records = false;

    auto recover_forward = [&]() -> bool {
        bool recovered = !ShouldInjectFailure(detail::OverrideRepairFailurePoint::RollbackFailure);

        // 1. Resurrect any tombstoned attachments in forward order.
        if (recovered && !undone_attachment_indices.empty()) {
            std::vector<std::size_t> forward_att = undone_attachment_indices;
            std::sort(forward_att.begin(), forward_att.end());
            for (const std::size_t idx : forward_att) {
                auto& att = executed_attachments_[idx];
                Node* attach_parent = instance_root->ResolveOwnedOverrideTarget(att.new_parent_subpath);
                Node* node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(att.reattached_node_id));
                if (attach_parent == nullptr || node == nullptr || !att.detached_owner) {
                    recovered = false;
                    break;
                }
                instance_root->RemoveUnresolvedInstanceAttachment(att.attachment_id, nullptr, nullptr);
                node->SetDeletedInUndo(false);
                if (!attach_parent->AttachChild(node, false, att.attached_name) ||
                    node->GetParent() != attach_parent) {
                    node->SetDeletedInUndo(true);
                    recovered = false;
                    break;
                }
                if (attach_parent->GetChildCount() > 0) {
                    const std::size_t clamped_index =
                            std::min(att.attached_index, attach_parent->GetChildCount() - 1);
                    attach_parent->MoveChild(node, static_cast<int>(clamped_index));
                }
                att.detached_owner.reset();
            }
        }

        // 2. Re-apply any undone overrides in forward order (Phase 2 -> Phase 3).
        if (recovered && !undone_override_indices.empty()) {
            std::vector<std::size_t> forward_ov = undone_override_indices;
            std::sort(forward_ov.begin(), forward_ov.end());
            for (const std::size_t idx : forward_ov) {
                const auto& ov = executed_overrides_[idx];
                if (restored_old_override_records) {
                    instance_root->ClearPropertyOverride(
                            ov.previous_old_override.target, ov.previous_old_override.property);
                }
                if (!instance_root->SetPropertyOverride(
                            ov.new_target_path, ov.new_property, ov.original_value)) {
                    recovered = false;
                    break;
                }
                if (ov.post_undo_state != nullptr) {
                    if (Node* target = instance_root->ResolveOwnedOverrideTarget(ov.new_target_path)) {
                        target->RestorePropertyUndoState(ov.new_property, *ov.post_undo_state);
                    }
                }
            }
        }

        applied_ = true;
        last_failure_mutated_scene_ = !recovered;
        return false;
    };

    // 1. Undo overrides in reverse order (Phase 3 -> Phase 2) so deferred Motion locks release first.
    for (std::size_t i = executed_overrides_.size(); i > 0; --i) {
        const std::size_t idx = i - 1;
        const auto& ov = executed_overrides_[idx];
        if (ShouldInjectFailure(detail::OverrideRepairFailurePoint::UndoOverrideStep, idx)) {
            return recover_forward();
        }
        if (!instance_root->ClearPropertyOverride(ov.new_target_path, ov.new_property)) {
            return recover_forward();
        }
        if (ov.pre_undo_state != nullptr) {
            if (Node* target = instance_root->ResolveOwnedOverrideTarget(ov.new_target_path)) {
                target->RestorePropertyUndoState(ov.new_property, *ov.pre_undo_state);
            }
        }
        undone_override_indices.push_back(idx);
    }

    // 2. Re-insert original unresolved override records in ascending original index order.
    if (!executed_overrides_.empty()) {
        std::vector<std::size_t> ascending(executed_overrides_.size());
        for (std::size_t i = 0; i < executed_overrides_.size(); ++i) {
            ascending[i] = i;
        }
        std::sort(ascending.begin(), ascending.end(), [&](std::size_t a, std::size_t b) {
            return executed_overrides_[a].source_override_index <
                   executed_overrides_[b].source_override_index;
        });
        for (const std::size_t idx : ascending) {
            const auto& ov = executed_overrides_[idx];
            if (!instance_root->InsertPropertyOverrideRecordAt(
                        ov.source_override_index, ov.previous_old_override)) {
                restored_old_override_records = true;
                return recover_forward();
            }
        }
        restored_old_override_records = true;
    }

    // 3. Undo attachments in reverse order (Phase 1): move mounted roots to DetachedNodeOwner tombstones.
    for (std::size_t i = executed_attachments_.size(); i > 0; --i) {
        const std::size_t idx = i - 1;
        auto& att = executed_attachments_[idx];
        if (ShouldInjectFailure(detail::OverrideRepairFailurePoint::UndoAttachmentStep, idx)) {
            return recover_forward();
        }
        Node* attach_parent = ResolveNodeForRepair(att.attached_parent_id, GetName().c_str(), "mount parent");
        Node* mounted = ResolveNodeForRepair(att.reattached_node_id, GetName().c_str(), "reattached child");
        if (attach_parent == nullptr || mounted == nullptr || mounted->GetParent() != attach_parent) {
            return recover_forward();
        }
        if (!attach_parent->CanEditChildren(mounted)) {
            return recover_forward();
        }

        att.attached_index = static_cast<std::size_t>(mounted->GetIndex());
        attach_parent->RemoveChild(mounted);
        att.detached_owner = mounted->RetainWhileDetached();
        mounted->SetDeletedInUndo(true);
        undone_attachment_indices.push_back(idx);
    }

    // 4. Re-insert removed unresolved attachments in ascending original index order.
    if (!executed_attachments_.empty()) {
        std::vector<std::size_t> ascending(executed_attachments_.size());
        for (std::size_t i = 0; i < executed_attachments_.size(); ++i) {
            ascending[i] = i;
        }
        std::sort(ascending.begin(), ascending.end(), [&](std::size_t a, std::size_t b) {
            return executed_attachments_[a].source_attachment_index <
                   executed_attachments_[b].source_attachment_index;
        });
        for (const std::size_t idx : ascending) {
            const auto& att = executed_attachments_[idx];
            const std::size_t insert_pos = std::min(
                    att.source_attachment_index, instance_root->GetUnresolvedInstanceAttachments().size());
            if (!instance_root->InsertUnresolvedInstanceAttachment(insert_pos, att.removed_attachment)) {
                return recover_forward();
            }
        }
    }

    // 5. Capture post-Undo verification baseline so Redo detects any drift occurring after Undo.
    undo_scene_instance_id_ = instance_root->GetSceneInstance()->GetInstanceId();
    undo_scene_instance_fingerprint_ = CapturePackedSceneFingerprint(instance_root->GetSceneInstance());
    for (auto& att : executed_attachments_) {
        UnresolvedInstanceAttachment live_att;
        if (instance_root->TryGetUnresolvedInstanceAttachment(att.attachment_id, &live_att)) {
            att.undo_attachment = live_att;
            att.undo_subtree_fingerprint = CapturePackedSceneFingerprint(live_att.subtree);
        } else {
            att.undo_attachment.reset();
            att.undo_subtree_fingerprint.reset();
        }
        Node* attach_parent = instance_root->ResolveOwnedOverrideTarget(att.new_parent_subpath);
        Node* node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(att.reattached_node_id));
        const bool parent_edit_ok =
                (attach_parent != nullptr && node != nullptr) ? attach_parent->CanEditChildren(node) : false;
        att.undo_parent_state_snapshot = detail::CaptureTargetNodeStateSnapshot(
                instance_root, attach_parent, att.new_parent_subpath, {}, parent_edit_ok);
        if (node != nullptr) {
            att.undo_detached_subtree_snapshot = detail::CaptureDetachedSubtreeStateSnapshot(node);
        } else {
            att.undo_detached_subtree_snapshot.reset();
        }
    }
    for (auto& ov : executed_overrides_) {
        PropertyOverride live_source;
        if (instance_root->TryGetPropertyOverrideRecord(
                    ov.previous_old_override.target, ov.previous_old_override.property, &live_source)) {
            ov.undo_source_override = live_source;
            ov.undo_source_resource_snapshot = CaptureVariantResourceSnapshot(live_source.value);
        } else {
            ov.undo_source_override.reset();
            ov.undo_source_resource_snapshot.reset();
        }
        Node* target_node = instance_root->ResolveOwnedOverrideTarget(ov.new_target_path);
        const bool prop_edit_ok =
                (target_node != nullptr) ? target_node->CanEditProperty(ov.new_property) : false;
        ov.undo_target_state_snapshot = detail::CaptureTargetNodeStateSnapshot(
                instance_root, target_node, ov.new_target_path, ov.snapshot_seed_properties, prop_edit_ok);
    }
    has_undo_baseline_ = true;

    applied_ = false;
    last_failure_mutated_scene_ = false;
    return true;
}

bool ApplyOverrideRepairPlanCommand::Rollback() {
    return Undo();
}

OverrideRepairApplyResult ApplyOverrideRepairPlan(
        Node* instance_root,
        const OverrideRepairPlan& plan,
        SceneCommandStack* command_stack) {
    OverrideRepairApplyResult result;
    result.remaining_overrides = CountNonAppliedOverrides(instance_root);
    result.remaining_attachments =
            instance_root != nullptr ? instance_root->GetUnresolvedInstanceAttachments().size() : 0;

    std::string stale_reason;
    if (!IsOverrideRepairPlanFresh(instance_root, plan, &stale_reason)) {
        result.status = OverrideRepairApplyStatus::StalePlan;
        result.error = std::move(stale_reason);
        return result;
    }

    if (!plan.HasSafeActions()) {
        result.status = OverrideRepairApplyStatus::NothingToApply;
        return result;
    }

    auto shared_result = std::make_shared<OverrideRepairApplyResult>();
    auto command = std::make_unique<ApplyOverrideRepairPlanCommand>(plan, shared_result);
    if (command_stack != nullptr) {
        // Never touch `command` after Execute(): SetMaxHistorySize(0) destroys it synchronously.
        (void)command_stack->Execute(std::move(command));
    } else {
        (void)command->Do();
    }
    return *shared_result;
}

OverrideRepairApplyResult ApplySafeOverrideRepairs(
        Node* instance_root,
        SceneCommandStack* command_stack) {
    const OverrideRepairPlan fresh_plan = BuildOverrideRepairPlan(instance_root);
    if (!fresh_plan.valid) {
        OverrideRepairApplyResult result;
        result.status = OverrideRepairApplyStatus::NothingToApply;
        result.error = "Node is not an owning scene instance root.";
        return result;
    }
    return ApplyOverrideRepairPlan(instance_root, fresh_plan, command_stack);
}

} // namespace gobot
