/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 22-11-6
 * SPDX-License-Identifier: Apache-2.0
 */


#pragma once

#include <unordered_map>

#include "gobot/editor/property_inspector/editor_inspector.hpp"
#include "gobot/editor/property_inspector/variant_cache.hpp"
#include "gobot/editor/property_inspector/editor_property.hpp"
#include "gobot/scene/imgui_node.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/scene_identity.hpp"
#include "gobot/scene/scene_override_repair.hpp"
#include "gobot/core/ref_counted.hpp"

namespace gobot {

class GOBOT_EXPORT EditorInspectorGroup : public ImGuiNode {
    GOBCLASS(EditorInspectorGroup, ImGuiNode)

public:
    EditorInspectorGroup(std::string group_name, bool default_open = true);

    [[nodiscard]] const std::string& GetGroupName() const { return group_name_; }

    [[nodiscard]] bool IsDefaultOpen() const { return default_open_; }

    void SetFilteredVisible(bool visible) { filtered_visible_ = visible; }

    [[nodiscard]] bool IsFilteredVisible() const { return filtered_visible_; }

    void SetForceOpenForFilter(bool force_open) { force_open_for_filter_ = force_open; }

    [[nodiscard]] bool IsEffectivelyVisible() const;

protected:
    bool Begin() override;

    void End() override;

private:
    std::string group_name_;
    bool default_open_{true};
    bool filtered_visible_{true};
    bool force_open_for_filter_{false};
    bool tree_open_{false};
};

class GOBOT_EXPORT EditorInspectorSection : public ImGuiNode {
    GOBCLASS(EditorInspectorSection, ImGuiNode)

public:
    explicit EditorInspectorSection(Type type);

    [[nodiscard]] Type GetSectionType() const { return type_; }

    void SetFilteredVisible(bool visible) { filtered_visible_ = visible; }

    [[nodiscard]] bool IsFilteredVisible() const;

    [[nodiscard]] bool IsEffectivelyVisible() const;

protected:
    bool Begin() override;

    void End() override;

private:
    Type type_;
    bool filtered_visible_{true};
};

class EditorInspectorPlugin : public RefCounted {
    GOBCLASS(EditorInspectorPlugin, RefCounted)
public:
    virtual bool CanHandle(VariantCache& variant_cache) = 0;

    virtual bool ParseProperty(std::unique_ptr<VariantDataModel> variant_data) = 0;

    void AddEditor(ImGuiNode* editor) {
        added_editors_.emplace_back(editor);
    }

    const std::vector<ImGuiNode*>& GetAddEditors() const {
        return added_editors_;
    }

    std::vector<ImGuiNode*>& GetAddEditors() {
        return added_editors_;
    }


public:
    std::vector<ImGuiNode*> added_editors_{};
};


class EngineContext;
class PropertyDataModel;

struct OverrideWarningEntry {
    NodePath target;
    std::string property;
    PropertyOverrideStatus status{PropertyOverrideStatus::Unresolved};
    std::string value_preview;
    std::string full_value_text;
};

struct ActiveOverrideEntry {
    ObjectID instance_root_id{};
    NodePath target;
    std::string property;
    std::string value_preview;
    std::string inherited_preview;
    bool has_inherited_value{false};
};

struct InspectorOverrideRebindCandidate {
    NodePath target;
    std::string node_name;
    std::string node_type;
    std::string property;
    bool exact_property_match{false};
    RepairMatchConfidence confidence{RepairMatchConfidence::Low};
    RepairMatchReason match_reason{RepairMatchReason::CompatibleFallback};
    bool slot_occupied{false};
    bool value_would_change{false};
    std::string original_value_preview;
    std::string expected_effective_value_preview;
};

struct UnresolvedAttachmentWarningEntry {
    std::uint64_t attachment_id{0};
    NodePath parent_subpath;
    std::string node_name;
    std::string node_type;
    UnresolvedAttachmentReason reason{UnresolvedAttachmentReason::MissingParent};
    std::size_t subtree_node_count{0};
};

struct InspectorAttachmentReattachCandidate {
    NodePath parent_subpath;
    std::string node_name;
    std::string node_type;
    bool matches_original_parent{false};
    bool has_name_conflict{false};
    std::string suggested_name;
    RepairMatchConfidence confidence{RepairMatchConfidence::Low};
    RepairMatchReason match_reason{RepairMatchReason::CompatibleFallback};
};

struct InspectorGroupChip {
    std::string name;
    bool in_all_targets{true};
    bool has_persistent{false};
    bool persistent_in_all{false};
    bool has_runtime{false};
    bool runtime_only{false};
};

enum class InspectorEditScopeKind {
    None = 0,
    SourceLocalNode = 1,
    InstanceRootOverride = 2,
    InheritedNodeOverride = 3,
    RuntimeReadOnly = 4,
    MixedMultiSelection = 5,
};

struct GOBOT_EXPORT InspectorEditScopeInfo {
    InspectorEditScopeKind kind{InspectorEditScopeKind::None};
    std::string badge_text;
    std::string detail_text;
    std::string owning_instance_name;
    std::string source_scene_path;
    std::string relative_override_path;
};

struct InspectorGroupsSummary {
    bool visible{false};
    bool read_only{false};
    bool is_multi_target{false};
    std::size_t target_count{0};
    InspectorEditScopeInfo edit_scope;
    PropertyProvenance provenance{PropertyProvenance::ClassDefault};
    bool is_scene_instance_property{false};
    bool can_revert_to_source{false};
    bool can_clear_all{false};
    bool has_explicit_empty_override{false};
    std::vector<InspectorGroupChip> chips;
    std::vector<std::string> autocomplete_suggestions;
};

struct GOBOT_EXPORT InspectorSemanticLabelSummary {
    bool visible{false};
    bool read_only{false};
    bool is_multi_target{false};
    bool is_mixed_value{false};
    std::size_t target_count{0};
    InspectorEditScopeInfo edit_scope;
    std::string value;
    PropertyProvenance provenance{PropertyProvenance::ClassDefault};
    bool is_scene_instance_property{false};
    bool can_revert_to_source{false};
    bool has_explicit_empty_override{false};
    std::vector<std::string> autocomplete_suggestions;
};

struct GOBOT_EXPORT InspectorIdentitySummary {
    bool visible{false};
    bool read_only{false};
    bool is_multi_target{false};
    std::size_t target_count{0};
    std::size_t missing_stable_id_count{0};
    std::size_t path_fallback_count{0};
    InspectorEditScopeInfo edit_scope;
    std::string authored_stable_id;
    std::string resolved_stable_key;
    std::uint64_t resolved_stable_id{0};
    std::string resolved_stable_id_hex;
    StableIdentitySource source{StableIdentitySource::PathFallback};
    PropertyProvenance stable_id_provenance{PropertyProvenance::ClassDefault};
    bool is_scene_instance_property{false};
    bool can_revert_stable_id_to_source{false};
    bool has_duplicate_resolved_id{false};
    std::vector<std::string> duplicate_node_paths;
};

class GOBOT_EXPORT EditorInspector : public ImGuiNode {
    GOBCLASS(EditorInspector, ImGuiNode)
public:
    EditorInspector(Variant& variant);

    explicit EditorInspector(std::vector<Variant> variants);

    ~EditorInspector() override;

    [[nodiscard]] bool IsMultiTarget() const { return target_caches_.size() > 1; }

    [[nodiscard]] std::size_t GetTargetCount() const {
        return target_caches_.empty() ? 1u : target_caches_.size();
    }

    void PrintAllProperties();

    void InitializeEditors();

    void SetPropertyFilter(const std::string& filter_text);

    [[nodiscard]] const std::string& GetPropertyFilter() const { return property_filter_; }

    [[nodiscard]] std::vector<std::string> GetVisiblePropertyNames() const;

    [[nodiscard]] std::vector<std::string> GetVisibleSectionNames() const;

    [[nodiscard]] std::vector<std::string> GetVisibleGroupNames() const;

    static void AddInspectorPlugin(const Ref<EditorInspectorPlugin> &plugin);

    static void RemoveInspectorPlugin(const Ref<EditorInspectorPlugin> &plugin);

    static void CleanupPlugins();

    bool Begin() override;

    void OnImGuiContent() override;

    void End() override;

    VariantCache& GetVariantCache();

    PropertyDataModel* GetNameProperty();

    static std::vector<OverrideWarningEntry> CollectOverrideWarnings(
            const Node* node,
            const Node* scene_root);

    static std::vector<ActiveOverrideEntry> CollectActiveOverrides(
            const Node* node,
            const Node* scene_root);

    static bool RevertNodeOverridesToSource(
            Node* node,
            const Node* scene_root,
            EngineContext* context);

    static bool RevertAllInstanceOverrides(
            Node* instance_root,
            EngineContext* context);

    static std::vector<InspectorOverrideRebindCandidate> CollectRebindCandidates(
            const Node* instance_root,
            const PropertyOverride& source_record,
            bool include_different_property_names = false);

    static bool DeleteOverrideWarning(Node* instance_root,
                                      const NodePath& target,
                                      const std::string& property,
                                      EngineContext* context);

    static bool RebindOverrideWarning(Node* instance_root,
                                      const NodePath& old_target,
                                      const std::string& old_property,
                                      const NodePath& new_target,
                                      const std::string& new_property,
                                      EngineContext* context);

    static std::vector<UnresolvedAttachmentWarningEntry> CollectUnresolvedAttachmentWarnings(
            const Node* node,
            const Node* scene_root);

    static std::vector<InspectorAttachmentReattachCandidate> CollectReattachParentCandidates(
            const Node* instance_root,
            const UnresolvedInstanceAttachment& attachment);

    static bool DeleteUnresolvedAttachmentWarning(Node* instance_root,
                                                  std::uint64_t attachment_id,
                                                  EngineContext* context);

    static bool ReattachUnresolvedAttachmentWarning(Node* instance_root,
                                                    std::uint64_t attachment_id,
                                                    const std::string& new_parent_subpath,
                                                    const std::string& target_name,
                                                    EngineContext* context);

    static OverrideRepairPlan BuildOverrideRepairPlan(const Node* instance_root);

    static OverrideRepairApplyResult ApplyPreparedOverrideRepairPlan(
            Node* instance_root,
            const OverrideRepairPlan& plan,
            EngineContext* context);

    static OverrideRepairApplyResult ApplySafeRepairPlan(
            Node* instance_root,
            EngineContext* context);

    const OverrideRepairPlan& EnsureRepairPlanDisplayCache(
            const Node* instance_root,
            std::uint64_t scene_version,
            std::size_t unresolved_override_count);

    void InvalidateRepairPlanDisplayCache();

    [[nodiscard]] std::size_t GetRepairPlanDisplayCacheRebuildCount() const noexcept {
        return repair_plan_cache_rebuilds_;
    }

    void OpenApplySafeRepairsModal(const Node* instance_root, std::uint64_t scene_version = 0);

    OverrideRepairApplyResult ConfirmApplySafeRepairsModal(
            Node* instance_root,
            EngineContext* context,
            std::uint64_t scene_version = 0);

    bool ApplyInlineSafeOverrideSuggestion(
            Node* instance_root,
            const NodePath& old_target,
            const std::string& old_property,
            const NodePath& expected_new_target,
            const std::string& expected_new_property,
            EngineContext* context);

    bool ApplyInlineSafeAttachmentSuggestion(
            Node* instance_root,
            std::uint64_t attachment_id,
            const NodePath& expected_new_parent_subpath,
            const std::string& expected_effective_name,
            EngineContext* context);

    [[nodiscard]] const OverrideRepairPlan& GetModalRepairPlan() const noexcept {
        return modal_repair_plan_;
    }

    [[nodiscard]] const std::string& GetModalStaleNotice() const noexcept {
        return modal_stale_notice_;
    }

    [[nodiscard]] const std::string& GetModalErrorNotice() const noexcept {
        return modal_error_notice_;
    }

    [[nodiscard]] bool IsApplySafeRepairsModalOpen() const noexcept {
        return apply_safe_modal_open_;
    }

    [[nodiscard]] InspectorGroupsSummary InspectGroups(const Node* scope_root = nullptr) const;

    bool AddPersistentGroupToTargets(std::string_view group, EngineContext* context = nullptr);

    bool RemovePersistentGroupFromTargets(std::string_view group, EngineContext* context = nullptr);

    bool ClearPersistentGroupsOnTargets(EngineContext* context = nullptr);

    bool RevertGroupsToSource(EngineContext* context = nullptr);

    [[nodiscard]] const std::string& GetGroupsErrorNotice() const noexcept {
        return groups_error_notice_;
    }

    [[nodiscard]] InspectorSemanticLabelSummary InspectSemanticLabel(const Node* scope_root = nullptr) const;

    bool SetSemanticLabelOnTargets(std::string_view label, EngineContext* context = nullptr);

    bool RevertSemanticLabelToSource(EngineContext* context = nullptr);

    [[nodiscard]] const std::string& GetSemanticLabelErrorNotice() const noexcept {
        return semantic_label_error_notice_;
    }

    static InspectorEditScopeInfo DescribeEditScope(
            const std::vector<Node*>& nodes,
            const Node* edited_scene_root,
            bool is_runtime_or_play);

    [[nodiscard]] InspectorIdentitySummary InspectIdentity(const Node* scope_root = nullptr) const;

    bool SetStableIdOnTargets(std::string_view stable_id, EngineContext* context = nullptr);

    bool RevertStableIdToSource(EngineContext* context = nullptr);

    [[nodiscard]] const std::string& GetIdentityErrorNotice() const noexcept {
        return identity_error_notice_;
    }

private:
    void BuildCommonPropertiesAndEditors();

    void DrawOverrideWarningsSection();

    void DrawInstanceOverridesSection();

    void DrawIdentitySection();

    void DrawSemanticLabelSection();

    void DrawGroupsSection();

    [[nodiscard]] std::vector<Node*> CollectGroupTargetNodes() const;

    [[nodiscard]] bool AreGroupTargetsReadOnly(const std::vector<Node*>& nodes,
                                               EngineContext* context = nullptr) const;

    enum {
        MAX_PLUGINS = 1024
    };

    static Ref<EditorInspectorPlugin> s_inspector_plugins[MAX_PLUGINS];
    static int s_inspector_plugin_count;

    // Must precede cache_ so multi-target Variant references remain valid for cache_'s lifetime.
    std::vector<Variant> owned_variants_;
    VariantCache cache_;
    std::vector<std::unique_ptr<VariantCache>> target_caches_;
    PropertyDataModel* property_name_{nullptr};

    // base class --> derived class
    std::vector<Type> inheritance_chain_{};
    std::map<Type, std::vector<Property>> properties_map_{};
    std::unordered_map<std::string, Variant> default_property_values_{};
    std::unordered_map<Type, std::unordered_map<std::string, Variant>> default_values_by_type_{};
    std::string property_filter_;
    struct RepairPlanDisplayCacheKey {
        ObjectID instance_id{};
        std::uint64_t scene_version{0};
        std::size_t override_count{0};
        std::size_t unresolved_override_count{0};
        std::size_t attachment_count{0};
        const PackedScene* scene_instance_ptr{nullptr};
        std::uint64_t scene_instance_revision{0};
        const SceneState* scene_instance_state_ptr{nullptr};
        std::uint64_t scene_instance_state_revision{0};

        bool operator==(const RepairPlanDisplayCacheKey& other) const = default;
    };

    static RepairPlanDisplayCacheKey BuildRepairPlanDisplayCacheKey(
            const Node* instance_root,
            std::uint64_t scene_version,
            std::size_t unresolved_override_count);

    bool open_rebind_popup_{false};
    NodePath rebind_old_target_;
    std::string rebind_old_property_;
    std::string rebind_filter_;
    bool rebind_show_other_properties_{false};
    bool rebind_candidates_valid_{false};
    ObjectID rebind_cached_instance_id_{};
    NodePath rebind_cached_old_target_;
    std::string rebind_cached_old_property_;
    bool rebind_cached_show_other_{false};
    std::uint64_t rebind_cached_scene_version_{0};
    std::vector<InspectorOverrideRebindCandidate> rebind_candidates_;
    std::optional<std::size_t> rebind_pending_confirm_index_;

    bool open_reattach_popup_{false};
    std::uint64_t reattach_attachment_id_{0};
    std::string reattach_target_name_;
    std::string reattach_filter_;
    bool reattach_candidates_valid_{false};
    ObjectID reattach_cached_instance_id_{};
    std::uint64_t reattach_cached_attachment_id_{0};
    std::uint64_t reattach_cached_scene_version_{0};
    std::vector<InspectorAttachmentReattachCandidate> reattach_candidates_;

    bool repair_plan_cache_valid_{false};
    RepairPlanDisplayCacheKey repair_plan_cache_key_{};
    OverrideRepairPlan repair_plan_cache_;
    std::size_t repair_plan_cache_rebuilds_{0};

    bool open_apply_safe_modal_{false};
    bool apply_safe_modal_open_{false};
    OverrideRepairPlan modal_repair_plan_;
    std::string modal_stale_notice_;
    std::string modal_error_notice_;

    std::string groups_add_input_;
    std::string groups_error_notice_;

    ObjectID identity_input_node_id_{};
    std::string identity_input_buffer_;
    std::string identity_synced_authored_id_;
    std::string identity_error_notice_;

    ObjectID semantic_input_node_id_{};
    std::string semantic_input_buffer_;
    std::string semantic_synced_value_;
    std::string semantic_label_error_notice_;
};


/////////////////////////////////////////////////////////////////////////////


class EditorInspectorDefaultPlugin : public EditorInspectorPlugin {
    GOBCLASS(EditorInspectorDefaultPlugin, EditorInspectorPlugin);
public:
    EditorInspectorDefaultPlugin() = default;

    bool CanHandle(VariantCache& variant_cache) override;

    bool ParseProperty(std::unique_ptr<VariantDataModel> variant_data) override;

    static ImGuiNode* GetEditorForProperty(std::unique_ptr<VariantDataModel> variant_data);

};


}
