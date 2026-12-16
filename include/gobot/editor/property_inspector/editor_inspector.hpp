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

struct OverrideRebindCandidate {
    NodePath target;
    std::string node_name;
    std::string node_type;
    std::string property;
    bool exact_property_match{false};
};

struct UnresolvedAttachmentWarningEntry {
    std::uint64_t attachment_id{0};
    NodePath parent_subpath;
    std::string node_name;
    std::string node_type;
    UnresolvedAttachmentReason reason{UnresolvedAttachmentReason::MissingParent};
    std::size_t subtree_node_count{0};
};

struct AttachmentReattachCandidate {
    NodePath parent_subpath;
    std::string node_name;
    std::string node_type;
    bool matches_original_parent{false};
    bool has_name_conflict{false};
    std::string suggested_name;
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

    static std::vector<OverrideRebindCandidate> CollectRebindCandidates(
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

    static std::vector<AttachmentReattachCandidate> CollectReattachParentCandidates(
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

private:
    void BuildCommonPropertiesAndEditors();

    void DrawOverrideWarningsSection();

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
    bool open_rebind_popup_{false};
    NodePath rebind_old_target_;
    std::string rebind_old_property_;
    std::string rebind_filter_;
    bool rebind_show_other_properties_{false};
    bool open_reattach_popup_{false};
    std::uint64_t reattach_attachment_id_{0};
    std::string reattach_target_name_;
    std::string reattach_filter_;
    bool reattach_candidates_valid_{false};
    ObjectID reattach_cached_instance_id_{};
    std::uint64_t reattach_cached_attachment_id_{0};
    std::uint64_t reattach_cached_scene_version_{0};
    std::vector<AttachmentReattachCandidate> reattach_candidates_;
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
