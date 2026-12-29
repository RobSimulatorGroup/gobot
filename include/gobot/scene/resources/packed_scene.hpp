/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 22-12-21
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "gobot/core/io/resource.hpp"
#include "gobot/scene/node_path.hpp"

namespace gobot {

class Node;
class PackedScene;
class ResourceFormatLoaderSceneInstance;

enum class PropertyOverrideStatus {
    Applied,
    Unresolved,
    Rejected
};

struct PropertyOverride {
    NodePath target;       // "." for the instance root; relative path for descendants
    std::string property;
    Variant value;
    std::optional<Json> raw_json;  // Preserved raw JSON payload for unresolved overrides loaded from disk
    PropertyOverrideStatus status = PropertyOverrideStatus::Applied;
};

enum class UnresolvedAttachmentReason {
    MissingParent,
    NameConflict
};

struct FlattenedIdentityConflict {
    std::string stable_key;
    std::uint64_t stable_id = 0;
    std::string first_node_path;
    std::string second_node_path;
};

struct FlattenedExportReport {
    std::size_t flattened_instance_count = 0;
    std::size_t excluded_unresolved_overrides = 0;
    std::size_t excluded_rejected_overrides = 0;
    std::size_t excluded_unresolved_attachments = 0;
    std::vector<FlattenedIdentityConflict> identity_conflicts;
    std::string error;

    [[nodiscard]] bool HasWarnings() const {
        return excluded_unresolved_overrides > 0 ||
               excluded_rejected_overrides > 0 ||
               excluded_unresolved_attachments > 0;
    }

    [[nodiscard]] bool HasIdentityConflicts() const {
        return !identity_conflicts.empty();
    }
};

struct UnresolvedInstanceAttachment {
    std::uint64_t id = 0;
    NodePath parent_subpath;
    std::string node_name;
    std::string node_type;
    UnresolvedAttachmentReason reason = UnresolvedAttachmentReason::MissingParent;
    Ref<PackedScene> subtree;
};

class GOBOT_EXPORT SceneState : public RefCounted {
    GOBCLASS(SceneState, RefCounted)
public:
    using PropertyOverride = gobot::PropertyOverride;

    struct PropertyData {
        std::string name;
        Variant value;
    };

    struct NodeData {
        std::string type;
        std::string name;
        int parent = -1;
        NodePath parent_subpath; // Empty for ordinary parents; "." or relative path when mounted under an instanced parent
        Ref<PackedScene> instance;
        std::vector<PropertyData> properties;
        std::vector<PropertyOverride> overrides;
        std::string expanded_stable_key; // Populated only by PackMode::ExpandInstances for InstanceScoped nodes.
    };

    std::size_t GetNodeCount() const;

    const NodeData* GetNodeData(std::size_t idx) const;

    Ref<PackedScene> GetNodeInstance(std::size_t idx) const;

    [[nodiscard]] bool HasLocalInstanceAttachments() const;

    int AddNode(const NodeData& node);

    void Clear();

    [[nodiscard]] std::uint64_t GetRevision() const noexcept;

private:
    std::vector<NodeData> nodes_;
    std::uint64_t revision_{1};
};

class GOBOT_EXPORT PackedScene : public Resource {
    GOBCLASS(PackedScene, Resource)
public:
    enum class PackMode {
        Authoring,
        ExpandInstances
    };

    PackedScene();
    ~PackedScene() override;

    Ref<SceneState> GetState() const;
    void SetState(const Ref<SceneState>& state);

    bool Pack(Node* root, PackMode mode = PackMode::Authoring);

    static FlattenedExportReport CollectFlattenedExportReport(const Node* root);
    static bool ExportFlattenedSnapshot(Node* root,
                                        const std::string& path,
                                        FlattenedExportReport* out_report = nullptr);
    static bool CollectReferencedScenePaths(
            const Node* root,
            std::unordered_set<std::string>* out_resolved_paths,
            std::string* out_error = nullptr);
    static bool CollectReferencedScenePaths(
            const Ref<PackedScene>& scene,
            std::unordered_set<std::string>* out_resolved_paths,
            std::string* out_error = nullptr);
    static bool CollectReferencedScenePaths(
            const std::string& scene_path,
            std::unordered_set<std::string>* out_resolved_paths,
            std::string* out_error = nullptr);

    Node* Instantiate() const;
    Node* InstantiateDeferred(std::vector<Node*>* out_pending_instantiated) const;
    static void DispatchSceneInstantiated(const std::vector<Node*>& pending_nodes);

    static bool WouldCreateSceneDependencyCycle(
            const std::string& target_scene_path,
            const Ref<PackedScene>& candidate_scene,
            std::string* out_cycle_chain = nullptr);

    static bool WouldDependencyPathCreateSceneCycle(
            const std::string& target_scene_path,
            const std::string& dependency_path,
            std::string* out_cycle_chain = nullptr,
            bool require_exists = true);

    static bool HasSceneDependencyCycleForSaveTarget(
            const std::string& target_scene_path,
            const Ref<PackedScene>& packed_scene,
            std::string* out_cycle_chain = nullptr);

    static bool ValidateSerializedDocumentForSave(
            const std::string& target_scene_path,
            const Json& document,
            std::string* out_error = nullptr);

    static bool NormalizeOverrideTarget(const NodePath& target, NodePath* out_normalized);

    static bool NormalizeLocalAttachmentParentSubpath(
            const std::string& raw_subpath,
            NodePath* out_normalized);

    static bool NormalizeLocalAttachmentParentSubpath(
            const NodePath& subpath,
            NodePath* out_normalized);

    static Ref<PackedScene> SliceSubtreeState(
            const SceneState& source_state,
            std::size_t root_index);

    static bool ResolvePropertyOverrideValueForTarget(
            const Node* target_node,
            const std::string& property_name,
            const PropertyOverride& source_record,
            Variant* out_value,
            std::string* out_error = nullptr);

    static bool DeserializeStrictOverrideJson(
            const Type& target_type,
            const Json& raw,
            Variant* out_value,
            const Variant* fallback_prototype = nullptr,
            ResourceFormatLoaderSceneInstance* resource_format_loader = nullptr,
            Ref<Resource>* out_incompatible_resource = nullptr);

    static bool ConvertNumericVariantStrict(
            const Variant& src,
            const Type& dst_type,
            Variant* out_value);

    [[nodiscard]] static bool VariantHasOnlyFiniteNumbers(const Variant& value);

    [[nodiscard]] bool HasNodePath(const NodePath& target) const;

    bool TryGetNodeType(const NodePath& target, std::string* out_type) const;

    bool TryGetAuthoredInheritedProperty(
            const NodePath& target,
            const std::string& property,
            Variant* out_value) const;

    [[nodiscard]] bool HasExplicitlyAuthoredInheritedProperty(
            const NodePath& target,
            const std::string& property) const;

    bool TryGetInheritedProperty(
            const NodePath& target,
            const std::string& property,
            Variant* out_value) const;

    [[nodiscard]] Variant GetInheritedProperty(
            const NodePath& target,
            const std::string& property) const;

private:
    struct InheritedPropertyCache;
    struct InstantiationContext;

    Node* InstantiateInternal(
            std::unordered_set<const PackedScene*>& visiting,
            std::vector<Node*>* out_pending_instantiated) const;

    const InheritedPropertyCache& EnsureInheritedPropertyCache() const;

    Ref<SceneState> state_;
    mutable std::unique_ptr<InheritedPropertyCache> inherited_property_cache_;
};

}
