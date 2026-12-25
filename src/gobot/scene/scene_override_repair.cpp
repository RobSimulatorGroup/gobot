/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/scene_override_repair.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <queue>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "gobot/core/io/image.hpp"
#include "gobot/core/object.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/resources/array_mesh.hpp"
#include "gobot/scene/resources/surface_mesh.hpp"
#include "gobot/scene/resources/tetrahedral_mesh.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/type_categroy.hpp"

namespace gobot {
namespace {

bool IsAllDigits(std::string_view text) {
    if (text.empty()) {
        return false;
    }
    for (const char ch : text) {
        if (ch < '0' || ch > '9') {
            return false;
        }
    }
    return true;
}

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

PropertyInfo GetPropertyInfo(const Property& prop) {
    if (!prop.is_valid()) {
        return {};
    }
    const Variant meta = prop.get_metadata(PROPERTY_INFO_KEY);
    if (!meta.is_valid()) {
        return {};
    }
    return meta.get_value<PropertyInfo>();
}

bool IsOverridableStorageProperty(const Property& prop, PropertyInfo* out_info = nullptr) {
    if (!prop.is_valid() || prop.is_readonly()) {
        return false;
    }
    const std::string name = prop.get_name().to_string();
    if (name.empty() || name == "name") {
        return false;
    }
    const PropertyInfo info = GetPropertyInfo(prop);
    USING_ENUM_BITWISE_OPERATORS;
    if (!static_cast<bool>(info.usage & PropertyUsageFlags::Storage) ||
        !info.instance_overridable) {
        return false;
    }
    if (out_info != nullptr) {
        *out_info = info;
    }
    return true;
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

const Robot3D* FindOwningRobotForDescendant(const Node* node) {
    if (node == nullptr) {
        return nullptr;
    }
    return Robot3D::FindOwningRobot(node->GetParent());
}

bool SubtreeHasArticulatedJoint(const Node* node) {
    if (node == nullptr ||
        (Object::PointerCastTo<Robot3D>(node) != nullptr && !Robot3D::IsMountedSubRobot(node))) {
        return false;
    }
    if (Object::PointerCastTo<Joint3D>(node) != nullptr) {
        return true;
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        if (SubtreeHasArticulatedJoint(node->GetChild(static_cast<int>(i)))) {
            return true;
        }
    }
    return false;
}

bool IsJointKinematicsProperty(const std::string& prop) {
    return prop == "joint_type" ||
           prop == "axis" ||
           prop == "lower_limit" ||
           prop == "upper_limit" ||
           prop == "joint_reference_position" ||
           prop == "joint_position" ||
           prop == "initial_position" ||
           prop == "initial_velocity" ||
           prop == "motion_reference_position";
}

bool IsAssemblyTransformProperty(const std::string& prop) {
    return prop == "position" ||
           prop == "rotation_degrees" ||
           prop == "scale";
}

std::vector<std::string> ExtractNormalizedPathSegments(const NodePath& path) {
    NodePath normalized;
    if (!PackedScene::NormalizeOverrideTarget(path, &normalized)) {
        return {};
    }
    if (normalized == NodePath(".")) {
        return {};
    }
    return normalized.GetNames();
}

bool IsOrderPreservingSubsequenceEndingAtLeaf(
        const std::vector<std::string>& old_segs,
        const std::vector<std::string>& cand_segs) {
    if (old_segs.size() < 2 || cand_segs.size() < old_segs.size()) {
        return false;
    }
    if (cand_segs.back() != old_segs.back()) {
        return false;
    }
    std::size_t old_idx = 0;
    const std::size_t ancestor_count = old_segs.size() - 1;
    for (std::size_t cand_idx = 0; cand_idx + 1 < cand_segs.size() && old_idx < ancestor_count; ++cand_idx) {
        if (cand_segs[cand_idx] == old_segs[old_idx]) {
            ++old_idx;
        }
    }
    return old_idx == ancestor_count;
}

std::size_t CountMatchedSubsequenceSegments(
        const std::vector<std::string>& old_segs,
        const std::vector<std::string>& cand_segs) {
    if (old_segs.empty() || cand_segs.empty() || cand_segs.back() != old_segs.back()) {
        return 0;
    }
    std::size_t old_idx = 0;
    const std::size_t ancestor_count = old_segs.size() - 1;
    for (std::size_t cand_idx = 0; cand_idx + 1 < cand_segs.size() && old_idx < ancestor_count; ++cand_idx) {
        if (cand_segs[cand_idx] == old_segs[old_idx]) {
            ++old_idx;
        }
    }
    return old_idx + 1;
}

std::size_t CountMatchingTrailingSuffix(
        const std::vector<std::string>& old_segs,
        const std::vector<std::string>& cand_segs) {
    std::size_t matched = 0;
    while (matched < old_segs.size() &&
           matched < cand_segs.size() &&
           old_segs[old_segs.size() - 1 - matched] == cand_segs[cand_segs.size() - 1 - matched]) {
        ++matched;
    }
    return matched;
}

int ConfidenceRank(RepairMatchConfidence confidence) {
    switch (confidence) {
        case RepairMatchConfidence::High:
            return 3;
        case RepairMatchConfidence::Medium:
            return 2;
        case RepairMatchConfidence::Low:
            return 1;
    }
    return 0;
}

int MatchReasonRank(RepairMatchReason reason) {
    switch (reason) {
        case RepairMatchReason::UniqueAncestorPreservingPath:
            return 8;
        case RepairMatchReason::AutoGeneratedNamePathMatch:
            return 7;
        case RepairMatchReason::UniquePathSuffix:
            return 6;
        case RepairMatchReason::PathSuffixAncestorConflict:
            return 5;
        case RepairMatchReason::UniqueLeafName:
            return 4;
        case RepairMatchReason::UniqueBaseName:
            return 3;
        case RepairMatchReason::UniqueSemanticLabel:
            return 2;
        case RepairMatchReason::CompatibleFallback:
            return 1;
    }
    return 0;
}

void CollectOwnedSemanticLabelCounts(
        const Node* instance_root,
        std::unordered_map<std::string, std::size_t>* out_counts) {
    if (instance_root == nullptr || out_counts == nullptr) {
        return;
    }
    auto walk = [&](const Node* current, const auto& self_ref) -> void {
        if (current == nullptr || Node::FindOwningSceneInstance(current, instance_root) != instance_root) {
            return;
        }
        if (current != instance_root) {
            const std::string& label = current->GetSemanticLabel();
            if (!label.empty()) {
                ++(*out_counts)[label];
            }
        }
        for (std::size_t i = 0; i < current->GetChildCount(); ++i) {
            self_ref(current->GetChild(static_cast<int>(i)), self_ref);
        }
    };
    walk(instance_root, walk);
}

struct PathMatchCandidateView {
    std::size_t candidate_index{0};
    bool is_root{false};
    bool eligible_for_structured_match{false};
    std::vector<std::string> segments;
    std::string node_name;
    std::string semantic_label;
};

struct PathClassificationResult {
    std::optional<std::size_t> winner_candidate_index;
    RepairMatchConfidence winner_confidence{RepairMatchConfidence::Low};
    RepairMatchReason winner_reason{RepairMatchReason::CompatibleFallback};
    bool ambiguous_tie{false};
    std::size_t tied_count{0};
    std::vector<std::size_t> matched_suffix_by_index;
    std::vector<std::size_t> matched_subsequence_by_index;
};

PathClassificationResult ClassifyPathCandidates(
        const std::vector<std::string>& old_segs,
        const std::vector<PathMatchCandidateView>& views,
        const std::unordered_map<std::string, std::size_t>& owned_semantic_label_counts) {
    PathClassificationResult result;
    result.matched_suffix_by_index.assign(views.size(), 0);
    result.matched_subsequence_by_index.assign(views.size(), 0);

    if (old_segs.empty()) {
        return result;
    }

    const std::string& old_leaf = old_segs.back();
    bool old_has_auto_generated = false;
    for (const auto& seg : old_segs) {
        if (IsAutoGeneratedNodeName(seg)) {
            old_has_auto_generated = true;
            break;
        }
    }
    std::string old_leaf_base = old_leaf;
    const bool old_leaf_unwrapped = TryUnwrapAutoGeneratedNodeName(old_leaf, &old_leaf_base);
    const bool old_leaf_auto_generated = IsAutoGeneratedNodeName(old_leaf);

    std::vector<std::size_t> eligible_indices;
    eligible_indices.reserve(views.size());
    for (std::size_t i = 0; i < views.size(); ++i) {
        const auto& v = views[i];
        if (v.is_root || v.segments.empty()) {
            continue;
        }
        result.matched_suffix_by_index[i] = CountMatchingTrailingSuffix(old_segs, v.segments);
        result.matched_subsequence_by_index[i] = CountMatchedSubsequenceSegments(old_segs, v.segments);
        if (v.eligible_for_structured_match) {
            eligible_indices.push_back(i);
        }
    }

    if (eligible_indices.empty()) {
        return result;
    }

    // Tier 1: Order-preserving full-path subsequence ending at exact leaf (requires old_segs >= 2).
    if (old_segs.size() >= 2) {
        std::vector<std::size_t> tier1;
        for (const std::size_t idx : eligible_indices) {
            if (IsOrderPreservingSubsequenceEndingAtLeaf(old_segs, views[idx].segments)) {
                tier1.push_back(idx);
            }
        }
        if (tier1.size() == 1) {
            result.winner_candidate_index = views[tier1.front()].candidate_index;
            if (!old_has_auto_generated) {
                result.winner_confidence = RepairMatchConfidence::High;
                result.winner_reason = RepairMatchReason::UniqueAncestorPreservingPath;
            } else {
                result.winner_confidence = RepairMatchConfidence::Medium;
                result.winner_reason = RepairMatchReason::AutoGeneratedNamePathMatch;
            }
            return result;
        }
        if (tier1.size() >= 2) {
            result.ambiguous_tie = true;
            result.tied_count = tier1.size();
            return result;
        }
    }

    // Tier 2a: Trailing suffix k >= 2 (pure prefix removal or ancestor-branch change; both Medium).
    if (old_segs.size() >= 2) {
        std::size_t max_suffix = 0;
        std::vector<std::size_t> tier2a;
        for (const std::size_t idx : eligible_indices) {
            const std::size_t k = result.matched_suffix_by_index[idx];
            if (k < 2) {
                continue;
            }
            if (k > max_suffix) {
                max_suffix = k;
                tier2a.clear();
                tier2a.push_back(idx);
            } else if (k == max_suffix) {
                tier2a.push_back(idx);
            }
        }
        if (tier2a.size() == 1) {
            const std::size_t idx = tier2a.front();
            result.winner_candidate_index = views[idx].candidate_index;
            result.winner_confidence = RepairMatchConfidence::Medium;
            if (old_has_auto_generated) {
                result.winner_reason = RepairMatchReason::AutoGeneratedNamePathMatch;
            } else if (views[idx].segments.size() == max_suffix) {
                result.winner_reason = RepairMatchReason::UniquePathSuffix;
            } else {
                result.winner_reason = RepairMatchReason::PathSuffixAncestorConflict;
            }
            return result;
        }
        if (tier2a.size() >= 2) {
            result.ambiguous_tie = true;
            result.tied_count = tier2a.size();
            return result;
        }
    }

    // Tier 2b: Exact leaf name match (Medium).
    {
        std::vector<std::size_t> tier2b;
        for (const std::size_t idx : eligible_indices) {
            if (views[idx].node_name == old_leaf) {
                tier2b.push_back(idx);
            }
        }
        if (tier2b.size() == 1) {
            result.winner_candidate_index = views[tier2b.front()].candidate_index;
            result.winner_confidence = RepairMatchConfidence::Medium;
            result.winner_reason = old_leaf_auto_generated
                    ? RepairMatchReason::AutoGeneratedNamePathMatch
                    : RepairMatchReason::UniqueLeafName;
            return result;
        }
        if (tier2b.size() >= 2) {
            result.ambiguous_tie = true;
            result.tied_count = tier2b.size();
            return result;
        }
    }

    // Tier 3: Unwrapped @<base>@<digits> logical base name (Medium; at least one side uses @base@N).
    if (!old_leaf_base.empty()) {
        std::vector<std::size_t> tier3;
        for (const std::size_t idx : eligible_indices) {
            std::string cand_base = views[idx].node_name;
            const bool cand_unwrapped = TryUnwrapAutoGeneratedNodeName(views[idx].node_name, &cand_base);
            if (!old_leaf_unwrapped && !cand_unwrapped) {
                continue;
            }
            if (cand_base == old_leaf_base) {
                tier3.push_back(idx);
            }
        }
        if (tier3.size() == 1) {
            result.winner_candidate_index = views[tier3.front()].candidate_index;
            result.winner_confidence = RepairMatchConfidence::Medium;
            result.winner_reason = RepairMatchReason::UniqueBaseName;
            return result;
        }
        if (tier3.size() >= 2) {
            result.ambiguous_tie = true;
            result.tied_count = tier3.size();
            return result;
        }
    }

    // Tier 4: Explicit user-authored non-empty Node::semantic_label unique across ALL owned descendants (Medium).
    if (!old_leaf.empty()) {
        const auto count_it = owned_semantic_label_counts.find(old_leaf);
        if (count_it != owned_semantic_label_counts.end()) {
            if (count_it->second >= 2) {
                result.ambiguous_tie = true;
                result.tied_count = count_it->second;
                return result;
            }
            if (count_it->second == 1) {
                for (const std::size_t idx : eligible_indices) {
                    if (views[idx].semantic_label == old_leaf) {
                        result.winner_candidate_index = views[idx].candidate_index;
                        result.winner_confidence = RepairMatchConfidence::Medium;
                        result.winner_reason = RepairMatchReason::UniqueSemanticLabel;
                        return result;
                    }
                }
            }
        }
    }

    return result;
}

struct ResourceGraphAccumulator {
    std::unordered_set<const PackedScene*> visited_scenes;
    std::unordered_set<const Resource*> visited_resources;
    std::vector<PackedSceneRevisionEntry> packed_scenes;
    std::vector<ResourceStateEntry> resources;

    void FinalizeCanonical() {
        std::sort(packed_scenes.begin(), packed_scenes.end(),
                  [](const PackedSceneRevisionEntry& a, const PackedSceneRevisionEntry& b) {
                      if (a.scene_id != b.scene_id) {
                          return static_cast<std::uint64_t>(a.scene_id) <
                                 static_cast<std::uint64_t>(b.scene_id);
                      }
                      return std::less<const PackedScene*>{}(a.scene_ptr, b.scene_ptr);
                  });
        std::sort(resources.begin(), resources.end(),
                  [](const ResourceStateEntry& a, const ResourceStateEntry& b) {
                      if (a.resource_id != b.resource_id) {
                          return static_cast<std::uint64_t>(a.resource_id) <
                                 static_cast<std::uint64_t>(b.resource_id);
                      }
                      return std::less<const Resource*>{}(a.resource_ptr, b.resource_ptr);
                  });
    }
};

bool IsRefWrapperType(const Type& type) {
    return type.is_valid() &&
           type.is_wrapper() &&
           type.get_wrapper_holder_type() == WrapperHolderType::Ref;
}

Variant UnwrapNonRefVariant(const Variant& value) {
    if (!value.is_valid()) {
        return value;
    }
    const Type type = value.get_type();
    if (type.is_wrapper() && !IsRefWrapperType(type)) {
        return value.extract_wrapped_value();
    }
    return value;
}

bool VariantContainsRefRecursive(const Variant& raw_value, int depth = 0) {
    if (!raw_value.is_valid() || depth > 16) {
        return false;
    }
    const Variant value = UnwrapNonRefVariant(raw_value);
    const Type type = value.get_type();
    if (!type.is_valid()) {
        return false;
    }
    const TypeCategory category = GetTypeCategory(type);
    if (category == TypeCategory::Ref) {
        return true;
    }
    if (category == TypeCategory::Array) {
        const VariantListView view = value.create_sequential_view();
        for (std::size_t i = 0; i < view.get_size(); ++i) {
            if (VariantContainsRefRecursive(view.get_value(i), depth + 1)) {
                return true;
            }
        }
        return false;
    }
    if (category == TypeCategory::Dictionary) {
        const VariantMapView view = value.create_associative_view();
        for (const auto& item : view) {
            if (VariantContainsRefRecursive(item.first, depth + 1) ||
                (!view.is_key_only_type() && VariantContainsRefRecursive(item.second, depth + 1))) {
                return true;
            }
        }
        return false;
    }
    if (category == TypeCategory::Compound) {
        const Instance inst(value);
        USING_ENUM_BITWISE_OPERATORS;
        for (const auto& prop : type.get_properties()) {
            if (!prop.is_valid()) {
                continue;
            }
            const PropertyInfo info = GetPropertyInfo(prop);
            if (!static_cast<bool>(info.usage & PropertyUsageFlags::Storage)) {
                continue;
            }
            if (VariantContainsRefRecursive(prop.get_value(inst), depth + 1)) {
                return true;
            }
        }
        return false;
    }
    return false;
}

std::uint64_t ComputeBytesFnv1a64(const std::vector<std::uint8_t>& bytes) noexcept {
    std::uint64_t hash = 14695981039346656037ULL;
    for (const std::uint8_t byte : bytes) {
        hash ^= static_cast<std::uint64_t>(byte);
        hash *= 1099511628211ULL;
    }
    return hash;
}

void VisitPackedScene(const Ref<PackedScene>& scene, ResourceGraphAccumulator* acc);
void VisitResource(const Ref<Resource>& res, ResourceGraphAccumulator* acc);
void VisitVariantForResources(const Variant& raw_value, ResourceGraphAccumulator* acc, int depth = 0);

void CollectRefObjectIdsInVariant(
        const Variant& raw_value,
        std::vector<ObjectID>* out_ids,
        ResourceGraphAccumulator* acc,
        int depth = 0) {
    if (!raw_value.is_valid() || out_ids == nullptr || acc == nullptr || depth > 16) {
        return;
    }
    const Variant value = UnwrapNonRefVariant(raw_value);
    const Type type = value.get_type();
    if (!type.is_valid()) {
        return;
    }
    const TypeCategory category = GetTypeCategory(type);
    if (category == TypeCategory::Ref) {
        bool ok = false;
        const Ref<Resource> res = value.convert<Ref<Resource>>(&ok);
        out_ids->push_back((ok && res.IsValid()) ? res->GetInstanceId() : ObjectID{});
        if (ok && res.IsValid()) {
            VisitResource(res, acc);
        }
        return;
    }
    if (category == TypeCategory::Array) {
        const VariantListView view = value.create_sequential_view();
        for (std::size_t i = 0; i < view.get_size(); ++i) {
            CollectRefObjectIdsInVariant(view.get_value(i), out_ids, acc, depth + 1);
        }
        return;
    }
    if (category == TypeCategory::Dictionary) {
        const VariantMapView view = value.create_associative_view();
        for (const auto& item : view) {
            CollectRefObjectIdsInVariant(item.first, out_ids, acc, depth + 1);
            if (!view.is_key_only_type()) {
                CollectRefObjectIdsInVariant(item.second, out_ids, acc, depth + 1);
            }
        }
        return;
    }
    if (category == TypeCategory::Compound) {
        const Instance inst(value);
        USING_ENUM_BITWISE_OPERATORS;
        for (const auto& prop : type.get_properties()) {
            if (!prop.is_valid()) {
                continue;
            }
            const PropertyInfo info = GetPropertyInfo(prop);
            if (!static_cast<bool>(info.usage & PropertyUsageFlags::Storage)) {
                continue;
            }
            CollectRefObjectIdsInVariant(prop.get_value(inst), out_ids, acc, depth + 1);
        }
    }
}

void CollectSanitizedPropertyValue(
        const std::string& path_key,
        const Variant& raw_value,
        std::vector<std::pair<std::string, Variant>>* out_scalar_props,
        std::vector<std::pair<std::string, std::vector<ObjectID>>>* out_ref_slots,
        ResourceGraphAccumulator* acc,
        int depth = 0) {
    if (!raw_value.is_valid() || out_scalar_props == nullptr || out_ref_slots == nullptr || acc == nullptr) {
        return;
    }
    if (depth > 16 || !VariantContainsRefRecursive(raw_value)) {
        out_scalar_props->emplace_back(path_key, raw_value);
        return;
    }

    const Variant value = UnwrapNonRefVariant(raw_value);
    const Type type = value.get_type();
    if (!type.is_valid()) {
        return;
    }
    const TypeCategory category = GetTypeCategory(type);
    if (category == TypeCategory::Ref) {
        bool ok = false;
        const Ref<Resource> res = value.convert<Ref<Resource>>(&ok);
        const ObjectID id = (ok && res.IsValid()) ? res->GetInstanceId() : ObjectID{};
        out_ref_slots->emplace_back(path_key, std::vector<ObjectID>{id});
        if (ok && res.IsValid()) {
            VisitResource(res, acc);
        }
        return;
    }
    if (category == TypeCategory::Array) {
        const VariantListView view = value.create_sequential_view();
        out_scalar_props->emplace_back(path_key + ".#size", Variant(static_cast<std::uint64_t>(view.get_size())));
        for (std::size_t i = 0; i < view.get_size(); ++i) {
            CollectSanitizedPropertyValue(
                    path_key + "[" + std::to_string(i) + "]",
                    view.get_value(i),
                    out_scalar_props,
                    out_ref_slots,
                    acc,
                    depth + 1);
        }
        return;
    }
    if (category == TypeCategory::Dictionary) {
        const VariantMapView view = value.create_associative_view();
        out_scalar_props->emplace_back(path_key + ".#size", Variant(static_cast<std::uint64_t>(view.get_size())));
        std::vector<ObjectID> dict_refs;
        CollectRefObjectIdsInVariant(value, &dict_refs, acc, depth + 1);
        std::sort(dict_refs.begin(), dict_refs.end(), [](ObjectID a, ObjectID b) {
            return static_cast<std::uint64_t>(a) < static_cast<std::uint64_t>(b);
        });
        out_ref_slots->emplace_back(path_key, std::move(dict_refs));
        return;
    }
    if (category == TypeCategory::Compound) {
        const Instance inst(value);
        std::vector<std::pair<std::string, Property>> storage_props;
        std::set<std::string> seen;
        USING_ENUM_BITWISE_OPERATORS;
        for (const auto& prop : type.get_properties()) {
            if (!prop.is_valid()) {
                continue;
            }
            const std::string sub_name = prop.get_name().to_string();
            if (sub_name.empty() || !seen.insert(sub_name).second) {
                continue;
            }
            const PropertyInfo info = GetPropertyInfo(prop);
            if (!static_cast<bool>(info.usage & PropertyUsageFlags::Storage)) {
                continue;
            }
            storage_props.emplace_back(sub_name, prop);
        }
        std::sort(storage_props.begin(), storage_props.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& [sub_name, prop] : storage_props) {
            CollectSanitizedPropertyValue(
                    path_key + "." + sub_name,
                    prop.get_value(inst),
                    out_scalar_props,
                    out_ref_slots,
                    acc,
                    depth + 1);
        }
        return;
    }
    out_scalar_props->emplace_back(path_key, raw_value);
}

void VisitVariantForResources(const Variant& raw_value, ResourceGraphAccumulator* acc, int depth) {
    if (!raw_value.is_valid() || acc == nullptr || depth > 16) {
        return;
    }
    const Variant value = UnwrapNonRefVariant(raw_value);
    const Type type = value.get_type();
    if (!type.is_valid()) {
        return;
    }
    const TypeCategory category = GetTypeCategory(type);
    if (category == TypeCategory::Ref) {
        bool ok = false;
        const Ref<Resource> res = value.convert<Ref<Resource>>(&ok);
        if (ok && res.IsValid()) {
            VisitResource(res, acc);
        }
        return;
    }
    if (category == TypeCategory::Array) {
        const VariantListView view = value.create_sequential_view();
        for (std::size_t i = 0; i < view.get_size(); ++i) {
            VisitVariantForResources(view.get_value(i), acc, depth + 1);
        }
        return;
    }
    if (category == TypeCategory::Dictionary) {
        const VariantMapView view = value.create_associative_view();
        for (const auto& item : view) {
            VisitVariantForResources(item.first, acc, depth + 1);
            if (!view.is_key_only_type()) {
                VisitVariantForResources(item.second, acc, depth + 1);
            }
        }
        return;
    }
    if (category == TypeCategory::Compound) {
        const Instance inst(value);
        USING_ENUM_BITWISE_OPERATORS;
        for (const auto& prop : type.get_properties()) {
            if (!prop.is_valid()) {
                continue;
            }
            const PropertyInfo info = GetPropertyInfo(prop);
            if (!static_cast<bool>(info.usage & PropertyUsageFlags::Storage)) {
                continue;
            }
            VisitVariantForResources(prop.get_value(inst), acc, depth + 1);
        }
    }
}

void VisitResource(const Ref<Resource>& res, ResourceGraphAccumulator* acc) {
    if (!res.IsValid() || acc == nullptr) {
        return;
    }
    if (const auto packed = dynamic_pointer_cast<PackedScene>(res); packed.IsValid()) {
        VisitPackedScene(packed, acc);
        return;
    }
    if (!acc->visited_resources.insert(res.Get()).second) {
        return;
    }

    ResourceStateEntry entry;
    entry.resource_id = res->GetInstanceId();
    entry.resource_ptr = res.Get();
    entry.resource_revision = res->GetRevision();
    entry.resource_path = res->GetPath();

    std::unordered_set<std::string> skipped_heavy_props;
    if (const auto* array_mesh = Object::PointerCastTo<ArrayMesh>(res.Get())) {
        skipped_heavy_props.insert("surfaces");
        entry.storage_properties.emplace_back(
                "__array_mesh_geometry_revision", Variant(array_mesh->GetGeometryRevision()));
        entry.storage_properties.emplace_back(
                "__array_mesh_topology_revision", Variant(array_mesh->GetTopologyRevision()));
        entry.storage_properties.emplace_back(
                "__array_mesh_surface_count", Variant(static_cast<std::uint64_t>(array_mesh->GetSurfaceCount())));
        std::vector<ObjectID> surface_mat_ids;
        const auto& surface_mats = array_mesh->GetSurfaceMaterials();
        surface_mat_ids.reserve(surface_mats.size());
        for (const Ref<Material>& mat : surface_mats) {
            surface_mat_ids.push_back(mat.IsValid() ? mat->GetInstanceId() : ObjectID{});
            if (mat.IsValid()) {
                VisitResource(mat, acc);
            }
        }
        entry.resource_ref_slots.emplace_back("__array_mesh_surface_materials", std::move(surface_mat_ids));
    } else if (const auto* image = Object::PointerCastTo<Image>(res.Get())) {
        skipped_heavy_props.insert("storage");
        entry.storage_properties.emplace_back("__image_width", Variant(image->GetWidth()));
        entry.storage_properties.emplace_back("__image_height", Variant(image->GetHeight()));
        entry.storage_properties.emplace_back("__image_use_mipmaps", Variant(image->HasMipmaps()));
        entry.storage_properties.emplace_back(
                "__image_format", Variant(static_cast<int>(image->GetFormat())));
        const auto& bytes = image->GetDataRef();
        entry.storage_properties.emplace_back(
                "__image_data_size", Variant(static_cast<std::uint64_t>(bytes.size())));
        entry.storage_properties.emplace_back(
                "__image_data_fnv1a", Variant(ComputeBytesFnv1a64(bytes)));
    } else if (const auto* surface_mesh = Object::PointerCastTo<SurfaceMesh>(res.Get())) {
        skipped_heavy_props.insert("vertices");
        skipped_heavy_props.insert("triangles");
        skipped_heavy_props.insert("uv0");
        entry.storage_properties.emplace_back(
                "__surface_mesh_vertex_count",
                Variant(static_cast<std::uint64_t>(surface_mesh->GetVertices().size())));
        entry.storage_properties.emplace_back(
                "__surface_mesh_triangle_count",
                Variant(static_cast<std::uint64_t>(surface_mesh->GetTriangles().size())));
        entry.storage_properties.emplace_back(
                "__surface_mesh_uv_count",
                Variant(static_cast<std::uint64_t>(surface_mesh->GetUV0().size())));
    } else if (const auto* tet_mesh = Object::PointerCastTo<TetrahedralMesh>(res.Get())) {
        skipped_heavy_props.insert("vertices");
        skipped_heavy_props.insert("tetrahedra");
        skipped_heavy_props.insert("surface_triangles");
        entry.storage_properties.emplace_back(
                "__tet_mesh_vertex_count",
                Variant(static_cast<std::uint64_t>(tet_mesh->GetVertices().size())));
        entry.storage_properties.emplace_back(
                "__tet_mesh_tetrahedron_count",
                Variant(static_cast<std::uint64_t>(tet_mesh->GetTetrahedra().size())));
        entry.storage_properties.emplace_back(
                "__tet_mesh_surface_triangle_count",
                Variant(static_cast<std::uint64_t>(tet_mesh->GetSurfaceTriangles().size())));
    }

    const Type res_type = Object::GetDerivedTypeByInstance(Instance(res.Get()));
    if (res_type.is_valid()) {
        std::set<std::string> seen;
        USING_ENUM_BITWISE_OPERATORS;
        for (const auto& prop : res_type.get_properties()) {
            if (!prop.is_valid() || prop.is_readonly()) {
                continue;
            }
            const std::string prop_name = prop.get_name().to_string();
            if (prop_name.empty() ||
                skipped_heavy_props.contains(prop_name) ||
                !seen.insert(prop_name).second) {
                continue;
            }
            const PropertyInfo info = GetPropertyInfo(prop);
            if (!static_cast<bool>(info.usage & PropertyUsageFlags::Storage)) {
                continue;
            }
            Variant prop_val = res->Get(prop_name);
            if (prop_val.is_valid()) {
                CollectSanitizedPropertyValue(
                        prop_name, prop_val, &entry.storage_properties, &entry.resource_ref_slots, acc);
            }
        }
    }

    std::sort(entry.storage_properties.begin(),
              entry.storage_properties.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    std::sort(entry.resource_ref_slots.begin(),
              entry.resource_ref_slots.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    acc->resources.push_back(std::move(entry));
}

void VisitPackedScene(const Ref<PackedScene>& scene, ResourceGraphAccumulator* acc) {
    if (!scene.IsValid() || acc == nullptr) {
        return;
    }
    if (!acc->visited_scenes.insert(scene.Get()).second) {
        return;
    }
    const Ref<SceneState> state = scene->GetState();
    acc->packed_scenes.push_back({
            scene->GetInstanceId(),
            scene.Get(),
            scene->GetRevision(),
            state.IsValid() ? state->GetInstanceId() : ObjectID{},
            state.Get(),
            state.IsValid() ? state->GetRevision() : 0});
    if (!state.IsValid()) {
        return;
    }
    for (std::size_t i = 0; i < state->GetNodeCount(); ++i) {
        const SceneState::NodeData* data = state->GetNodeData(i);
        if (data == nullptr) {
            continue;
        }
        if (data->instance.IsValid()) {
            VisitPackedScene(data->instance, acc);
        }
        for (const auto& prop : data->properties) {
            VisitVariantForResources(prop.value, acc);
        }
        for (const auto& ov : data->overrides) {
            VisitVariantForResources(ov.value, acc);
        }
    }
}

std::unordered_set<std::string> CollectDependencyPropertyClosure(
        const Node* target_node,
        const std::vector<std::string>& seed_properties) {
    std::unordered_set<std::string> closure;
    if (target_node == nullptr) {
        return closure;
    }
    const Type target_type = Object::GetDerivedTypeByInstance(Instance(const_cast<Node*>(target_node)));
    if (!target_type.is_valid()) {
        return closure;
    }

    std::queue<std::string> queue;
    for (const auto& seed : seed_properties) {
        if (!seed.empty() && closure.insert(seed).second) {
            queue.push(seed);
        }
    }

    while (!queue.empty()) {
        const std::string current = std::move(queue.front());
        queue.pop();

        // Upstream prerequisites via PropertyInfo::depends_on.
        const Property prop = target_type.get_property(current);
        if (prop.is_valid()) {
            const PropertyInfo info = GetPropertyInfo(prop);
            for (const auto& dep : info.depends_on) {
                if (!dep.empty() && closure.insert(dep).second) {
                    queue.push(dep);
                }
            }
        }

        // Downstream dependents via Node::CollectDependentProperties.
        std::vector<std::string> dependents;
        target_node->CollectDependentProperties(current, &dependents);
        for (const auto& dep : dependents) {
            if (!dep.empty() && closure.insert(dep).second) {
                queue.push(dep);
            }
        }
    }

    return closure;
}

std::unordered_set<std::string> CollectTransitiveDependents(
        const Node* target_node,
        const std::string& property_name) {
    std::unordered_set<std::string> result;
    if (target_node == nullptr || property_name.empty()) {
        return result;
    }
    std::queue<std::string> queue;
    std::unordered_set<std::string> visited;
    visited.insert(property_name);
    queue.push(property_name);
    while (!queue.empty()) {
        const std::string current = std::move(queue.front());
        queue.pop();
        std::vector<std::string> dependents;
        target_node->CollectDependentProperties(current, &dependents);
        for (const auto& dep : dependents) {
            if (!dep.empty() && visited.insert(dep).second) {
                result.insert(dep);
                queue.push(dep);
            }
        }
    }
    return result;
}

struct ShadowNodeDeleter {
    void operator()(Node* node) const {
        if (node != nullptr) {
            Object::Delete(node);
        }
    }
};

using ShadowNodePtr = std::unique_ptr<Node, ShadowNodeDeleter>;

ShadowNodePtr CreateShadowNodeOfSameType(const Node* target_node) {
    if (target_node == nullptr) {
        return nullptr;
    }
    const Type target_type = Object::GetDerivedTypeByInstance(Instance(const_cast<Node*>(target_node)));
    if (!target_type.is_valid()) {
        return nullptr;
    }
    Variant created = target_type.create();
    bool ok = false;
    Node* shadow = created.convert<Node*>(&ok);
    if (!ok || shadow == nullptr) {
        return nullptr;
    }
    return ShadowNodePtr(shadow);
}

struct OrderedPropertyWrite {
    std::string property;
    Variant value;
    bool deferred_restore{false};
    int restore_priority{PropertyInfo::kDefaultRestorePriority};
};

void CopyClosurePropertiesToShadow(
        const Node* target_node,
        Node* shadow_node,
        const std::unordered_set<std::string>& property_names) {
    if (target_node == nullptr || shadow_node == nullptr || property_names.empty()) {
        return;
    }
    const Type target_type = Object::GetDerivedTypeByInstance(Instance(const_cast<Node*>(target_node)));
    if (!target_type.is_valid()) {
        return;
    }

    std::vector<OrderedPropertyWrite> writes;
    writes.reserve(property_names.size());
    for (const auto& prop_name : property_names) {
        const Property prop = target_type.get_property(prop_name);
        PropertyInfo info;
        if (!IsOverridableStorageProperty(prop, &info)) {
            continue;
        }
        Variant value = ReadEffectiveAuthoringPropertyValue(target_node, prop_name);
        if (!value.is_valid()) {
            continue;
        }
        writes.push_back({prop_name, std::move(value), info.deferred_restore, info.restore_priority});
    }

    std::sort(writes.begin(), writes.end(), [](const OrderedPropertyWrite& a, const OrderedPropertyWrite& b) {
        if (a.deferred_restore != b.deferred_restore) {
            return !a.deferred_restore && b.deferred_restore;
        }
        if (a.restore_priority != b.restore_priority) {
            return a.restore_priority < b.restore_priority;
        }
        return a.property < b.property;
    });

    for (const auto& w : writes) {
        shadow_node->Set(w.property, w.value);
    }
}

bool PreviewSinglePropertyEffect(
        const Node* target_node,
        const std::string& property_name,
        const Variant& resolved_value,
        Variant* out_expected_effective,
        bool* out_value_would_change) {
    if (target_node == nullptr || property_name.empty() || !resolved_value.is_valid()) {
        return false;
    }

    Variant accepted = resolved_value;
    if (!target_node->ValidatePropertyValue(property_name, resolved_value, &accepted)) {
        return false;
    }
    if (!accepted.is_valid()) {
        accepted = resolved_value;
    }

    Variant effective = accepted;
    if (ShadowNodePtr shadow = CreateShadowNodeOfSameType(target_node)) {
        std::unordered_set<std::string> copy_set = CollectDependencyPropertyClosure(target_node, {property_name});
        CopyClosurePropertiesToShadow(target_node, shadow.get(), copy_set);
        Variant shadow_effective;
        if (Node::ApplyValidatedPropertyValue(shadow.get(), property_name, resolved_value, &shadow_effective)) {
            const Variant readback = ReadEffectiveAuthoringPropertyValue(shadow.get(), property_name);
            effective = readback.is_valid() ? readback : shadow_effective;
        }
    }

    const bool changed = !Node::ArePropertyValuesEquivalent(effective, resolved_value);
    if (out_expected_effective != nullptr) {
        *out_expected_effective = std::move(effective);
    }
    if (out_value_would_change != nullptr) {
        *out_value_would_change = changed;
    }
    return true;
}

TargetNodeStateSnapshot CaptureTargetNodeStateSnapshotImpl(
        const Node* instance_root,
        const Node* target_node,
        const NodePath& target_path,
        const std::vector<std::string>& touched_properties,
        bool edit_allowed) {
    TargetNodeStateSnapshot snapshot;
    if (instance_root == nullptr || target_node == nullptr) {
        return snapshot;
    }
    snapshot.target_node_id = target_node->GetInstanceId();
    snapshot.target_path = target_path;
    snapshot.class_name = target_node->GetClassStringName();
    snapshot.edit_allowed = edit_allowed;

    std::vector<std::string> seeds = touched_properties;
    for (const auto& entry : instance_root->GetPropertyOverrides()) {
        if (entry.status == PropertyOverrideStatus::Applied && entry.target == target_path) {
            snapshot.existing_applied_overrides.push_back(entry);
            seeds.push_back(entry.property);
        }
    }
    std::sort(snapshot.existing_applied_overrides.begin(),
              snapshot.existing_applied_overrides.end(),
              [](const PropertyOverride& a, const PropertyOverride& b) {
                  return a.property < b.property;
              });

    // Snapshot all writable Storage properties on this target node (plus any touched/dependent properties)
    // so direct in-place C++ mutations (e.g., SetUpperLimit, SetSemanticLabel, SetMode) are caught as StalePlan.
    std::unordered_set<std::string> props_to_capture =
            CollectDependencyPropertyClosure(target_node, seeds);
    const Type target_type = Object::GetDerivedTypeByInstance(Instance(const_cast<Node*>(target_node)));
    if (target_type.is_valid()) {
        USING_ENUM_BITWISE_OPERATORS;
        for (const auto& prop : target_type.get_properties()) {
            if (!prop.is_valid() || prop.is_readonly()) {
                continue;
            }
            const std::string prop_name = prop.get_name().to_string();
            if (prop_name.empty() || prop_name == "name") {
                continue;
            }
            const PropertyInfo info = GetPropertyInfo(prop);
            if (static_cast<bool>(info.usage & PropertyUsageFlags::Storage)) {
                props_to_capture.insert(prop_name);
            }
        }
    }
    std::vector<std::string> sorted_props(props_to_capture.begin(), props_to_capture.end());
    std::sort(sorted_props.begin(), sorted_props.end());
    ResourceGraphAccumulator res_acc;
    for (const auto& prop_name : sorted_props) {
        Variant val = ReadEffectiveAuthoringPropertyValue(target_node, prop_name);
        if (val.is_valid()) {
            CollectSanitizedPropertyValue(
                    prop_name, val, &snapshot.dependency_properties, &snapshot.resource_ref_slots, &res_acc);
        }
    }
    for (const auto& entry : snapshot.existing_applied_overrides) {
        VisitVariantForResources(entry.value, &res_acc);
    }
    std::sort(snapshot.dependency_properties.begin(),
              snapshot.dependency_properties.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    std::sort(snapshot.resource_ref_slots.begin(),
              snapshot.resource_ref_slots.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    if (!res_acc.packed_scenes.empty() || !res_acc.resources.empty()) {
        res_acc.FinalizeCanonical();
        ResourceValueSnapshot res_snap;
        res_snap.packed_scenes = std::move(res_acc.packed_scenes);
        res_snap.resources = std::move(res_acc.resources);
        snapshot.resource_snapshot = std::move(res_snap);
    }

    if (const auto* joint = Object::PointerCastTo<Joint3D>(target_node)) {
        snapshot.joint_motion_reference_position = joint->GetMotionReferencePosition();
        snapshot.joint_has_authored_motion_reference = joint->HasAuthoredMotionReference();
        snapshot.joint_motion_mode_enabled = joint->IsMotionModeEnabled();
    }
    if (const auto* self_robot = Object::PointerCastTo<Robot3D>(target_node);
        self_robot != nullptr && !self_robot->IsMountedSubRobot()) {
        snapshot.owning_robot_mode = static_cast<int>(self_robot->GetMode());
    } else if (const Robot3D* owning_robot = FindOwningRobotForDescendant(target_node)) {
        snapshot.owning_robot_mode = static_cast<int>(owning_robot->GetMode());
    }

    return snapshot;
}

DetachedSubtreeStateSnapshot CaptureDetachedSubtreeStateSnapshotImpl(const Node* subtree_root) {
    DetachedSubtreeStateSnapshot snapshot;
    if (subtree_root == nullptr) {
        return snapshot;
    }

    ResourceGraphAccumulator res_acc;

    auto walk = [&](const Node* node,
                    ObjectID parent_id,
                    std::size_t sibling_index,
                    bool is_root,
                    const auto& self_ref) -> void {
        if (node == nullptr) {
            return;
        }

        DetachedSubtreeNodeSnapshot entry;
        entry.node_id = node->GetInstanceId();
        entry.parent_id = parent_id;
        entry.sibling_index = sibling_index;
        entry.child_count = node->GetChildCount();
        entry.name = node->GetName();
        entry.class_name = node->GetClassStringName();
        entry.inherited_from_scene_instance = node->IsInheritedFromSceneInstance();
        if (const Ref<PackedScene> inst_scene = node->GetSceneInstance(); inst_scene.IsValid()) {
            entry.scene_instance_id = inst_scene->GetInstanceId();
            entry.scene_instance_ptr = inst_scene.Get();
            VisitPackedScene(inst_scene, &res_acc);
        }

        const Type node_type = Object::GetDerivedTypeByInstance(Instance(const_cast<Node*>(node)));
        if (node_type.is_valid()) {
            std::set<std::string> seen;
            std::vector<std::string> storage_props;
            USING_ENUM_BITWISE_OPERATORS;
            for (const auto& prop : node_type.get_properties()) {
                if (!prop.is_valid() || prop.is_readonly()) {
                    continue;
                }
                const std::string prop_name = prop.get_name().to_string();
                if (prop_name.empty() || prop_name == "name" || !seen.insert(prop_name).second) {
                    continue;
                }
                const PropertyInfo info = GetPropertyInfo(prop);
                if (static_cast<bool>(info.usage & PropertyUsageFlags::Storage)) {
                    storage_props.push_back(prop_name);
                }
            }
            std::sort(storage_props.begin(), storage_props.end());
            for (const auto& prop_name : storage_props) {
                // For the subtree root itself, read its own property directly instead of delegating to
                // an external parent's ResolveChildSerializedProperty so attached vs detached baselines match.
                Variant val = is_root
                        ? node->Get(prop_name)
                        : ReadEffectiveAuthoringPropertyValue(node, prop_name);
                if (val.is_valid()) {
                    CollectSanitizedPropertyValue(
                            prop_name,
                            val,
                            &entry.storage_properties,
                            &entry.resource_ref_slots,
                            &res_acc);
                }
            }
        }

        std::sort(entry.storage_properties.begin(),
                  entry.storage_properties.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        std::sort(entry.resource_ref_slots.begin(),
                  entry.resource_ref_slots.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        const auto& overrides = node->GetPropertyOverrides();
        entry.property_overrides.reserve(overrides.size());
        for (const auto& ov : overrides) {
            DetachedSubtreeOverrideSnapshot ov_snap;
            ov_snap.target = ov.target;
            ov_snap.property = ov.property;
            ov_snap.status = ov.status;
            ov_snap.raw_json = ov.raw_json;
            if (ov.value.is_valid()) {
                CollectSanitizedPropertyValue(
                        "value",
                        ov.value,
                        &ov_snap.scalar_values,
                        &ov_snap.resource_ref_slots,
                        &res_acc);
            }
            std::sort(ov_snap.scalar_values.begin(),
                      ov_snap.scalar_values.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            std::sort(ov_snap.resource_ref_slots.begin(),
                      ov_snap.resource_ref_slots.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            entry.property_overrides.push_back(std::move(ov_snap));
        }

        const auto& unresolved_atts = node->GetUnresolvedInstanceAttachments();
        entry.unresolved_attachments.reserve(unresolved_atts.size());
        for (const auto& att : unresolved_atts) {
            DetachedSubtreeAttachmentSnapshot att_snap;
            att_snap.id = att.id;
            att_snap.parent_subpath = att.parent_subpath;
            att_snap.node_name = att.node_name;
            att_snap.node_type = att.node_type;
            att_snap.reason = att.reason;
            if (att.subtree.IsValid()) {
                att_snap.subtree_id = att.subtree->GetInstanceId();
                att_snap.subtree_ptr = att.subtree.Get();
                VisitPackedScene(att.subtree, &res_acc);
            }
            entry.unresolved_attachments.push_back(std::move(att_snap));
        }

        if (const auto* joint = Object::PointerCastTo<Joint3D>(node)) {
            entry.joint_motion_reference_position = joint->GetMotionReferencePosition();
            entry.joint_has_authored_motion_reference = joint->HasAuthoredMotionReference();
            entry.joint_motion_mode_enabled = joint->IsMotionModeEnabled();
        }
        if (const auto* robot = Object::PointerCastTo<Robot3D>(node)) {
            entry.robot_mode = static_cast<int>(robot->GetMode());
        }

        const ObjectID this_id = entry.node_id;
        snapshot.nodes.push_back(std::move(entry));

        for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
            const Node* child = node->GetChild(static_cast<int>(i));
            self_ref(child, this_id, i, false, self_ref);
        }
    };

    walk(subtree_root, ObjectID{}, 0, true, walk);

    if (!res_acc.packed_scenes.empty() || !res_acc.resources.empty()) {
        res_acc.FinalizeCanonical();
        ResourceValueSnapshot res_snap;
        res_snap.packed_scenes = std::move(res_acc.packed_scenes);
        res_snap.resources = std::move(res_acc.resources);
        snapshot.resource_snapshot = std::move(res_snap);
    }

    return snapshot;
}

struct OverrideCandidateCollectionInternal {
    std::vector<OverrideRebindCandidate> candidates;
    PathClassificationResult classification;
    std::optional<std::size_t> winner_index_in_candidates;
};

OverrideCandidateCollectionInternal CollectOverrideCandidatesInternal(
        const Node* instance_root,
        const PropertyOverride& source_record,
        const OverrideRebindCandidateOptions& options,
        const std::unordered_map<std::string, std::size_t>& owned_semantic_label_counts) {
    OverrideCandidateCollectionInternal out;
    if (instance_root == nullptr ||
        instance_root->IsDeletedInUndo() ||
        !instance_root->GetSceneInstance().IsValid() ||
        Node::IsInheritedSceneInstanceNode(instance_root) ||
        source_record.property.empty() ||
        source_record.property == "name") {
        return out;
    }

    NodePath normalized_old_target;
    const bool has_old_target = PackedScene::NormalizeOverrideTarget(source_record.target, &normalized_old_target);
    const std::vector<std::string> old_segs = has_old_target
            ? ExtractNormalizedPathSegments(normalized_old_target)
            : std::vector<std::string>{};

    // Collect full structural/value-compatible denominator BEFORE edit-lock filtering.
    std::vector<OverrideRebindCandidate> raw_candidates;
    std::vector<PathMatchCandidateView> views;

    auto walk = [&](const Node* candidate_node, const auto& self_ref) -> void {
        if (candidate_node == nullptr) {
            return;
        }
        if (Node::FindOwningSceneInstance(candidate_node, instance_root) != instance_root) {
            return;
        }

        const bool is_root = (candidate_node == instance_root);
        NodePath rel_path(".");
        if (!is_root) {
            if (!PackedScene::NormalizeOverrideTarget(instance_root->GetPathTo(candidate_node), &rel_path)) {
                return;
            }
        }

        const Type node_type = Object::GetDerivedTypeByInstance(Instance(const_cast<Node*>(candidate_node)));
        const std::string node_type_name = node_type.get_name().to_string();
        const std::vector<std::string> cand_segs = is_root
                ? std::vector<std::string>{}
                : rel_path.GetNames();

        auto try_add_property = [&](const Property& prop) {
            if (!IsOverridableStorageProperty(prop)) {
                return;
            }
            const std::string prop_name = prop.get_name().to_string();
            if (has_old_target &&
                source_record.status == PropertyOverrideStatus::Rejected &&
                rel_path == normalized_old_target &&
                prop_name == source_record.property) {
                return;
            }

            Variant resolved_value;
            if (!PackedScene::ResolvePropertyOverrideValueForTarget(
                        candidate_node, prop_name, source_record, &resolved_value, nullptr)) {
                return;
            }

            Variant expected_effective;
            bool value_would_change = false;
            if (!PreviewSinglePropertyEffect(
                        candidate_node, prop_name, resolved_value, &expected_effective, &value_would_change)) {
                return;
            }

            std::string lock_reason;
            const bool edit_locked = !candidate_node->CanEditProperty(prop_name, &lock_reason);
            const bool slot_occupied =
                    instance_root->TryGetPropertyOverrideRecord(rel_path, prop_name, nullptr);
            const bool exact_prop = (prop_name == source_record.property);

            const std::size_t idx = raw_candidates.size();
            OverrideRebindCandidate cand;
            cand.node_id = candidate_node->GetInstanceId();
            cand.target_path = rel_path;
            cand.node_name = candidate_node->GetName();
            cand.node_type = node_type_name;
            cand.property = prop_name;
            cand.semantic_label = candidate_node->GetSemanticLabel();
            cand.exact_property_match = exact_prop;
            cand.edit_locked = edit_locked;
            cand.edit_lock_reason = std::move(lock_reason);
            cand.slot_occupied = slot_occupied;
            cand.original_value = std::move(resolved_value);
            cand.expected_effective_value = std::move(expected_effective);
            cand.value_would_change = value_would_change;
            raw_candidates.push_back(std::move(cand));

            PathMatchCandidateView view;
            view.candidate_index = idx;
            view.is_root = is_root;
            view.eligible_for_structured_match = (!is_root && exact_prop);
            view.segments = cand_segs;
            view.node_name = candidate_node->GetName();
            view.semantic_label = candidate_node->GetSemanticLabel();
            views.push_back(std::move(view));
        };

        if (!options.include_different_property_names) {
            try_add_property(node_type.get_property(source_record.property));
        } else {
            std::set<std::string> seen;
            for (const auto& prop : node_type.get_properties()) {
                const std::string prop_name = prop.get_name().to_string();
                if (!seen.insert(prop_name).second) {
                    continue;
                }
                try_add_property(prop);
            }
        }

        for (std::size_t i = 0; i < candidate_node->GetChildCount(); ++i) {
            const Node* child = candidate_node->GetChild(static_cast<int>(i));
            if (child == nullptr || Node::FindOwningSceneInstance(child, instance_root) != instance_root) {
                continue;
            }
            self_ref(child, self_ref);
        }
    };

    walk(instance_root, walk);

    // Run path classification ONLY for MissingTarget overrides (not Rejected or existing-target property issues).
    const UnresolvedOverrideCause cause = ClassifyUnresolvedOverrideCause(instance_root, source_record);
    if (cause == UnresolvedOverrideCause::MissingTarget && !old_segs.empty()) {
        out.classification = ClassifyPathCandidates(old_segs, views, owned_semantic_label_counts);
        for (std::size_t i = 0; i < raw_candidates.size(); ++i) {
            raw_candidates[i].matched_suffix_segments = out.classification.matched_suffix_by_index[i];
            raw_candidates[i].matched_subsequence_segments = out.classification.matched_subsequence_by_index[i];
        }
        if (out.classification.winner_candidate_index.has_value()) {
            auto& winner = raw_candidates[*out.classification.winner_candidate_index];
            winner.confidence = out.classification.winner_confidence;
            winner.match_reason = out.classification.winner_reason;
        }
    }

    // Apply caller visibility filters AFTER denominator-based uniqueness classification.
    std::vector<OverrideRebindCandidate> filtered;
    filtered.reserve(raw_candidates.size());
    for (std::size_t i = 0; i < raw_candidates.size(); ++i) {
        const auto& cand = raw_candidates[i];
        if (!options.include_instance_root && cand.target_path == NodePath(".")) {
            continue;
        }
        if (!options.include_edit_locked && cand.edit_locked) {
            continue;
        }
        filtered.push_back(cand);
    }

    std::stable_sort(filtered.begin(), filtered.end(),
                     [](const OverrideRebindCandidate& a, const OverrideRebindCandidate& b) {
                         if (a.exact_property_match != b.exact_property_match) {
                             return a.exact_property_match;
                         }
                         const int conf_a = ConfidenceRank(a.confidence);
                         const int conf_b = ConfidenceRank(b.confidence);
                         if (conf_a != conf_b) {
                             return conf_a > conf_b;
                         }
                         const int reason_a = MatchReasonRank(a.match_reason);
                         const int reason_b = MatchReasonRank(b.match_reason);
                         if (reason_a != reason_b) {
                             return reason_a > reason_b;
                         }
                         const bool root_a = (a.target_path == NodePath("."));
                         const bool root_b = (b.target_path == NodePath("."));
                         if (root_a != root_b) {
                             return !root_a;
                         }
                         if (a.edit_locked != b.edit_locked) {
                             return !a.edit_locked;
                         }
                         if (a.slot_occupied != b.slot_occupied) {
                             return !a.slot_occupied;
                         }
                         if (a.value_would_change != b.value_would_change) {
                             return !a.value_would_change;
                         }
                         if (a.matched_subsequence_segments != b.matched_subsequence_segments) {
                             return a.matched_subsequence_segments > b.matched_subsequence_segments;
                         }
                         if (a.matched_suffix_segments != b.matched_suffix_segments) {
                             return a.matched_suffix_segments > b.matched_suffix_segments;
                         }
                         const std::string path_a = static_cast<std::string>(a.target_path);
                         const std::string path_b = static_cast<std::string>(b.target_path);
                         if (path_a != path_b) {
                             return path_a < path_b;
                         }
                         return a.property < b.property;
                     });

    if (out.classification.winner_candidate_index.has_value()) {
        const auto& winner_raw = raw_candidates[*out.classification.winner_candidate_index];
        for (std::size_t i = 0; i < filtered.size(); ++i) {
            if (filtered[i].node_id == winner_raw.node_id &&
                filtered[i].property == winner_raw.property) {
                out.winner_index_in_candidates = i;
                break;
            }
        }
    }

    out.candidates = std::move(filtered);
    return out;
}

struct AttachmentCandidateCollectionInternal {
    std::vector<AttachmentReattachCandidate> candidates;
    PathClassificationResult classification;
    std::optional<std::size_t> winner_index_in_candidates;
    bool probe_valid{false};
    bool probe_has_articulated_joint{false};
    std::string effective_name;
};

AttachmentCandidateCollectionInternal CollectAttachmentCandidatesInternal(
        const Node* instance_root,
        const UnresolvedInstanceAttachment& attachment,
        const AttachmentReattachCandidateOptions& options,
        const std::unordered_map<std::string, std::size_t>& owned_semantic_label_counts) {
    AttachmentCandidateCollectionInternal out;
    if (instance_root == nullptr ||
        instance_root->IsDeletedInUndo() ||
        !instance_root->GetSceneInstance().IsValid() ||
        Node::IsInheritedSceneInstanceNode(instance_root) ||
        !attachment.subtree.IsValid()) {
        return out;
    }

    out.effective_name = Node::NormalizeSerializedNodeName(attachment.node_name);
    if (!IsValidAttachmentExactName(out.effective_name)) {
        return out;
    }

    // Silent probe without firing OnSceneInstantiated() so CanEditChildren(probe) gets exact child semantics.
    ShadowNodePtr probe(attachment.subtree->InstantiateDeferred(nullptr));
    if (probe == nullptr || probe->IsInheritedFromSceneInstance()) {
        return out;
    }
    out.probe_valid = true;
    out.probe_has_articulated_joint = SubtreeHasArticulatedJoint(probe.get());

    NodePath normalized_old_parent;
    const bool has_old_parent = PackedScene::NormalizeLocalAttachmentParentSubpath(
            attachment.parent_subpath, &normalized_old_parent);
    const std::vector<std::string> old_segs = has_old_parent
            ? ExtractNormalizedPathSegments(normalized_old_parent)
            : std::vector<std::string>{};

    std::vector<AttachmentReattachCandidate> raw_candidates;
    std::vector<PathMatchCandidateView> views;

    auto walk = [&](const Node* candidate_node, const auto& self_ref) -> void {
        if (candidate_node == nullptr) {
            return;
        }
        if (Node::FindOwningSceneInstance(candidate_node, instance_root) != instance_root) {
            return;
        }

        const bool is_root = (candidate_node == instance_root);
        NodePath rel_path(".");
        if (!is_root) {
            if (!PackedScene::NormalizeLocalAttachmentParentSubpath(
                        instance_root->GetPathTo(candidate_node), &rel_path)) {
                return;
            }
        }

        std::string lock_reason;
        const bool edit_locked = !candidate_node->CanEditChildren(probe.get(), &lock_reason);
        const bool name_occupied = !candidate_node->IsChildNameAvailable(nullptr, out.effective_name);

        const std::size_t idx = raw_candidates.size();
        AttachmentReattachCandidate cand;
        cand.node_id = candidate_node->GetInstanceId();
        cand.parent_subpath = rel_path;
        cand.node_name = candidate_node->GetName();
        cand.node_type = candidate_node->GetClassStringName();
        cand.semantic_label = candidate_node->GetSemanticLabel();
        cand.edit_locked = edit_locked;
        cand.edit_lock_reason = std::move(lock_reason);
        cand.name_occupied = name_occupied;
        raw_candidates.push_back(std::move(cand));

        PathMatchCandidateView view;
        view.candidate_index = idx;
        view.is_root = is_root;
        view.eligible_for_structured_match = !is_root;
        view.segments = is_root ? std::vector<std::string>{} : rel_path.GetNames();
        view.node_name = candidate_node->GetName();
        view.semantic_label = candidate_node->GetSemanticLabel();
        views.push_back(std::move(view));

        for (std::size_t i = 0; i < candidate_node->GetChildCount(); ++i) {
            const Node* child = candidate_node->GetChild(static_cast<int>(i));
            if (child == nullptr || Node::FindOwningSceneInstance(child, instance_root) != instance_root) {
                continue;
            }
            self_ref(child, self_ref);
        }
    };

    walk(instance_root, walk);

    if (attachment.reason == UnresolvedAttachmentReason::MissingParent && !old_segs.empty()) {
        out.classification = ClassifyPathCandidates(old_segs, views, owned_semantic_label_counts);
        for (std::size_t i = 0; i < raw_candidates.size(); ++i) {
            raw_candidates[i].matched_suffix_segments = out.classification.matched_suffix_by_index[i];
            raw_candidates[i].matched_subsequence_segments = out.classification.matched_subsequence_by_index[i];
        }
        if (out.classification.winner_candidate_index.has_value()) {
            auto& winner = raw_candidates[*out.classification.winner_candidate_index];
            winner.confidence = out.classification.winner_confidence;
            winner.match_reason = out.classification.winner_reason;
        }
    }

    std::vector<AttachmentReattachCandidate> filtered;
    filtered.reserve(raw_candidates.size());
    for (const auto& cand : raw_candidates) {
        if (!options.include_instance_root && cand.parent_subpath == NodePath(".")) {
            continue;
        }
        if (!options.include_edit_locked && cand.edit_locked) {
            continue;
        }
        if (!options.include_name_occupied && cand.name_occupied) {
            continue;
        }
        filtered.push_back(cand);
    }

    std::stable_sort(filtered.begin(), filtered.end(),
                     [](const AttachmentReattachCandidate& a, const AttachmentReattachCandidate& b) {
                         const int conf_a = ConfidenceRank(a.confidence);
                         const int conf_b = ConfidenceRank(b.confidence);
                         if (conf_a != conf_b) {
                             return conf_a > conf_b;
                         }
                         const int reason_a = MatchReasonRank(a.match_reason);
                         const int reason_b = MatchReasonRank(b.match_reason);
                         if (reason_a != reason_b) {
                             return reason_a > reason_b;
                         }
                         const bool root_a = (a.parent_subpath == NodePath("."));
                         const bool root_b = (b.parent_subpath == NodePath("."));
                         if (root_a != root_b) {
                             return !root_a;
                         }
                         if (a.edit_locked != b.edit_locked) {
                             return !a.edit_locked;
                         }
                         if (a.name_occupied != b.name_occupied) {
                             return !a.name_occupied;
                         }
                         if (a.matched_subsequence_segments != b.matched_subsequence_segments) {
                             return a.matched_subsequence_segments > b.matched_subsequence_segments;
                         }
                         if (a.matched_suffix_segments != b.matched_suffix_segments) {
                             return a.matched_suffix_segments > b.matched_suffix_segments;
                         }
                         return static_cast<std::string>(a.parent_subpath) <
                                static_cast<std::string>(b.parent_subpath);
                     });

    if (out.classification.winner_candidate_index.has_value()) {
        const auto& winner_raw = raw_candidates[*out.classification.winner_candidate_index];
        for (std::size_t i = 0; i < filtered.size(); ++i) {
            if (filtered[i].node_id == winner_raw.node_id) {
                out.winner_index_in_candidates = i;
                break;
            }
        }
    }

    out.candidates = std::move(filtered);
    return out;
}

} // namespace

const char* RepairMatchConfidenceToString(RepairMatchConfidence confidence) noexcept {
    switch (confidence) {
        case RepairMatchConfidence::High:
            return "high";
        case RepairMatchConfidence::Medium:
            return "medium";
        case RepairMatchConfidence::Low:
            return "low";
    }
    return "low";
}

const char* RepairMatchReasonToString(RepairMatchReason reason) noexcept {
    switch (reason) {
        case RepairMatchReason::UniqueAncestorPreservingPath:
            return "unique_ancestor_preserving_path";
        case RepairMatchReason::AutoGeneratedNamePathMatch:
            return "auto_generated_name_path_match";
        case RepairMatchReason::UniquePathSuffix:
            return "unique_path_suffix";
        case RepairMatchReason::PathSuffixAncestorConflict:
            return "path_suffix_ancestor_conflict";
        case RepairMatchReason::UniqueLeafName:
            return "unique_leaf_name";
        case RepairMatchReason::UniqueBaseName:
            return "unique_base_name";
        case RepairMatchReason::UniqueSemanticLabel:
            return "unique_semantic_label";
        case RepairMatchReason::CompatibleFallback:
            return "compatible_fallback";
    }
    return "compatible_fallback";
}

const char* UnresolvedOverrideCauseToString(UnresolvedOverrideCause cause) noexcept {
    switch (cause) {
        case UnresolvedOverrideCause::MissingTarget:
            return "missing_target";
        case UnresolvedOverrideCause::MissingProperty:
            return "missing_property";
        case UnresolvedOverrideCause::ReadOnlyProperty:
            return "read_only_property";
        case UnresolvedOverrideCause::NotOverridable:
            return "not_overridable";
        case UnresolvedOverrideCause::RejectedValue:
            return "rejected_value";
    }
    return "missing_target";
}

const char* RepairBlockReasonToString(RepairBlockReason reason) noexcept {
    switch (reason) {
        case RepairBlockReason::None:
            return "none";
        case RepairBlockReason::BelowHighConfidence:
            return "below_high_confidence";
        case RepairBlockReason::AmbiguousTie:
            return "ambiguous_tie";
        case RepairBlockReason::NoCompatibleCandidate:
            return "no_compatible_candidate";
        case RepairBlockReason::TargetSlotOccupied:
            return "target_slot_occupied";
        case RepairBlockReason::TargetEditLocked:
            return "target_edit_locked";
        case RepairBlockReason::BatchTargetCollision:
            return "batch_target_collision";
        case RepairBlockReason::ValueWouldChange:
            return "value_would_change";
        case RepairBlockReason::DependentPropertyConflict:
            return "dependent_property_conflict";
        case RepairBlockReason::RejectedOverride:
            return "rejected_override";
        case RepairBlockReason::TargetPropertyIncompatible:
            return "target_property_incompatible";
        case RepairBlockReason::AttachmentNameConflict:
            return "attachment_name_conflict";
        case RepairBlockReason::InvalidSourceOrTarget:
            return "invalid_source_or_target";
    }
    return "no_compatible_candidate";
}

bool TryUnwrapAutoGeneratedNodeName(std::string_view name, std::string* out_base) {
    if (name.size() < 4 || name.front() != '@') {
        return false;
    }
    const std::size_t second_at = name.find('@', 1);
    if (second_at == std::string_view::npos || second_at < 2 || second_at + 1 >= name.size()) {
        return false;
    }
    const std::string_view suffix = name.substr(second_at + 1);
    if (!IsAllDigits(suffix)) {
        return false;
    }
    if (out_base != nullptr) {
        *out_base = std::string(name.substr(1, second_at - 1));
    }
    return true;
}

bool IsAutoGeneratedNodeName(std::string_view name) {
    if (name.size() < 3 || name.front() != '@') {
        return false;
    }
    const std::size_t second_at = name.find('@', 1);
    if (second_at == std::string_view::npos || second_at + 1 >= name.size()) {
        return false;
    }
    const std::string_view suffix = name.substr(second_at + 1);
    if (IsAllDigits(suffix)) {
        return true;
    }
    constexpr std::string_view kLegacyPrefix = "legacy_";
    if (second_at >= 2 &&
        suffix.size() > kLegacyPrefix.size() &&
        suffix.substr(0, kLegacyPrefix.size()) == kLegacyPrefix &&
        IsAllDigits(suffix.substr(kLegacyPrefix.size()))) {
        return true;
    }
    return false;
}

UnresolvedOverrideCause ClassifyUnresolvedOverrideCause(
        const Node* instance_root,
        const PropertyOverride& record) {
    if (record.status == PropertyOverrideStatus::Rejected) {
        return UnresolvedOverrideCause::RejectedValue;
    }
    if (instance_root == nullptr ||
        instance_root->IsDeletedInUndo() ||
        !instance_root->GetSceneInstance().IsValid() ||
        Node::IsInheritedSceneInstanceNode(instance_root)) {
        return UnresolvedOverrideCause::MissingTarget;
    }

    Node* existing_target = instance_root->ResolveOwnedOverrideTarget(record.target);
    if (existing_target == nullptr) {
        return UnresolvedOverrideCause::MissingTarget;
    }

    if (record.property.empty() || record.property == "name") {
        return UnresolvedOverrideCause::NotOverridable;
    }

    const Type target_type = Object::GetDerivedTypeByInstance(Instance(existing_target));
    const Property prop = target_type.get_property(record.property);
    if (!prop.is_valid()) {
        return UnresolvedOverrideCause::MissingProperty;
    }
    if (prop.is_readonly()) {
        return UnresolvedOverrideCause::ReadOnlyProperty;
    }
    const PropertyInfo info = GetPropertyInfo(prop);
    USING_ENUM_BITWISE_OPERATORS;
    if (!static_cast<bool>(info.usage & PropertyUsageFlags::Storage) ||
        !info.instance_overridable) {
        return UnresolvedOverrideCause::NotOverridable;
    }

    if (!PackedScene::ResolvePropertyOverrideValueForTarget(
                existing_target, record.property, record, nullptr, nullptr)) {
        return UnresolvedOverrideCause::RejectedValue;
    }
    return UnresolvedOverrideCause::NotOverridable;
}

bool ResourceStateEntry::operator==(const ResourceStateEntry& other) const {
    if (resource_id != other.resource_id ||
        resource_ptr != other.resource_ptr ||
        resource_revision != other.resource_revision ||
        resource_path != other.resource_path ||
        storage_properties.size() != other.storage_properties.size() ||
        resource_ref_slots != other.resource_ref_slots) {
        return false;
    }
    for (std::size_t i = 0; i < storage_properties.size(); ++i) {
        if (storage_properties[i].first != other.storage_properties[i].first ||
            !Node::ArePropertyValuesEquivalent(
                    storage_properties[i].second, other.storage_properties[i].second)) {
            return false;
        }
    }
    return true;
}

bool PackedSceneFingerprint::operator==(const PackedSceneFingerprint& other) const {
    return entries == other.entries && resource_entries == other.resource_entries;
}

bool ResourceValueSnapshot::operator==(const ResourceValueSnapshot& other) const {
    return packed_scenes == other.packed_scenes && resources == other.resources;
}

bool TargetNodeStateSnapshot::operator==(const TargetNodeStateSnapshot& other) const {
    if (target_node_id != other.target_node_id ||
        target_path != other.target_path ||
        class_name != other.class_name ||
        edit_allowed != other.edit_allowed ||
        resource_ref_slots != other.resource_ref_slots ||
        resource_snapshot != other.resource_snapshot ||
        joint_has_authored_motion_reference != other.joint_has_authored_motion_reference ||
        joint_motion_mode_enabled != other.joint_motion_mode_enabled ||
        owning_robot_mode != other.owning_robot_mode ||
        dependency_properties.size() != other.dependency_properties.size() ||
        existing_applied_overrides.size() != other.existing_applied_overrides.size()) {
        return false;
    }
    if (joint_motion_reference_position.has_value() != other.joint_motion_reference_position.has_value()) {
        return false;
    }
    if (joint_motion_reference_position.has_value() &&
        std::abs(*joint_motion_reference_position - *other.joint_motion_reference_position) > 1e-6) {
        return false;
    }
    for (std::size_t i = 0; i < dependency_properties.size(); ++i) {
        if (dependency_properties[i].first != other.dependency_properties[i].first ||
            !Node::ArePropertyValuesEquivalent(
                    dependency_properties[i].second, other.dependency_properties[i].second)) {
            return false;
        }
    }
    for (std::size_t i = 0; i < existing_applied_overrides.size(); ++i) {
        if (!detail::PropertyOverrideRecordsEqual(
                    existing_applied_overrides[i], other.existing_applied_overrides[i])) {
            return false;
        }
    }
    return true;
}

bool DetachedSubtreeOverrideSnapshot::operator==(const DetachedSubtreeOverrideSnapshot& other) const {
    if (target != other.target ||
        property != other.property ||
        status != other.status ||
        raw_json != other.raw_json ||
        resource_ref_slots != other.resource_ref_slots ||
        scalar_values.size() != other.scalar_values.size()) {
        return false;
    }
    for (std::size_t i = 0; i < scalar_values.size(); ++i) {
        if (scalar_values[i].first != other.scalar_values[i].first ||
            !Node::ArePropertyValuesEquivalent(scalar_values[i].second, other.scalar_values[i].second)) {
            return false;
        }
    }
    return true;
}

bool DetachedSubtreeNodeSnapshot::operator==(const DetachedSubtreeNodeSnapshot& other) const {
    if (node_id != other.node_id ||
        parent_id != other.parent_id ||
        sibling_index != other.sibling_index ||
        child_count != other.child_count ||
        name != other.name ||
        class_name != other.class_name ||
        inherited_from_scene_instance != other.inherited_from_scene_instance ||
        scene_instance_id != other.scene_instance_id ||
        scene_instance_ptr != other.scene_instance_ptr ||
        resource_ref_slots != other.resource_ref_slots ||
        property_overrides != other.property_overrides ||
        unresolved_attachments != other.unresolved_attachments ||
        joint_has_authored_motion_reference != other.joint_has_authored_motion_reference ||
        joint_motion_mode_enabled != other.joint_motion_mode_enabled ||
        robot_mode != other.robot_mode ||
        storage_properties.size() != other.storage_properties.size()) {
        return false;
    }
    if (joint_motion_reference_position.has_value() != other.joint_motion_reference_position.has_value()) {
        return false;
    }
    if (joint_motion_reference_position.has_value() &&
        std::abs(*joint_motion_reference_position - *other.joint_motion_reference_position) > 1e-6) {
        return false;
    }
    for (std::size_t i = 0; i < storage_properties.size(); ++i) {
        if (storage_properties[i].first != other.storage_properties[i].first ||
            !Node::ArePropertyValuesEquivalent(
                    storage_properties[i].second, other.storage_properties[i].second)) {
            return false;
        }
    }
    return true;
}

bool DetachedSubtreeStateSnapshot::operator==(const DetachedSubtreeStateSnapshot& other) const {
    return nodes == other.nodes && resource_snapshot == other.resource_snapshot;
}

namespace detail {

bool PropertyOverrideRecordsEqual(const PropertyOverride& a, const PropertyOverride& b) {
    return a.target == b.target &&
           a.property == b.property &&
           a.status == b.status &&
           a.raw_json == b.raw_json &&
           Node::ArePropertyValuesEquivalent(a.value, b.value);
}

bool UnresolvedInstanceAttachmentsEqual(
        const UnresolvedInstanceAttachment& a,
        const UnresolvedInstanceAttachment& b) {
    const ObjectID a_sub_id = a.subtree.IsValid() ? a.subtree->GetInstanceId() : ObjectID{};
    const ObjectID b_sub_id = b.subtree.IsValid() ? b.subtree->GetInstanceId() : ObjectID{};
    return a.id == b.id &&
           a.parent_subpath == b.parent_subpath &&
           a.node_name == b.node_name &&
           a.node_type == b.node_type &&
           a.reason == b.reason &&
           a.subtree.Get() == b.subtree.Get() &&
           a_sub_id == b_sub_id;
}

TargetNodeStateSnapshot CaptureTargetNodeStateSnapshot(
        const Node* instance_root,
        const Node* target_node,
        const NodePath& target_path,
        const std::vector<std::string>& touched_properties,
        bool edit_allowed) {
    return CaptureTargetNodeStateSnapshotImpl(
            instance_root, target_node, target_path, touched_properties, edit_allowed);
}

DetachedSubtreeStateSnapshot CaptureDetachedSubtreeStateSnapshot(const Node* subtree_root) {
    return CaptureDetachedSubtreeStateSnapshotImpl(subtree_root);
}

} // namespace detail

PackedSceneFingerprint CapturePackedSceneFingerprint(const Ref<PackedScene>& scene) {
    PackedSceneFingerprint fp;
    if (!scene.IsValid()) {
        return fp;
    }
    ResourceGraphAccumulator acc;
    VisitPackedScene(scene, &acc);
    acc.FinalizeCanonical();
    fp.entries = std::move(acc.packed_scenes);
    fp.resource_entries = std::move(acc.resources);
    return fp;
}

std::optional<ResourceValueSnapshot> CaptureVariantResourceSnapshot(const Variant& value) {
    if (!value.is_valid()) {
        return std::nullopt;
    }
    ResourceGraphAccumulator acc;
    VisitVariantForResources(value, &acc);
    if (acc.packed_scenes.empty() && acc.resources.empty()) {
        return std::nullopt;
    }
    acc.FinalizeCanonical();
    ResourceValueSnapshot snapshot;
    snapshot.packed_scenes = std::move(acc.packed_scenes);
    snapshot.resources = std::move(acc.resources);
    return snapshot;
}

std::vector<OverrideRebindCandidate> CollectOverrideRebindCandidates(
        const Node* instance_root,
        const PropertyOverride& source_record,
        const OverrideRebindCandidateOptions& options) {
    std::unordered_map<std::string, std::size_t> semantic_counts;
    CollectOwnedSemanticLabelCounts(instance_root, &semantic_counts);
    return CollectOverrideCandidatesInternal(
                   instance_root, source_record, options, semantic_counts)
            .candidates;
}

std::vector<AttachmentReattachCandidate> CollectAttachmentReattachCandidates(
        const Node* instance_root,
        const UnresolvedInstanceAttachment& attachment,
        const AttachmentReattachCandidateOptions& options) {
    std::unordered_map<std::string, std::size_t> semantic_counts;
    CollectOwnedSemanticLabelCounts(instance_root, &semantic_counts);
    return CollectAttachmentCandidatesInternal(
                   instance_root, attachment, options, semantic_counts)
            .candidates;
}

OverrideRepairPlan BuildOverrideRepairPlan(const Node* instance_root) {
    OverrideRepairPlan plan;
    if (instance_root == nullptr ||
        instance_root->IsDeletedInUndo() ||
        !instance_root->GetSceneInstance().IsValid() ||
        Node::IsInheritedSceneInstanceNode(instance_root)) {
        return plan;
    }

    plan.valid = true;
    plan.instance_id = instance_root->GetInstanceId();
    plan.scene_instance = instance_root->GetSceneInstance();
    plan.scene_instance_fingerprint = CapturePackedSceneFingerprint(plan.scene_instance);

    std::unordered_map<std::string, std::size_t> owned_semantic_label_counts;
    CollectOwnedSemanticLabelCounts(instance_root, &owned_semantic_label_counts);

    struct TentativeOverride {
        OverrideRepairAction action;
        std::vector<OverrideRebindCandidate> candidates;
        OverrideRebindCandidate winner_candidate;
        const Node* target_node{nullptr};
    };

    struct TentativeAttachment {
        AttachmentRepairAction action;
        std::vector<AttachmentReattachCandidate> candidates;
        AttachmentReattachCandidate winner_candidate;
        const Node* parent_node{nullptr};
        bool probe_has_articulated_joint{false};
    };

    std::vector<TentativeOverride> tentative_overrides;
    std::vector<TentativeAttachment> tentative_attachments;

    auto demote_override = [&](TentativeOverride& item,
                               RepairBlockReason reason,
                               std::string detail) {
        OverrideRepairManualItem manual;
        manual.source_override_index = item.action.source_override_index;
        manual.source_record = item.action.source_record;
        manual.unresolved_cause = UnresolvedOverrideCause::MissingTarget;
        manual.block_reason = reason;
        manual.detail = std::move(detail);
        item.winner_candidate.expected_effective_value = item.action.expected_effective_value;
        item.winner_candidate.value_would_change =
                !Node::ArePropertyValuesEquivalent(
                        item.action.expected_effective_value, item.action.original_value);
        manual.suggested_candidate = item.winner_candidate;
        manual.candidates = std::move(item.candidates);
        for (auto& cand : manual.candidates) {
            if (cand.node_id == item.winner_candidate.node_id &&
                cand.property == item.winner_candidate.property) {
                cand.expected_effective_value = item.winner_candidate.expected_effective_value;
                cand.value_would_change = item.winner_candidate.value_would_change;
                break;
            }
        }
        plan.manual_overrides.push_back(std::move(manual));
    };

    auto demote_attachment = [&](TentativeAttachment& item,
                                 RepairBlockReason reason,
                                 std::string detail) {
        AttachmentRepairManualItem manual;
        manual.source_attachment_index = item.action.source_attachment_index;
        manual.attachment_id = item.action.attachment_id;
        manual.old_parent_subpath = item.action.old_parent_subpath;
        manual.node_name = item.action.node_name;
        manual.node_type = item.action.node_type;
        manual.reason = item.action.reason;
        manual.effective_node_name = item.action.effective_node_name;
        manual.block_reason = reason;
        manual.detail = std::move(detail);
        manual.suggested_candidate = item.winner_candidate;
        manual.candidates = std::move(item.candidates);
        plan.manual_attachments.push_back(std::move(manual));
    };

    // 1. Inspect all non-Applied property overrides.
    const auto& overrides = instance_root->GetPropertyOverrides();
    OverrideRebindCandidateOptions override_opts;
    override_opts.include_different_property_names = false;
    override_opts.include_instance_root = true;
    override_opts.include_edit_locked = true;

    for (std::size_t idx = 0; idx < overrides.size(); ++idx) {
        const PropertyOverride& record = overrides[idx];
        if (record.status == PropertyOverrideStatus::Applied) {
            continue;
        }

        const UnresolvedOverrideCause cause = ClassifyUnresolvedOverrideCause(instance_root, record);
        auto collected = CollectOverrideCandidatesInternal(
                instance_root, record, override_opts, owned_semantic_label_counts);

        if (cause == UnresolvedOverrideCause::RejectedValue) {
            OverrideRepairManualItem manual;
            manual.source_override_index = idx;
            manual.source_record = record;
            manual.unresolved_cause = cause;
            manual.block_reason = RepairBlockReason::RejectedOverride;
            manual.detail = "Override value was rejected on its target and requires manual confirmation.";
            manual.candidates = std::move(collected.candidates);
            plan.manual_overrides.push_back(std::move(manual));
            continue;
        }

        if (cause != UnresolvedOverrideCause::MissingTarget) {
            OverrideRepairManualItem manual;
            manual.source_override_index = idx;
            manual.source_record = record;
            manual.unresolved_cause = cause;
            manual.block_reason = RepairBlockReason::TargetPropertyIncompatible;
            manual.detail = "Original target node still exists, but its property is missing, read-only, or not overridable.";
            manual.candidates = std::move(collected.candidates);
            plan.manual_overrides.push_back(std::move(manual));
            continue;
        }

        if (record.target == NodePath(".") || ExtractNormalizedPathSegments(record.target).empty()) {
            OverrideRepairManualItem manual;
            manual.source_override_index = idx;
            manual.source_record = record;
            manual.unresolved_cause = cause;
            manual.block_reason = RepairBlockReason::InvalidSourceOrTarget;
            manual.detail = "Root or invalid override target cannot be auto-matched.";
            manual.candidates = std::move(collected.candidates);
            plan.manual_overrides.push_back(std::move(manual));
            continue;
        }

        if (collected.classification.ambiguous_tie) {
            OverrideRepairManualItem manual;
            manual.source_override_index = idx;
            manual.source_record = record;
            manual.unresolved_cause = cause;
            manual.block_reason = RepairBlockReason::AmbiguousTie;
            manual.tied_candidate_count = collected.classification.tied_count;
            manual.detail = "Multiple candidates tied in the winning match tier.";
            manual.candidates = std::move(collected.candidates);
            plan.manual_overrides.push_back(std::move(manual));
            continue;
        }

        if (!collected.winner_index_in_candidates.has_value()) {
            OverrideRepairManualItem manual;
            manual.source_override_index = idx;
            manual.source_record = record;
            manual.unresolved_cause = cause;
            manual.block_reason = collected.candidates.empty()
                    ? RepairBlockReason::NoCompatibleCandidate
                    : RepairBlockReason::BelowHighConfidence;
            manual.detail = collected.candidates.empty()
                    ? "No compatible owned descendant candidate was found."
                    : "Only low-confidence compatible fallback candidates are available.";
            manual.candidates = std::move(collected.candidates);
            plan.manual_overrides.push_back(std::move(manual));
            continue;
        }

        const OverrideRebindCandidate& winner = collected.candidates[*collected.winner_index_in_candidates];
        if (winner.confidence != RepairMatchConfidence::High) {
            OverrideRepairManualItem manual;
            manual.source_override_index = idx;
            manual.source_record = record;
            manual.unresolved_cause = cause;
            manual.block_reason = RepairBlockReason::BelowHighConfidence;
            manual.detail = "Match confidence is below High and requires manual confirmation.";
            manual.suggested_candidate = winner;
            manual.candidates = std::move(collected.candidates);
            plan.manual_overrides.push_back(std::move(manual));
            continue;
        }

        if (winner.slot_occupied) {
            OverrideRepairManualItem manual;
            manual.source_override_index = idx;
            manual.source_record = record;
            manual.unresolved_cause = cause;
            manual.block_reason = RepairBlockReason::TargetSlotOccupied;
            manual.detail = "Destination override slot already has an existing override record.";
            manual.suggested_candidate = winner;
            manual.candidates = std::move(collected.candidates);
            plan.manual_overrides.push_back(std::move(manual));
            continue;
        }

        if (winner.edit_locked) {
            OverrideRepairManualItem manual;
            manual.source_override_index = idx;
            manual.source_record = record;
            manual.unresolved_cause = cause;
            manual.block_reason = RepairBlockReason::TargetEditLocked;
            manual.detail = winner.edit_lock_reason.empty()
                    ? "Destination property is currently locked against editing."
                    : winner.edit_lock_reason;
            manual.suggested_candidate = winner;
            manual.candidates = std::move(collected.candidates);
            plan.manual_overrides.push_back(std::move(manual));
            continue;
        }

        const Node* target_node = instance_root->ResolveOwnedOverrideTarget(winner.target_path);
        if (target_node == nullptr || target_node->GetInstanceId() != winner.node_id) {
            OverrideRepairManualItem manual;
            manual.source_override_index = idx;
            manual.source_record = record;
            manual.unresolved_cause = cause;
            manual.block_reason = RepairBlockReason::InvalidSourceOrTarget;
            manual.detail = "Resolved target node is no longer owned by the instance.";
            manual.candidates = std::move(collected.candidates);
            plan.manual_overrides.push_back(std::move(manual));
            continue;
        }

        const Type target_type = Object::GetDerivedTypeByInstance(Instance(const_cast<Node*>(target_node)));
        const Property reflected_prop = target_type.get_property(winner.property);
        const PropertyInfo prop_info = GetPropertyInfo(reflected_prop);

        TentativeOverride tentative;
        tentative.action.source_override_index = idx;
        tentative.action.source_record = record;
        tentative.action.target_node_id = winner.node_id;
        tentative.action.new_target_path = winner.target_path;
        tentative.action.new_property = winner.property;
        tentative.action.target_node_type = winner.node_type;
        tentative.action.confidence = winner.confidence;
        tentative.action.match_reason = winner.match_reason;
        tentative.action.deferred_restore = prop_info.deferred_restore;
        tentative.action.restore_priority = prop_info.restore_priority;
        tentative.action.original_value = winner.original_value;
        tentative.action.expected_effective_value = winner.expected_effective_value;
        tentative.winner_candidate = winner;
        tentative.candidates = std::move(collected.candidates);
        tentative.target_node = target_node;
        tentative_overrides.push_back(std::move(tentative));
    }

    // 2. Inspect all unresolved attachments.
    const auto& attachments = instance_root->GetUnresolvedInstanceAttachments();
    AttachmentReattachCandidateOptions attach_opts;
    attach_opts.include_instance_root = true;
    attach_opts.include_edit_locked = true;
    attach_opts.include_name_occupied = true;

    for (std::size_t idx = 0; idx < attachments.size(); ++idx) {
        const UnresolvedInstanceAttachment& record = attachments[idx];
        const std::string effective_name = Node::NormalizeSerializedNodeName(record.node_name);

        if (!record.subtree.IsValid() || !IsValidAttachmentExactName(effective_name)) {
            AttachmentRepairManualItem manual;
            manual.source_attachment_index = idx;
            manual.attachment_id = record.id;
            manual.old_parent_subpath = record.parent_subpath;
            manual.node_name = record.node_name;
            manual.node_type = record.node_type;
            manual.reason = record.reason;
            manual.effective_node_name = effective_name;
            manual.block_reason = RepairBlockReason::InvalidSourceOrTarget;
            manual.detail = !record.subtree.IsValid()
                    ? "Unresolved attachment is missing its saved subtree."
                    : "Unresolved attachment node name is invalid.";
            plan.manual_attachments.push_back(std::move(manual));
            continue;
        }

        auto collected = CollectAttachmentCandidatesInternal(
                instance_root, record, attach_opts, owned_semantic_label_counts);

        if (!collected.probe_valid) {
            AttachmentRepairManualItem manual;
            manual.source_attachment_index = idx;
            manual.attachment_id = record.id;
            manual.old_parent_subpath = record.parent_subpath;
            manual.node_name = record.node_name;
            manual.node_type = record.node_type;
            manual.reason = record.reason;
            manual.effective_node_name = effective_name;
            manual.block_reason = RepairBlockReason::InvalidSourceOrTarget;
            manual.detail = "Unresolved attachment subtree cannot be instantiated as a local child.";
            plan.manual_attachments.push_back(std::move(manual));
            continue;
        }

        if (record.reason == UnresolvedAttachmentReason::NameConflict) {
            AttachmentRepairManualItem manual;
            manual.source_attachment_index = idx;
            manual.attachment_id = record.id;
            manual.old_parent_subpath = record.parent_subpath;
            manual.node_name = record.node_name;
            manual.node_type = record.node_type;
            manual.reason = record.reason;
            manual.effective_node_name = effective_name;
            manual.block_reason = RepairBlockReason::AttachmentNameConflict;
            manual.detail = "Attachment collided with an existing sibling name; manual rename or reattach is required.";
            manual.candidates = std::move(collected.candidates);
            plan.manual_attachments.push_back(std::move(manual));
            continue;
        }

        if (record.parent_subpath == NodePath(".") ||
            ExtractNormalizedPathSegments(record.parent_subpath).empty()) {
            AttachmentRepairManualItem manual;
            manual.source_attachment_index = idx;
            manual.attachment_id = record.id;
            manual.old_parent_subpath = record.parent_subpath;
            manual.node_name = record.node_name;
            manual.node_type = record.node_type;
            manual.reason = record.reason;
            manual.effective_node_name = effective_name;
            manual.block_reason = RepairBlockReason::InvalidSourceOrTarget;
            manual.detail = "Root or invalid parent_subpath cannot be auto-matched.";
            manual.candidates = std::move(collected.candidates);
            plan.manual_attachments.push_back(std::move(manual));
            continue;
        }

        if (collected.classification.ambiguous_tie) {
            AttachmentRepairManualItem manual;
            manual.source_attachment_index = idx;
            manual.attachment_id = record.id;
            manual.old_parent_subpath = record.parent_subpath;
            manual.node_name = record.node_name;
            manual.node_type = record.node_type;
            manual.reason = record.reason;
            manual.effective_node_name = effective_name;
            manual.block_reason = RepairBlockReason::AmbiguousTie;
            manual.tied_candidate_count = collected.classification.tied_count;
            manual.detail = "Multiple mount parent candidates tied in the winning match tier.";
            manual.candidates = std::move(collected.candidates);
            plan.manual_attachments.push_back(std::move(manual));
            continue;
        }

        if (!collected.winner_index_in_candidates.has_value()) {
            AttachmentRepairManualItem manual;
            manual.source_attachment_index = idx;
            manual.attachment_id = record.id;
            manual.old_parent_subpath = record.parent_subpath;
            manual.node_name = record.node_name;
            manual.node_type = record.node_type;
            manual.reason = record.reason;
            manual.effective_node_name = effective_name;
            manual.block_reason = collected.candidates.empty()
                    ? RepairBlockReason::NoCompatibleCandidate
                    : RepairBlockReason::BelowHighConfidence;
            manual.detail = collected.candidates.empty()
                    ? "No compatible owned mount parent candidate was found."
                    : "Only low-confidence fallback mount parent candidates are available.";
            manual.candidates = std::move(collected.candidates);
            plan.manual_attachments.push_back(std::move(manual));
            continue;
        }

        const AttachmentReattachCandidate& winner =
                collected.candidates[*collected.winner_index_in_candidates];
        if (winner.confidence != RepairMatchConfidence::High) {
            AttachmentRepairManualItem manual;
            manual.source_attachment_index = idx;
            manual.attachment_id = record.id;
            manual.old_parent_subpath = record.parent_subpath;
            manual.node_name = record.node_name;
            manual.node_type = record.node_type;
            manual.reason = record.reason;
            manual.effective_node_name = effective_name;
            manual.block_reason = RepairBlockReason::BelowHighConfidence;
            manual.detail = "Match confidence is below High and requires manual confirmation.";
            manual.suggested_candidate = winner;
            manual.candidates = std::move(collected.candidates);
            plan.manual_attachments.push_back(std::move(manual));
            continue;
        }

        if (winner.name_occupied) {
            AttachmentRepairManualItem manual;
            manual.source_attachment_index = idx;
            manual.attachment_id = record.id;
            manual.old_parent_subpath = record.parent_subpath;
            manual.node_name = record.node_name;
            manual.node_type = record.node_type;
            manual.reason = record.reason;
            manual.effective_node_name = effective_name;
            manual.block_reason = RepairBlockReason::TargetSlotOccupied;
            manual.detail = "Destination mount parent already has a child with the same normalized name.";
            manual.suggested_candidate = winner;
            manual.candidates = std::move(collected.candidates);
            plan.manual_attachments.push_back(std::move(manual));
            continue;
        }

        if (winner.edit_locked) {
            AttachmentRepairManualItem manual;
            manual.source_attachment_index = idx;
            manual.attachment_id = record.id;
            manual.old_parent_subpath = record.parent_subpath;
            manual.node_name = record.node_name;
            manual.node_type = record.node_type;
            manual.reason = record.reason;
            manual.effective_node_name = effective_name;
            manual.block_reason = RepairBlockReason::TargetEditLocked;
            manual.detail = winner.edit_lock_reason.empty()
                    ? "Destination mount parent is currently locked against child edits."
                    : winner.edit_lock_reason;
            manual.suggested_candidate = winner;
            manual.candidates = std::move(collected.candidates);
            plan.manual_attachments.push_back(std::move(manual));
            continue;
        }

        const Node* parent_node = instance_root->ResolveOwnedOverrideTarget(winner.parent_subpath);
        if (parent_node == nullptr || parent_node->GetInstanceId() != winner.node_id) {
            AttachmentRepairManualItem manual;
            manual.source_attachment_index = idx;
            manual.attachment_id = record.id;
            manual.old_parent_subpath = record.parent_subpath;
            manual.node_name = record.node_name;
            manual.node_type = record.node_type;
            manual.reason = record.reason;
            manual.effective_node_name = effective_name;
            manual.block_reason = RepairBlockReason::InvalidSourceOrTarget;
            manual.detail = "Resolved mount parent is no longer owned by the instance.";
            manual.candidates = std::move(collected.candidates);
            plan.manual_attachments.push_back(std::move(manual));
            continue;
        }

        TentativeAttachment tentative;
        tentative.action.source_attachment_index = idx;
        tentative.action.attachment_id = record.id;
        tentative.action.old_parent_subpath = record.parent_subpath;
        tentative.action.node_name = record.node_name;
        tentative.action.node_type = record.node_type;
        tentative.action.reason = record.reason;
        tentative.action.subtree = record.subtree;
        tentative.action.subtree_fingerprint = CapturePackedSceneFingerprint(record.subtree);
        tentative.action.new_parent_node_id = winner.node_id;
        tentative.action.new_parent_subpath = winner.parent_subpath;
        tentative.action.effective_node_name = effective_name;
        tentative.action.confidence = winner.confidence;
        tentative.action.match_reason = winner.match_reason;
        tentative.winner_candidate = winner;
        tentative.candidates = std::move(collected.candidates);
        tentative.parent_node = parent_node;
        tentative.probe_has_articulated_joint = collected.probe_has_articulated_joint;
        tentative_attachments.push_back(std::move(tentative));
    }

    // 3. Intra-batch target collision gate (demote ALL colliding entries).
    {
        std::map<std::pair<std::string, std::string>, std::vector<std::size_t>> override_slots;
        for (std::size_t i = 0; i < tentative_overrides.size(); ++i) {
            override_slots[{static_cast<std::string>(tentative_overrides[i].action.new_target_path),
                            tentative_overrides[i].action.new_property}]
                    .push_back(i);
        }
        std::vector<bool> keep(tentative_overrides.size(), true);
        for (const auto& [slot, indices] : override_slots) {
            (void)slot;
            if (indices.size() >= 2) {
                for (const std::size_t i : indices) {
                    keep[i] = false;
                    demote_override(
                            tentative_overrides[i],
                            RepairBlockReason::BatchTargetCollision,
                            "Multiple overrides in this repair batch map to the same destination slot.");
                }
            }
        }
        std::vector<TentativeOverride> remaining;
        remaining.reserve(tentative_overrides.size());
        for (std::size_t i = 0; i < tentative_overrides.size(); ++i) {
            if (keep[i]) {
                remaining.push_back(std::move(tentative_overrides[i]));
            }
        }
        tentative_overrides = std::move(remaining);
    }

    {
        std::map<std::pair<std::string, std::string>, std::vector<std::size_t>> attach_slots;
        for (std::size_t i = 0; i < tentative_attachments.size(); ++i) {
            attach_slots[{static_cast<std::string>(tentative_attachments[i].action.new_parent_subpath),
                          tentative_attachments[i].action.effective_node_name}]
                    .push_back(i);
        }
        std::vector<bool> keep(tentative_attachments.size(), true);
        for (const auto& [slot, indices] : attach_slots) {
            (void)slot;
            if (indices.size() >= 2) {
                for (const std::size_t i : indices) {
                    keep[i] = false;
                    demote_attachment(
                            tentative_attachments[i],
                            RepairBlockReason::BatchTargetCollision,
                            "Multiple attachments in this repair batch map to the same parent and normalized name.");
                }
            }
        }
        std::vector<TentativeAttachment> remaining;
        remaining.reserve(tentative_attachments.size());
        for (std::size_t i = 0; i < tentative_attachments.size(); ++i) {
            if (keep[i]) {
                remaining.push_back(std::move(tentative_attachments[i]));
            }
        }
        tentative_attachments = std::move(remaining);
    }

    // 4. Conservative cross-node Motion coupling gate.
    {
        std::vector<bool> keep_overrides(tentative_overrides.size(), true);
        std::vector<bool> keep_attachments(tentative_attachments.size(), true);

        // Rule A: Robot3D.mode modified together with coupled descendant kinematics / transforms / articulated mounts.
        std::unordered_map<const Robot3D*, std::vector<std::size_t>> mode_overrides_by_robot;
        for (std::size_t i = 0; i < tentative_overrides.size(); ++i) {
            if (tentative_overrides[i].action.new_property == "mode") {
                if (const auto* robot = Object::PointerCastTo<Robot3D>(tentative_overrides[i].target_node)) {
                    mode_overrides_by_robot[robot].push_back(i);
                }
            }
        }

        for (const auto& [robot, mode_indices] : mode_overrides_by_robot) {
            std::vector<std::size_t> coupled_overrides;
            std::vector<std::size_t> coupled_attachments;

            for (std::size_t i = 0; i < tentative_overrides.size(); ++i) {
                if (!keep_overrides[i]) {
                    continue;
                }
                const Node* target = tentative_overrides[i].target_node;
                if (target == robot) {
                    continue;
                }
                if (FindOwningRobotForDescendant(target) != robot) {
                    continue;
                }
                const std::string& prop = tentative_overrides[i].action.new_property;
                const bool is_joint_kinematics =
                        Object::PointerCastTo<Joint3D>(target) != nullptr &&
                        IsJointKinematicsProperty(prop);
                const bool is_joint_child_transform =
                        target->GetParent() != nullptr &&
                        Object::PointerCastTo<Joint3D>(target->GetParent()) != nullptr &&
                        Object::PointerCastTo<Node3D>(target) != nullptr &&
                        IsAssemblyTransformProperty(prop);
                if (is_joint_kinematics || is_joint_child_transform) {
                    coupled_overrides.push_back(i);
                }
            }

            for (std::size_t i = 0; i < tentative_attachments.size(); ++i) {
                if (!keep_attachments[i] || !tentative_attachments[i].probe_has_articulated_joint) {
                    continue;
                }
                const Node* parent = tentative_attachments[i].parent_node;
                if (parent == robot || FindOwningRobotForDescendant(parent) == robot) {
                    coupled_attachments.push_back(i);
                }
            }

            if (!coupled_overrides.empty() || !coupled_attachments.empty()) {
                for (const std::size_t i : mode_indices) {
                    if (keep_overrides[i]) {
                        keep_overrides[i] = false;
                        demote_override(
                                tentative_overrides[i],
                                RepairBlockReason::DependentPropertyConflict,
                                "Changing Robot3D.mode in the same batch as articulated joint or child transform repairs requires manual confirmation.");
                    }
                }
                for (const std::size_t i : coupled_overrides) {
                    if (keep_overrides[i]) {
                        keep_overrides[i] = false;
                        demote_override(
                                tentative_overrides[i],
                                RepairBlockReason::DependentPropertyConflict,
                                "Cross-node coupling with Robot3D.mode in the same batch requires manual confirmation.");
                    }
                }
                for (const std::size_t i : coupled_attachments) {
                    if (keep_attachments[i]) {
                        keep_attachments[i] = false;
                        demote_attachment(
                                tentative_attachments[i],
                                RepairBlockReason::DependentPropertyConflict,
                                "Mounting an articulated subtree while Robot3D.mode changes in the same batch requires manual confirmation.");
                    }
                }
            }
        }

        // Rule B: Joint3D kinematics modified together with direct Node3D child assembly transform under Motion mode.
        std::unordered_map<const Joint3D*, std::vector<std::size_t>> joint_kinematics_overrides;
        std::unordered_map<const Joint3D*, std::vector<std::size_t>> joint_child_transform_overrides;
        for (std::size_t i = 0; i < tentative_overrides.size(); ++i) {
            if (!keep_overrides[i]) {
                continue;
            }
            const Node* target = tentative_overrides[i].target_node;
            const std::string& prop = tentative_overrides[i].action.new_property;
            if (const auto* joint = Object::PointerCastTo<Joint3D>(target);
                joint != nullptr && joint->IsMotionModeEnabled() && IsJointKinematicsProperty(prop)) {
                joint_kinematics_overrides[joint].push_back(i);
            }
            if (target != nullptr &&
                target->GetParent() != nullptr &&
                Object::PointerCastTo<Node3D>(target) != nullptr &&
                IsAssemblyTransformProperty(prop)) {
                if (const auto* parent_joint = Object::PointerCastTo<Joint3D>(target->GetParent());
                    parent_joint != nullptr && parent_joint->IsMotionModeEnabled()) {
                    joint_child_transform_overrides[parent_joint].push_back(i);
                }
            }
        }

        for (const auto& [joint, kin_indices] : joint_kinematics_overrides) {
            const auto child_it = joint_child_transform_overrides.find(joint);
            if (child_it == joint_child_transform_overrides.end()) {
                continue;
            }
            for (const std::size_t i : kin_indices) {
                if (keep_overrides[i]) {
                    keep_overrides[i] = false;
                    demote_override(
                            tentative_overrides[i],
                            RepairBlockReason::DependentPropertyConflict,
                            "Modifying Joint3D kinematics alongside a direct child's assembly transform in Motion mode requires manual confirmation.");
                }
            }
            for (const std::size_t i : child_it->second) {
                if (keep_overrides[i]) {
                    keep_overrides[i] = false;
                    demote_override(
                            tentative_overrides[i],
                            RepairBlockReason::DependentPropertyConflict,
                            "Modifying a direct child's assembly transform alongside its Motion-mode Joint3D kinematics requires manual confirmation.");
                }
            }
        }

        std::vector<TentativeOverride> remaining_overrides;
        remaining_overrides.reserve(tentative_overrides.size());
        for (std::size_t i = 0; i < tentative_overrides.size(); ++i) {
            if (keep_overrides[i]) {
                remaining_overrides.push_back(std::move(tentative_overrides[i]));
            }
        }
        tentative_overrides = std::move(remaining_overrides);

        std::vector<TentativeAttachment> remaining_attachments;
        remaining_attachments.reserve(tentative_attachments.size());
        for (std::size_t i = 0; i < tentative_attachments.size(); ++i) {
            if (keep_attachments[i]) {
                remaining_attachments.push_back(std::move(tentative_attachments[i]));
            }
        }
        tentative_attachments = std::move(remaining_attachments);
    }

    // 5. Fixed-point single-node shadow simulation for ValueWouldChange & DependentPropertyConflict.
    {
        std::map<ObjectID, std::vector<std::size_t>> groups_by_node;
        for (std::size_t i = 0; i < tentative_overrides.size(); ++i) {
            groups_by_node[tentative_overrides[i].action.target_node_id].push_back(i);
        }

        std::vector<bool> keep(tentative_overrides.size(), true);

        for (auto& [node_id, group_indices] : groups_by_node) {
            (void)node_id;
            if (group_indices.empty()) {
                continue;
            }
            const Node* target_node = tentative_overrides[group_indices.front()].target_node;
            const NodePath target_path = tentative_overrides[group_indices.front()].action.new_target_path;

            // Collect existing Applied overrides on this target node once.
            std::vector<PropertyOverride> existing_applied;
            for (const auto& entry : instance_root->GetPropertyOverrides()) {
                if (entry.status == PropertyOverrideStatus::Applied && entry.target == target_path) {
                    existing_applied.push_back(entry);
                }
            }

            std::vector<std::size_t> active = group_indices;
            bool changed_in_pass = true;
            while (changed_in_pass && !active.empty()) {
                changed_in_pass = false;

                // Sort active items in actual execution order (Phase 2 -> Phase 3, restore_priority).
                std::stable_sort(active.begin(), active.end(),
                                 [&](std::size_t a, std::size_t b) {
                                     const auto& oa = tentative_overrides[a].action;
                                     const auto& ob = tentative_overrides[b].action;
                                     if (oa.deferred_restore != ob.deferred_restore) {
                                         return !oa.deferred_restore && ob.deferred_restore;
                                     }
                                     if (oa.restore_priority != ob.restore_priority) {
                                         return oa.restore_priority < ob.restore_priority;
                                     }
                                     return oa.new_property < ob.new_property;
                                 });

                ShadowNodePtr shadow = CreateShadowNodeOfSameType(target_node);
                if (shadow == nullptr) {
                    // Fallback when type cannot be default-constructed: verify single-item ValueWouldChange only.
                    std::vector<std::size_t> next_active;
                    for (const std::size_t idx : active) {
                        auto& item = tentative_overrides[idx];
                        if (!Node::ArePropertyValuesEquivalent(
                                    item.action.expected_effective_value, item.action.original_value)) {
                            keep[idx] = false;
                            changed_in_pass = true;
                            demote_override(
                                    item,
                                    RepairBlockReason::ValueWouldChange,
                                    "Effective property value differs from the original override value.");
                        } else {
                            next_active.push_back(idx);
                        }
                    }
                    active = std::move(next_active);
                    continue;
                }

                std::vector<std::string> seeds;
                seeds.reserve(active.size() + existing_applied.size());
                std::unordered_set<std::string> active_props;
                for (const std::size_t idx : active) {
                    seeds.push_back(tentative_overrides[idx].action.new_property);
                    active_props.insert(tentative_overrides[idx].action.new_property);
                }
                for (const auto& ex : existing_applied) {
                    seeds.push_back(ex.property);
                }

                const std::unordered_set<std::string> closure =
                        CollectDependencyPropertyClosure(target_node, seeds);
                CopyClosurePropertiesToShadow(target_node, shadow.get(), closure);

                // Apply active batch overrides onto shadow in Phase 2 -> Phase 3 order.
                std::unordered_set<std::size_t> apply_failed;
                for (const std::size_t idx : active) {
                    auto& item = tentative_overrides[idx];
                    Variant shadow_effective;
                    if (!Node::ApplyValidatedPropertyValue(
                                shadow.get(),
                                item.action.new_property,
                                item.action.original_value,
                                &shadow_effective)) {
                        apply_failed.insert(idx);
                    }
                }

                // Mirror Node::ReapplyTargetProperties for transitive dependents not in active_props.
                std::unordered_set<std::string> dependents_to_reapply;
                for (const std::size_t idx : active) {
                    const auto deps = CollectTransitiveDependents(
                            target_node, tentative_overrides[idx].action.new_property);
                    for (const auto& dep : deps) {
                        if (!active_props.contains(dep)) {
                            dependents_to_reapply.insert(dep);
                        }
                    }
                }
                if (!dependents_to_reapply.empty()) {
                    const Type target_type =
                            Object::GetDerivedTypeByInstance(Instance(const_cast<Node*>(target_node)));
                    std::vector<OrderedPropertyWrite> rewrites;
                    for (const auto& dep : dependents_to_reapply) {
                        const Property prop = target_type.get_property(dep);
                        PropertyInfo info;
                        if (!IsOverridableStorageProperty(prop, &info)) {
                            continue;
                        }
                        Variant effective_val;
                        bool found = false;
                        for (const auto& ex : existing_applied) {
                            if (ex.property == dep && ex.value.is_valid()) {
                                effective_val = ex.value;
                                found = true;
                                break;
                            }
                        }
                        if (!found) {
                            found = instance_root->TryGetInheritedProperty(target_path, dep, &effective_val) &&
                                    effective_val.is_valid();
                        }
                        if (found) {
                            rewrites.push_back({dep, std::move(effective_val), info.deferred_restore, info.restore_priority});
                        }
                    }
                    std::sort(rewrites.begin(), rewrites.end(),
                              [](const OrderedPropertyWrite& a, const OrderedPropertyWrite& b) {
                                  if (a.deferred_restore != b.deferred_restore) {
                                      return !a.deferred_restore && b.deferred_restore;
                                  }
                                  if (a.restore_priority != b.restore_priority) {
                                      return a.restore_priority < b.restore_priority;
                                  }
                                  return a.property < b.property;
                              });
                    for (const auto& rw : rewrites) {
                        shadow->Set(rw.property, rw.value);
                    }
                }

                // Check 1: Did any active override change value or fail?
                std::unordered_map<std::size_t, std::pair<RepairBlockReason, std::string>> to_demote;
                for (const std::size_t idx : active) {
                    auto& item = tentative_overrides[idx];
                    const Variant final_val =
                            ReadEffectiveAuthoringPropertyValue(shadow.get(), item.action.new_property);
                    if (final_val.is_valid()) {
                        item.action.expected_effective_value = final_val;
                    }
                    if (apply_failed.contains(idx) ||
                        !final_val.is_valid() ||
                        !Node::ArePropertyValuesEquivalent(final_val, item.action.original_value)) {
                        to_demote.emplace(
                                idx,
                                std::make_pair(
                                        RepairBlockReason::ValueWouldChange,
                                        "Applying override on target node would clamp or alter its original value."));
                    }
                }

                // Check 2: Did the batch alter any existing Applied override on this target node?
                for (const auto& ex : existing_applied) {
                    if (active_props.contains(ex.property) || !ex.value.is_valid()) {
                        continue;
                    }
                    const Variant final_ex =
                            ReadEffectiveAuthoringPropertyValue(shadow.get(), ex.property);
                    if (!final_ex.is_valid() ||
                        !Node::ArePropertyValuesEquivalent(final_ex, ex.value)) {
                        // Demote active overrides whose transitive dependents include ex.property
                        // (or all active overrides on this node if the side effect wasn't declared).
                        bool matched_declared_trigger = false;
                        for (const std::size_t idx : active) {
                            const auto deps = CollectTransitiveDependents(
                                    target_node, tentative_overrides[idx].action.new_property);
                            if (deps.contains(ex.property)) {
                                matched_declared_trigger = true;
                                to_demote.emplace(
                                        idx,
                                        std::make_pair(
                                                RepairBlockReason::DependentPropertyConflict,
                                                "Modifying '" + tentative_overrides[idx].action.new_property +
                                                        "' would alter existing applied override '" +
                                                        ex.property + "' on the same target node."));
                            }
                        }
                        if (!matched_declared_trigger) {
                            for (const std::size_t idx : active) {
                                to_demote.emplace(
                                        idx,
                                        std::make_pair(
                                                RepairBlockReason::DependentPropertyConflict,
                                                "Batch update would alter existing applied override '" +
                                                        ex.property + "' on the same target node."));
                            }
                        }
                    }
                }

                if (!to_demote.empty()) {
                    changed_in_pass = true;
                    std::vector<std::size_t> next_active;
                    next_active.reserve(active.size());
                    for (const std::size_t idx : active) {
                        const auto demote_it = to_demote.find(idx);
                        if (demote_it != to_demote.end()) {
                            keep[idx] = false;
                            demote_override(
                                    tentative_overrides[idx],
                                    demote_it->second.first,
                                    demote_it->second.second);
                        } else {
                            next_active.push_back(idx);
                        }
                    }
                    active = std::move(next_active);
                }
            }
        }

        std::vector<TentativeOverride> remaining;
        remaining.reserve(tentative_overrides.size());
        for (std::size_t i = 0; i < tentative_overrides.size(); ++i) {
            if (keep[i]) {
                remaining.push_back(std::move(tentative_overrides[i]));
            }
        }
        tentative_overrides = std::move(remaining);
    }

    // 6. Finalize safe actions in deterministic execution order with staleness snapshots.
    std::map<ObjectID, std::vector<std::string>> touched_props_by_node;
    for (const auto& item : tentative_overrides) {
        touched_props_by_node[item.action.target_node_id].push_back(item.action.new_property);
    }

    plan.safe_overrides.reserve(tentative_overrides.size());
    for (auto& item : tentative_overrides) {
        item.action.resource_value_snapshot =
                CaptureVariantResourceSnapshot(item.action.original_value);
        item.action.target_state_snapshot = CaptureTargetNodeStateSnapshotImpl(
                instance_root,
                item.target_node,
                item.action.new_target_path,
                touched_props_by_node[item.action.target_node_id],
                true);
        plan.safe_overrides.push_back(std::move(item.action));
    }

    std::sort(plan.safe_overrides.begin(), plan.safe_overrides.end(),
              [](const OverrideRepairAction& a, const OverrideRepairAction& b) {
                  if (a.deferred_restore != b.deferred_restore) {
                      return !a.deferred_restore && b.deferred_restore;
                  }
                  if (a.restore_priority != b.restore_priority) {
                      return a.restore_priority < b.restore_priority;
                  }
                  const std::string pa = static_cast<std::string>(a.new_target_path);
                  const std::string pb = static_cast<std::string>(b.new_target_path);
                  if (pa != pb) {
                      return pa < pb;
                  }
                  if (a.new_property != b.new_property) {
                      return a.new_property < b.new_property;
                  }
                  return a.source_override_index < b.source_override_index;
              });

    plan.safe_attachments.reserve(tentative_attachments.size());
    for (auto& item : tentative_attachments) {
        item.action.parent_state_snapshot = CaptureTargetNodeStateSnapshotImpl(
                instance_root,
                item.parent_node,
                item.action.new_parent_subpath,
                {},
                true);
        plan.safe_attachments.push_back(std::move(item.action));
    }

    std::sort(plan.safe_attachments.begin(), plan.safe_attachments.end(),
              [](const AttachmentRepairAction& a, const AttachmentRepairAction& b) {
                  if (a.source_attachment_index != b.source_attachment_index) {
                      return a.source_attachment_index < b.source_attachment_index;
                  }
                  return a.attachment_id < b.attachment_id;
              });

    std::sort(plan.manual_overrides.begin(), plan.manual_overrides.end(),
              [](const OverrideRepairManualItem& a, const OverrideRepairManualItem& b) {
                  return a.source_override_index < b.source_override_index;
              });

    std::sort(plan.manual_attachments.begin(), plan.manual_attachments.end(),
              [](const AttachmentRepairManualItem& a, const AttachmentRepairManualItem& b) {
                  return a.source_attachment_index < b.source_attachment_index;
              });

    return plan;
}

} // namespace gobot
