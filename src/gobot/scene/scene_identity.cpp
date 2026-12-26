/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/scene_identity.hpp"

#include <vector>

#include "gobot/scene/node.hpp"
#include "gobot/scene/node_path.hpp"

namespace gobot {
namespace {

const Node* FindImmediateOwningInstance(const Node* node, const Node* scene_root) {
    if (node == nullptr || node == scene_root) {
        return nullptr;
    }
    const std::uint32_t depth = node->GetInheritedInstanceDepth();
    if (depth == 0) {
        return nullptr;
    }
    for (const Node* current = node->GetParent(); current != nullptr; current = current->GetParent()) {
        if (current->GetInheritedInstanceDepth() < depth && current->GetSceneInstance().IsValid()) {
            return current;
        }
        if (current == scene_root) {
            break;
        }
    }
    return nullptr;
}

std::string RelativePathStringFrom(const Node* ancestor, const Node* descendant) {
    if (ancestor == nullptr || descendant == nullptr || ancestor == descendant) {
        return {};
    }
    std::vector<std::string> segments;
    bool reached = false;
    for (const Node* current = descendant; current != nullptr; current = current->GetParent()) {
        if (current == ancestor) {
            reached = true;
            break;
        }
        segments.push_back(current->GetName());
    }
    if (!reached) {
        return {};
    }
    std::string out;
    for (auto it = segments.rbegin(); it != segments.rend(); ++it) {
        if (!out.empty()) {
            out.push_back('/');
        }
        out += *it;
    }
    return out;
}

NodePath RelativeNodePathFrom(const Node* ancestor, const Node* descendant) {
    if (ancestor == descendant) {
        return NodePath(".");
    }
    const std::string rel = RelativePathStringFrom(ancestor, descendant);
    return rel.empty() ? NodePath() : NodePath(rel);
}

// Finds the outermost enclosing scene instance (at or below scene_root) that explicitly
// overrides the "stable_id" property targeting `node`.
const Node* FindOutermostExplicitStableIdOverrideOwner(const Node* node, const Node* scene_root) {
    if (node == nullptr) {
        return nullptr;
    }
    std::vector<const Node*> chain;
    for (const Node* current = node; current != nullptr; current = current->GetParent()) {
        chain.push_back(current);
        if (current == scene_root) {
            break;
        }
    }
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        const Node* candidate = *it;
        if (!candidate->GetSceneInstance().IsValid()) {
            continue;
        }
        if (candidate != node && candidate->GetInheritedInstanceDepth() >= node->GetInheritedInstanceDepth()) {
            continue;
        }
        const NodePath rel = RelativeNodePathFrom(candidate, node);
        if (!rel.IsEmpty() && candidate->HasPropertyOverride(rel, "stable_id")) {
            return candidate;
        }
    }
    return nullptr;
}

} // namespace

const char* ToString(StableIdentitySource source) noexcept {
    switch (source) {
        case StableIdentitySource::PathFallback:
            return "path_fallback";
        case StableIdentitySource::Authored:
            return "authored";
        case StableIdentitySource::InstanceScoped:
            return "instance_scoped";
    }
    return "path_fallback";
}

std::string CanonicalScenePath(const Node* node, const Node* stop_at_root) {
    if (node == nullptr) {
        return {};
    }
    std::vector<std::string> names;
    for (const Node* current = node; current != nullptr; current = current->GetParent()) {
        names.push_back(current->GetName());
        if (stop_at_root != nullptr && current == stop_at_root) {
            break;
        }
    }
    std::string path;
    for (auto it = names.rbegin(); it != names.rend(); ++it) {
        path.push_back('/');
        path += *it;
    }
    return path.empty() ? std::string{"/"} : path;
}

std::uint64_t HashStableIdentityFnv1a64(std::string_view text) noexcept {
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (const unsigned char byte : text) {
        hash ^= byte;
        hash *= UINT64_C(1099511628211);
    }
    return hash == 0 ? UINT64_C(1) : hash;
}

ResolvedStableIdentity ResolveNodeStableIdentity(const Node* node, const Node* scene_root) {
    ResolvedStableIdentity out;
    if (node == nullptr) {
        return out;
    }

    if (!node->GetResolvedStableKeyOverride().empty()) {
        out.stable_key = node->GetResolvedStableKeyOverride();
        out.source = StableIdentitySource::InstanceScoped;
        out.stable_id = HashStableIdentityFnv1a64("uid:" + out.stable_key);
        return out;
    }

    const std::string& local_authored = node->GetStableId();

    // Case 1: Explicit "stable_id" override authored on an enclosing scene instance.
    if (!local_authored.empty()) {
        if (const Node* override_owner = FindOutermostExplicitStableIdOverrideOwner(node, scene_root)) {
            if (const Node* outer_owner = FindImmediateOwningInstance(override_owner, scene_root)) {
                const ResolvedStableIdentity outer_id = ResolveNodeStableIdentity(outer_owner, scene_root);
                out.stable_key = outer_id.stable_key + "::" + local_authored;
                out.source = StableIdentitySource::InstanceScoped;
                out.stable_id = HashStableIdentityFnv1a64("uid:" + out.stable_key);
                return out;
            }
            out.stable_key = local_authored;
            out.source = StableIdentitySource::Authored;
            out.stable_id = HashStableIdentityFnv1a64("uid:" + out.stable_key);
            return out;
        }
    }

    // Case 2: Determine immediate owning scene instance (nullptr if top-level or local attached child).
    const Node* owner = FindImmediateOwningInstance(node, scene_root);
    if (owner == nullptr) {
        if (!local_authored.empty()) {
            out.stable_key = local_authored;
            out.source = StableIdentitySource::Authored;
            out.stable_id = HashStableIdentityFnv1a64("uid:" + out.stable_key);
            return out;
        }
        out.stable_key = CanonicalScenePath(node, scene_root);
        out.source = StableIdentitySource::PathFallback;
        out.stable_id = HashStableIdentityFnv1a64(out.stable_key);
        return out;
    }

    // Case 3: Inherited node inside an owning scene instance.
    const ResolvedStableIdentity parent_id = ResolveNodeStableIdentity(owner, scene_root);
    if (!local_authored.empty()) {
        out.stable_key = parent_id.stable_key + "::" + local_authored;
        out.source = StableIdentitySource::InstanceScoped;
        out.stable_id = HashStableIdentityFnv1a64("uid:" + out.stable_key);
        return out;
    }
    if (parent_id.source != StableIdentitySource::PathFallback) {
        const std::string rel = RelativePathStringFrom(owner, node);
        out.stable_key = parent_id.stable_key + "::/" + rel;
        out.source = StableIdentitySource::InstanceScoped;
        out.stable_id = HashStableIdentityFnv1a64("uid:" + out.stable_key);
        return out;
    }

    // Legacy fallback: neither node nor enclosing instances author a stable_id.
    out.stable_key = CanonicalScenePath(node, scene_root);
    out.source = StableIdentitySource::PathFallback;
    out.stable_id = HashStableIdentityFnv1a64(out.stable_key);
    return out;
}

} // namespace gobot
