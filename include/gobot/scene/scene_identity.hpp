/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "gobot_export.h"

namespace gobot {

class Node;

enum class StableIdentitySource : std::uint8_t {
    // No authored stable_id on node or enclosing scene instances; falls back to FNV-1a(scene_path).
    PathFallback = 0,
    // Directly authored on the node (or explicitly overridden at top-level owning scene instance).
    Authored = 1,
    // Deterministically composed from enclosing scene-instance stable identity + local identity.
    InstanceScoped = 2,
};

struct ResolvedStableIdentity {
    std::uint64_t stable_id{0};
    std::string stable_key;
    StableIdentitySource source{StableIdentitySource::PathFallback};
};

GOBOT_EXPORT const char* ToString(StableIdentitySource source) noexcept;

// Computes the canonical slash-prefixed scene path of a node (stopping at stop_at_root if given).
GOBOT_EXPORT std::string CanonicalScenePath(const Node* node, const Node* stop_at_root = nullptr);

// 64-bit FNV-1a hash used for deterministic stable_id derivation (guaranteed non-zero).
GOBOT_EXPORT std::uint64_t HashStableIdentityFnv1a64(std::string_view text) noexcept;

// Resolves a node's deterministic persistent identity, invariant to node renames and tool remounts
// whenever stable_id is authored on the node and/or its enclosing scene-instance root.
GOBOT_EXPORT ResolvedStableIdentity ResolveNodeStableIdentity(
        const Node* node,
        const Node* scene_root = nullptr);

} // namespace gobot
