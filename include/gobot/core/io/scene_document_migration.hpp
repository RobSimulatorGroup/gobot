/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gobot/core/macros.hpp"
#include "gobot/core/types.hpp"

namespace gobot {

inline constexpr int kSceneDocumentMinSupportedVersion = 1;
inline constexpr int kSceneDocumentCurrentVersion = 1;
inline constexpr std::size_t kSceneDocumentMaxGroupNameLength = 256;

enum class SceneDocumentKind {
    Scene,
    Resource
};

struct SceneDocumentMigrationStep {
    int from_version = 0;
    int to_version = 0;
    std::function<bool(Json& document,
                       SceneDocumentKind kind,
                       const std::string& source_path,
                       std::string* error)> migrate;
};

struct SceneDocumentMigrationResult {
    bool ok = false;
    int source_version = 0;
    int target_version = 0;
    bool migrated = false;
    SceneDocumentKind kind = SceneDocumentKind::Scene;
    std::string error;
};

struct SceneDocumentExternalResourceEntry {
    std::string id;
    std::string type;
    std::string raw_path;
    std::string resolved_path;
};

struct SceneDocumentSubResourceSummary {
    std::string id;
    std::string type;
};

struct SceneDocumentValidatedSummary {
    SceneDocumentKind kind = SceneDocumentKind::Scene;
    int source_version = 0;
    bool migrated = false;
    std::string resource_type;
    std::vector<SceneDocumentExternalResourceEntry> ext_resources;
    std::vector<SceneDocumentSubResourceSummary> sub_resources;
    std::unordered_map<std::string, std::vector<std::string>> ext_required_types;
    std::unordered_set<std::string> instance_ext_ids;
};

GOBOT_EXPORT bool ValidateSceneDocumentHeader(
        const Json& document,
        const std::string& source_path,
        int min_supported_version = kSceneDocumentMinSupportedVersion,
        int max_supported_version = kSceneDocumentCurrentVersion,
        SceneDocumentKind* out_kind = nullptr,
        int* out_version = nullptr,
        std::string* out_error = nullptr);

GOBOT_EXPORT bool ReadSceneDocumentParentIndex(
        const Json& value,
        std::size_t node_count,
        int& out_parent);

GOBOT_EXPORT bool ValidateSceneDocumentNodeHierarchy(const std::vector<int>& parents);

GOBOT_EXPORT bool IsValidSceneDocumentLocalAttachmentParentSubpath(std::string_view raw_subpath);

GOBOT_EXPORT bool IsValidSceneDocumentOverrideTargetPath(std::string_view raw_target);

GOBOT_EXPORT bool IsValidSceneDocumentGroupName(std::string_view group);

GOBOT_EXPORT bool IsSceneDocumentResourceTypeCompatible(
        const std::string& actual_type_name,
        const std::string& expected_type_name);

GOBOT_EXPORT bool ParseSceneDocumentResourceReference(
        const Json& value,
        bool* out_is_external = nullptr,
        std::string* out_id = nullptr);

GOBOT_EXPORT bool ParseSceneDocumentExternalResources(
        const Json& document,
        const std::string& owner_local_path,
        std::vector<SceneDocumentExternalResourceEntry>* out_entries,
        std::string* out_error = nullptr);

GOBOT_EXPORT bool ParseSceneDocumentSubResources(
        const Json& document,
        const std::string& owner_local_path,
        std::vector<SceneDocumentSubResourceSummary>* out_entries,
        std::string* out_error = nullptr);

GOBOT_EXPORT bool ValidateMigratedSceneDocument(
        const Json& document,
        const std::string& owner_local_path,
        SceneDocumentValidatedSummary* out_summary = nullptr,
        std::string* out_error = nullptr);

GOBOT_EXPORT bool ValidateSceneDocument(
        Json& document,
        const std::string& owner_local_path,
        SceneDocumentValidatedSummary* out_summary = nullptr,
        std::string* out_error = nullptr,
        bool run_migration = true);

GOBOT_EXPORT const std::vector<SceneDocumentMigrationStep>& GetSceneDocumentMigrationSteps();

GOBOT_EXPORT SceneDocumentMigrationResult MigrateSceneDocumentWithSteps(
        Json& document,
        const std::string& source_path,
        int min_supported_version,
        int target_version,
        const std::vector<SceneDocumentMigrationStep>& steps);

GOBOT_EXPORT SceneDocumentMigrationResult MigrateSceneDocumentToCurrentVersion(
        Json& document,
        const std::string& source_path);

} // namespace gobot
