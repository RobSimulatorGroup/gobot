/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <functional>
#include <string>
#include <unordered_set>
#include <vector>

#include "gobot/core/macros.hpp"
#include "gobot/core/types.hpp"

namespace gobot {

inline constexpr int kSceneDocumentMinSupportedVersion = 3;
inline constexpr int kSceneDocumentCurrentVersion = 5;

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

GOBOT_EXPORT bool ValidateSceneDocumentHeader(
        const Json& document,
        const std::string& source_path,
        int min_supported_version = kSceneDocumentMinSupportedVersion,
        int max_supported_version = kSceneDocumentCurrentVersion,
        SceneDocumentKind* out_kind = nullptr,
        int* out_version = nullptr,
        std::string* out_error = nullptr);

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

GOBOT_EXPORT bool ValidateSceneDocumentInstanceReferences(
        const Json& document,
        SceneDocumentKind kind,
        const std::string& owner_local_path,
        const std::vector<SceneDocumentExternalResourceEntry>& ext_entries,
        const std::vector<SceneDocumentSubResourceSummary>& sub_entries,
        std::unordered_set<std::string>* out_instance_ext_ids = nullptr,
        std::string* out_error = nullptr);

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
