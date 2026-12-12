/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/core/io/scene_document_migration.hpp"

#include <cstdint>
#include <limits>
#include <utility>

#include <fmt/format.h>

namespace gobot {

const std::vector<SceneDocumentMigrationStep>& GetSceneDocumentMigrationSteps() {
    static const std::vector<SceneDocumentMigrationStep> kSteps{};
    return kSteps;
}

SceneDocumentMigrationResult MigrateSceneDocumentWithSteps(
        Json& document,
        const std::string& source_path,
        int min_supported_version,
        int target_version,
        const std::vector<SceneDocumentMigrationStep>& steps) {
    SceneDocumentMigrationResult result;
    result.target_version = target_version;

    if (min_supported_version > target_version) {
        result.error = fmt::format(
                "Invalid scene/resource migration bounds for '{}': min supported version {} exceeds target version {}.",
                source_path,
                min_supported_version,
                target_version);
        return result;
    }

    if (!document.is_object()) {
        result.error = fmt::format("Scene/resource root JSON must be an object in '{}'.", source_path);
        return result;
    }

    const auto version_it = document.find("__VERSION__");
    if (version_it == document.end() ||
        (!version_it->is_number_integer() && !version_it->is_number_unsigned())) {
        result.error = fmt::format("The json in '{}' must contain integer __VERSION__.", source_path);
        return result;
    }

    int version = 0;
    if (version_it->is_number_unsigned()) {
        const auto raw = version_it->get<std::uint64_t>();
        if (target_version < 0 || raw > static_cast<std::uint64_t>(target_version)) {
            result.error = fmt::format(
                    "Unsupported future scene/resource version {} in '{}'; latest supported version is {}.",
                    raw,
                    source_path,
                    target_version);
            return result;
        }
        if (min_supported_version > 0 && raw < static_cast<std::uint64_t>(min_supported_version)) {
            result.error = fmt::format(
                    "Unsupported legacy scene/resource version {} in '{}'; minimum supported version is {}.",
                    raw,
                    source_path,
                    min_supported_version);
            return result;
        }
        version = static_cast<int>(raw);
    } else {
        const auto raw = version_it->get<std::int64_t>();
        if (raw < static_cast<std::int64_t>(min_supported_version)) {
            result.error = fmt::format(
                    "Unsupported legacy scene/resource version {} in '{}'; minimum supported version is {}.",
                    raw,
                    source_path,
                    min_supported_version);
            return result;
        }
        if (raw > static_cast<std::int64_t>(target_version)) {
            result.error = fmt::format(
                    "Unsupported future scene/resource version {} in '{}'; latest supported version is {}.",
                    raw,
                    source_path,
                    target_version);
            return result;
        }
        version = static_cast<int>(raw);
    }

    result.source_version = version;

    const auto meta_type_it = document.find("__META_TYPE__");
    if (meta_type_it == document.end() || !meta_type_it->is_string()) {
        result.error = fmt::format("The json in '{}' must contain string __META_TYPE__.", source_path);
        return result;
    }

    const std::string meta_type = meta_type_it->get<std::string>();
    if (meta_type == "SCENE") {
        result.kind = SceneDocumentKind::Scene;
    } else if (meta_type == "RESOURCE") {
        result.kind = SceneDocumentKind::Resource;
    } else {
        result.error = fmt::format(
                "Unsupported __META_TYPE__ '{}' in '{}'; expected SCENE or RESOURCE.",
                meta_type,
                source_path);
        return result;
    }

    if (version == target_version) {
        result.ok = true;
        result.migrated = false;
        return result;
    }

    Json working = document;
    int current_version = version;
    while (current_version < target_version) {
        const SceneDocumentMigrationStep* matched_step = nullptr;
        for (const auto& step : steps) {
            if (step.from_version != current_version) {
                continue;
            }
            if (matched_step != nullptr) {
                result.error = fmt::format(
                        "Ambiguous scene/resource migration steps from version {} in '{}'.",
                        current_version,
                        source_path);
                return result;
            }
            matched_step = &step;
        }

        if (matched_step == nullptr) {
            result.error = fmt::format(
                    "Missing scene/resource migration step from version {} toward {} in '{}'.",
                    current_version,
                    target_version,
                    source_path);
            return result;
        }

        if (matched_step->to_version <= current_version ||
            matched_step->to_version > target_version ||
            !matched_step->migrate) {
            result.error = fmt::format(
                    "Invalid scene/resource migration step {} -> {} in '{}'.",
                    matched_step->from_version,
                    matched_step->to_version,
                    source_path);
            return result;
        }

        std::string step_error;
        if (!matched_step->migrate(working, result.kind, source_path, &step_error)) {
            if (!step_error.empty()) {
                result.error = fmt::format(
                        "Failed to migrate scene/resource '{}' from version {} to {}: {}",
                        source_path,
                        matched_step->from_version,
                        matched_step->to_version,
                        step_error);
            } else {
                result.error = fmt::format(
                        "Failed to migrate scene/resource '{}' from version {} to {}.",
                        source_path,
                        matched_step->from_version,
                        matched_step->to_version);
            }
            return result;
        }

        working["__VERSION__"] = matched_step->to_version;
        current_version = matched_step->to_version;
    }

    document = std::move(working);
    result.ok = true;
    result.migrated = true;
    return result;
}

SceneDocumentMigrationResult MigrateSceneDocumentToCurrentVersion(
        Json& document,
        const std::string& source_path) {
    return MigrateSceneDocumentWithSteps(
            document,
            source_path,
            kSceneDocumentMinSupportedVersion,
            kSceneDocumentCurrentVersion,
            GetSceneDocumentMigrationSteps());
}

} // namespace gobot
