/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>

#include "gobot/physics/physics_bundle_contract.hpp"
#include "gobot/scene/scene_descriptor.hpp"
#include "gobot_export.h"

namespace gobot {

enum class SceneBundleLoadErrorCode : std::uint8_t {
    Ok = 0,
    InvalidArgument = 1,
    MissingDirectoryOrFile = 2,
    IntegrityMismatch = 3,
    UnsupportedSchemaVersion = 4,
    JsonParseError = 5,
    ValidationError = 6,
    PrecisionMismatch = 7,
    MissingCompiledPhysicsArtifact = 8,
    BackendUnavailable = 9,
    PhysicsModelLoadFailed = 10,
    ModelDescriptorMismatch = 11,
    InitialStateMismatch = 12,
    Cancelled = 13,
};

GOBOT_EXPORT const char* ToString(SceneBundleLoadErrorCode code) noexcept;

struct SceneBundleLoadOptions {
    // Strict production default: accept only bundles exported with build_real_precision == "f64"
    // and allow_f32_preview == false. Set true only when explicitly loading non-production f32 preview bundles.
    bool allow_f32_preview{false};
    // D1=A default: fail closed if compiled_model.xml is absent from the bundle.
    bool require_compiled_physics_artifact{true};
    // Verify compiled_model.xml in memory via MuJoCo mjVFS, cross-check model topology against
    // scene_descriptor.v1.json, restore authoritative t=0 initial_state without mutating qpos0,
    // and verify <key name="initial_state"> parity.
    bool verify_physics_model_and_initial_state{true};
    // Override for keyframe / model numeric tolerance; <= 0 selects automatic contract tolerance
    // (1e-12 for f64 bundles, 1e-5 for f32 preview bundles).
    double keyframe_tolerance{0.0};
    // Optional progress & cancellation hooks (safe off UI thread).
    SceneBundleProgressCallback progress_callback;
    SceneBundleCancelCheck is_cancelled;
};

struct VerifiedSceneBundle {
    std::string bundle_dir;
    std::uint32_t schema_version{0};
    std::string build_real_precision;
    bool manifest_allow_f32_preview{false};
    bool preview_f32{false};
    std::string gobot_version;
    std::string gobot_commit;
    std::string source_scene_path;
    std::uint64_t checked_file_count{0};

    // Single-read SHA-256-verified in-memory file bytes (never re-read from disk after verification).
    std::string manifest_sha256;
    std::string manifest_json_bytes;
    std::string descriptor_sha256;
    std::string descriptor_json_bytes;
    std::string compiled_mujoco_xml_relpath;
    std::string compiled_mujoco_xml_sha256;
    std::string compiled_mujoco_xml_bytes;
    // All additional verified payload files (e.g. "assets/meshes/<sha256>.json") -> verified raw bytes.
    std::map<std::string, std::string> verified_asset_payloads;

    // Strongly-typed v1 descriptor parsed strictly from descriptor_json_bytes.
    ReadOnlySceneDescriptor descriptor;

    // Populated when verify_physics_model_and_initial_state == true.
    std::optional<PhysicsBundleVerificationReport> physics_verification;

    // Optional v1 forward-compatibility required feature tokens from manifest/descriptor.
    std::vector<std::string> required_features;

    [[nodiscard]] bool HasCompiledPhysicsArtifact() const noexcept {
        return descriptor.compiled_physics_artifact.has_value() && !compiled_mujoco_xml_bytes.empty();
    }
};

struct SceneBundleLoadResult {
    bool ok{false};
    SceneBundleLoadErrorCode error_code{SceneBundleLoadErrorCode::Ok};
    std::string error;
    VerifiedSceneBundle bundle;
};

class GOBOT_EXPORT SceneBundleReader {
public:
    // Loads and cryptographically verifies a read-only Gobot Scene Bundle v1 in a single disk pass:
    //   1. Refuses symlinks, path escapes, untracked files/directories, and digest/size mismatches.
    //   2. Reads every tracked file once into memory and verifies exact SHA-256 & manifest.sha256.
    //   3. Parses scene_descriptor.v1.json and loads compiled_model.xml strictly from verified
    //      in-memory bytes (via MuJoCo mjVFS), eliminating post-verify disk re-read TOCTOU.
    //   4. Cross-checks compiled model structure & keyframe against authoritative descriptor state.
    static SceneBundleLoadResult LoadVerified(
            const std::string& bundle_dir,
            const SceneBundleLoadOptions& options = {});

    // Builds the backend-neutral PhysicsBundleContract from an already verified in-memory bundle.
    static bool BuildPhysicsBundleContract(
            const VerifiedSceneBundle& bundle,
            double keyframe_tolerance,
            PhysicsBundleContract* out_contract,
            std::string* out_error = nullptr);

    // Internal test-only mutex-protected hook invoked strictly AFTER all bundle files have been read
    // and cryptographically verified into memory, and strictly BEFORE JSON parsing and MuJoCo VFS load
    // (enables deterministic post-verify disk mutation / deletion TOCTOU regression tests).
    using PostVerifyHook = std::function<void(const std::string& bundle_dir)>;
    static void SetPostVerifyHookForTesting(PostVerifyHook hook);
};

} // namespace gobot
