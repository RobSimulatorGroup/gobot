/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/scene_descriptor.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/math/rigid_transform.hpp"
#include "gobot/core/sha256.hpp"
#include "gobot/physics/physics_scene_compiler.hpp"
#include "gobot/physics/physics_sensor_utils.hpp"
#include "gobot/physics/physics_server.hpp"
#include "gobot/scene/camera_3d.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/rigid_body_3d.hpp"
#include "gobot/scene/robot_3d.hpp"

namespace gobot {
namespace {

constexpr double kRotationOrthoTolerance = kNearUnitRigidOrthoTolerance;
constexpr double kQuaternionNormTolerance = 1.0e-4;

bool Sha256FileHex(const std::filesystem::path& path,
                   std::string* out_hex,
                   std::string* out_error) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        if (out_error) {
            *out_error = "Failed to open file for SHA-256 hashing: " + path.string();
        }
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (ifs.bad()) {
        if (out_error) {
            *out_error = "I/O error while reading file for SHA-256 hashing: " + path.string();
        }
        return false;
    }
    const std::string data = oss.str();
    if (out_hex) {
        *out_hex = Sha256Hex(data);
    }
    return true;
}

template <std::size_t N>
bool AllFinite(const std::array<double, N>& values) {
    for (double v : values) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

bool ValidateMatrix3SO3(const Matrix3d& r, std::string* out_reason = nullptr) {
    if (!r.allFinite()) {
        if (out_reason) *out_reason = "rotation matrix contains non-finite entries";
        return false;
    }
    const Matrix3d err = r.transpose() * r - Matrix3d::Identity();
    const double max_err = err.cwiseAbs().maxCoeff();
    if (!std::isfinite(max_err) || max_err > kRotationOrthoTolerance) {
        if (out_reason) {
            *out_reason = "transform linear part is not orthonormal (|R^T R - I| = " +
                          std::to_string(max_err) + ")";
        }
        return false;
    }
    const double det = r.determinant();
    if (!std::isfinite(det) || std::abs(det - 1.0) > kRotationOrthoTolerance) {
        if (out_reason) {
            *out_reason = "transform rotation determinant is not +1 (det = " +
                          std::to_string(det) + ")";
        }
        return false;
    }
    return true;
}

bool AffineToPoseDescriptor(const Affine3& transform,
                            PoseDescriptor* out_pose,
                            std::string* out_reason = nullptr) {
    const Matrix4d mat = transform.matrix().cast<double>();
    if (!mat.allFinite()) {
        if (out_reason) *out_reason = "transform contains non-finite entries";
        return false;
    }
    const Matrix3d rot = mat.block<3, 3>(0, 0);
    if (!ValidateMatrix3SO3(rot, out_reason)) {
        return false;
    }
    const Matrix3d pure_rot = PolarProjectSO3IfNeeded(rot);
    Quaterniond q(pure_rot);
    const double n = q.norm();
    if (!std::isfinite(n) || std::abs(n - 1.0) > kQuaternionNormTolerance) {
        if (out_reason) *out_reason = "quaternion norm is not unit length";
        return false;
    }
    q.normalize();
    // Canonicalize quaternion hemisphere (w >= 0, or first non-zero component positive) for determinism.
    if (q.w() < 0.0 ||
        (q.w() == 0.0 && (q.x() < 0.0 || (q.x() == 0.0 && (q.y() < 0.0 || (q.y() == 0.0 && q.z() < 0.0)))))) {
        q.coeffs() = -q.coeffs();
    }
    out_pose->position_m = {mat(0, 3), mat(1, 3), mat(2, 3)};
    out_pose->quaternion_wxyz = {q.w(), q.x(), q.y(), q.z()};
    return true;
}

std::array<double, 16> Matrix4dToRowMajor(const Matrix4d& m) {
    std::array<double, 16> out{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            out[static_cast<std::size_t>(r * 4 + c)] = m(r, c);
        }
    }
    return out;
}

bool ValidateMatrix4dRigid(const Matrix4d& m, std::string* out_reason = nullptr) {
    if (!m.allFinite()) {
        if (out_reason) *out_reason = "4x4 transform contains non-finite entries";
        return false;
    }
    if (!ValidateMatrix3SO3(m.block<3, 3>(0, 0), out_reason)) {
        return false;
    }
    if (std::abs(m(3, 0)) > 1e-9 || std::abs(m(3, 1)) > 1e-9 ||
        std::abs(m(3, 2)) > 1e-9 || std::abs(m(3, 3) - 1.0) > 1e-9) {
        if (out_reason) *out_reason = "4x4 homogeneous bottom row is not [0, 0, 0, 1]";
        return false;
    }
    return true;
}

std::string ShapeTypeToString(PhysicsShapeType type) {
    switch (type) {
        case PhysicsShapeType::Box: return "box";
        case PhysicsShapeType::Sphere: return "sphere";
        case PhysicsShapeType::Cylinder: return "cylinder";
        case PhysicsShapeType::Capsule: return "capsule";
        case PhysicsShapeType::Mesh: return "mesh";
        case PhysicsShapeType::Plane: return "plane";
        case PhysicsShapeType::Unknown: break;
    }
    return "unknown";
}

bool IsSupportedV1JointType(JointType type) noexcept {
    switch (type) {
        case JointType::Fixed:
        case JointType::Revolute:
        case JointType::Continuous:
        case JointType::Prismatic:
        case JointType::Floating:
            return true;
        case JointType::Planar:
        case JointType::Ball:
            return false;
    }
    return false;
}

bool IsValidSha256HexString(std::string_view hex) noexcept {
    if (hex.size() != 64) {
        return false;
    }
    for (unsigned char c : hex) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

bool IsSafeBundleRelativePath(std::string_view relpath) {
    if (relpath.empty() || relpath.find('\0') != std::string_view::npos ||
        relpath.find('\\') != std::string_view::npos) {
        return false;
    }
    const std::filesystem::path p{std::string(relpath)};
    if (p.is_absolute() || p.has_root_name() || p.has_root_directory()) {
        return false;
    }
    bool has_component = false;
    for (const auto& comp : p) {
        const std::string s = comp.string();
        if (s.empty() || s == "." || s == "..") {
            return false;
        }
        has_component = true;
    }
    return has_component;
}

std::string MakeUniqueSiblingTag(std::string_view prefix) {
    static std::atomic<std::uint64_t> counter{0};
    const auto ticks = static_cast<std::uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
    const auto tid = static_cast<std::uint64_t>(
            std::hash<std::thread::id>{}(std::this_thread::get_id()));
    const std::uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
    std::ostringstream oss;
    oss << "." << prefix << "_" << std::hex << ticks << "_" << tid << "_" << seq;
    return oss.str();
}

std::mutex g_write_bundle_pre_publish_hook_mutex;
ReadOnlySceneExtractor::WriteBundleStageHook g_write_bundle_pre_publish_hook;
std::mutex g_write_bundle_in_publish_hook_mutex;
ReadOnlySceneExtractor::WriteBundleInPublishHook g_write_bundle_in_publish_hook;

bool RemoveEmptyDirectoryOnly(const std::filesystem::path& dir, std::error_code& ec) {
    ec.clear();
#ifdef _WIN32
    if (::RemoveDirectoryW(dir.c_str()) != 0) {
        return true;
    }
    ec = std::error_code(static_cast<int>(::GetLastError()), std::system_category());
    return false;
#else
    if (::rmdir(dir.c_str()) == 0) {
        return true;
    }
    ec = std::error_code(errno, std::generic_category());
    return false;
#endif
}

struct ExistingBundleSnapshot {
    std::string source_scene_path;
    std::string descriptor_sha256;
    std::string manifest_sha256_file_hash;
    std::map<std::string, std::string> file_sha256;
    std::set<std::string> allowed_dirs;

    bool operator==(const ExistingBundleSnapshot& other) const {
        return source_scene_path == other.source_scene_path &&
               descriptor_sha256 == other.descriptor_sha256 &&
               manifest_sha256_file_hash == other.manifest_sha256_file_hash &&
               file_sha256 == other.file_sha256 &&
               allowed_dirs == other.allowed_dirs;
    }

    bool operator!=(const ExistingBundleSnapshot& other) const {
        return !(*this == other);
    }
};

SceneBundleTargetPreflightSnapshot ToTargetPreflightSnapshot(const ExistingBundleSnapshot& snap) {
    SceneBundleTargetPreflightSnapshot out;
    out.kind = SceneBundleTargetStateKind::ExistingVerifiedBundle;
    out.source_scene_path = snap.source_scene_path;
    out.descriptor_sha256 = snap.descriptor_sha256;
    out.manifest_sha256_file_hash = snap.manifest_sha256_file_hash;
    out.file_sha256 = snap.file_sha256;
    out.allowed_dirs = snap.allowed_dirs;
    return out;
}

bool NormalizeBundleOutputPath(const std::string& output_dir,
                               std::filesystem::path* out_abs_path,
                               std::string* out_error) {
    if (output_dir.empty()) {
        if (out_error) *out_error = "Bundle output directory must not be empty.";
        return false;
    }
    std::error_code ec;
    std::filesystem::path abs_out = std::filesystem::absolute(std::filesystem::path(output_dir), ec);
    if (ec) {
        if (out_error) {
            *out_error = "Failed to resolve bundle output directory '" + output_dir + "': " + ec.message();
        }
        return false;
    }
    abs_out = abs_out.lexically_normal();
    while (abs_out.has_relative_path() && abs_out.filename().empty()) {
        abs_out = abs_out.parent_path();
    }
    if (abs_out.empty() || abs_out == abs_out.root_path() || abs_out.filename().empty() ||
        abs_out.filename() == "." || abs_out.filename() == "..") {
        if (out_error) {
            *out_error = "Bundle output directory '" + output_dir + "' is not a valid target directory.";
        }
        return false;
    }
    if (out_abs_path != nullptr) {
        *out_abs_path = std::move(abs_out);
    }
    return true;
}

bool ValidateExistingGobotBundleDirectory(const std::filesystem::path& dir,
                                          ExistingBundleSnapshot* out_snapshot,
                                          std::string* out_reason,
                                          const SceneBundleProgressCallback& progress_callback = {},
                                          const SceneBundleCancelCheck& is_cancelled = {},
                                          bool* out_cancelled = nullptr) {
    if (out_cancelled != nullptr) {
        *out_cancelled = false;
    }
    auto fail = [&](std::string msg) -> bool {
        if (out_reason) *out_reason = std::move(msg);
        return false;
    };
    auto check_cancel = [&]() -> bool {
        if (is_cancelled && is_cancelled()) {
            if (out_cancelled != nullptr) {
                *out_cancelled = true;
            }
            if (out_reason != nullptr) {
                *out_reason = "bundle verification cancelled";
            }
            return true;
        }
        return false;
    };
    if (check_cancel()) {
        return false;
    }

    const std::filesystem::path manifest_path = dir / "manifest.json";
    const std::filesystem::path sha_path = dir / "manifest.sha256";
    const std::filesystem::path desc_path = dir / "scene_descriptor.v1.json";

    for (const auto& required : {manifest_path, sha_path, desc_path}) {
        std::error_code ec;
        const auto st = std::filesystem::symlink_status(required, ec);
        if (ec || st.type() != std::filesystem::file_type::regular) {
            return fail("existing directory does not contain regular Gobot bundle file '" +
                        required.filename().string() + "'");
        }
    }

    // Parse manifest.json and verify schema identity + safe file inventory.
    std::string manifest_bytes;
    {
        std::ifstream ifs(manifest_path, std::ios::binary);
        if (!ifs.is_open()) {
            return fail("failed to read existing manifest.json");
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        if (ifs.bad()) {
            return fail("I/O error reading existing manifest.json");
        }
        manifest_bytes = oss.str();
    }

    Json manifest_doc;
    try {
        manifest_doc = Json::parse(manifest_bytes);
    } catch (const std::exception& e) {
        return fail(std::string("existing manifest.json is not valid JSON: ") + e.what());
    }
    if (!manifest_doc.is_object() ||
        !manifest_doc.contains("schema_version") || !manifest_doc["schema_version"].is_number_unsigned() ||
        !manifest_doc.contains("descriptor_relpath") || !manifest_doc["descriptor_relpath"].is_string() ||
        manifest_doc["descriptor_relpath"].get<std::string>() != "scene_descriptor.v1.json" ||
        !manifest_doc.contains("files") || !manifest_doc["files"].is_array()) {
        return fail("existing manifest.json does not match Gobot read-only scene bundle format");
    }

    std::map<std::string, std::string> expected_sha_by_rel;
    std::set<std::string> allowed_files{"manifest.json", "manifest.sha256", "scene_descriptor.v1.json"};
    expected_sha_by_rel["manifest.json"] = Sha256Hex(manifest_bytes);
    for (const auto& item : manifest_doc["files"]) {
        if (!item.is_object() ||
            !item.contains("relpath") || !item["relpath"].is_string() ||
            !item.contains("sha256") || !item["sha256"].is_string()) {
            return fail("existing manifest.json contains malformed files[] entry");
        }
        const std::string rel = item["relpath"].get<std::string>();
        const std::string sha = item["sha256"].get<std::string>();
        if (!IsSafeBundleRelativePath(rel) || !IsValidSha256HexString(sha)) {
            return fail("existing manifest.json contains unsafe path or invalid sha256 entry '" + rel + "'");
        }
        allowed_files.insert(rel);
        expected_sha_by_rel[rel] = sha;
    }
    if (!expected_sha_by_rel.contains("scene_descriptor.v1.json")) {
        return fail("existing manifest.json does not list scene_descriptor.v1.json");
    }
    const std::string manifest_descriptor_sha =
            (manifest_doc.contains("descriptor_sha256") && manifest_doc["descriptor_sha256"].is_string())
                    ? manifest_doc["descriptor_sha256"].get<std::string>()
                    : expected_sha_by_rel["scene_descriptor.v1.json"];
    if (manifest_descriptor_sha != expected_sha_by_rel["scene_descriptor.v1.json"]) {
        return fail("existing manifest.json descriptor_sha256 disagrees with files[] entry");
    }
    const std::string manifest_source_scene_path =
            (manifest_doc.contains("source_scene_path") && manifest_doc["source_scene_path"].is_string())
                    ? manifest_doc["source_scene_path"].get<std::string>()
                    : std::string{};

    // Cross-check manifest.sha256 against manifest.json so crafted manifests cannot authorize deleting user files.
    std::string sha_file_bytes;
    {
        std::ifstream ifs(sha_path, std::ios::binary);
        if (!ifs.is_open()) {
            return fail("failed to read existing manifest.sha256");
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        if (ifs.bad()) {
            return fail("I/O error reading existing manifest.sha256");
        }
        sha_file_bytes = oss.str();
    }
    std::map<std::string, std::string> sha_file_entries;
    {
        std::istringstream iss(sha_file_bytes);
        std::string line;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.empty()) {
                continue;
            }
            const std::size_t sep = line.find("  ");
            if (sep != 64 || sep + 2 >= line.size()) {
                return fail("existing manifest.sha256 contains malformed line");
            }
            const std::string sha = line.substr(0, 64);
            const std::string rel = line.substr(66);
            if (!IsValidSha256HexString(sha) || !IsSafeBundleRelativePath(rel)) {
                return fail("existing manifest.sha256 contains invalid hash or unsafe path '" + rel + "'");
            }
            if (!sha_file_entries.emplace(rel, sha).second) {
                return fail("existing manifest.sha256 contains duplicate entry '" + rel + "'");
            }
        }
    }
    if (sha_file_entries != expected_sha_by_rel) {
        return fail("existing manifest.sha256 does not match existing manifest.json inventory");
    }

    std::set<std::string> allowed_dirs;
    for (const std::string& rel : allowed_files) {
        std::filesystem::path p = std::filesystem::path(rel).parent_path();
        while (!p.empty() && p != ".") {
            allowed_dirs.insert(p.generic_string());
            p = p.parent_path();
        }
    }

    // Refuse if ANY symlink, untracked file, or untracked subdirectory exists under dir.
    std::set<std::string> seen_regular_files;
    std::error_code ec;
    std::filesystem::recursive_directory_iterator it(
            dir, std::filesystem::directory_options::none, ec);
    if (ec) {
        return fail("failed to scan existing directory: " + ec.message());
    }
    const std::filesystem::recursive_directory_iterator end;
    for (; it != end; it.increment(ec)) {
        if (check_cancel()) {
            return false;
        }
        if (ec) {
            return fail("failed scanning existing directory: " + ec.message());
        }
        const auto entry_st = std::filesystem::symlink_status(it->path(), ec);
        if (ec) {
            return fail("failed inspecting existing entry '" + it->path().string() + "': " + ec.message());
        }
        const std::string rel = it->path().lexically_relative(dir).generic_string();
        if (entry_st.type() == std::filesystem::file_type::symlink) {
            return fail("existing directory contains symlink '" + rel + "'");
        }
        if (entry_st.type() == std::filesystem::file_type::directory) {
            if (allowed_dirs.find(rel) == allowed_dirs.end()) {
                return fail("existing directory contains untracked subdirectory '" + rel + "'");
            }
        } else if (entry_st.type() == std::filesystem::file_type::regular) {
            if (allowed_files.find(rel) == allowed_files.end()) {
                return fail("existing directory contains untracked file '" + rel + "'");
            }
            seen_regular_files.insert(rel);
        } else {
            return fail("existing directory contains non-regular entry '" + rel + "'");
        }
    }

    // Verify every tracked file exists on disk and matches its manifest SHA-256 digest so locally edited
    // or truncated files inside a bundle directory are never silently deleted.
    const std::uint64_t total_files = static_cast<std::uint64_t>(expected_sha_by_rel.size());
    std::uint64_t verified_files = 0;
    for (const auto& [rel, expected_sha] : expected_sha_by_rel) {
        if (check_cancel()) {
            return false;
        }
        if (seen_regular_files.find(rel) == seen_regular_files.end()) {
            return fail("existing bundle is missing tracked file '" + rel + "'");
        }
        std::string actual_sha;
        std::string hash_err;
        if (!Sha256FileHex(dir / rel, &actual_sha, &hash_err)) {
            return fail("failed hashing existing tracked file '" + rel + "': " + hash_err);
        }
        if (actual_sha != expected_sha) {
            return fail("existing tracked file '" + rel + "' has been modified (SHA-256 mismatch)");
        }
        ++verified_files;
        if (progress_callback) {
            progress_callback(SceneBundleProgressInfo{"verify_files", verified_files, total_files, rel});
        }
    }
    if (seen_regular_files.find("manifest.sha256") == seen_regular_files.end()) {
        return fail("existing bundle is missing manifest.sha256");
    }

    if (out_snapshot != nullptr) {
        out_snapshot->source_scene_path = manifest_source_scene_path;
        out_snapshot->descriptor_sha256 = manifest_descriptor_sha;
        out_snapshot->manifest_sha256_file_hash = Sha256Hex(sha_file_bytes);
        out_snapshot->file_sha256 = std::move(expected_sha_by_rel);
        out_snapshot->allowed_dirs = std::move(allowed_dirs);
    }
    return true;
}

// Deletes ONLY the verified bundle files and empty tracked directories from backup_dir without ever
// invoking recursive remove_all, so any unexpected concurrently created file cannot be lost.
bool RemoveVerifiedBundleBackupOnly(const std::filesystem::path& backup_dir,
                                    const ExistingBundleSnapshot& snapshot) {
    bool all_clean = true;
    auto remove_tracked_file = [&](const std::string& rel) {
        const std::filesystem::path p = backup_dir / rel;
        std::error_code ec;
        const auto st = std::filesystem::symlink_status(p, ec);
        if (ec || st.type() != std::filesystem::file_type::regular) {
            all_clean = false;
            return;
        }
        if (!std::filesystem::remove(p, ec) || ec) {
            all_clean = false;
        }
    };

    for (const auto& [rel, _sha] : snapshot.file_sha256) {
        remove_tracked_file(rel);
    }
    remove_tracked_file("manifest.sha256");

    std::vector<std::string> dirs(snapshot.allowed_dirs.begin(), snapshot.allowed_dirs.end());
    std::sort(dirs.begin(), dirs.end(), [](const std::string& a, const std::string& b) {
        const auto depth_a = std::count(a.begin(), a.end(), '/');
        const auto depth_b = std::count(b.begin(), b.end(), '/');
        if (depth_a != depth_b) {
            return depth_a > depth_b;
        }
        return a > b;
    });
    for (const std::string& rel_dir : dirs) {
        std::error_code ec;
        if (!RemoveEmptyDirectoryOnly(backup_dir / rel_dir, ec)) {
            all_clean = false;
        }
    }
    std::error_code root_ec;
    if (!RemoveEmptyDirectoryOnly(backup_dir, root_ec)) {
        all_clean = false;
    }
    return all_clean;
}

std::string JointTypeToString(int raw_joint_type) {
    switch (static_cast<JointType>(raw_joint_type)) {
        case JointType::Fixed: return "fixed";
        case JointType::Revolute: return "revolute";
        case JointType::Continuous: return "continuous";
        case JointType::Prismatic: return "prismatic";
        case JointType::Floating: return "floating";
        case JointType::Planar: return "planar";
        case JointType::Ball: return "ball";
    }
    return "unknown";
}

std::string DriveModeToString(int raw_drive_mode) {
    switch (static_cast<JointDriveMode>(raw_drive_mode)) {
        case JointDriveMode::Passive: return "passive";
        case JointDriveMode::Motor: return "effort";
        case JointDriveMode::Position: return "position";
        case JointDriveMode::Velocity: return "velocity";
    }
    return "passive";
}

std::string SensorTypeToString(PhysicsSensorType type) {
    switch (type) {
        case PhysicsSensorType::IMU: return "imu";
        case PhysicsSensorType::AngularMomentum: return "angular_momentum";
        case PhysicsSensorType::Contact: return "contact";
        case PhysicsSensorType::RayCast: return "raycast";
        case PhysicsSensorType::TerrainHeight: return "terrain_height";
        case PhysicsSensorType::HeightScanner: return "height_scanner";
        case PhysicsSensorType::Unknown: break;
    }
    return "unknown";
}

bool ParseSensorTypeString(std::string_view value, PhysicsSensorType* out_type) {
    if (value == "imu") { *out_type = PhysicsSensorType::IMU; return true; }
    if (value == "angular_momentum") { *out_type = PhysicsSensorType::AngularMomentum; return true; }
    if (value == "contact") { *out_type = PhysicsSensorType::Contact; return true; }
    if (value == "raycast") { *out_type = PhysicsSensorType::RayCast; return true; }
    if (value == "terrain_height") { *out_type = PhysicsSensorType::TerrainHeight; return true; }
    if (value == "height_scanner") { *out_type = PhysicsSensorType::HeightScanner; return true; }
    if (value == "unknown") { *out_type = PhysicsSensorType::Unknown; return true; }
    return false;
}

std::string RayReductionModeToString(RayReductionMode mode) {
    switch (mode) {
        case RayReductionMode::None: return "none";
        case RayReductionMode::Min: return "min";
        case RayReductionMode::Max: return "max";
        case RayReductionMode::Mean: return "mean";
    }
    return "none";
}

bool ParseRayReductionModeString(std::string_view value, RayReductionMode* out_mode) {
    if (value == "none") { *out_mode = RayReductionMode::None; return true; }
    if (value == "min") { *out_mode = RayReductionMode::Min; return true; }
    if (value == "max") { *out_mode = RayReductionMode::Max; return true; }
    if (value == "mean") { *out_mode = RayReductionMode::Mean; return true; }
    return false;
}

std::string RayPatternModeToString(RayPatternMode mode) {
    switch (mode) {
        case RayPatternMode::Custom: return "custom";
        case RayPatternMode::Grid: return "grid";
    }
    return "custom";
}

bool ParseRayPatternModeString(std::string_view value, RayPatternMode* out_mode) {
    if (value == "custom") { *out_mode = RayPatternMode::Custom; return true; }
    if (value == "grid") { *out_mode = RayPatternMode::Grid; return true; }
    return false;
}

std::string RayAlignmentModeToString(RayAlignmentMode mode) {
    switch (mode) {
        case RayAlignmentMode::World: return "world";
        case RayAlignmentMode::Base: return "base";
        case RayAlignmentMode::Yaw: return "yaw";
    }
    return "world";
}

bool ParseRayAlignmentModeString(std::string_view value, RayAlignmentMode* out_mode) {
    if (value == "world") { *out_mode = RayAlignmentMode::World; return true; }
    if (value == "base") { *out_mode = RayAlignmentMode::Base; return true; }
    if (value == "yaw") { *out_mode = RayAlignmentMode::Yaw; return true; }
    return false;
}

bool IsSupportedBundleV1FeatureImpl(std::string_view feature) noexcept {
    return feature == "sensor_noise_model_v1" ||
           feature == "sensor_contact_v1" ||
           feature == "sensor_raycast_v1" ||
           feature == "loose_sensors_v1";
}

bool ValidateSensorDescriptorFields(const SensorDescriptor& s,
                                    const std::string& ctx,
                                    std::string* out_error) {
    auto fail = [&](std::string msg) -> bool {
        if (out_error != nullptr) {
            *out_error = std::move(msg);
        }
        return false;
    };

    PhysicsSensorType parsed_type = PhysicsSensorType::Unknown;
    if (!ParseSensorTypeString(s.type, &parsed_type)) {
        return fail(ctx + ": unsupported sensor type '" + s.type + "'.");
    }
    if (!std::isfinite(s.sensor_period_s) || s.sensor_period_s < 0.0) {
        return fail(ctx + ": sensor_period_s must be finite and non-negative.");
    }
    if (!std::isfinite(s.noise_stddev) || s.noise_stddev < 0.0) {
        return fail(ctx + ": noise_stddev must be finite and non-negative.");
    }

    if (s.noise_model.has_value()) {
        if (!s.has_noise_model) {
            return fail(ctx + ": noise_model object present while has_noise_model is false.");
        }
        const SensorNoiseModelDescriptor& nm = *s.noise_model;
        if (!std::isfinite(nm.white_noise_stddev) || nm.white_noise_stddev < 0.0 ||
            !std::isfinite(nm.bias_mean) ||
            !std::isfinite(nm.bias_stddev) || nm.bias_stddev < 0.0 ||
            !std::isfinite(nm.random_walk_stddev) || nm.random_walk_stddev < 0.0 ||
            !std::isfinite(nm.quantization_step) || nm.quantization_step < 0.0) {
            return fail(ctx + ".noise_model contains negative or non-finite parameters.");
        }
        const double tol = 1.0e-12 * std::max(1.0, std::abs(s.noise_stddev));
        if (std::abs(nm.white_noise_stddev - s.noise_stddev) > tol) {
            return fail(ctx + ".noise_model.white_noise_stddev disagrees with sensor noise_stddev.");
        }
        if (nm.clip_min.has_value() && !std::isfinite(*nm.clip_min)) {
            return fail(ctx + ".noise_model.clip_min must be finite when present.");
        }
        if (nm.clip_max.has_value() && !std::isfinite(*nm.clip_max)) {
            return fail(ctx + ".noise_model.clip_max must be finite when present.");
        }
        if (nm.clip_min.has_value() && nm.clip_max.has_value() && *nm.clip_min > *nm.clip_max) {
            return fail(ctx + ".noise_model clip_min must not exceed clip_max.");
        }
    }

    if (s.contact.has_value()) {
        if (parsed_type != PhysicsSensorType::Contact) {
            return fail(ctx + ": contact descriptor is only valid when type == 'contact'.");
        }
        const ContactSensorDescriptor& c = *s.contact;
        if (!std::isfinite(c.radius_m) || c.radius_m < 0.0 ||
            !std::isfinite(c.min_threshold_n) || c.min_threshold_n < 0.0 ||
            !std::isfinite(c.max_threshold_n) || c.max_threshold_n < 0.0) {
            return fail(ctx + ".contact contains negative or non-finite parameters.");
        }
    }

    if (s.raycast.has_value()) {
        if (!IsRaycastPhysicsSensorType(parsed_type)) {
            return fail(ctx + ": raycast descriptor is only valid for raycast/terrain_height/height_scanner.");
        }
        const RaycastSensorDescriptor& rc = *s.raycast;
        for (std::size_t oi = 0; oi < rc.sample_offsets_m.size(); ++oi) {
            const auto& pt = rc.sample_offsets_m[oi];
            if (!std::isfinite(pt[0]) || !std::isfinite(pt[1]) || !std::isfinite(pt[2])) {
                return fail(ctx + ".raycast.sample_offsets_m[" + std::to_string(oi) + "] must be finite.");
            }
        }
        const double dir_norm = std::sqrt(
                rc.ray_direction[0] * rc.ray_direction[0] +
                rc.ray_direction[1] * rc.ray_direction[1] +
                rc.ray_direction[2] * rc.ray_direction[2]);
        if (!std::isfinite(rc.ray_direction[0]) || !std::isfinite(rc.ray_direction[1]) ||
            !std::isfinite(rc.ray_direction[2]) || !std::isfinite(dir_norm) || dir_norm <= 1.0e-8) {
            return fail(ctx + ".raycast.ray_direction must be finite and non-zero.");
        }
        if (!std::isfinite(rc.max_distance_m) || rc.max_distance_m <= 0.0) {
            return fail(ctx + ".raycast.max_distance_m must be finite and strictly positive.");
        }
        RayReductionMode red = RayReductionMode::None;
        RayPatternMode pat = RayPatternMode::Custom;
        RayAlignmentMode align = RayAlignmentMode::World;
        if (!ParseRayReductionModeString(rc.reduction_mode, &red)) {
            return fail(ctx + ".raycast.reduction_mode has unsupported value '" + rc.reduction_mode + "'.");
        }
        if (!ParseRayPatternModeString(rc.pattern_mode, &pat)) {
            return fail(ctx + ".raycast.pattern_mode has unsupported value '" + rc.pattern_mode + "'.");
        }
        if (!ParseRayAlignmentModeString(rc.ray_alignment, &align)) {
            return fail(ctx + ".raycast.ray_alignment has unsupported value '" + rc.ray_alignment + "'.");
        }
        if (!std::isfinite(rc.grid_size_m[0]) || !std::isfinite(rc.grid_size_m[1]) ||
            rc.grid_size_m[0] < 0.0 || rc.grid_size_m[1] < 0.0) {
            return fail(ctx + ".raycast.grid_size_m must be finite and non-negative.");
        }
        if (!std::isfinite(rc.grid_resolution_m) || rc.grid_resolution_m < 0.0 ||
            (pat == RayPatternMode::Grid && rc.grid_resolution_m <= 0.0)) {
            return fail(ctx + ".raycast.grid_resolution_m must be finite and non-negative (strictly positive for grid).");
        }
    }

    if (!s.channel_names.empty()) {
        for (std::size_t ci = 0; ci < s.channel_names.size(); ++ci) {
            if (s.channel_names[ci].empty()) {
                return fail(ctx + ".channel_names[" + std::to_string(ci) + "] must not be empty.");
            }
        }
        if (IsFixedDimensionPhysicsSensorType(parsed_type)) {
            const std::vector<std::string> expected = GetFixedSensorChannelNames(parsed_type);
            if (s.channel_names != expected) {
                return fail(ctx + ".channel_names disagrees with canonical fixed-dimension channel contract.");
            }
        } else if (IsRaycastPhysicsSensorType(parsed_type) && s.raycast.has_value()) {
            RayReductionMode red = RayReductionMode::None;
            ParseRayReductionModeString(s.raycast->reduction_mode, &red);
            const std::vector<std::string> expected = ResolvePhysicsSensorChannelNames(
                    parsed_type, s.raycast->sample_offsets_m.size(), red);
            if (s.channel_names != expected) {
                return fail(ctx + ".channel_names disagrees with canonical raycast channel contract.");
            }
        }
    }

    return true;
}

std::string SolverToString(PhysicsSolverType solver) {
    switch (solver) {
        case PhysicsSolverType::ProjectedGaussSeidel: return "pgs";
        case PhysicsSolverType::ConjugateGradient: return "cg";
        case PhysicsSolverType::Newton: return "newton";
    }
    return "newton";
}

std::string IntegratorToString(PhysicsIntegratorType integrator) {
    switch (integrator) {
        case PhysicsIntegratorType::Euler: return "euler";
        case PhysicsIntegratorType::RungeKutta4: return "rk4";
        case PhysicsIntegratorType::Implicit: return "implicit";
        case PhysicsIntegratorType::ImplicitFast: return "implicitfast";
    }
    return "euler";
}

std::string ConeToString(PhysicsFrictionConeType cone) {
    switch (cone) {
        case PhysicsFrictionConeType::Pyramidal: return "pyramidal";
        case PhysicsFrictionConeType::Elliptic: return "elliptic";
    }
    return "pyramidal";
}

std::string JacobianToString(PhysicsJacobianType jacobian) {
    switch (jacobian) {
        case PhysicsJacobianType::Dense: return "dense";
        case PhysicsJacobianType::Sparse: return "sparse";
        case PhysicsJacobianType::Auto: return "auto";
    }
    return "auto";
}

std::string PoolModeToString(DynamicAttachmentPoolMode mode) {
    switch (mode) {
        case DynamicAttachmentPoolMode::Auto: return "auto";
        case DynamicAttachmentPoolMode::Disabled: return "disabled";
        case DynamicAttachmentPoolMode::Explicit: return "explicit";
    }
    return "auto";
}

std::string MechanismToString(AttachmentPadMechanism mechanism) {
    switch (mechanism) {
        case AttachmentPadMechanism::Vacuum: return "vacuum";
        case AttachmentPadMechanism::Magnetic: return "magnetic";
    }
    return "vacuum";
}

std::string ConstraintTypeToString(DynamicAttachmentType type) {
    switch (type) {
        case DynamicAttachmentType::Weld: return "weld";
        case DynamicAttachmentType::Connect: return "connect";
    }
    return "weld";
}

std::string OpticalFrameToLowerString(CameraOpticalFrame frame) {
    return frame == CameraOpticalFrame::OpenCV ? "opencv" : "opengl";
}

std::string IntrinsicsModeToLowerString(CameraIntrinsicsMode mode) {
    return mode == CameraIntrinsicsMode::Pinhole ? "pinhole" : "field_of_view";
}

template <std::size_t N>
std::array<double, N> VectorToFixedArray(const std::vector<RealType>& vec,
                                         const std::array<double, N>& fallback) {
    std::array<double, N> out = fallback;
    for (std::size_t i = 0; i < std::min(N, vec.size()); ++i) {
        out[i] = static_cast<double>(vec[i]);
    }
    return out;
}

PhysicsMaterialDescriptor ConvertMaterial(const PhysicsMaterialSnapshot& src) {
    PhysicsMaterialDescriptor dst;
    dst.sliding_friction = static_cast<double>(src.sliding_friction);
    dst.torsional_friction = static_cast<double>(src.torsional_friction);
    dst.rolling_friction = static_cast<double>(src.rolling_friction);
    dst.restitution = static_cast<double>(src.restitution);
    dst.contact_compliance = static_cast<double>(src.contact_compliance);
    dst.contact_damping = static_cast<double>(src.contact_damping);
    dst.contact_friction_mode = src.contact_friction_mode;
    dst.contact_priority = src.contact_priority;
    dst.contact_impedance = VectorToFixedArray<5>(src.contact_impedance, dst.contact_impedance);
    return dst;
}

bool ValidateMaterial(const PhysicsMaterialDescriptor& m, std::string* out_reason) {
    if (!std::isfinite(m.sliding_friction) || m.sliding_friction < 0.0 ||
        !std::isfinite(m.torsional_friction) || m.torsional_friction < 0.0 ||
        !std::isfinite(m.rolling_friction) || m.rolling_friction < 0.0 ||
        !std::isfinite(m.restitution) || m.restitution < 0.0 ||
        !std::isfinite(m.contact_compliance) || m.contact_compliance < 0.0 ||
        !std::isfinite(m.contact_damping) || m.contact_damping < 0.0 ||
        !AllFinite(m.contact_impedance)) {
        if (out_reason) *out_reason = "material contains non-finite or negative physical parameter";
        return false;
    }
    return true;
}

std::string NormalizeSourceSceneLabel(const std::string& raw_path,
                                      const std::filesystem::path& fallback_root_dir = {}) {
    if (raw_path.empty()) {
        return {};
    }
    if (raw_path.rfind("res://", 0) == 0) {
        std::string normalized = raw_path;
        std::replace(normalized.begin(), normalized.end(), '\\', '/');
        return normalized;
    }
    if (ProjectSettings::HasInstance()) {
        const std::string localized = ProjectSettings::GetInstance()->LocalizePath(raw_path);
        if (localized.rfind("res://", 0) == 0) {
            std::string normalized = localized;
            std::replace(normalized.begin(), normalized.end(), '\\', '/');
            return normalized;
        }
    }
    const std::filesystem::path p(raw_path);
    if (!fallback_root_dir.empty()) {
        std::error_code ec;
        const std::filesystem::path canon_root = std::filesystem::weakly_canonical(fallback_root_dir, ec);
        std::error_code ec2;
        const std::filesystem::path canon_p = std::filesystem::weakly_canonical(p, ec2);
        if (!ec && !ec2) {
            const std::filesystem::path rel = canon_p.lexically_relative(canon_root);
            const std::string rel_str = rel.generic_string();
            if (!rel_str.empty() && rel_str != "." && rel_str.rfind("..", 0) != 0) {
                return rel_str;
            }
        }
    }
    // Never leak host absolute paths into deterministic bundle provenance.
    return p.filename().string();
}

std::filesystem::path ResolveFilesystemPath(const std::string& path,
                                            const std::filesystem::path& referrer_dir = {}) {
    if (path.rfind("res://", 0) == 0 && ProjectSettings::HasInstance()) {
        return std::filesystem::path(ProjectSettings::GetInstance()->GlobalizePath(path));
    }
    const std::filesystem::path p(path);
    if (p.is_relative() && !referrer_dir.empty()) {
        return (referrer_dir / p).lexically_normal();
    }
    return p;
}

std::string TrimAsciiWhitespace(std::string_view sv) {
    std::size_t start = 0;
    while (start < sv.size() && std::isspace(static_cast<unsigned char>(sv[start])) != 0) {
        ++start;
    }
    std::size_t end = sv.size();
    while (end > start && std::isspace(static_cast<unsigned char>(sv[end - 1])) != 0) {
        --end;
    }
    return std::string(sv.substr(start, end - start));
}

std::string DecodeUriPercentEncoding(std::string_view uri) {
    std::string out;
    out.reserve(uri.size());
    auto hex_val = [](char ch) -> int {
        if (ch >= '0' && ch <= '9') return ch - '0';
        if (ch >= 'a' && ch <= 'f') return 10 + (ch - 'a');
        if (ch >= 'A' && ch <= 'F') return 10 + (ch - 'A');
        return -1;
    };
    for (std::size_t i = 0; i < uri.size(); ++i) {
        if (uri[i] == '%' && i + 2 < uri.size()) {
            const int hi = hex_val(uri[i + 1]);
            const int lo = hex_val(uri[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(uri[i]);
    }
    return out;
}

bool EndsWithCaseInsensitive(std::string_view text, std::string_view suffix) {
    if (text.size() < suffix.size()) {
        return false;
    }
    const std::size_t offset = text.size() - suffix.size();
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        const unsigned char a = static_cast<unsigned char>(text[offset + i]);
        const unsigned char b = static_cast<unsigned char>(suffix[i]);
        const char la = (a >= 'A' && a <= 'Z') ? static_cast<char>(a - 'A' + 'a') : static_cast<char>(a);
        const char lb = (b >= 'A' && b <= 'Z') ? static_cast<char>(b - 'A' + 'a') : static_cast<char>(b);
        if (la != lb) {
            return false;
        }
    }
    return true;
}

bool StartsWithCaseInsensitive(std::string_view text, std::string_view prefix) {
    if (text.size() < prefix.size()) {
        return false;
    }
    for (std::size_t i = 0; i < prefix.size(); ++i) {
        const unsigned char a = static_cast<unsigned char>(text[i]);
        const unsigned char b = static_cast<unsigned char>(prefix[i]);
        const char la = (a >= 'A' && a <= 'Z') ? static_cast<char>(a - 'A' + 'a') : static_cast<char>(a);
        const char lb = (b >= 'A' && b <= 'Z') ? static_cast<char>(b - 'A' + 'a') : static_cast<char>(b);
        if (la != lb) {
            return false;
        }
    }
    return true;
}

struct DependencyAuditState {
    std::filesystem::path fallback_root_dir;
    std::vector<std::string> active_stack;
    std::map<std::string, ReferencedSceneProvenance> scenes_by_label;
    std::map<std::string, ReferencedResourceProvenance> resources_by_label;
    std::unordered_set<std::string> scanned_resource_keys;
    SceneBundleProgressCallback progress_callback;
    SceneBundleCancelCheck is_cancelled;
    std::uint64_t hashed_items{0};
};

bool AuditSceneOrResourceRecursive(
        const std::string& raw_path,
        const std::filesystem::path& referrer_dir,
        const std::string& declared_type,
        bool is_scene,
        DependencyAuditState& state,
        ReadOnlySceneExportErrorCode* out_error_code,
        std::string* out_error,
        std::string* out_offending_path,
        bool* out_offending_is_scene);

bool RecordExternalResourceAndCompanions(
        const std::filesystem::path& fs_path,
        const std::string& label,
        const std::string& resource_type,
        DependencyAuditState& state,
        ReadOnlySceneExportErrorCode* out_error_code,
        std::string* out_error,
        std::string* out_offending_path,
        bool* out_offending_is_scene) {
    if (state.is_cancelled && state.is_cancelled()) {
        if (out_error_code) *out_error_code = ReadOnlySceneExportErrorCode::Cancelled;
        if (out_error) *out_error = "Dependency audit cancelled.";
        return false;
    }

    std::error_code ec;
    const std::filesystem::path canon_path = std::filesystem::weakly_canonical(fs_path, ec);
    const std::string key = ec ? fs_path.lexically_normal().string() : canon_path.string();
    ec.clear();

    if (!std::filesystem::is_regular_file(fs_path, ec) || ec) {
        if (out_error_code) *out_error_code = ReadOnlySceneExportErrorCode::MissingDependency;
        if (out_error) {
            *out_error = "Missing required external resource '" + label + "'.";
        }
        if (out_offending_path) *out_offending_path = label;
        if (out_offending_is_scene) *out_offending_is_scene = false;
        return false;
    }

    if (state.scanned_resource_keys.contains(key)) {
        return true;
    }

    std::string digest_hex;
    std::string sha_err;
    if (!Sha256FileHex(fs_path, &digest_hex, &sha_err)) {
        if (out_error_code) *out_error_code = ReadOnlySceneExportErrorCode::IoError;
        if (out_error) *out_error = sha_err;
        if (out_offending_path) *out_offending_path = label;
        if (out_offending_is_scene) *out_offending_is_scene = false;
        return false;
    }
    ++state.hashed_items;
    if (state.progress_callback) {
        state.progress_callback(SceneBundleProgressInfo{"hash_dependencies", state.hashed_items, 0, label});
    }
    const std::uint64_t file_bytes = static_cast<std::uint64_t>(std::filesystem::file_size(fs_path, ec));
    if (ec) {
        if (out_error_code) *out_error_code = ReadOnlySceneExportErrorCode::IoError;
        if (out_error) *out_error = "Failed to stat external resource '" + label + "': " + ec.message();
        if (out_offending_path) *out_offending_path = label;
        if (out_offending_is_scene) *out_offending_is_scene = false;
        return false;
    }

    ReferencedResourceProvenance rec;
    rec.path = label;
    rec.sha256 = digest_hex;
    rec.type = resource_type.empty() ? "Resource" : resource_type;
    rec.bytes = file_bytes;
    state.resources_by_label.emplace(label, std::move(rec));
    state.scanned_resource_keys.insert(key);

    const std::filesystem::path parent_dir = fs_path.parent_path();

    // 1. Gobot .jres resources are JSON documents that may themselves declare __EXT_RESOURCES__.
    if (EndsWithCaseInsensitive(fs_path.string(), ".jres")) {
        return AuditSceneOrResourceRecursive(
                fs_path.string(),
                parent_dir,
                resource_type,
                /*is_scene=*/false,
                state,
                out_error_code,
                out_error,
                out_offending_path,
                out_offending_is_scene);
    }

    // 2. Wavefront .obj meshes may reference companion .mtl files (which in turn reference textures).
    if (EndsWithCaseInsensitive(fs_path.string(), ".obj")) {
        std::ifstream ifs(fs_path);
        std::string line;
        while (std::getline(ifs, line)) {
            const std::string trimmed = TrimAsciiWhitespace(line);
            if (!StartsWithCaseInsensitive(trimmed, "mtllib")) {
                continue;
            }
            if (trimmed.size() <= 6 || std::isspace(static_cast<unsigned char>(trimmed[6])) == 0) {
                continue;
            }
            const std::string rest = TrimAsciiWhitespace(std::string_view(trimmed).substr(6));
            if (rest.empty()) {
                continue;
            }
            // Handle either a single filename (possibly with spaces) or whitespace-separated list.
            std::vector<std::string> candidates;
            const std::filesystem::path single_path = ResolveFilesystemPath(rest, parent_dir);
            if (std::filesystem::is_regular_file(single_path, ec) && !ec) {
                candidates.push_back(rest);
            } else {
                ec.clear();
                std::istringstream iss(rest);
                std::string token;
                while (iss >> token) {
                    candidates.push_back(token);
                }
            }
            for (const std::string& mtl_ref : candidates) {
                const std::filesystem::path mtl_fs = ResolveFilesystemPath(mtl_ref, parent_dir);
                ec.clear();
                if (!std::filesystem::is_regular_file(mtl_fs, ec) || ec) {
                    continue; // Optional CAD/collision OBJ without .mtl sidecar on disk.
                }
                const std::string mtl_label = NormalizeSourceSceneLabel(mtl_fs.string(), state.fallback_root_dir);
                if (!RecordExternalResourceAndCompanions(
                            mtl_fs, mtl_label, "obj_mtl", state,
                            out_error_code, out_error, out_offending_path, out_offending_is_scene)) {
                    return false;
                }
            }
        }
        return true;
    }

    // 3. Wavefront .mtl files may reference texture maps.
    if (EndsWithCaseInsensitive(fs_path.string(), ".mtl")) {
        static const std::unordered_set<std::string> kMtlTextureDirectives = {
                "map_kd", "map_ka", "map_ks", "map_ns", "map_d", "map_bump", "bump", "disp",
                "decal", "norm", "refl", "map_pr", "map_pm", "map_ps", "map_ke", "map_ao",
        };
        std::ifstream ifs(fs_path);
        std::string line;
        while (std::getline(ifs, line)) {
            const std::string trimmed = TrimAsciiWhitespace(line);
            if (trimmed.empty() || trimmed[0] == '#') {
                continue;
            }
            std::istringstream iss(trimmed);
            std::string directive;
            iss >> directive;
            std::string lower_dir = directive;
            std::transform(lower_dir.begin(), lower_dir.end(), lower_dir.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (!kMtlTextureDirectives.contains(lower_dir)) {
                continue;
            }
            // Collect tokens; the texture path is the trailing non-option token(s).
            std::string rest;
            std::getline(iss, rest);
            rest = TrimAsciiWhitespace(rest);
            if (rest.empty()) {
                continue;
            }
            std::string tex_ref;
            {
                std::istringstream tok_ss(rest);
                std::vector<std::string> tokens;
                std::string t;
                while (tok_ss >> t) {
                    tokens.push_back(t);
                }
                if (!tokens.empty()) {
                    tex_ref = tokens.back();
                }
            }
            if (tex_ref.empty()) {
                continue;
            }
            const std::filesystem::path tex_fs = ResolveFilesystemPath(tex_ref, parent_dir);
            ec.clear();
            if (!std::filesystem::is_regular_file(tex_fs, ec) || ec) {
                continue;
            }
            const std::string tex_label = NormalizeSourceSceneLabel(tex_fs.string(), state.fallback_root_dir);
            if (!RecordExternalResourceAndCompanions(
                        tex_fs, tex_label, "mtl_texture", state,
                        out_error_code, out_error, out_offending_path, out_offending_is_scene)) {
                return false;
            }
        }
        return true;
    }

    // 4. glTF 2.0 JSON files may reference external buffers (.bin) and images (.png/.jpg/...).
    if (EndsWithCaseInsensitive(fs_path.string(), ".gltf")) {
        std::ifstream ifs(fs_path);
        Json gltf_doc;
        try {
            ifs >> gltf_doc;
        } catch (const std::exception&) {
            return true; // Let mesh loader emit parse error if truly malformed.
        }
        auto scan_uri_array = [&](const char* key_name, const char* dep_kind) -> bool {
            if (!gltf_doc.is_object() || !gltf_doc.contains(key_name) || !gltf_doc[key_name].is_array()) {
                return true;
            }
            for (const auto& item : gltf_doc[key_name]) {
                if (!item.is_object() || !item.contains("uri") || !item["uri"].is_string()) {
                    continue;
                }
                const std::string raw_uri = item["uri"].get<std::string>();
                if (raw_uri.empty() || StartsWithCaseInsensitive(raw_uri, "data:")) {
                    continue;
                }
                const std::string decoded_uri = DecodeUriPercentEncoding(raw_uri);
                const std::filesystem::path dep_fs = ResolveFilesystemPath(decoded_uri, parent_dir);
                const std::string dep_label = NormalizeSourceSceneLabel(dep_fs.string(), state.fallback_root_dir);
                if (!RecordExternalResourceAndCompanions(
                            dep_fs, dep_label, dep_kind, state,
                            out_error_code, out_error, out_offending_path, out_offending_is_scene)) {
                    return false;
                }
            }
            return true;
        };
        if (!scan_uri_array("buffers", "gltf_buffer")) {
            return false;
        }
        if (!scan_uri_array("images", "gltf_image")) {
            return false;
        }
    }

    return true;
}

bool AuditSceneOrResourceRecursive(
        const std::string& raw_path,
        const std::filesystem::path& referrer_dir,
        const std::string& declared_type,
        bool is_scene,
        DependencyAuditState& state,
        ReadOnlySceneExportErrorCode* out_error_code,
        std::string* out_error,
        std::string* out_offending_path,
        bool* out_offending_is_scene) {
    (void)declared_type;
    if (state.is_cancelled && state.is_cancelled()) {
        if (out_error_code) *out_error_code = ReadOnlySceneExportErrorCode::Cancelled;
        if (out_error) *out_error = "Dependency audit cancelled.";
        return false;
    }
    const std::filesystem::path fs_path = ResolveFilesystemPath(raw_path, referrer_dir);
    std::error_code ec;
    const std::filesystem::path canonical_key_path = std::filesystem::weakly_canonical(fs_path, ec);
    const std::string key = ec ? fs_path.lexically_normal().string() : canonical_key_path.string();
    const std::string label = NormalizeSourceSceneLabel(raw_path, state.fallback_root_dir);

    if (std::find(state.active_stack.begin(), state.active_stack.end(), key) != state.active_stack.end()) {
        if (out_error_code) *out_error_code = ReadOnlySceneExportErrorCode::CyclicDependency;
        if (out_error) {
            *out_error = std::string(is_scene ? "Cyclic scene dependency detected involving '"
                                              : "Cyclic resource dependency detected involving '") +
                         label + "'.";
        }
        if (out_offending_path) *out_offending_path = label;
        if (out_offending_is_scene) *out_offending_is_scene = is_scene;
        return false;
    }

    ec.clear();
    if (!std::filesystem::is_regular_file(fs_path, ec) || ec) {
        if (out_error_code) *out_error_code = ReadOnlySceneExportErrorCode::MissingDependency;
        if (out_error) {
            *out_error = std::string(is_scene ? "Missing required scene file '"
                                              : "Missing required resource file '") +
                         label + "'.";
        }
        if (out_offending_path) *out_offending_path = label;
        if (out_offending_is_scene) *out_offending_is_scene = is_scene;
        return false;
    }

    if (is_scene && state.scenes_by_label.contains(label)) {
        return true;
    }

    std::string digest_hex;
    std::string sha_err;
    if (is_scene) {
        if (!Sha256FileHex(fs_path, &digest_hex, &sha_err)) {
            if (out_error_code) *out_error_code = ReadOnlySceneExportErrorCode::IoError;
            if (out_error) *out_error = sha_err;
            if (out_offending_path) *out_offending_path = label;
            if (out_offending_is_scene) *out_offending_is_scene = true;
            return false;
        }
        ++state.hashed_items;
        if (state.progress_callback) {
            state.progress_callback(SceneBundleProgressInfo{"hash_dependencies", state.hashed_items, 0, label});
        }
    }

    std::ifstream ifs(fs_path);
    if (!ifs.is_open()) {
        if (out_error_code) *out_error_code = ReadOnlySceneExportErrorCode::IoError;
        if (out_error) *out_error = "Failed to open file '" + label + "'.";
        if (out_offending_path) *out_offending_path = label;
        if (out_offending_is_scene) *out_offending_is_scene = is_scene;
        return false;
    }
    Json doc;
    try {
        ifs >> doc;
    } catch (const std::exception& e) {
        if (out_error_code) *out_error_code = ReadOnlySceneExportErrorCode::SceneLoadFailed;
        if (out_error) *out_error = "Failed to parse JSON document '" + label + "': " + e.what();
        if (out_offending_path) *out_offending_path = label;
        if (out_offending_is_scene) *out_offending_is_scene = is_scene;
        return false;
    }

    if (is_scene) {
        state.scenes_by_label.emplace(label, ReferencedSceneProvenance{label, digest_hex});
    }
    state.active_stack.push_back(key);

    const std::filesystem::path doc_dir = fs_path.parent_path();
    if (doc.is_object() && doc.contains("__EXT_RESOURCES__") && doc["__EXT_RESOURCES__"].is_array()) {
        for (const auto& entry : doc["__EXT_RESOURCES__"]) {
            if (!entry.is_object() || !entry.contains("__PATH__") || !entry["__PATH__"].is_string()) {
                continue;
            }
            const std::string dep_path = entry["__PATH__"].get<std::string>();
            if (dep_path.empty()) {
                continue;
            }
            const std::string dep_type = entry.contains("__TYPE__") && entry["__TYPE__"].is_string()
                                                 ? entry["__TYPE__"].get<std::string>()
                                                 : std::string{};
            const std::filesystem::path dep_fs = ResolveFilesystemPath(dep_path, doc_dir);
            const std::string dep_label = NormalizeSourceSceneLabel(
                    dep_path.rfind("res://", 0) == 0 ? dep_path : dep_fs.string(),
                    state.fallback_root_dir);
            ec.clear();
            if (!std::filesystem::is_regular_file(dep_fs, ec) || ec) {
                state.active_stack.pop_back();
                if (out_error_code) *out_error_code = ReadOnlySceneExportErrorCode::MissingDependency;
                if (out_error) {
                    *out_error = "Scene '" + label + "' references missing external resource '" +
                                 dep_label + "'.";
                }
                if (out_offending_path) *out_offending_path = dep_label;
                if (out_offending_is_scene) {
                    *out_offending_is_scene = (dep_type == "PackedScene" || EndsWithCaseInsensitive(dep_path, ".jscn"));
                }
                return false;
            }
            if (dep_type == "PackedScene" || EndsWithCaseInsensitive(dep_path, ".jscn")) {
                if (!AuditSceneOrResourceRecursive(
                            dep_path, doc_dir, dep_type, /*is_scene=*/true, state,
                            out_error_code, out_error, out_offending_path, out_offending_is_scene)) {
                    state.active_stack.pop_back();
                    return false;
                }
            } else {
                if (!RecordExternalResourceAndCompanions(
                            dep_fs, dep_label, dep_type, state,
                            out_error_code, out_error, out_offending_path, out_offending_is_scene)) {
                    state.active_stack.pop_back();
                    return false;
                }
            }
        }
    }

    state.active_stack.pop_back();
    return true;
}

// Mirrors PhysicsSceneCompiler::ResolveNodeLocalTransformForCompile so Camera3D poses
// are always extracted in assembly pose (immune to Motion-mode preview deltas).
Affine3 ResolveAssemblyLocalTransform(const Node3D* node) {
    if (node == nullptr) {
        return Affine3::Identity();
    }
    if (const auto* parent_joint = Object::PointerCastTo<Joint3D>(node->GetParent());
        parent_joint != nullptr && parent_joint->IsMotionModeEnabled()) {
        Affine3 assembly_local = Affine3::Identity();
        if (parent_joint->GetAssemblyChildTransform(node, &assembly_local)) {
            return assembly_local;
        }
    }
    return node->GetTransform();
}

std::string ScopeIdentifier(const std::string& scope_prefix, const std::string& identifier) {
    if (scope_prefix.empty() || identifier.empty()) {
        return identifier;
    }
    return scope_prefix + identifier;
}

EntityIdentityDescriptor BuildIdentity(const Node* node,
                                       const Node* scene_root,
                                       const std::string& scoped_name,
                                       const std::string& canonical_path,
                                       std::uint64_t fallback_stable_id) {
    EntityIdentityDescriptor id;
    id.name = scoped_name;
    if (node != nullptr) {
        const std::string rooted_path = CanonicalScenePath(node, scene_root);
        id.scene_path = !rooted_path.empty() ? rooted_path : canonical_path;
        const ResolvedStableIdentity resolved = ResolveNodeStableIdentity(node, scene_root);
        id.stable_id = resolved.stable_id;
        id.stable_key = resolved.stable_key;
        id.stable_id_source = resolved.source;
        id.semantic_label = node->GetSemanticLabel();
        id.persistent_groups = node->GetPersistentGroups();
        std::sort(id.persistent_groups.begin(), id.persistent_groups.end());
    } else {
        id.scene_path = canonical_path;
        id.stable_id = fallback_stable_id != 0 ? fallback_stable_id : HashStableIdentityFnv1a64(canonical_path);
        id.stable_key = canonical_path;
        id.stable_id_source = StableIdentitySource::PathFallback;
    }
    return id;
}

struct CameraCollectionContext {
    const Node* scene_root{nullptr};
    std::vector<CameraDescriptor>* cameras{nullptr};
    std::string* error{nullptr};
    bool ok{true};
};

void CollectCamerasRecursive(const Node* node,
                             const Affine3& parent_global_transform,
                             const std::string& current_robot_name,
                             const std::string& current_link_name,
                             const std::optional<Affine3>& current_link_world_transform,
                             const std::string& scope_prefix,
                             const Joint3D* parent_joint_node,
                             CameraCollectionContext* ctx) {
    if (node == nullptr || !ctx->ok) {
        return;
    }

    const Node3D* node_3d = Object::PointerCastTo<Node3D>(node);
    const Affine3 local_transform = CanonicalizeNearUnitRigidTransform(ResolveAssemblyLocalTransform(node_3d));
    const Affine3 raw_global_transform =
            node_3d != nullptr ? parent_global_transform * local_transform : parent_global_transform;
    const Affine3 global_transform = CanonicalizeNearUnitRigidTransform(raw_global_transform);

    std::string robot_name = current_robot_name;
    std::string link_name = current_link_name;
    std::optional<Affine3> link_world_tf = current_link_world_transform;
    std::string next_scope = scope_prefix;
    const Joint3D* next_parent_joint = nullptr;

    if (const auto* rigid_body = Object::PointerCastTo<RigidBody3D>(node)) {
        robot_name = rigid_body->GetName();
        link_name = rigid_body->GetName();
        link_world_tf = global_transform;
        next_scope.clear();
    } else if (const auto* robot = Object::PointerCastTo<Robot3D>(node)) {
        if (!robot_name.empty() && robot->IsMountedSubRobot() && parent_joint_node != nullptr) {
            // Mounted sub-robot shares parent robot ownership and prefixes link names with mount joint name.
            const std::string mount_joint_scoped = ScopeIdentifier(scope_prefix, parent_joint_node->GetName());
            next_scope = mount_joint_scoped + "/";
        } else {
            robot_name = robot->GetName();
            link_name.clear();
            link_world_tf.reset();
            next_scope.clear();
        }
    } else if (const auto* link = Object::PointerCastTo<Link3D>(node)) {
        if (!robot_name.empty()) {
            link_name = ScopeIdentifier(scope_prefix, link->GetName());
            link_world_tf = global_transform;
        }
    } else if (const auto* joint = Object::PointerCastTo<Joint3D>(node)) {
        next_parent_joint = joint;
    } else if (const auto* camera = Object::PointerCastTo<Camera3D>(node)) {
        // Validate authored camera calibration fail-closed (do not rely on silent clamps).
        const int w = camera->GetImageWidth();
        const int h = camera->GetImageHeight();
        const double z_near = static_cast<double>(camera->GetNear());
        const double z_far = static_cast<double>(camera->GetFar());
        const double stereo_baseline = static_cast<double>(camera->GetStereoBaseline());
        if (w <= 0 || h <= 0) {
            ctx->ok = false;
            *ctx->error = "Camera3D '" + CanonicalScenePath(camera, ctx->scene_root) +
                          "' has non-positive resolution (" + std::to_string(w) + "x" + std::to_string(h) + ").";
            return;
        }
        if (!std::isfinite(z_near) || !std::isfinite(z_far) || z_near <= 0.0 || z_far <= z_near) {
            ctx->ok = false;
            *ctx->error = "Camera3D '" + CanonicalScenePath(camera, ctx->scene_root) +
                          "' has invalid clip planes (near=" + std::to_string(z_near) +
                          ", far=" + std::to_string(z_far) + ").";
            return;
        }
        if (!std::isfinite(stereo_baseline) || stereo_baseline < 0.0) {
            ctx->ok = false;
            *ctx->error = "Camera3D '" + CanonicalScenePath(camera, ctx->scene_root) +
                          "' has invalid stereo_baseline (" + std::to_string(stereo_baseline) + ").";
            return;
        }
        if (camera->GetIntrinsicsMode() == CameraIntrinsicsMode::Pinhole) {
            const double fx = static_cast<double>(camera->GetFx());
            const double fy = static_cast<double>(camera->GetFy());
            const double cx = static_cast<double>(camera->GetCx());
            const double cy = static_cast<double>(camera->GetCy());
            if (!std::isfinite(fx) || fx <= 0.0 || !std::isfinite(fy) || fy <= 0.0 ||
                !std::isfinite(cx) || !std::isfinite(cy)) {
                ctx->ok = false;
                *ctx->error = "Camera3D '" + CanonicalScenePath(camera, ctx->scene_root) +
                              "' has invalid pinhole intrinsics (fx, fy must be finite > 0; cx, cy finite).";
                return;
            }
        } else {
            const double fovy = static_cast<double>(camera->GetFovy());
            if (!std::isfinite(fovy) || fovy <= 0.0 || fovy >= 180.0) {
                ctx->ok = false;
                *ctx->error = "Camera3D '" + CanonicalScenePath(camera, ctx->scene_root) +
                              "' has invalid vertical field of view (" + std::to_string(fovy) + " deg).";
                return;
            }
        }

        CameraDescriptor desc;
        const std::string cam_path = CanonicalScenePath(camera, ctx->scene_root);
        const std::string cam_scoped_name = ScopeIdentifier(scope_prefix, camera->GetName());
        desc.identity = BuildIdentity(camera, ctx->scene_root, cam_scoped_name, cam_path, 0);
        desc.frame_id = camera->GetFrameId();
        desc.parent_robot_name = robot_name;
        desc.parent_link_name = link_name;

        std::string pose_err;
        if (!AffineToPoseDescriptor(global_transform, &desc.world_pose, &pose_err)) {
            ctx->ok = false;
            *ctx->error = "Camera3D '" + cam_path + "' has invalid world transform: " + pose_err;
            return;
        }
        if (link_world_tf.has_value()) {
            const Affine3 cam_in_link = link_world_tf->inverse() * global_transform;
            PoseDescriptor local_pose;
            if (!AffineToPoseDescriptor(cam_in_link, &local_pose, &pose_err)) {
                ctx->ok = false;
                *ctx->error = "Camera3D '" + cam_path + "' has invalid parent-link local transform: " + pose_err;
                return;
            }
            desc.local_pose_in_parent_link = local_pose;
        }

        const CameraIntrinsics intr = camera->ComputeIntrinsics();
        if (!intr.IsValid()) {
            ctx->ok = false;
            *ctx->error = "Camera3D '" + cam_path + "' produced invalid CameraIntrinsics.";
            return;
        }
        desc.intrinsics.width = intr.width;
        desc.intrinsics.height = intr.height;
        desc.intrinsics.fx = intr.fx;
        desc.intrinsics.fy = intr.fy;
        desc.intrinsics.cx = intr.cx;
        desc.intrinsics.cy = intr.cy;
        desc.intrinsics.z_near = intr.z_near;
        desc.intrinsics.z_far = intr.z_far;
        desc.intrinsics.fov_y_deg = intr.fov_y_deg;
        desc.intrinsics.optical_frame = OpticalFrameToLowerString(intr.optical_frame);
        desc.intrinsics.intrinsics_mode = IntrinsicsModeToLowerString(camera->GetIntrinsicsMode());

        const Matrix4d world_from_optical_raw = global_transform.matrix().cast<double>();
        if (!ValidateMatrix4dRigid(world_from_optical_raw, &pose_err)) {
            ctx->ok = false;
            *ctx->error = "Camera3D '" + cam_path + "' optical transform failed SO(3) check: " + pose_err;
            return;
        }
        const CameraExtrinsics extr = CameraExtrinsics::FromWorldOpticalTransform(
                world_from_optical_raw, camera->GetOpticalFrame());
        if (!extr.IsValid()) {
            ctx->ok = false;
            *ctx->error = "Camera3D '" + cam_path + "' produced invalid CameraExtrinsics.";
            return;
        }
        desc.extrinsics.optical_frame = OpticalFrameToLowerString(extr.optical_frame);
        desc.extrinsics.world_position_m = {
                extr.world_position.x(), extr.world_position.y(), extr.world_position.z()};
        desc.extrinsics.world_from_camera_gl = Matrix4dToRowMajor(extr.world_from_camera_gl);
        desc.extrinsics.world_from_optical = Matrix4dToRowMajor(extr.world_from_optical);
        desc.extrinsics.world_from_opencv = Matrix4dToRowMajor(extr.world_from_opencv);
        desc.stereo_baseline_m = stereo_baseline;

        ctx->cameras->push_back(std::move(desc));
    }

    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        CollectCamerasRecursive(node->GetChild(static_cast<int>(i)),
                                global_transform,
                                robot_name,
                                link_name,
                                link_world_tf,
                                next_scope,
                                next_parent_joint,
                                ctx);
        if (!ctx->ok) {
            return;
        }
    }
}

bool StageMeshAsset(const PhysicsShapeSnapshot& shape,
                    std::map<std::string, std::string>* staged_payloads,
                    std::string* out_relpath,
                    std::string* out_sha256,
                    std::string* out_error) {
    if (shape.vertices.empty() || shape.indices.empty() || (shape.indices.size() % 3u) != 0u) {
        if (out_error) {
            *out_error = "Mesh collision shape '" + shape.scene_path +
                         "' must have non-empty vertices and triangle indices (multiple of 3).";
        }
        return false;
    }
    Json vertices_json = Json::array();
    for (const Vector3& v : shape.vertices) {
        const double x = static_cast<double>(v.x());
        const double y = static_cast<double>(v.y());
        const double z = static_cast<double>(v.z());
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            if (out_error) {
                *out_error = "Mesh collision shape '" + shape.scene_path + "' contains non-finite vertex.";
            }
            return false;
        }
        vertices_json.push_back(Json::array({x, y, z}));
    }
    Json indices_json = Json::array();
    for (std::uint32_t idx : shape.indices) {
        if (idx >= shape.vertices.size()) {
            if (out_error) {
                *out_error = "Mesh collision shape '" + shape.scene_path + "' has out-of-range triangle index.";
            }
            return false;
        }
        indices_json.push_back(idx);
    }

    Json mesh_doc = {
            {"schema_version", 1},
            {"vertex_count", shape.vertices.size()},
            {"index_count", shape.indices.size()},
            {"vertices_m", std::move(vertices_json)},
            {"indices", std::move(indices_json)},
    };
    const std::string payload = mesh_doc.dump(2) + "\n";
    const std::string sha = Sha256Hex(payload);
    const std::string relpath = "assets/meshes/" + sha + ".json";
    if (staged_payloads != nullptr) {
        (*staged_payloads)[relpath] = payload;
    }
    if (out_relpath) *out_relpath = relpath;
    if (out_sha256) *out_sha256 = sha;
    return true;
}

bool ConvertCollisionShape(const PhysicsShapeSnapshot& src,
                           const std::optional<Affine3>& parent_link_world_tf,
                           const std::unordered_map<std::string, const Node*>& path_to_node,
                           const Node* scene_root,
                           bool stage_mesh_assets,
                           std::map<std::string, std::string>* staged_payloads,
                           CollisionShapeDescriptor* out_shape,
                           std::string* out_error) {
    CollisionShapeDescriptor dst;
    const auto it = path_to_node.find(src.scene_path);
    const Node* node = it != path_to_node.end() ? it->second : nullptr;
    dst.identity = BuildIdentity(node, scene_root, src.name, src.scene_path, src.stable_id);
    dst.type = ShapeTypeToString(src.type);
    if (dst.type == "unknown") {
        if (out_error) *out_error = "CollisionShape3D '" + src.scene_path + "' has unknown shape type.";
        return false;
    }
    dst.convex = src.convex;
    dst.disabled = src.disabled;

    std::string pose_err;
    if (!AffineToPoseDescriptor(src.global_transform, &dst.world_pose, &pose_err)) {
        if (out_error) *out_error = "CollisionShape3D '" + src.scene_path + "' invalid world_pose: " + pose_err;
        return false;
    }
    if (parent_link_world_tf.has_value()) {
        const Affine3 local_tf = parent_link_world_tf->inverse() * src.global_transform;
        if (!AffineToPoseDescriptor(local_tf, &dst.local_pose, &pose_err)) {
            if (out_error) *out_error = "CollisionShape3D '" + src.scene_path + "' invalid local_pose: " + pose_err;
            return false;
        }
    } else {
        dst.local_pose = dst.world_pose;
    }

    dst.box_size_m = {
            static_cast<double>(src.box_size.x()),
            static_cast<double>(src.box_size.y()),
            static_cast<double>(src.box_size.z())};
    dst.radius_m = static_cast<double>(src.radius);
    dst.height_m = static_cast<double>(src.height);
    dst.collision_layer = src.collision_layer;
    dst.collision_mask = src.collision_mask;
    dst.contact_offset_m = static_cast<double>(src.contact_offset);
    dst.rest_offset_m = static_cast<double>(src.rest_offset);
    dst.material = ConvertMaterial(src.material);

    if (!AllFinite(dst.box_size_m) || !std::isfinite(dst.radius_m) || !std::isfinite(dst.height_m) ||
        !std::isfinite(dst.contact_offset_m) || !std::isfinite(dst.rest_offset_m)) {
        if (out_error) *out_error = "CollisionShape3D '" + src.scene_path + "' contains non-finite dimensions.";
        return false;
    }
    if (src.type == PhysicsShapeType::Box &&
        (dst.box_size_m[0] <= 0.0 || dst.box_size_m[1] <= 0.0 || dst.box_size_m[2] <= 0.0)) {
        if (out_error) *out_error = "Box CollisionShape3D '" + src.scene_path + "' dimensions must be positive.";
        return false;
    }
    if ((src.type == PhysicsShapeType::Sphere || src.type == PhysicsShapeType::Cylinder ||
         src.type == PhysicsShapeType::Capsule) && dst.radius_m <= 0.0) {
        if (out_error) *out_error = "CollisionShape3D '" + src.scene_path + "' radius must be positive.";
        return false;
    }
    if ((src.type == PhysicsShapeType::Cylinder || src.type == PhysicsShapeType::Capsule) &&
        dst.height_m <= 0.0) {
        if (out_error) *out_error = "CollisionShape3D '" + src.scene_path + "' height must be positive.";
        return false;
    }
    if (src.type == PhysicsShapeType::Mesh) {
        dst.mesh_vertex_count = src.vertices.size();
        dst.mesh_index_count = src.indices.size();
        if (stage_mesh_assets) {
            if (!StageMeshAsset(src, staged_payloads, &dst.mesh_asset_relpath, &dst.mesh_asset_sha256, out_error)) {
                return false;
            }
        }
    }
    if (!ValidateMaterial(dst.material, &pose_err)) {
        if (out_error) *out_error = "CollisionShape3D '" + src.scene_path + "' invalid material: " + pose_err;
        return false;
    }
    *out_shape = std::move(dst);
    return true;
}

Json PoseToJson(const PoseDescriptor& p) {
    return Json{
            {"position_m", p.position_m},
            {"quaternion_wxyz", p.quaternion_wxyz},
    };
}

Json IdentityToJson(const EntityIdentityDescriptor& id) {
    return Json{
            {"name", id.name},
            {"persistent_groups", id.persistent_groups},
            {"scene_path", id.scene_path},
            {"semantic_label", id.semantic_label},
            {"stable_id", id.stable_id},
            {"stable_id_source", ToString(id.stable_id_source)},
            {"stable_key", id.stable_key},
    };
}

Json MaterialToJson(const PhysicsMaterialDescriptor& m) {
    return Json{
            {"contact_compliance", m.contact_compliance},
            {"contact_damping", m.contact_damping},
            {"contact_friction_mode", m.contact_friction_mode},
            {"contact_impedance", m.contact_impedance},
            {"contact_priority", m.contact_priority},
            {"restitution", m.restitution},
            {"rolling_friction", m.rolling_friction},
            {"sliding_friction", m.sliding_friction},
            {"torsional_friction", m.torsional_friction},
    };
}

Json SensorDescriptorToJson(const SensorDescriptor& s) {
    Json sj = IdentityToJson(s.identity);
    sj["enabled"] = s.enabled;
    sj["has_noise_model"] = s.has_noise_model;
    sj["link_name"] = s.link_name;
    sj["local_pose"] = PoseToJson(s.local_pose);
    sj["noise_stddev"] = s.noise_stddev;
    sj["sensor_period_s"] = s.sensor_period_s;
    sj["type"] = s.type;
    sj["world_pose"] = PoseToJson(s.world_pose);
    if (!s.channel_names.empty()) {
        sj["channel_names"] = s.channel_names;
    }
    if (s.noise_model.has_value()) {
        const SensorNoiseModelDescriptor& nm = *s.noise_model;
        Json nmj = {
                {"bias_mean", nm.bias_mean},
                {"bias_stddev", nm.bias_stddev},
                {"clip_max", nm.clip_max.has_value() ? Json(*nm.clip_max) : Json(nullptr)},
                {"clip_min", nm.clip_min.has_value() ? Json(*nm.clip_min) : Json(nullptr)},
                {"quantization_step", nm.quantization_step},
                {"random_walk_stddev", nm.random_walk_stddev},
                {"seed_offset", nm.seed_offset},
                {"white_noise_stddev", nm.white_noise_stddev},
        };
        sj["noise_model"] = std::move(nmj);
    }
    if (s.contact.has_value()) {
        const ContactSensorDescriptor& c = *s.contact;
        sj["contact"] = {
                {"max_threshold_n", c.max_threshold_n},
                {"min_threshold_n", c.min_threshold_n},
                {"radius_m", c.radius_m},
        };
    }
    if (s.raycast.has_value()) {
        const RaycastSensorDescriptor& rc = *s.raycast;
        sj["raycast"] = {
                {"grid_resolution_m", rc.grid_resolution_m},
                {"grid_size_m", rc.grid_size_m},
                {"max_distance_m", rc.max_distance_m},
                {"pattern_mode", rc.pattern_mode},
                {"ray_alignment", rc.ray_alignment},
                {"ray_direction", rc.ray_direction},
                {"ray_direction_world_space", rc.ray_direction_world_space},
                {"reduction_mode", rc.reduction_mode},
                {"sample_offsets_m", rc.sample_offsets_m},
        };
    }
    return sj;
}

Json CollisionShapeToJson(const CollisionShapeDescriptor& s) {
    Json j = IdentityToJson(s.identity);
    j["box_size_m"] = s.box_size_m;
    j["collision_layer"] = s.collision_layer;
    j["collision_mask"] = s.collision_mask;
    j["contact_offset_m"] = s.contact_offset_m;
    j["convex"] = s.convex;
    j["disabled"] = s.disabled;
    j["height_m"] = s.height_m;
    j["local_pose"] = PoseToJson(s.local_pose);
    j["material"] = MaterialToJson(s.material);
    j["mesh_asset_relpath"] = s.mesh_asset_relpath;
    j["mesh_asset_sha256"] = s.mesh_asset_sha256;
    j["mesh_index_count"] = s.mesh_index_count;
    j["mesh_vertex_count"] = s.mesh_vertex_count;
    j["radius_m"] = s.radius_m;
    j["rest_offset_m"] = s.rest_offset_m;
    j["type"] = s.type;
    j["world_pose"] = PoseToJson(s.world_pose);
    return j;
}

bool WriteTextFileStrict(const std::filesystem::path& path,
                         std::string_view content,
                         std::string* out_error) {
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            if (out_error) {
                *out_error = "Failed to create directory '" + path.parent_path().string() +
                             "': " + ec.message();
            }
            return false;
        }
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        if (out_error) *out_error = "Failed to open output file '" + path.string() + "' for writing.";
        return false;
    }
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    ofs.flush();
    if (!ofs.good()) {
        if (out_error) *out_error = "Failed writing output file '" + path.string() + "'.";
        return false;
    }
    return true;
}

const CollisionShapeDescriptor* FindCollisionShapeInLink(const LinkDescriptor* link,
                                                         const std::string& shape_name,
                                                         const std::string& shape_path,
                                                         std::uint64_t shape_stable_id) {
    if (link == nullptr) {
        return nullptr;
    }
    if (shape_stable_id != 0) {
        for (const CollisionShapeDescriptor& s : link->collision_shapes) {
            if (s.identity.stable_id == shape_stable_id) {
                return &s;
            }
        }
    }
    if (!shape_path.empty()) {
        for (const CollisionShapeDescriptor& s : link->collision_shapes) {
            if (s.identity.scene_path == shape_path) {
                return &s;
            }
        }
        // Fallback suffix match when PhysicsSceneCompiler recorded a full scene-tree path
        // while the descriptor normalized relative to scene_root.
        for (const CollisionShapeDescriptor& s : link->collision_shapes) {
            if (!s.identity.scene_path.empty() &&
                shape_path.size() >= s.identity.scene_path.size() &&
                shape_path.compare(shape_path.size() - s.identity.scene_path.size(),
                                   s.identity.scene_path.size(),
                                   s.identity.scene_path) == 0 &&
                (shape_path.size() == s.identity.scene_path.size() ||
                 shape_path[shape_path.size() - s.identity.scene_path.size() - 1] == '/')) {
                return &s;
            }
        }
    }
    if (!shape_name.empty()) {
        for (const CollisionShapeDescriptor& s : link->collision_shapes) {
            if (s.identity.name == shape_name) {
                return &s;
            }
        }
    }
    return nullptr;
}

std::vector<InitialSelfContactJointInfo> CollectRelevantJointsForLinkPair(
        const RobotDescriptor& robot,
        const std::string& link_a,
        const std::string& link_b) {
    std::unordered_map<std::string, std::vector<const JointDescriptor*>> parent_joints_by_child;
    for (const JointDescriptor& j : robot.joints) {
        if (!j.child_link.empty()) {
            parent_joints_by_child[j.child_link].push_back(&j);
        }
    }

    auto collect_chain_to_root = [&](const std::string& start_link) {
        std::vector<std::pair<std::string, std::vector<const JointDescriptor*>>> chain;
        std::unordered_set<std::string> visited;
        std::string cursor = start_link;
        while (!cursor.empty() && visited.insert(cursor).second) {
            const auto it = parent_joints_by_child.find(cursor);
            if (it == parent_joints_by_child.end() || it->second.empty()) {
                chain.push_back({cursor, {}});
                break;
            }
            chain.push_back({cursor, it->second});
            const std::string next_parent = it->second.front()->parent_link;
            if (next_parent.empty() || next_parent == cursor) {
                break;
            }
            cursor = next_parent;
        }
        return chain;
    };

    const auto chain_a = collect_chain_to_root(link_a);
    const auto chain_b = collect_chain_to_root(link_b);

    std::unordered_map<std::string, std::size_t> index_in_a;
    for (std::size_t i = 0; i < chain_a.size(); ++i) {
        index_in_a.emplace(chain_a[i].first, i);
    }

    std::size_t lca_a = chain_a.size();
    std::size_t lca_b = chain_b.size();
    for (std::size_t j = 0; j < chain_b.size(); ++j) {
        if (const auto it = index_in_a.find(chain_b[j].first); it != index_in_a.end()) {
            lca_a = it->second;
            lca_b = j;
            break;
        }
    }

    std::vector<InitialSelfContactJointInfo> relevant;
    std::unordered_set<std::string> seen_joints;
    auto push_joints = [&](const std::vector<const JointDescriptor*>& joints) {
        for (const JointDescriptor* j : joints) {
            if (j == nullptr || j->joint_type == "fixed") {
                continue;
            }
            if (!seen_joints.insert(j->identity.name).second) {
                continue;
            }
            InitialSelfContactJointInfo info;
            info.joint_name = j->identity.name;
            info.stable_id = j->identity.stable_id;
            info.stable_key = j->identity.stable_key;
            info.scene_path = j->identity.scene_path;
            info.joint_type = j->joint_type;
            info.initial_position = j->state_separation.initial_position;
            info.reference_position = j->state_separation.reference_position;
            relevant.push_back(std::move(info));
        }
    };

    for (std::size_t i = 0; i < lca_a; ++i) {
        push_joints(chain_a[i].second);
    }
    for (std::size_t j = lca_b; j > 0; --j) {
        push_joints(chain_b[j - 1].second);
    }
    return relevant;
}

std::string FormatInitialSelfContactDiagnosticMessage(const InitialSelfContactPair& pair,
                                                      double threshold_m) {
    std::ostringstream oss;
    oss << std::fixed;
    oss << "Initial self-contact in robot '" << pair.robot_name << "': "
        << pair.link_a_name << "/" << pair.shape_a_name << " <-> "
        << pair.link_b_name << "/" << pair.shape_b_name
        << " (max penetration " << std::setprecision(2) << (pair.max_penetration_m * 1000.0)
        << " mm > " << std::setprecision(2) << (threshold_m * 1000.0) << " mm, "
        << pair.contact_point_count << " contact point(s) at ["
        << std::setprecision(4) << pair.contact_position_m[0] << ", "
        << pair.contact_position_m[1] << ", " << pair.contact_position_m[2] << "] m)";
    if (!pair.relevant_joints.empty()) {
        oss << "; relevant initial joints: ";
        for (std::size_t i = 0; i < pair.relevant_joints.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << pair.relevant_joints[i].joint_name << "="
                << std::setprecision(4) << pair.relevant_joints[i].initial_position;
        }
    }
    return oss.str();
}

void RunInitialSelfContactPreflight(const PhysicsSceneSnapshot& snapshot,
                                    const PhysicsWorldSettings& effective_settings,
                                    const ReadOnlySceneDescriptor& desc,
                                    const ReadOnlySceneExportOptions& options,
                                    InitialSelfContactCheckReport* out_report,
                                    std::vector<PhysicsSceneCompileDiagnostic>* out_diagnostics,
                                    const Ref<PhysicsWorld>& prebuilt_world = {}) {
    InitialSelfContactCheckReport report;
    report.enabled = options.check_initial_self_contacts;
    report.penetration_threshold_m = options.initial_self_contact_penetration_threshold_m;

    if (!options.check_initial_self_contacts) {
        report.executed = false;
        report.status = "disabled";
        report.reason = "Initial self-contact preflight disabled by options.";
        *out_report = std::move(report);
        return;
    }

    report.backend = "mujoco_cpu";
    const PhysicsBackendInfo backend_info = PhysicsServer::GetBackendInfo(PhysicsBackendType::MuJoCoCpu);
    if (!backend_info.available) {
        report.executed = false;
        report.status = "skipped_backend_unavailable";
        report.reason = backend_info.status.empty()
                                ? "MuJoCo CPU backend is unavailable in this build."
                                : backend_info.status;
        *out_report = std::move(report);
        return;
    }

    std::unordered_map<std::string, const RobotDescriptor*> articulated_robots_by_name;
    for (const RobotDescriptor& r : desc.robots) {
        if (!r.standalone_rigid_body) {
            articulated_robots_by_name.emplace(r.identity.name, &r);
        }
    }
    report.checked_robot_count = articulated_robots_by_name.size();

    if (articulated_robots_by_name.empty()) {
        report.executed = true;
        report.status = "passed";
        report.reason = "Scene contains no articulated Robot3D instances.";
        *out_report = std::move(report);
        return;
    }

    // Evaluate t=0 forward kinematics + collision contacts with complete authored initial state
    // (MuJoCoPhysicsWorld::Build runs SyncStateToMuJoCo -> mj_forward without stepping time).
    // When export already compiled and evaluated an identical sleep-free MuJoCo world, reuse it
    // directly to avoid redundant mj_compile() and mj_forward() passes while keeping diagnostics
    // 100% identical.
    Ref<PhysicsWorld> world = prebuilt_world;
    if (!world.IsValid()) {
        // Preserve effective_settings.dynamic_attachment_pool (already validated against
        // scene-declared AttachmentPad3D nodes) while disabling sleep so MuJoCoBatch executes cleanly.
        PhysicsWorldSettings preflight_settings = effective_settings;
        preflight_settings.mujoco_solver.enable_sleep = false;

        world = PhysicsServer::CreateWorld(PhysicsBackendType::MuJoCoCpu, preflight_settings);
        if (!world.IsValid() || !world->Build(snapshot)) {
            report.executed = false;
            report.status = "error";
            report.reason = world.IsValid() && !world->GetLastError().empty()
                                    ? world->GetLastError()
                                    : "Failed to initialize MuJoCo CPU physics world for t=0 preflight.";
            if (out_diagnostics != nullptr) {
                out_diagnostics->push_back({
                        options.fail_on_initial_self_contact ? PhysicsSceneCompileSeverity::Error
                                                             : PhysicsSceneCompileSeverity::Warning,
                        {},
                        "Initial self-contact preflight could not execute: " + report.reason});
            }
            *out_report = std::move(report);
            return;
        }
    }

    report.executed = true;

    // Build per-robot link lookup tables for resolving stable IDs and canonical scene paths.
    std::unordered_map<std::string, std::unordered_map<std::string, const LinkDescriptor*>> links_by_robot;
    for (const auto& [rname, rdesc] : articulated_robots_by_name) {
        auto& lmap = links_by_robot[rname];
        for (const LinkDescriptor& l : rdesc->links) {
            lmap.emplace(l.identity.name, &l);
        }
    }

    using PairKey = std::tuple<std::string, std::string, std::string>;
    std::map<PairKey, InitialSelfContactPair> aggregated_pairs;

    const PhysicsSceneState& scene_state = world->GetSceneState();
    for (const PhysicsContactState& c : scene_state.contacts) {
        // Strictly robot internal self-contacts only: ignore environment, terrain, loose shapes,
        // carton-table support contacts, standalone RigidBody3D contacts, and cross-robot contacts.
        if (c.robot_name.empty() || c.robot_name != c.other_robot_name) {
            continue;
        }
        const auto r_it = articulated_robots_by_name.find(c.robot_name);
        if (r_it == articulated_robots_by_name.end()) {
            continue;
        }
        const RobotDescriptor* robot_desc = r_it->second;
        const double penetration_m = -static_cast<double>(c.distance);
        if (!std::isfinite(penetration_m) || penetration_m <= options.initial_self_contact_penetration_threshold_m) {
            continue;
        }

        const auto& lmap = links_by_robot[c.robot_name];
        const auto la_it = lmap.find(c.link_name);
        const auto lb_it = lmap.find(c.other_link_name);
        const LinkDescriptor* link_a = la_it != lmap.end() ? la_it->second : nullptr;
        const LinkDescriptor* link_b = lb_it != lmap.end() ? lb_it->second : nullptr;
        const CollisionShapeDescriptor* shape_a =
                FindCollisionShapeInLink(link_a, c.shape_name, c.shape_path, c.shape_stable_id);
        const CollisionShapeDescriptor* shape_b =
                FindCollisionShapeInLink(link_b, c.other_shape_name, c.other_shape_path, c.other_shape_stable_id);

        const std::string key_a = shape_a != nullptr
                                          ? (c.link_name + "|" + shape_a->identity.stable_key)
                                          : (c.link_name + "|" + c.shape_path + "|" + c.shape_name + "|" +
                                             std::to_string(c.shape_stable_id));
        const std::string key_b = shape_b != nullptr
                                          ? (c.other_link_name + "|" + shape_b->identity.stable_key)
                                          : (c.other_link_name + "|" + c.other_shape_path + "|" + c.other_shape_name + "|" +
                                             std::to_string(c.other_shape_stable_id));
        // SyncContactsFromMuJoCo emits both (A, B) and (B, A) views for every internal robot mjContact;
        // retain strictly key_a < key_b so contact_point_count matches the exact MuJoCo contact count.
        if (!(key_a < key_b)) {
            continue;
        }

        const PairKey pair_key{c.robot_name, key_a, key_b};
        auto [pair_it, inserted] = aggregated_pairs.try_emplace(pair_key);
        InitialSelfContactPair& pair = pair_it->second;
        if (inserted) {
            pair.robot_name = robot_desc->identity.name;
            pair.robot_stable_id = robot_desc->identity.stable_id;
            pair.robot_stable_key = robot_desc->identity.stable_key;
            pair.robot_scene_path = robot_desc->identity.scene_path;

            pair.link_a_name = c.link_name;
            if (link_a != nullptr) {
                pair.link_a_stable_id = link_a->identity.stable_id;
                pair.link_a_stable_key = link_a->identity.stable_key;
                pair.link_a_scene_path = link_a->identity.scene_path;
            }
            pair.shape_a_name = shape_a != nullptr ? shape_a->identity.name : c.shape_name;
            pair.shape_a_stable_id = shape_a != nullptr ? shape_a->identity.stable_id : c.shape_stable_id;
            pair.shape_a_stable_key = shape_a != nullptr ? shape_a->identity.stable_key : std::string{};
            pair.shape_a_scene_path = shape_a != nullptr ? shape_a->identity.scene_path : c.shape_path;

            pair.link_b_name = c.other_link_name;
            if (link_b != nullptr) {
                pair.link_b_stable_id = link_b->identity.stable_id;
                pair.link_b_stable_key = link_b->identity.stable_key;
                pair.link_b_scene_path = link_b->identity.scene_path;
            }
            pair.shape_b_name = shape_b != nullptr ? shape_b->identity.name : c.other_shape_name;
            pair.shape_b_stable_id = shape_b != nullptr ? shape_b->identity.stable_id : c.other_shape_stable_id;
            pair.shape_b_stable_key = shape_b != nullptr ? shape_b->identity.stable_key : std::string{};
            pair.shape_b_scene_path = shape_b != nullptr ? shape_b->identity.scene_path : c.other_shape_path;
            pair.max_penetration_m = -1.0;
        }

        ++pair.contact_point_count;
        ++report.total_self_contact_points;
        if (penetration_m > pair.max_penetration_m) {
            pair.max_penetration_m = penetration_m;
            pair.contact_position_m = {
                    static_cast<double>(c.position.x()),
                    static_cast<double>(c.position.y()),
                    static_cast<double>(c.position.z())};
        }
        if (penetration_m > report.max_penetration_m) {
            report.max_penetration_m = penetration_m;
        }
    }

    report.pairs.reserve(aggregated_pairs.size());
    for (auto& [_, pair] : aggregated_pairs) {
        const RobotDescriptor* robot_desc = articulated_robots_by_name[pair.robot_name];
        pair.relevant_joints = CollectRelevantJointsForLinkPair(*robot_desc, pair.link_a_name, pair.link_b_name);
        report.pairs.push_back(std::move(pair));
    }

    std::sort(report.pairs.begin(), report.pairs.end(),
              [](const InitialSelfContactPair& a, const InitialSelfContactPair& b) {
                  if (std::abs(a.max_penetration_m - b.max_penetration_m) > 1e-12) {
                      return a.max_penetration_m > b.max_penetration_m;
                  }
                  return std::tie(a.robot_name, a.link_a_name, a.shape_a_name, a.link_b_name, a.shape_b_name) <
                         std::tie(b.robot_name, b.link_a_name, b.shape_a_name, b.link_b_name, b.shape_b_name);
              });

    if (report.pairs.empty()) {
        report.status = "passed";
    } else {
        report.status = options.fail_on_initial_self_contact ? "failed" : "warning";
        if (out_diagnostics != nullptr) {
            const PhysicsSceneCompileSeverity sev = options.fail_on_initial_self_contact
                                                            ? PhysicsSceneCompileSeverity::Error
                                                            : PhysicsSceneCompileSeverity::Warning;
            for (const InitialSelfContactPair& pair : report.pairs) {
                const std::string diag_path =
                        !pair.shape_a_scene_path.empty() ? pair.shape_a_scene_path : pair.robot_scene_path;
                out_diagnostics->push_back({
                        sev,
                        diag_path,
                        FormatInitialSelfContactDiagnosticMessage(pair, report.penetration_threshold_m)});
            }
        }
    }

    *out_report = std::move(report);
}

} // namespace

const char* ToString(ReadOnlySceneExportErrorCode code) noexcept {
    switch (code) {
        case ReadOnlySceneExportErrorCode::Ok: return "ok";
        case ReadOnlySceneExportErrorCode::InvalidArgument: return "invalid_argument";
        case ReadOnlySceneExportErrorCode::PrecisionMismatch: return "precision_mismatch";
        case ReadOnlySceneExportErrorCode::MissingDependency: return "missing_dependency";
        case ReadOnlySceneExportErrorCode::CyclicDependency: return "cyclic_dependency";
        case ReadOnlySceneExportErrorCode::SceneLoadFailed: return "scene_load_failed";
        case ReadOnlySceneExportErrorCode::UnresolvedSceneOverride: return "unresolved_scene_override";
        case ReadOnlySceneExportErrorCode::PhysicsCompileFailed: return "physics_compile_failed";
        case ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry: return "non_finite_or_invalid_geometry";
        case ReadOnlySceneExportErrorCode::DuplicateStableIdentity: return "duplicate_stable_identity";
        case ReadOnlySceneExportErrorCode::ArtifactCompileFailed: return "artifact_compile_failed";
        case ReadOnlySceneExportErrorCode::IoError: return "io_error";
        case ReadOnlySceneExportErrorCode::UnsupportedJointType: return "unsupported_joint_type";
        case ReadOnlySceneExportErrorCode::PathFallbackIdentityNotAllowed:
            return "path_fallback_identity_not_allowed";
        case ReadOnlySceneExportErrorCode::Cancelled:
            return "cancelled";
        case ReadOnlySceneExportErrorCode::InitialSelfContactDetected:
            return "initial_self_contact_detected";
    }
    return "unknown";
}

bool ReadOnlySceneExtractor::IsDoublePrecisionBuild() noexcept {
    return true;
}

const char* ReadOnlySceneExtractor::GetBuildRealPrecision() noexcept {
    return "f64";
}

bool ReadOnlySceneExtractor::IsMuJoCoArtifactSupported() noexcept {
    return PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu);
}

bool ReadOnlySceneExtractor::IsSupportedBundleV1Feature(std::string_view feature) noexcept {
    return IsSupportedBundleV1FeatureImpl(feature);
}

std::string ReadOnlySceneExtractor::ComputeSha256Hex(std::string_view data) {
    return Sha256Hex(data);
}

ReadOnlySceneExportResult ReadOnlySceneExtractor::Extract(
        const Node* scene_root,
        const std::string& source_scene_path,
        const ReadOnlySceneExportOptions& options) {
    ReadOnlySceneExportResult result;
    auto fail = [&](ReadOnlySceneExportErrorCode code, std::string msg) -> ReadOnlySceneExportResult {
        result.ok = false;
        result.error_code = code;
        result.error = std::move(msg);
        return result;
    };

    if (scene_root == nullptr || scene_root->IsDeletedInUndo()) {
        return fail(ReadOnlySceneExportErrorCode::InvalidArgument,
                    "Cannot extract read-only scene descriptor from null or deleted scene root.");
    }

    if (!std::isfinite(options.initial_self_contact_penetration_threshold_m) ||
        options.initial_self_contact_penetration_threshold_m < 0.0) {
        return fail(ReadOnlySceneExportErrorCode::InvalidArgument,
                    "initial_self_contact_penetration_threshold_m must be finite and non-negative.");
    }

    if (options.fail_on_unresolved_overrides) {
        const FlattenedExportReport report = PackedScene::CollectFlattenedExportReport(scene_root);
        if (report.HasWarnings()) {
            return fail(ReadOnlySceneExportErrorCode::UnresolvedSceneOverride,
                        "Scene contains non-active instance entries (" +
                        std::to_string(report.excluded_unresolved_overrides) + " unresolved override(s), " +
                        std::to_string(report.excluded_rejected_overrides) + " rejected override(s), " +
                        std::to_string(report.excluded_unresolved_attachments) +
                        " unresolved local attachment(s)); repair or remove them before export.");
        }
    }

    CompiledPhysicsScene compiled;
    std::string compile_error;
    if (!PhysicsSceneCompiler::Compile(scene_root, &compiled, &compile_error)) {
        result.diagnostics = std::move(compiled.diagnostics);
        return fail(ReadOnlySceneExportErrorCode::PhysicsCompileFailed,
                    compile_error.empty() ? "Physics scene compilation failed." : compile_error);
    }
    result.diagnostics = compiled.diagnostics;

    if (options.fail_on_compile_warnings) {
        for (const auto& diag : compiled.diagnostics) {
            if (diag.severity == PhysicsSceneCompileSeverity::Warning) {
                return fail(ReadOnlySceneExportErrorCode::PhysicsCompileFailed,
                            "Physics compile warning promoted to error (" + diag.path + "): " + diag.message);
            }
        }
    }

    const PhysicsWorldSettings effective_settings =
            compiled.snapshot.authored_world_settings.value_or(PhysicsWorldSettings{});
    std::string settings_err;
    if (!ValidatePhysicsWorldSettings(effective_settings, &settings_err)) {
        return fail(ReadOnlySceneExportErrorCode::PhysicsCompileFailed, settings_err);
    }
    DynamicAttachmentPoolCapacity resolved_pool;
    if (!ResolveDynamicAttachmentPoolCapacity(compiled.snapshot, effective_settings, &resolved_pool, &settings_err)) {
        return fail(ReadOnlySceneExportErrorCode::PhysicsCompileFailed, settings_err);
    }

    // Index all nodes by canonical path relative to scene_root (and root-to-node absolute path),
    // and collect instantiated PackedScene nodes for semantic instance-replacement provenance.
    std::unordered_map<std::string, const Node*> path_to_node;
    std::vector<SceneInstanceProvenance> collected_instances;
    auto index_nodes = [&](const Node* node, auto&& self_ref) -> void {
        if (node == nullptr) {
            return;
        }
        path_to_node.emplace(CanonicalScenePath(node), node);
        const std::string rooted = CanonicalScenePath(node, scene_root);
        if (!rooted.empty()) {
            path_to_node.emplace(rooted, node);
        }
        if (node->GetSceneInstance().IsValid()) {
            const std::string src_path = NormalizeSourceSceneLabel(node->GetSceneInstance()->GetPath());
            if (!src_path.empty()) {
                const ResolvedStableIdentity inst_id = ResolveNodeStableIdentity(node, scene_root);
                SceneInstanceProvenance inst;
                inst.stable_id = inst_id.stable_id;
                inst.stable_key = inst_id.stable_key;
                inst.stable_id_source = inst_id.source;
                inst.name = node->GetName();
                inst.scene_path = rooted;
                inst.parent_scene_path =
                        (node->GetParent() != nullptr && node != scene_root)
                                ? CanonicalScenePath(node->GetParent(), scene_root)
                                : std::string{};
                inst.source_scene_path = src_path;
                collected_instances.push_back(std::move(inst));
            }
        }
        for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
            self_ref(node->GetChild(static_cast<int>(i)), self_ref);
        }
    };
    index_nodes(scene_root, index_nodes);

    ReadOnlySceneDescriptor& desc = result.descriptor;
    desc.schema_version = kReadOnlySceneDescriptorSchemaVersion;
    desc.provenance.schema_version = kReadOnlySceneDescriptorSchemaVersion;
    desc.provenance.gobot_version = GOBOT_VERSION;
    desc.provenance.gobot_commit = GOBOT_VERSION_COMMIT;
    desc.provenance.build_real_precision = GetBuildRealPrecision();
    desc.provenance.allow_f32_preview = false;
    desc.provenance.source_scene_path = NormalizeSourceSceneLabel(source_scene_path);
    desc.provenance.scene_instances = std::move(collected_instances);
    desc.diagnostics = compiled.diagnostics;
    for (PhysicsSceneCompileDiagnostic& diag : desc.diagnostics) {
        if (!diag.path.empty()) {
            if (const auto d_it = path_to_node.find(diag.path); d_it != path_to_node.end()) {
                const std::string rooted = CanonicalScenePath(d_it->second, scene_root);
                if (!rooted.empty()) {
                    diag.path = rooted;
                }
            }
        }
    }

    // Effective physics settings (complete S4.1 settings).
    {
        PhysicsSettingsDescriptor& ps = desc.physics_settings;
        ps.has_scene_authored_settings = compiled.snapshot.authored_world_settings.has_value();
        ps.source_scene_path = compiled.snapshot.authored_world_settings_path;
        if (!ps.source_scene_path.empty()) {
            if (const auto ps_it = path_to_node.find(ps.source_scene_path); ps_it != path_to_node.end()) {
                const std::string rooted = CanonicalScenePath(ps_it->second, scene_root);
                if (!rooted.empty()) {
                    ps.source_scene_path = rooted;
                }
            }
        }
        ps.gravity_mps2 = {
                static_cast<double>(effective_settings.gravity.x()),
                static_cast<double>(effective_settings.gravity.y()),
                static_cast<double>(effective_settings.gravity.z())};
        ps.fixed_time_step_s = static_cast<double>(effective_settings.fixed_time_step);
        ps.default_joint_stiffness = static_cast<double>(effective_settings.default_joint_gains.position_stiffness);
        ps.default_joint_damping = static_cast<double>(effective_settings.default_joint_gains.velocity_damping);
        ps.default_joint_effort_limit = static_cast<double>(effective_settings.default_joint_gains.integral_gain);
        ps.default_joint_velocity_limit = static_cast<double>(effective_settings.default_joint_gains.integral_limit);

        const MuJoCoSolverSettings& mj = effective_settings.mujoco_solver;
        ps.solver = SolverToString(mj.solver);
        ps.integrator = IntegratorToString(mj.integrator);
        ps.cone = ConeToString(mj.cone);
        ps.jacobian = JacobianToString(mj.jacobian);
        ps.iterations = mj.iterations;
        ps.line_search_iterations = mj.line_search_iterations;
        ps.no_slip_iterations = mj.no_slip_iterations;
        ps.convex_collision_iterations = mj.convex_collision_iterations;
        ps.tolerance = static_cast<double>(mj.tolerance);
        ps.line_search_tolerance = static_cast<double>(mj.line_search_tolerance);
        ps.no_slip_tolerance = static_cast<double>(mj.no_slip_tolerance);
        ps.convex_collision_tolerance = static_cast<double>(mj.convex_collision_tolerance);
        ps.impedance_ratio = static_cast<double>(mj.impedance_ratio);
        ps.enable_multiccd = mj.enable_multiccd;
        ps.disable_nativeccd = mj.disable_nativeccd;
        ps.disable_gravity = mj.disable_gravity;
        ps.enable_sleep = mj.enable_sleep;
        ps.enable_contact_override = mj.enable_contact_override;
        ps.override_margin = static_cast<double>(mj.override_margin);
        ps.override_solref = VectorToFixedArray<2>(mj.override_solref, ps.override_solref);
        ps.override_solimp = VectorToFixedArray<5>(mj.override_solimp, ps.override_solimp);
        ps.override_friction = VectorToFixedArray<5>(mj.override_friction, ps.override_friction);
        ps.memory_size_mb = mj.memory_size_mb;
        ps.dynamic_attachment_pool_mode = PoolModeToString(effective_settings.dynamic_attachment_pool.mode);
        ps.dynamic_attachment_weld_slot_capacity = effective_settings.dynamic_attachment_pool.weld_slot_capacity;
        ps.dynamic_attachment_connect_slot_capacity = effective_settings.dynamic_attachment_pool.connect_slot_capacity;
        ps.resolved_dynamic_weld_slots = resolved_pool.weld_slots;
        ps.resolved_dynamic_connect_slots = resolved_pool.connect_slots;
    }

    // Track global identity uniqueness across ALL exported entities (robots, links, joints, shapes, pads,
    // sensors, cameras, terrains). Standalone RigidBody3D intentionally shares stable_id with its sole link.
    std::unordered_map<std::uint64_t, std::string> seen_stable_ids;
    std::unordered_map<std::string, std::string> seen_stable_keys;
    auto register_identity = [&](const EntityIdentityDescriptor& id, std::string_view kind) -> bool {
        if (id.stable_id == 0 || id.stable_key.empty()) {
            result.error_code = ReadOnlySceneExportErrorCode::DuplicateStableIdentity;
            result.error = std::string(kind) + " '" + id.scene_path + "' has empty or zero stable identity.";
            return false;
        }
        if (options.require_authored_stable_ids &&
            id.stable_id_source == StableIdentitySource::PathFallback) {
            result.error_code = ReadOnlySceneExportErrorCode::PathFallbackIdentityNotAllowed;
            result.error = std::string(kind) + " '" + id.scene_path +
                           "' uses PathFallback stable identity; author stable_id on the node or enclosing "
                           "scene instance when require_authored_stable_ids is enabled.";
            return false;
        }
        if (const auto it = seen_stable_ids.find(id.stable_id); it != seen_stable_ids.end()) {
            result.error_code = ReadOnlySceneExportErrorCode::DuplicateStableIdentity;
            result.error = "Duplicate stable_id (" + std::to_string(id.stable_id) + ", key='" +
                           id.stable_key + "') shared between '" + it->second + "' and '" +
                           id.scene_path + "'.";
            return false;
        }
        if (const auto it = seen_stable_keys.find(id.stable_key); it != seen_stable_keys.end()) {
            result.error_code = ReadOnlySceneExportErrorCode::DuplicateStableIdentity;
            result.error = "Duplicate stable_key '" + id.stable_key + "' shared between '" +
                           it->second + "' and '" + id.scene_path + "'.";
            return false;
        }
        seen_stable_ids.emplace(id.stable_id, id.scene_path);
        seen_stable_keys.emplace(id.stable_key, id.scene_path);
        return true;
    };

    // Robots (including standalone RigidBody3D).
    desc.robots.reserve(compiled.snapshot.robots.size());
    for (const PhysicsRobotSnapshot& src_robot : compiled.snapshot.robots) {
        RobotDescriptor r;
        const auto r_it = path_to_node.find(src_robot.scene_path);
        const Node* robot_node = r_it != path_to_node.end() ? r_it->second : nullptr;
        r.identity = BuildIdentity(robot_node, scene_root, src_robot.name, src_robot.scene_path, src_robot.stable_id);
        r.standalone_rigid_body = src_robot.standalone_rigid_body;
        if (robot_node != nullptr && robot_node->GetSceneInstance().IsValid()) {
            r.source_scene_path = NormalizeSourceSceneLabel(robot_node->GetSceneInstance()->GetPath());
        }
        std::string pose_err;
        if (!AffineToPoseDescriptor(src_robot.global_transform, &r.world_pose, &pose_err)) {
            return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry,
                        "Robot '" + src_robot.scene_path + "' has invalid world_pose: " + pose_err);
        }
        if (!r.standalone_rigid_body) {
            if (!register_identity(r.identity, "Robot3D")) {
                return result;
            }
        }

        // Links
        r.links.reserve(src_robot.links.size());
        for (const PhysicsLinkSnapshot& src_link : src_robot.links) {
            LinkDescriptor l;
            const auto l_it = path_to_node.find(src_link.scene_path);
            const Node* link_node = l_it != path_to_node.end() ? l_it->second : nullptr;
            l.identity = BuildIdentity(link_node, scene_root, src_link.name, src_link.scene_path, src_link.stable_id);
            if (!register_identity(l.identity, r.standalone_rigid_body ? "RigidBody3D" : "Link3D")) {
                return result;
            }
            l.role = src_link.role == PhysicsLinkRole::VirtualRoot ? "virtual_root" : "physical";
            if (!AffineToPoseDescriptor(src_link.local_transform, &l.local_pose, &pose_err)) {
                return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry,
                            "Link '" + src_link.scene_path + "' invalid local_pose: " + pose_err);
            }
            if (!AffineToPoseDescriptor(src_link.global_transform, &l.world_pose, &pose_err)) {
                return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry,
                            "Link '" + src_link.scene_path + "' invalid world_pose: " + pose_err);
            }
            l.inertial.has_inertial = src_link.has_inertial;
            l.inertial.mass_kg = static_cast<double>(src_link.mass);
            l.inertial.com_m = {
                    static_cast<double>(src_link.center_of_mass.x()),
                    static_cast<double>(src_link.center_of_mass.y()),
                    static_cast<double>(src_link.center_of_mass.z())};
            Quaterniond iq = src_link.inertia_orientation.cast<double>();
            if (!iq.coeffs().allFinite() || iq.norm() < 1e-8) {
                return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry,
                            "Link '" + src_link.scene_path + "' has invalid inertia_orientation quaternion.");
            }
            iq.normalize();
            if (iq.w() < 0.0) {
                iq.coeffs() = -iq.coeffs();
            }
            l.inertial.inertia_quat_wxyz = {iq.w(), iq.x(), iq.y(), iq.z()};
            l.inertial.diagonal = {
                    static_cast<double>(src_link.inertia_diagonal.x()),
                    static_cast<double>(src_link.inertia_diagonal.y()),
                    static_cast<double>(src_link.inertia_diagonal.z())};
            l.inertial.off_diagonal = {
                    static_cast<double>(src_link.inertia_off_diagonal.x()),
                    static_cast<double>(src_link.inertia_off_diagonal.y()),
                    static_cast<double>(src_link.inertia_off_diagonal.z())};
            l.inertial.gravity_compensation = static_cast<double>(src_link.gravity_compensation);
            if (!std::isfinite(l.inertial.mass_kg) || l.inertial.mass_kg < 0.0 ||
                !AllFinite(l.inertial.com_m) || !AllFinite(l.inertial.diagonal) ||
                !AllFinite(l.inertial.off_diagonal) || !std::isfinite(l.inertial.gravity_compensation)) {
                return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry,
                            "Link '" + src_link.scene_path + "' contains non-finite or negative inertial fields.");
            }

            l.initial_linear_velocity_world_mps = {
                    static_cast<double>(src_link.initial_linear_velocity.x()),
                    static_cast<double>(src_link.initial_linear_velocity.y()),
                    static_cast<double>(src_link.initial_linear_velocity.z())};
            l.initial_angular_velocity_world_radps = {
                    static_cast<double>(src_link.initial_angular_velocity.x()),
                    static_cast<double>(src_link.initial_angular_velocity.y()),
                    static_cast<double>(src_link.initial_angular_velocity.z())};
            if (!AllFinite(l.initial_linear_velocity_world_mps) ||
                !AllFinite(l.initial_angular_velocity_world_radps)) {
                return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry,
                            "Link '" + src_link.scene_path + "' contains non-finite initial velocities.");
            }

            l.collision_shapes.reserve(src_link.collision_shapes.size());
            for (const PhysicsShapeSnapshot& src_shape : src_link.collision_shapes) {
                CollisionShapeDescriptor shape_desc;
                std::string shape_err;
                if (!ConvertCollisionShape(src_shape,
                                           src_link.global_transform,
                                           path_to_node,
                                           scene_root,
                                           options.stage_external_mesh_assets,
                                           &result.staged_asset_payloads,
                                           &shape_desc,
                                           &shape_err)) {
                    return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry, shape_err);
                }
                if (!register_identity(shape_desc.identity, "CollisionShape3D")) {
                    return result;
                }
                l.collision_shapes.push_back(std::move(shape_desc));
            }
            r.links.push_back(std::move(l));
        }

        // Joints
        r.joints.reserve(src_robot.joints.size());
        for (const PhysicsJointSnapshot& src_joint : src_robot.joints) {
            JointDescriptor j;
            const auto j_it = path_to_node.find(src_joint.scene_path);
            const Node* joint_node = j_it != path_to_node.end() ? j_it->second : nullptr;
            j.identity = BuildIdentity(joint_node, scene_root, src_joint.name, src_joint.scene_path, src_joint.stable_id);
            if (!register_identity(j.identity, "Joint3D")) {
                return result;
            }
            j.joint_type = JointTypeToString(src_joint.joint_type);
            const auto joint_type_enum = static_cast<JointType>(src_joint.joint_type);
            if (!IsSupportedV1JointType(joint_type_enum)) {
                return fail(ReadOnlySceneExportErrorCode::UnsupportedJointType,
                            "Read-only scene descriptor v1 does not support multi-DOF/unsupported joint type '" +
                            j.joint_type + "' on '" + src_robot.name + "::" + src_joint.name +
                            "' (supported v1 joint types: fixed, revolute, continuous, prismatic, floating).");
            }
            j.parent_link = src_joint.parent_link;
            j.child_link = src_joint.child_link;
            j.axis = {
                    static_cast<double>(src_joint.axis.x()),
                    static_cast<double>(src_joint.axis.y()),
                    static_cast<double>(src_joint.axis.z())};
            if (!AllFinite(j.axis)) {
                return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry,
                            "Joint '" + src_joint.scene_path + "' has non-finite axis.");
            }
            if (!AffineToPoseDescriptor(src_joint.local_transform, &j.local_pose, &pose_err)) {
                return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry,
                            "Joint '" + src_joint.scene_path + "' invalid local_pose: " + pose_err);
            }
            if (!AffineToPoseDescriptor(src_joint.global_transform, &j.world_pose, &pose_err)) {
                return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry,
                            "Joint '" + src_joint.scene_path + "' invalid world_pose: " + pose_err);
            }
            j.limits.lower = static_cast<double>(src_joint.lower_limit);
            j.limits.upper = static_cast<double>(src_joint.upper_limit);
            j.limits.effort = static_cast<double>(src_joint.effort_limit);
            j.limits.velocity = static_cast<double>(src_joint.velocity_limit);
            j.limits.stiffness = static_cast<double>(src_joint.limit_stiffness);
            j.limits.damping = static_cast<double>(src_joint.limit_damping);
            j.limits.compliance = static_cast<double>(src_joint.limit_compliance);
            j.limits.damping_ratio = static_cast<double>(src_joint.limit_damping_ratio);
            j.limits.impedance = VectorToFixedArray<5>(src_joint.limit_impedance, j.limits.impedance);

            j.dynamics.damping = static_cast<double>(src_joint.damping);
            j.dynamics.armature = static_cast<double>(src_joint.armature);
            j.dynamics.friction_loss = static_cast<double>(src_joint.friction_loss);

            const double resolved_init_pos = src_joint.has_authored_initial_position
                                                     ? static_cast<double>(src_joint.initial_position)
                                                     : static_cast<double>(src_joint.joint_position);
            j.state_separation.reference_position = static_cast<double>(src_joint.joint_reference_position);
            j.state_separation.initial_position = resolved_init_pos;
            j.state_separation.authored_initial_position = static_cast<double>(src_joint.initial_position);
            j.state_separation.has_authored_initial_position = src_joint.has_authored_initial_position;
            j.state_separation.initial_velocity = static_cast<double>(src_joint.initial_velocity);

            if (!std::isfinite(j.state_separation.reference_position) ||
                !std::isfinite(j.state_separation.initial_position) ||
                !std::isfinite(j.state_separation.initial_velocity)) {
                return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry,
                            "Joint '" + src_joint.scene_path + "' has non-finite initial/reference state.");
            }

            j.actuator.drive_mode = DriveModeToString(src_joint.drive_mode);
            j.actuator.initial_target_position = resolved_init_pos;
            j.actuator.initial_target_velocity =
                    static_cast<JointDriveMode>(src_joint.drive_mode) == JointDriveMode::Velocity
                            ? static_cast<double>(src_joint.initial_velocity)
                            : 0.0;
            j.actuator.initial_target_effort = 0.0;
            j.actuator.stiffness = static_cast<double>(src_joint.drive_stiffness);
            j.actuator.damping = static_cast<double>(src_joint.drive_damping);
            j.actuator.control_lower_limit = static_cast<double>(src_joint.control_lower_limit);
            j.actuator.control_upper_limit = static_cast<double>(src_joint.control_upper_limit);
            j.actuator.force_lower_limit = static_cast<double>(src_joint.force_lower_limit);
            j.actuator.force_upper_limit = static_cast<double>(src_joint.force_upper_limit);
            j.actuator.gear = VectorToFixedArray<6>(src_joint.gear, j.actuator.gear);
            j.actuator.affine_enabled = src_joint.affine_actuator_enabled;
            j.actuator.affine_control_gain = static_cast<double>(src_joint.affine_actuator_control_gain);
            j.actuator.affine_force_offset = static_cast<double>(src_joint.affine_actuator_force_offset);
            j.actuator.affine_position_gain = static_cast<double>(src_joint.affine_actuator_position_gain);
            j.actuator.affine_velocity_gain = static_cast<double>(src_joint.affine_actuator_velocity_gain);
            j.actuator.affine_inherit_range = static_cast<double>(src_joint.affine_actuator_inherit_range);
            j.actuator.command_delay_steps = src_joint.actuator_model.command_delay_steps;
            j.actuator.command_deadband = static_cast<double>(src_joint.actuator_model.command_deadband);
            j.actuator.command_slew_rate = static_cast<double>(src_joint.actuator_model.command_slew_rate);
            j.actuator.strength_scale = static_cast<double>(src_joint.actuator_model.strength_scale);
            j.actuator.motor_velocity_limit = static_cast<double>(src_joint.actuator_model.motor_velocity_limit);
            j.actuator.motor_stall_effort = static_cast<double>(src_joint.actuator_model.motor_stall_effort);

            if (!src_joint.mimic_joint.empty()) {
                JointMimicDescriptor m;
                m.mimic_joint = src_joint.mimic_joint;
                m.multiplier = static_cast<double>(src_joint.mimic_multiplier);
                m.offset = static_cast<double>(src_joint.mimic_offset);
                m.stiffness = static_cast<double>(src_joint.mimic_stiffness);
                m.damping = static_cast<double>(src_joint.mimic_damping);
                m.compliance = static_cast<double>(src_joint.mimic_compliance);
                m.damping_ratio = static_cast<double>(src_joint.mimic_damping_ratio);
                m.impedance = VectorToFixedArray<5>(src_joint.mimic_impedance, m.impedance);
                j.mimic = std::move(m);
            }
            r.joints.push_back(std::move(j));
        }

        // Attachment pads (already explicit f64 in PhysicsAttachmentPadSnapshot)
        r.attachment_pads.reserve(src_robot.attachment_pads.size());
        for (const PhysicsAttachmentPadSnapshot& src_pad : src_robot.attachment_pads) {
            AttachmentPadDescriptor p;
            const auto p_it = path_to_node.find(src_pad.scene_path);
            const Node* pad_node = p_it != path_to_node.end() ? p_it->second : nullptr;
            p.identity = BuildIdentity(pad_node, scene_root, src_pad.name, src_pad.scene_path, src_pad.stable_id);
            if (!register_identity(p.identity, "AttachmentPad3D")) {
                return result;
            }
            p.host_link_name = src_pad.link_name;
            p.enabled = src_pad.enabled;
            if (!AffineToPoseDescriptor(src_pad.local_transform, &p.local_pose, &pose_err)) {
                return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry,
                            "AttachmentPad3D '" + src_pad.scene_path + "' invalid local_pose: " + pose_err);
            }
            if (!AffineToPoseDescriptor(src_pad.global_transform, &p.world_pose, &pose_err)) {
                return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry,
                            "AttachmentPad3D '" + src_pad.scene_path + "' invalid world_pose: " + pose_err);
            }
            p.mechanism = MechanismToString(src_pad.mechanism);
            p.constraint_type = ConstraintTypeToString(src_pad.constraint_type);
            p.pad_normal_local = {src_pad.pad_normal.x(), src_pad.pad_normal.y(), src_pad.pad_normal.z()};
            const double normal_norm = src_pad.pad_normal.norm();
            if (!AllFinite(p.pad_normal_local) || !std::isfinite(normal_norm) || normal_norm < 1e-8) {
                return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry,
                            "AttachmentPad3D '" + src_pad.scene_path + "' has invalid pad_normal.");
            }
            p.pad_radius_m = src_pad.pad_radius;
            p.contact_point_offsets_m.reserve(src_pad.contact_point_offsets.size());
            for (const Vector3d& pt : src_pad.contact_point_offsets) {
                const std::array<double, 3> arr{pt.x(), pt.y(), pt.z()};
                if (!AllFinite(arr)) {
                    return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry,
                                "AttachmentPad3D '" + src_pad.scene_path + "' contains non-finite contact offset.");
                }
                p.contact_point_offsets_m.push_back(arr);
            }
            p.engagement_distance_m = src_pad.engagement_distance;
            p.max_alignment_angle_deg = src_pad.max_alignment_angle_deg;
            p.min_engaged_points = src_pad.min_engaged_points;
            p.overload_limits.max_normal_tension_n = src_pad.max_normal_tension_n;
            p.overload_limits.max_tangential_shear_n = src_pad.max_tangential_shear_n;
            p.overload_limits.max_total_force_n = src_pad.max_total_force_n;
            p.overload_limits.max_peel_moment_nm = src_pad.max_peel_moment_nm;
            p.overload_limits.max_twist_moment_nm = src_pad.max_twist_moment_nm;
            p.overload_limits.max_total_torque_nm = src_pad.max_total_torque_nm;
            p.overload_limits.overload_break_time_s = src_pad.overload_break_time_s;
            p.compliance.solref = src_pad.compliance.solref;
            p.compliance.solimp = src_pad.compliance.solimp;
            p.compliance.torquescale = src_pad.compliance.torquescale;

            std::string comp_err;
            if (!std::isfinite(p.pad_radius_m) || p.pad_radius_m <= 0.0 ||
                !std::isfinite(p.engagement_distance_m) || p.engagement_distance_m <= 0.0 ||
                !std::isfinite(p.max_alignment_angle_deg) || p.max_alignment_angle_deg < 0.0 ||
                !std::isfinite(p.overload_limits.max_normal_tension_n) || p.overload_limits.max_normal_tension_n <= 0.0 ||
                !std::isfinite(p.overload_limits.max_tangential_shear_n) || p.overload_limits.max_tangential_shear_n <= 0.0 ||
                !std::isfinite(p.overload_limits.max_total_force_n) || p.overload_limits.max_total_force_n < 0.0 ||
                !std::isfinite(p.overload_limits.max_peel_moment_nm) || p.overload_limits.max_peel_moment_nm <= 0.0 ||
                !std::isfinite(p.overload_limits.max_twist_moment_nm) || p.overload_limits.max_twist_moment_nm <= 0.0 ||
                !std::isfinite(p.overload_limits.max_total_torque_nm) || p.overload_limits.max_total_torque_nm < 0.0 ||
                !std::isfinite(p.overload_limits.overload_break_time_s) || p.overload_limits.overload_break_time_s < 0.0 ||
                !ValidateDynamicAttachmentCompliance(src_pad.compliance, src_pad.constraint_type, &comp_err)) {
                return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry,
                            "AttachmentPad3D '" + src_pad.scene_path + "' has invalid parameters" +
                            (comp_err.empty() ? "." : ": " + comp_err));
            }
            r.attachment_pads.push_back(std::move(p));
        }

        // Sensors
        std::set<std::string> required_feature_set;
        auto populate_sensor_descriptor = [&](const PhysicsSensorSnapshot& src_sensor,
                                              SensorDescriptor* out_desc,
                                              std::string* out_err) -> bool {
            SensorDescriptor s;
            const auto s_it = path_to_node.find(src_sensor.scene_path);
            const Node* sensor_node = s_it != path_to_node.end() ? s_it->second : nullptr;
            s.identity = BuildIdentity(sensor_node, scene_root, src_sensor.name, src_sensor.scene_path, src_sensor.stable_id);
            if (!register_identity(s.identity, "Sensor3D")) {
                return false;
            }
            s.type = SensorTypeToString(src_sensor.type);
            s.link_name = src_sensor.link_name;
            if (!AffineToPoseDescriptor(src_sensor.local_transform, &s.local_pose, &pose_err) ||
                !AffineToPoseDescriptor(src_sensor.global_transform, &s.world_pose, &pose_err)) {
                if (out_err) *out_err = "Sensor3D '" + src_sensor.scene_path + "' invalid pose: " + pose_err;
                return false;
            }
            s.enabled = src_sensor.enabled;
            s.sensor_period_s = static_cast<double>(src_sensor.sensor_period);
            s.noise_stddev = static_cast<double>(src_sensor.noise_stddev);
            s.has_noise_model = src_sensor.has_noise_model;
            s.channel_names = !src_sensor.channel_names.empty()
                                      ? src_sensor.channel_names
                                      : ResolvePhysicsSensorChannelNames(src_sensor);

            if (src_sensor.has_noise_model) {
                SensorNoiseModelDescriptor nm;
                nm.white_noise_stddev = static_cast<double>(src_sensor.noise_stddev);
                nm.bias_mean = static_cast<double>(src_sensor.noise_bias_mean);
                nm.bias_stddev = static_cast<double>(src_sensor.noise_bias_stddev);
                nm.random_walk_stddev = static_cast<double>(src_sensor.noise_random_walk_stddev);
                nm.quantization_step = static_cast<double>(src_sensor.noise_quantization_step);
                const double cmin = static_cast<double>(src_sensor.noise_clip_min);
                const double cmax = static_cast<double>(src_sensor.noise_clip_max);
                if (std::isnan(cmin) || std::isnan(cmax) || cmin > cmax ||
                    (std::isinf(cmin) && cmin > 0.0) || (std::isinf(cmax) && cmax < 0.0)) {
                    if (out_err) {
                        *out_err = "Sensor3D '" + src_sensor.scene_path + "' has invalid noise clip bounds.";
                    }
                    return false;
                }
                if (std::isfinite(cmin)) {
                    nm.clip_min = cmin;
                }
                if (std::isfinite(cmax)) {
                    nm.clip_max = cmax;
                }
                nm.seed_offset = src_sensor.noise_seed_offset;
                s.noise_model = nm;
                required_feature_set.insert("sensor_noise_model_v1");
            }

            if (src_sensor.type == PhysicsSensorType::Contact) {
                ContactSensorDescriptor c;
                c.radius_m = static_cast<double>(src_sensor.radius);
                c.min_threshold_n = static_cast<double>(src_sensor.min_threshold);
                c.max_threshold_n = static_cast<double>(src_sensor.max_threshold);
                s.contact = c;
                required_feature_set.insert("sensor_contact_v1");
            } else if (IsRaycastPhysicsSensorType(src_sensor.type)) {
                RaycastSensorDescriptor rc;
                rc.sample_offsets_m.reserve(src_sensor.sample_offsets.size());
                for (const Vector3& offset : src_sensor.sample_offsets) {
                    rc.sample_offsets_m.push_back({
                            static_cast<double>(offset.x()),
                            static_cast<double>(offset.y()),
                            static_cast<double>(offset.z())});
                }
                rc.ray_direction = {
                        static_cast<double>(src_sensor.ray_direction.x()),
                        static_cast<double>(src_sensor.ray_direction.y()),
                        static_cast<double>(src_sensor.ray_direction.z())};
                rc.ray_direction_world_space = src_sensor.ray_direction_world_space;
                rc.max_distance_m = static_cast<double>(src_sensor.max_distance);
                rc.reduction_mode = RayReductionModeToString(src_sensor.reduction_mode);
                rc.pattern_mode = RayPatternModeToString(src_sensor.pattern_mode);
                rc.grid_size_m = {
                        static_cast<double>(src_sensor.grid_size.x()),
                        static_cast<double>(src_sensor.grid_size.y())};
                rc.grid_resolution_m = static_cast<double>(src_sensor.grid_resolution);
                rc.ray_alignment = RayAlignmentModeToString(src_sensor.ray_alignment);
                s.raycast = std::move(rc);
                required_feature_set.insert("sensor_raycast_v1");
            }

            std::string sensor_err;
            if (!ValidateSensorDescriptorFields(s, "Sensor3D '" + src_sensor.scene_path + "'", &sensor_err)) {
                if (out_err) *out_err = std::move(sensor_err);
                return false;
            }
            *out_desc = std::move(s);
            return true;
        };

        r.sensors.reserve(src_robot.sensors.size());
        for (const PhysicsSensorSnapshot& src_sensor : src_robot.sensors) {
            SensorDescriptor s;
            std::string sensor_err;
            if (!populate_sensor_descriptor(src_sensor, &s, &sensor_err)) {
                if (!result.error.empty()) {
                    return result;
                }
                return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry, sensor_err);
            }
            r.sensors.push_back(std::move(s));
        }

        for (const std::string& feat : required_feature_set) {
            if (std::find(desc.provenance.required_features.begin(),
                          desc.provenance.required_features.end(),
                          feat) == desc.provenance.required_features.end()) {
                desc.provenance.required_features.push_back(feat);
            }
        }

        r.collision_exclusions = src_robot.collision_exclusions;
        desc.robots.push_back(std::move(r));
    }

    // Loose (world-attached) sensors
    if (!compiled.snapshot.loose_sensors.empty()) {
        std::set<std::string> loose_features(
                desc.provenance.required_features.begin(),
                desc.provenance.required_features.end());
        loose_features.insert("loose_sensors_v1");
        desc.loose_sensors.reserve(compiled.snapshot.loose_sensors.size());
        for (const PhysicsSensorSnapshot& src_sensor : compiled.snapshot.loose_sensors) {
            SensorDescriptor s;
            const auto s_it = path_to_node.find(src_sensor.scene_path);
            const Node* sensor_node = s_it != path_to_node.end() ? s_it->second : nullptr;
            s.identity = BuildIdentity(sensor_node, scene_root, src_sensor.name, src_sensor.scene_path, src_sensor.stable_id);
            if (!register_identity(s.identity, "Sensor3D")) {
                return result;
            }
            s.type = SensorTypeToString(src_sensor.type);
            s.link_name.clear();
            std::string pose_err;
            if (!AffineToPoseDescriptor(src_sensor.local_transform, &s.local_pose, &pose_err) ||
                !AffineToPoseDescriptor(src_sensor.global_transform, &s.world_pose, &pose_err)) {
                return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry,
                            "Loose Sensor3D '" + src_sensor.scene_path + "' invalid pose: " + pose_err);
            }
            s.enabled = src_sensor.enabled;
            s.sensor_period_s = static_cast<double>(src_sensor.sensor_period);
            s.noise_stddev = static_cast<double>(src_sensor.noise_stddev);
            s.has_noise_model = src_sensor.has_noise_model;
            s.channel_names = !src_sensor.channel_names.empty()
                                      ? src_sensor.channel_names
                                      : ResolvePhysicsSensorChannelNames(src_sensor);
            if (src_sensor.has_noise_model) {
                SensorNoiseModelDescriptor nm;
                nm.white_noise_stddev = static_cast<double>(src_sensor.noise_stddev);
                nm.bias_mean = static_cast<double>(src_sensor.noise_bias_mean);
                nm.bias_stddev = static_cast<double>(src_sensor.noise_bias_stddev);
                nm.random_walk_stddev = static_cast<double>(src_sensor.noise_random_walk_stddev);
                nm.quantization_step = static_cast<double>(src_sensor.noise_quantization_step);
                const double cmin = static_cast<double>(src_sensor.noise_clip_min);
                const double cmax = static_cast<double>(src_sensor.noise_clip_max);
                if (std::isnan(cmin) || std::isnan(cmax) || cmin > cmax ||
                    (std::isinf(cmin) && cmin > 0.0) || (std::isinf(cmax) && cmax < 0.0)) {
                    return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry,
                                "Loose Sensor3D '" + src_sensor.scene_path + "' has invalid noise clip bounds.");
                }
                if (std::isfinite(cmin)) nm.clip_min = cmin;
                if (std::isfinite(cmax)) nm.clip_max = cmax;
                nm.seed_offset = src_sensor.noise_seed_offset;
                s.noise_model = nm;
                loose_features.insert("sensor_noise_model_v1");
            }
            if (src_sensor.type == PhysicsSensorType::Contact) {
                ContactSensorDescriptor c;
                c.radius_m = static_cast<double>(src_sensor.radius);
                c.min_threshold_n = static_cast<double>(src_sensor.min_threshold);
                c.max_threshold_n = static_cast<double>(src_sensor.max_threshold);
                s.contact = c;
                loose_features.insert("sensor_contact_v1");
            } else if (IsRaycastPhysicsSensorType(src_sensor.type)) {
                RaycastSensorDescriptor rc;
                rc.sample_offsets_m.reserve(src_sensor.sample_offsets.size());
                for (const Vector3& offset : src_sensor.sample_offsets) {
                    rc.sample_offsets_m.push_back({
                            static_cast<double>(offset.x()),
                            static_cast<double>(offset.y()),
                            static_cast<double>(offset.z())});
                }
                rc.ray_direction = {
                        static_cast<double>(src_sensor.ray_direction.x()),
                        static_cast<double>(src_sensor.ray_direction.y()),
                        static_cast<double>(src_sensor.ray_direction.z())};
                rc.ray_direction_world_space = src_sensor.ray_direction_world_space;
                rc.max_distance_m = static_cast<double>(src_sensor.max_distance);
                rc.reduction_mode = RayReductionModeToString(src_sensor.reduction_mode);
                rc.pattern_mode = RayPatternModeToString(src_sensor.pattern_mode);
                rc.grid_size_m = {
                        static_cast<double>(src_sensor.grid_size.x()),
                        static_cast<double>(src_sensor.grid_size.y())};
                rc.grid_resolution_m = static_cast<double>(src_sensor.grid_resolution);
                rc.ray_alignment = RayAlignmentModeToString(src_sensor.ray_alignment);
                s.raycast = std::move(rc);
                loose_features.insert("sensor_raycast_v1");
            }
            std::string sensor_err;
            if (!ValidateSensorDescriptorFields(s, "Loose Sensor3D '" + src_sensor.scene_path + "'", &sensor_err)) {
                return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry, sensor_err);
            }
            desc.loose_sensors.push_back(std::move(s));
        }
        desc.provenance.required_features.assign(loose_features.begin(), loose_features.end());
    }
    std::sort(desc.provenance.required_features.begin(), desc.provenance.required_features.end());
    desc.provenance.required_features.erase(
            std::unique(desc.provenance.required_features.begin(), desc.provenance.required_features.end()),
            desc.provenance.required_features.end());

    // Terrains
    desc.terrains.reserve(compiled.snapshot.terrains.size());
    for (const PhysicsTerrainSnapshot& src_terrain : compiled.snapshot.terrains) {
        TerrainDescriptor t;
        const auto t_it = path_to_node.find(src_terrain.scene_path);
        const Node* terrain_node = t_it != path_to_node.end() ? t_it->second : nullptr;
        t.identity = BuildIdentity(terrain_node, scene_root, src_terrain.name, src_terrain.scene_path, src_terrain.stable_id);
        if (!register_identity(t.identity, "Terrain3D")) {
            return result;
        }
        t.collision_layer = src_terrain.collision_layer;
        t.collision_mask = src_terrain.collision_mask;
        t.contact_offset_m = static_cast<double>(src_terrain.contact_offset);
        t.rest_offset_m = static_cast<double>(src_terrain.rest_offset);
        t.material = ConvertMaterial(src_terrain.material);
        std::string err;
        if (!ValidateMaterial(t.material, &err)) {
            return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry,
                        "Terrain3D '" + src_terrain.scene_path + "' invalid material: " + err);
        }
        for (const PhysicsTerrainBoxSnapshot& box : src_terrain.boxes) {
            TerrainBoxDescriptor tb;
            if (!AffineToPoseDescriptor(box.global_transform, &tb.world_pose, &err)) {
                return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry,
                            "Terrain3D '" + src_terrain.scene_path + "' box invalid pose: " + err);
            }
            tb.size_m = {
                    static_cast<double>(box.size.x()),
                    static_cast<double>(box.size.y()),
                    static_cast<double>(box.size.z())};
            if (!AllFinite(tb.size_m) || tb.size_m[0] <= 0.0 || tb.size_m[1] <= 0.0 || tb.size_m[2] <= 0.0) {
                return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry,
                            "Terrain3D '" + src_terrain.scene_path + "' box has invalid size.");
            }
            t.boxes.push_back(std::move(tb));
        }
        t.heightfield_count = src_terrain.heightfields.size();
        t.mesh_patch_count = src_terrain.mesh_patches.size();
        desc.terrains.push_back(std::move(t));
    }

    // Loose static collision shapes
    desc.loose_collision_shapes.reserve(compiled.snapshot.loose_collision_shapes.size());
    for (const PhysicsShapeSnapshot& src_shape : compiled.snapshot.loose_collision_shapes) {
        CollisionShapeDescriptor shape_desc;
        std::string shape_err;
        if (!ConvertCollisionShape(src_shape,
                                   std::nullopt,
                                   path_to_node,
                                   scene_root,
                                   options.stage_external_mesh_assets,
                                   &result.staged_asset_payloads,
                                   &shape_desc,
                                   &shape_err)) {
            return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry, shape_err);
        }
        if (!register_identity(shape_desc.identity, "CollisionShape3D")) {
            return result;
        }
        desc.loose_collision_shapes.push_back(std::move(shape_desc));
    }

    // Cameras (SceneCameraCollector using exact PhysicsSceneCompiler robot/mount ownership rules)
    {
        std::string cam_error;
        CameraCollectionContext cam_ctx;
        cam_ctx.scene_root = scene_root;
        cam_ctx.cameras = &desc.cameras;
        cam_ctx.error = &cam_error;
        CollectCamerasRecursive(scene_root,
                                Affine3::Identity(),
                                {},
                                {},
                                std::nullopt,
                                {},
                                nullptr,
                                &cam_ctx);
        if (!cam_ctx.ok) {
            return fail(ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry, cam_error);
        }
        for (const CameraDescriptor& cam : desc.cameras) {
            if (!register_identity(cam.identity, "Camera3D")) {
                return result;
            }
        }
    }

    // Optional Stage A compiled MuJoCo XML artifact (D4)
    std::unordered_map<std::string, std::string> robot_runtime_prefixes;
    Ref<PhysicsWorld> reused_preflight_world;
    if (options.include_compiled_mujoco_artifact) {
        PhysicsSceneArtifact artifact;
        std::string artifact_err;
        bool compiled_artifact_ok = false;

        const bool has_articulated_robot = std::any_of(
                desc.robots.begin(), desc.robots.end(),
                [](const RobotDescriptor& r) { return !r.standalone_rigid_body; });
        const bool can_share_preflight_world =
                options.check_initial_self_contacts &&
                has_articulated_robot &&
                !effective_settings.mujoco_solver.enable_sleep &&
                PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu);

        if (can_share_preflight_world) {
            Ref<PhysicsWorld> shared_world =
                    PhysicsServer::CreateWorld(PhysicsBackendType::MuJoCoCpu, effective_settings);
            if (shared_world.IsValid() && shared_world->Build(compiled.snapshot)) {
                if (const PhysicsSceneArtifact* built_artifact = shared_world->GetSceneArtifact()) {
                    artifact = *built_artifact;
                    reused_preflight_world = std::move(shared_world);
                    compiled_artifact_ok = true;
                }
            }
        }

        if (!compiled_artifact_ok &&
            !PhysicsServer::CompileSceneArtifact(
                    PhysicsBackendType::MuJoCoCpu,
                    compiled.snapshot,
                    effective_settings,
                    &artifact,
                    &artifact_err)) {
            return fail(ReadOnlySceneExportErrorCode::ArtifactCompileFailed,
                        artifact_err.empty() ? "Failed to compile MuJoCo physics artifact." : artifact_err);
        }

        CompiledPhysicsArtifactDescriptor art_desc;
        art_desc.backend = "mujoco_cpu";
        art_desc.schema_version = artifact.schema_version;
        art_desc.xml_relpath = "compiled_model.xml";
        art_desc.xml_sha256 = Sha256Hex(artifact.content);
        art_desc.content_digest = artifact.content_digest;
        art_desc.nq = artifact.nq;
        art_desc.nv = artifact.nv;
        art_desc.nu = artifact.nu;
        art_desc.nbody = artifact.nbody;
        art_desc.njoint = artifact.njoint;
        art_desc.ngeom = artifact.ngeom;
        art_desc.nsensor = artifact.nsensor;
        art_desc.nhfield = artifact.nhfield;
        art_desc.dynamic_weld_slot_count = artifact.dynamic_weld_slot_count;
        art_desc.dynamic_connect_slot_count = artifact.dynamic_connect_slot_count;
        art_desc.robots = artifact.robots;
        art_desc.controls = artifact.controls;

        for (const PhysicsArtifactRobotTopology& rt : artifact.robots) {
            robot_runtime_prefixes.emplace(rt.name, rt.runtime_prefix);
        }

        desc.compiled_physics_artifact = std::move(art_desc);
        result.mujoco_artifact = std::move(artifact);
    }

    // Complete initial_state bridge contract (D4): qpos/qvel/floating bases/actuators without mutating qpos0!
    {
        desc.initial_state.first_step_control_contract = "sync_before_first_step";
        std::unordered_map<std::string, const JointDescriptor*> joint_lookup;
        std::unordered_map<std::string, const JointDescriptor*> runtime_joint_lookup;

        for (const RobotDescriptor& robot : desc.robots) {
            const auto prefix_it = robot_runtime_prefixes.find(robot.identity.name);
            const std::string runtime_prefix =
                    prefix_it != robot_runtime_prefixes.end() ? prefix_it->second : std::string{};

            if (robot.standalone_rigid_body && robot.links.size() == 1) {
                const LinkDescriptor& link = robot.links.front();
                InitialFloatingBaseStateDescriptor fb;
                fb.robot_name = robot.identity.name;
                fb.link_name = link.identity.name;
                fb.joint_name = "free_joint";
                fb.runtime_joint_name = runtime_prefix + "free_joint";
                fb.standalone_rigid_body = true;
                fb.stable_id = link.identity.stable_id;
                fb.position_m = link.world_pose.position_m;
                fb.quaternion_wxyz = link.world_pose.quaternion_wxyz;
                fb.linear_velocity_world_mps = link.initial_linear_velocity_world_mps;
                fb.angular_velocity_world_radps = link.initial_angular_velocity_world_radps;
                desc.initial_state.floating_bases.push_back(std::move(fb));
                continue;
            }

            std::unordered_map<std::string, const LinkDescriptor*> links_by_name;
            for (const LinkDescriptor& link : robot.links) {
                links_by_name.emplace(link.identity.name, &link);
            }

            for (const JointDescriptor& joint : robot.joints) {
                joint_lookup.emplace(robot.identity.name + "::" + joint.identity.name, &joint);
                runtime_joint_lookup.emplace(runtime_prefix + joint.identity.name, &joint);
                if (joint.joint_type == "floating") {
                    const auto child_it = links_by_name.find(joint.child_link);
                    const LinkDescriptor* child = child_it != links_by_name.end() ? child_it->second : nullptr;
                    InitialFloatingBaseStateDescriptor fb;
                    fb.robot_name = robot.identity.name;
                    fb.link_name = joint.child_link;
                    fb.joint_name = joint.identity.name;
                    fb.runtime_joint_name = runtime_prefix + joint.identity.name;
                    fb.standalone_rigid_body = false;
                    fb.stable_id = joint.identity.stable_id;
                    fb.position_m = child != nullptr ? child->world_pose.position_m : joint.world_pose.position_m;
                    fb.quaternion_wxyz = child != nullptr ? child->world_pose.quaternion_wxyz
                                                          : joint.world_pose.quaternion_wxyz;
                    if (child != nullptr) {
                        fb.linear_velocity_world_mps = child->initial_linear_velocity_world_mps;
                        fb.angular_velocity_world_radps = child->initial_angular_velocity_world_radps;
                    }
                    desc.initial_state.floating_bases.push_back(std::move(fb));
                } else if (joint.joint_type == "revolute" ||
                           joint.joint_type == "continuous" ||
                           joint.joint_type == "prismatic") {
                    InitialJointStateDescriptor ij;
                    ij.robot_name = robot.identity.name;
                    ij.joint_name = joint.identity.name;
                    ij.runtime_joint_name = runtime_prefix + joint.identity.name;
                    ij.stable_id = joint.identity.stable_id;
                    ij.joint_type = joint.joint_type;
                    ij.reference_position = joint.state_separation.reference_position;
                    ij.initial_position = joint.state_separation.initial_position;
                    ij.initial_velocity = joint.state_separation.initial_velocity;
                    ij.drive_mode = joint.actuator.drive_mode;
                    ij.initial_target_position = joint.actuator.initial_target_position;
                    ij.initial_target_velocity = joint.actuator.initial_target_velocity;
                    ij.initial_target_effort = joint.actuator.initial_target_effort;
                    desc.initial_state.joints.push_back(std::move(ij));
                } else if (joint.joint_type != "fixed") {
                    return fail(ReadOnlySceneExportErrorCode::UnsupportedJointType,
                                "Read-only scene descriptor v1 initial_state does not support joint type '" +
                                joint.joint_type + "' on '" + robot.identity.name + "::" + joint.identity.name + "'.");
                }
            }
        }

        if (desc.compiled_physics_artifact.has_value()) {
            std::vector<PhysicsArtifactControlTopology> sorted_controls = desc.compiled_physics_artifact->controls;
            std::sort(sorted_controls.begin(), sorted_controls.end(),
                      [](const PhysicsArtifactControlTopology& a, const PhysicsArtifactControlTopology& b) {
                          return a.index < b.index;
                      });
            for (const PhysicsArtifactControlTopology& ctrl : sorted_controls) {
                InitialActuatorStateDescriptor act;
                act.control_index = ctrl.index;
                act.actuator_name = ctrl.name;
                act.robot_name = ctrl.robot;
                act.joint_name = ctrl.joint;
                act.mode = ctrl.mode;
                const JointDescriptor* j = nullptr;
                if (const auto rt_it = runtime_joint_lookup.find(ctrl.joint);
                    rt_it != runtime_joint_lookup.end()) {
                    j = rt_it->second;
                    act.joint_name = j->identity.name;
                } else if (const auto jt = joint_lookup.find(ctrl.robot + "::" + ctrl.joint);
                           jt != joint_lookup.end()) {
                    j = jt->second;
                    act.joint_name = j->identity.name;
                }
                if (j != nullptr) {
                    if (ctrl.mode == "position" || ctrl.mode == "affine" || j->actuator.drive_mode == "position") {
                        act.initial_ctrl = j->actuator.initial_target_position;
                    } else if (ctrl.mode == "velocity" || j->actuator.drive_mode == "velocity") {
                        act.initial_ctrl = j->actuator.initial_target_velocity;
                    } else {
                        act.initial_ctrl = j->actuator.initial_target_effort;
                    }
                }
                desc.initial_state.actuators.push_back(std::move(act));
            }
        } else {
            for (const InitialJointStateDescriptor& ij : desc.initial_state.joints) {
                if (ij.drive_mode == "passive") {
                    continue;
                }
                InitialActuatorStateDescriptor act;
                act.control_index = -1;
                act.actuator_name = ij.joint_name;
                act.robot_name = ij.robot_name;
                act.joint_name = ij.joint_name;
                act.mode = ij.drive_mode;
                if (ij.drive_mode == "position") {
                    act.initial_ctrl = ij.initial_target_position;
                } else if (ij.drive_mode == "velocity") {
                    act.initial_ctrl = ij.initial_target_velocity;
                } else {
                    act.initial_ctrl = ij.initial_target_effort;
                }
                desc.initial_state.actuators.push_back(std::move(act));
            }
        }
    }

    // Record sorted staged asset provenance inside descriptor.
    desc.provenance.staged_assets.clear();
    for (const auto& [relpath, payload] : result.staged_asset_payloads) {
        desc.provenance.staged_assets.push_back(
                {relpath, Sha256Hex(payload), static_cast<std::uint64_t>(payload.size())});
    }

    // Run t=0 robot internal self-contact preflight (without modifying descriptor schema v1).
    RunInitialSelfContactPreflight(
            compiled.snapshot,
            effective_settings,
            desc,
            options,
            &result.initial_self_contact_check,
            &result.diagnostics,
            reused_preflight_world);

    if (options.fail_on_initial_self_contact) {
        if (!result.initial_self_contact_check.executed) {
            const ReadOnlySceneExportErrorCode err_code =
                    result.initial_self_contact_check.status == "skipped_backend_unavailable"
                            ? ReadOnlySceneExportErrorCode::ArtifactCompileFailed
                            : (result.initial_self_contact_check.status == "disabled"
                                       ? ReadOnlySceneExportErrorCode::InvalidArgument
                                       : ReadOnlySceneExportErrorCode::PhysicsCompileFailed);
            return fail(err_code,
                        "fail_on_initial_self_contact requires executing the initial self-contact preflight, "
                        "but status was '" + result.initial_self_contact_check.status + "': " +
                        result.initial_self_contact_check.reason);
        }
        if (!result.initial_self_contact_check.pairs.empty()) {
            const InitialSelfContactPair& worst = result.initial_self_contact_check.pairs.front();
            return fail(ReadOnlySceneExportErrorCode::InitialSelfContactDetected,
                        "Detected " + std::to_string(result.initial_self_contact_check.pairs.size()) +
                        " initial robot self-contact geom pair(s) exceeding threshold: " +
                        FormatInitialSelfContactDiagnosticMessage(
                                worst, result.initial_self_contact_check.penetration_threshold_m));
        }
    }

    result.ok = true;
    result.error_code = ReadOnlySceneExportErrorCode::Ok;
    result.error.clear();
    return result;
}

bool ReadOnlySceneExtractor::CollectSceneDependencyClosure(
        const std::string& scene_path,
        SceneDependencyClosure* out_closure,
        ReadOnlySceneExportErrorCode* out_error_code,
        std::string* out_error,
        std::string* out_offending_path,
        bool* out_offending_is_scene) {
    return CollectSceneDependencyClosureWithProgress(
            scene_path,
            out_closure,
            {},
            {},
            out_error_code,
            out_error,
            out_offending_path,
            out_offending_is_scene);
}

bool ReadOnlySceneExtractor::CollectSceneDependencyClosureWithProgress(
        const std::string& scene_path,
        SceneDependencyClosure* out_closure,
        const SceneBundleProgressCallback& progress_callback,
        const SceneBundleCancelCheck& is_cancelled,
        ReadOnlySceneExportErrorCode* out_error_code,
        std::string* out_error,
        std::string* out_offending_path,
        bool* out_offending_is_scene) {
    if (out_closure != nullptr) {
        out_closure->referenced_scenes.clear();
        out_closure->referenced_resources.clear();
    }
    if (scene_path.empty()) {
        if (out_error_code) *out_error_code = ReadOnlySceneExportErrorCode::InvalidArgument;
        if (out_error) *out_error = "Scene path must not be empty.";
        return false;
    }

    const std::filesystem::path root_fs = ResolveFilesystemPath(scene_path);
    DependencyAuditState state;
    state.fallback_root_dir = root_fs.parent_path();
    state.progress_callback = progress_callback;
    state.is_cancelled = is_cancelled;

    if (!AuditSceneOrResourceRecursive(
                scene_path,
                {},
                "PackedScene",
                /*is_scene=*/true,
                state,
                out_error_code,
                out_error,
                out_offending_path,
                out_offending_is_scene)) {
        return false;
    }

    if (out_closure != nullptr) {
        out_closure->referenced_scenes.reserve(state.scenes_by_label.size());
        for (auto& [_, entry] : state.scenes_by_label) {
            out_closure->referenced_scenes.push_back(std::move(entry));
        }
        out_closure->referenced_resources.reserve(state.resources_by_label.size());
        for (auto& [_, entry] : state.resources_by_label) {
            out_closure->referenced_resources.push_back(std::move(entry));
        }
    }
    return true;
}

bool ReadOnlySceneExtractor::PopulateOnDiskDependencyProvenance(
        const std::string& scene_path,
        ReadOnlySceneExportResult* io_result) {
    if (io_result == nullptr || !io_result->ok || scene_path.empty()) {
        return false;
    }
    SceneDependencyClosure closure;
    ReadOnlySceneExportErrorCode audit_code = ReadOnlySceneExportErrorCode::Ok;
    std::string audit_error;
    if (!CollectSceneDependencyClosure(scene_path, &closure, &audit_code, &audit_error)) {
        io_result->ok = false;
        io_result->error_code = audit_code;
        io_result->error = std::move(audit_error);
        return false;
    }
    io_result->descriptor.provenance.referenced_scenes = std::move(closure.referenced_scenes);
    io_result->descriptor.provenance.referenced_resources = std::move(closure.referenced_resources);
    return true;
}

bool ReadOnlySceneExtractor::VerifyBundleDirectoryIntegrity(
        const std::string& bundle_dir,
        std::string* out_error) {
    return VerifyBundleDirectoryIntegrityWithProgress(bundle_dir, {}, {}, nullptr, out_error);
}

bool ReadOnlySceneExtractor::VerifyBundleDirectoryIntegrityWithProgress(
        const std::string& bundle_dir,
        const SceneBundleProgressCallback& progress_callback,
        const SceneBundleCancelCheck& is_cancelled,
        bool* out_cancelled,
        std::string* out_error) {
    if (out_cancelled != nullptr) {
        *out_cancelled = false;
    }
    if (bundle_dir.empty()) {
        if (out_error) *out_error = "Bundle directory path must not be empty.";
        return false;
    }
    std::error_code ec;
    const std::filesystem::path abs_dir = std::filesystem::absolute(std::filesystem::path(bundle_dir), ec);
    if (ec) {
        if (out_error) *out_error = "Failed to resolve bundle directory '" + bundle_dir + "': " + ec.message();
        return false;
    }
    const auto st = std::filesystem::symlink_status(abs_dir, ec);
    if (ec || st.type() != std::filesystem::file_type::directory) {
        if (out_error) *out_error = "Bundle path '" + bundle_dir + "' does not exist or is not a directory.";
        return false;
    }
    ExistingBundleSnapshot snapshot;
    return ValidateExistingGobotBundleDirectory(
            abs_dir, &snapshot, out_error, progress_callback, is_cancelled, out_cancelled);
}

ReadOnlySceneExportResult ReadOnlySceneExtractor::LoadAndExtractFromPathCore(
        const std::string& scene_path,
        const ReadOnlySceneExportOptions& options) {
    ReadOnlySceneExportResult result;
    if (scene_path.empty()) {
        result.error_code = ReadOnlySceneExportErrorCode::InvalidArgument;
        result.error = "Scene path must not be empty.";
        return result;
    }

    // Load PackedScene cleanly with CacheMode::Ignore (strict read-only, fresh load).
    Ref<PackedScene> packed = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(scene_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    if (!packed.IsValid()) {
        result.error_code = ReadOnlySceneExportErrorCode::SceneLoadFailed;
        result.error = "Failed to load PackedScene from '" + NormalizeSourceSceneLabel(scene_path) + "'.";
        return result;
    }

    Node* root = packed->Instantiate();
    if (root == nullptr) {
        result.error_code = ReadOnlySceneExportErrorCode::SceneLoadFailed;
        result.error = "Failed to instantiate PackedScene from '" + NormalizeSourceSceneLabel(scene_path) + "'.";
        return result;
    }

    struct NodeGuard {
        Node* ptr;
        ~NodeGuard() {
            if (ptr != nullptr) {
                Object::Delete(ptr);
            }
        }
    } guard{root};

    return Extract(root, scene_path, options);
}

ReadOnlySceneExportResult ReadOnlySceneExtractor::LoadAndExtractFromPath(
        const std::string& scene_path,
        const ReadOnlySceneExportOptions& options) {
    ReadOnlySceneExportResult result;
    if (scene_path.empty()) {
        result.error_code = ReadOnlySceneExportErrorCode::InvalidArgument;
        result.error = "Scene path must not be empty.";
        return result;
    }

    // 1. Audit recursive .jscn + external resource dependency closure and acyclicity before loading.
    SceneDependencyClosure closure;
    ReadOnlySceneExportErrorCode audit_code = ReadOnlySceneExportErrorCode::Ok;
    std::string audit_error;
    if (!CollectSceneDependencyClosure(scene_path, &closure, &audit_code, &audit_error)) {
        result.error_code = audit_code;
        result.error = std::move(audit_error);
        return result;
    }

    // 2. Load PackedScene cleanly with CacheMode::Ignore and extract strict-f64 descriptor.
    result = LoadAndExtractFromPathCore(scene_path, options);
    if (!result.ok) {
        return result;
    }

    result.descriptor.provenance.referenced_scenes = std::move(closure.referenced_scenes);
    result.descriptor.provenance.referenced_resources = std::move(closure.referenced_resources);
    return result;
}

Json ReadOnlySceneExtractor::ToJson(const ReadOnlySceneDescriptor& d) {
    Json ref_scenes = Json::array();
    for (const auto& r : d.provenance.referenced_scenes) {
        ref_scenes.push_back(Json{{"path", r.path}, {"sha256", r.sha256}});
    }
    Json ref_resources = Json::array();
    for (const auto& r : d.provenance.referenced_resources) {
        ref_resources.push_back(Json{
                {"bytes", r.bytes},
                {"path", r.path},
                {"sha256", r.sha256},
                {"type", r.type},
        });
    }
    Json scene_instances = Json::array();
    for (const auto& inst : d.provenance.scene_instances) {
        scene_instances.push_back(Json{
                {"name", inst.name},
                {"parent_scene_path", inst.parent_scene_path},
                {"scene_path", inst.scene_path},
                {"source_scene_path", inst.source_scene_path},
                {"stable_id", inst.stable_id},
                {"stable_id_source", ToString(inst.stable_id_source)},
                {"stable_key", inst.stable_key},
        });
    }
    Json staged_assets = Json::array();
    for (const auto& a : d.provenance.staged_assets) {
        staged_assets.push_back(Json{{"bytes", a.bytes}, {"relpath", a.relpath}, {"sha256", a.sha256}});
    }

    Json provenance = {
            {"allow_f32_preview", d.provenance.allow_f32_preview},
            {"build_real_precision", d.provenance.build_real_precision},
            {"gobot_commit", d.provenance.gobot_commit},
            {"gobot_version", d.provenance.gobot_version},
            {"referenced_resources", std::move(ref_resources)},
            {"referenced_scenes", std::move(ref_scenes)},
            {"scene_instances", std::move(scene_instances)},
            {"schema_version", d.provenance.schema_version},
            {"source_scene_path", d.provenance.source_scene_path},
            {"staged_assets", std::move(staged_assets)},
    };
    if (!d.provenance.required_features.empty()) {
        std::vector<std::string> sorted_features = d.provenance.required_features;
        std::sort(sorted_features.begin(), sorted_features.end());
        sorted_features.erase(std::unique(sorted_features.begin(), sorted_features.end()), sorted_features.end());
        provenance["required_features"] = std::move(sorted_features);
    }

    Json conventions = {
            {"first_step_control_contract", d.conventions.first_step_control_contract},
            {"quaternion_order", d.conventions.quaternion_order},
            {"units", d.conventions.units},
            {"up_axis", d.conventions.up_axis},
    };

    const auto& ps = d.physics_settings;
    Json physics_settings = {
            {"default_joint_gains", {
                    {"damping", ps.default_joint_damping},
                    {"effort_limit", ps.default_joint_effort_limit},
                    {"stiffness", ps.default_joint_stiffness},
                    {"velocity_limit", ps.default_joint_velocity_limit},
            }},
            {"dynamic_attachment_pool", {
                    {"connect_slot_capacity", ps.dynamic_attachment_connect_slot_capacity},
                    {"mode", ps.dynamic_attachment_pool_mode},
                    {"resolved_connect_slots", ps.resolved_dynamic_connect_slots},
                    {"resolved_weld_slots", ps.resolved_dynamic_weld_slots},
                    {"weld_slot_capacity", ps.dynamic_attachment_weld_slot_capacity},
            }},
            {"fixed_time_step_s", ps.fixed_time_step_s},
            {"gravity_mps2", ps.gravity_mps2},
            {"has_scene_authored_settings", ps.has_scene_authored_settings},
            {"mujoco_solver", {
                    {"cone", ps.cone},
                    {"convex_collision_iterations", ps.convex_collision_iterations},
                    {"convex_collision_tolerance", ps.convex_collision_tolerance},
                    {"disable_gravity", ps.disable_gravity},
                    {"disable_nativeccd", ps.disable_nativeccd},
                    {"enable_contact_override", ps.enable_contact_override},
                    {"enable_multiccd", ps.enable_multiccd},
                    {"enable_sleep", ps.enable_sleep},
                    {"impedance_ratio", ps.impedance_ratio},
                    {"integrator", ps.integrator},
                    {"iterations", ps.iterations},
                    {"jacobian", ps.jacobian},
                    {"line_search_iterations", ps.line_search_iterations},
                    {"line_search_tolerance", ps.line_search_tolerance},
                    {"memory_size_mb", ps.memory_size_mb},
                    {"no_slip_iterations", ps.no_slip_iterations},
                    {"no_slip_tolerance", ps.no_slip_tolerance},
                    {"override_friction", ps.override_friction},
                    {"override_margin", ps.override_margin},
                    {"override_solimp", ps.override_solimp},
                    {"override_solref", ps.override_solref},
                    {"solver", ps.solver},
                    {"tolerance", ps.tolerance},
            }},
            {"source_scene_path", ps.source_scene_path},
    };

    Json robots_json = Json::array();
    for (const RobotDescriptor& r : d.robots) {
        Json rj = IdentityToJson(r.identity);
        rj["standalone_rigid_body"] = r.standalone_rigid_body;
        rj["source_scene_path"] = r.source_scene_path;
        rj["world_pose"] = PoseToJson(r.world_pose);

        Json links_json = Json::array();
        for (const LinkDescriptor& l : r.links) {
            Json lj = IdentityToJson(l.identity);
            lj["role"] = l.role;
            lj["local_pose"] = PoseToJson(l.local_pose);
            lj["world_pose"] = PoseToJson(l.world_pose);
            lj["inertial"] = {
                    {"com_m", l.inertial.com_m},
                    {"diagonal", l.inertial.diagonal},
                    {"gravity_compensation", l.inertial.gravity_compensation},
                    {"has_inertial", l.inertial.has_inertial},
                    {"inertia_quat_wxyz", l.inertial.inertia_quat_wxyz},
                    {"mass_kg", l.inertial.mass_kg},
                    {"off_diagonal", l.inertial.off_diagonal},
            };
            lj["initial_linear_velocity_world_mps"] = l.initial_linear_velocity_world_mps;
            lj["initial_angular_velocity_world_radps"] = l.initial_angular_velocity_world_radps;
            Json shapes_json = Json::array();
            for (const CollisionShapeDescriptor& s : l.collision_shapes) {
                shapes_json.push_back(CollisionShapeToJson(s));
            }
            lj["collision_shapes"] = std::move(shapes_json);
            links_json.push_back(std::move(lj));
        }
        rj["links"] = std::move(links_json);

        Json joints_json = Json::array();
        for (const JointDescriptor& j : r.joints) {
            Json jj = IdentityToJson(j.identity);
            jj["joint_type"] = j.joint_type;
            jj["parent_link"] = j.parent_link;
            jj["child_link"] = j.child_link;
            jj["axis"] = j.axis;
            jj["local_pose"] = PoseToJson(j.local_pose);
            jj["world_pose"] = PoseToJson(j.world_pose);
            jj["limits"] = {
                    {"compliance", j.limits.compliance},
                    {"damping", j.limits.damping},
                    {"damping_ratio", j.limits.damping_ratio},
                    {"effort", j.limits.effort},
                    {"impedance", j.limits.impedance},
                    {"lower", j.limits.lower},
                    {"stiffness", j.limits.stiffness},
                    {"upper", j.limits.upper},
                    {"velocity", j.limits.velocity},
            };
            jj["dynamics"] = {
                    {"armature", j.dynamics.armature},
                    {"damping", j.dynamics.damping},
                    {"friction_loss", j.dynamics.friction_loss},
            };
            jj["state_separation"] = {
                    {"authored_initial_position", j.state_separation.authored_initial_position},
                    {"has_authored_initial_position", j.state_separation.has_authored_initial_position},
                    {"initial_position", j.state_separation.initial_position},
                    {"initial_velocity", j.state_separation.initial_velocity},
                    {"reference_position", j.state_separation.reference_position},
            };
            jj["actuator"] = {
                    {"affine_control_gain", j.actuator.affine_control_gain},
                    {"affine_enabled", j.actuator.affine_enabled},
                    {"affine_force_offset", j.actuator.affine_force_offset},
                    {"affine_inherit_range", j.actuator.affine_inherit_range},
                    {"affine_position_gain", j.actuator.affine_position_gain},
                    {"affine_velocity_gain", j.actuator.affine_velocity_gain},
                    {"command_deadband", j.actuator.command_deadband},
                    {"command_delay_steps", j.actuator.command_delay_steps},
                    {"command_slew_rate", j.actuator.command_slew_rate},
                    {"control_lower_limit", j.actuator.control_lower_limit},
                    {"control_upper_limit", j.actuator.control_upper_limit},
                    {"damping", j.actuator.damping},
                    {"drive_mode", j.actuator.drive_mode},
                    {"force_lower_limit", j.actuator.force_lower_limit},
                    {"force_upper_limit", j.actuator.force_upper_limit},
                    {"gear", j.actuator.gear},
                    {"initial_target_effort", j.actuator.initial_target_effort},
                    {"initial_target_position", j.actuator.initial_target_position},
                    {"initial_target_velocity", j.actuator.initial_target_velocity},
                    {"motor_stall_effort", j.actuator.motor_stall_effort},
                    {"motor_velocity_limit", j.actuator.motor_velocity_limit},
                    {"stiffness", j.actuator.stiffness},
                    {"strength_scale", j.actuator.strength_scale},
            };
            if (j.mimic.has_value()) {
                jj["mimic"] = {
                        {"compliance", j.mimic->compliance},
                        {"damping", j.mimic->damping},
                        {"damping_ratio", j.mimic->damping_ratio},
                        {"impedance", j.mimic->impedance},
                        {"mimic_joint", j.mimic->mimic_joint},
                        {"multiplier", j.mimic->multiplier},
                        {"offset", j.mimic->offset},
                        {"stiffness", j.mimic->stiffness},
                };
            } else {
                jj["mimic"] = nullptr;
            }
            joints_json.push_back(std::move(jj));
        }
        rj["joints"] = std::move(joints_json);

        Json pads_json = Json::array();
        for (const AttachmentPadDescriptor& p : r.attachment_pads) {
            Json pj = IdentityToJson(p.identity);
            pj["host_link_name"] = p.host_link_name;
            pj["enabled"] = p.enabled;
            pj["local_pose"] = PoseToJson(p.local_pose);
            pj["world_pose"] = PoseToJson(p.world_pose);
            pj["mechanism"] = p.mechanism;
            pj["constraint_type"] = p.constraint_type;
            pj["pad_normal_local"] = p.pad_normal_local;
            pj["pad_radius_m"] = p.pad_radius_m;
            pj["contact_point_offsets_m"] = p.contact_point_offsets_m;
            pj["engagement_distance_m"] = p.engagement_distance_m;
            pj["max_alignment_angle_deg"] = p.max_alignment_angle_deg;
            pj["min_engaged_points"] = p.min_engaged_points;
            pj["overload_limits"] = {
                    {"max_normal_tension_n", p.overload_limits.max_normal_tension_n},
                    {"max_peel_moment_nm", p.overload_limits.max_peel_moment_nm},
                    {"max_tangential_shear_n", p.overload_limits.max_tangential_shear_n},
                    {"max_total_force_n", p.overload_limits.max_total_force_n},
                    {"max_total_torque_nm", p.overload_limits.max_total_torque_nm},
                    {"max_twist_moment_nm", p.overload_limits.max_twist_moment_nm},
                    {"overload_break_time_s", p.overload_limits.overload_break_time_s},
            };
            pj["compliance"] = {
                    {"solimp", p.compliance.solimp},
                    {"solref", p.compliance.solref},
                    {"torquescale", p.compliance.torquescale},
            };
            pads_json.push_back(std::move(pj));
        }
        rj["attachment_pads"] = std::move(pads_json);

        Json sensors_json = Json::array();
        for (const SensorDescriptor& s : r.sensors) {
            sensors_json.push_back(SensorDescriptorToJson(s));
        }
        rj["sensors"] = std::move(sensors_json);
        rj["collision_exclusions"] = r.collision_exclusions;
        robots_json.push_back(std::move(rj));
    }

    Json cameras_json = Json::array();
    for (const CameraDescriptor& c : d.cameras) {
        Json cj = IdentityToJson(c.identity);
        cj["frame_id"] = c.frame_id;
        cj["parent_robot_name"] = c.parent_robot_name;
        cj["parent_link_name"] = c.parent_link_name;
        if (c.local_pose_in_parent_link.has_value()) {
            cj["local_pose_in_parent_link"] = PoseToJson(*c.local_pose_in_parent_link);
        } else {
            cj["local_pose_in_parent_link"] = nullptr;
        }
        cj["world_pose"] = PoseToJson(c.world_pose);
        cj["intrinsics"] = {
                {"cx", c.intrinsics.cx},
                {"cy", c.intrinsics.cy},
                {"fov_y_deg", c.intrinsics.fov_y_deg},
                {"fx", c.intrinsics.fx},
                {"fy", c.intrinsics.fy},
                {"height", c.intrinsics.height},
                {"intrinsics_mode", c.intrinsics.intrinsics_mode},
                {"optical_frame", c.intrinsics.optical_frame},
                {"width", c.intrinsics.width},
                {"z_far", c.intrinsics.z_far},
                {"z_near", c.intrinsics.z_near},
        };
        cj["extrinsics"] = {
                {"optical_frame", c.extrinsics.optical_frame},
                {"world_from_camera_gl", c.extrinsics.world_from_camera_gl},
                {"world_from_opencv", c.extrinsics.world_from_opencv},
                {"world_from_optical", c.extrinsics.world_from_optical},
                {"world_position_m", c.extrinsics.world_position_m},
        };
        cj["stereo_baseline_m"] = c.stereo_baseline_m;
        cameras_json.push_back(std::move(cj));
    }

    Json terrains_json = Json::array();
    for (const TerrainDescriptor& t : d.terrains) {
        Json tj = IdentityToJson(t.identity);
        tj["collision_layer"] = t.collision_layer;
        tj["collision_mask"] = t.collision_mask;
        tj["contact_offset_m"] = t.contact_offset_m;
        tj["heightfield_count"] = t.heightfield_count;
        tj["material"] = MaterialToJson(t.material);
        tj["mesh_patch_count"] = t.mesh_patch_count;
        tj["rest_offset_m"] = t.rest_offset_m;
        Json boxes = Json::array();
        for (const TerrainBoxDescriptor& b : t.boxes) {
            boxes.push_back(Json{{"size_m", b.size_m}, {"world_pose", PoseToJson(b.world_pose)}});
        }
        tj["boxes"] = std::move(boxes);
        terrains_json.push_back(std::move(tj));
    }

    Json loose_shapes_json = Json::array();
    for (const CollisionShapeDescriptor& s : d.loose_collision_shapes) {
        loose_shapes_json.push_back(CollisionShapeToJson(s));
    }

    Json fb_json = Json::array();
    for (const auto& fb : d.initial_state.floating_bases) {
        fb_json.push_back(Json{
                {"angular_velocity_world_radps", fb.angular_velocity_world_radps},
                {"joint_name", fb.joint_name},
                {"linear_velocity_world_mps", fb.linear_velocity_world_mps},
                {"link_name", fb.link_name},
                {"position_m", fb.position_m},
                {"quaternion_wxyz", fb.quaternion_wxyz},
                {"robot_name", fb.robot_name},
                {"runtime_joint_name", fb.runtime_joint_name},
                {"stable_id", fb.stable_id},
                {"standalone_rigid_body", fb.standalone_rigid_body},
        });
    }
    Json init_joints_json = Json::array();
    for (const auto& ij : d.initial_state.joints) {
        init_joints_json.push_back(Json{
                {"drive_mode", ij.drive_mode},
                {"initial_position", ij.initial_position},
                {"initial_target_effort", ij.initial_target_effort},
                {"initial_target_position", ij.initial_target_position},
                {"initial_target_velocity", ij.initial_target_velocity},
                {"initial_velocity", ij.initial_velocity},
                {"joint_name", ij.joint_name},
                {"joint_type", ij.joint_type},
                {"reference_position", ij.reference_position},
                {"robot_name", ij.robot_name},
                {"runtime_joint_name", ij.runtime_joint_name},
                {"stable_id", ij.stable_id},
        });
    }
    Json init_actuators_json = Json::array();
    for (const auto& act : d.initial_state.actuators) {
        init_actuators_json.push_back(Json{
                {"actuator_name", act.actuator_name},
                {"control_index", act.control_index},
                {"initial_ctrl", act.initial_ctrl},
                {"joint_name", act.joint_name},
                {"mode", act.mode},
                {"robot_name", act.robot_name},
        });
    }
    Json initial_state = {
            {"actuators", std::move(init_actuators_json)},
            {"first_step_control_contract", d.initial_state.first_step_control_contract},
            {"floating_bases", std::move(fb_json)},
            {"joints", std::move(init_joints_json)},
    };

    Json diagnostics_json = Json::array();
    for (const auto& diag : d.diagnostics) {
        diagnostics_json.push_back(Json{
                {"message", diag.message},
                {"path", diag.path},
                {"severity", diag.severity == PhysicsSceneCompileSeverity::Error ? "error" : "warning"},
        });
    }

    Json artifact_json = nullptr;
    if (d.compiled_physics_artifact.has_value()) {
        const auto& a = *d.compiled_physics_artifact;
        Json art_robots = Json::array();
        for (const auto& rt : a.robots) {
            art_robots.push_back(Json{
                    {"body_names", rt.body_names},
                    {"control_indices", rt.control_indices},
                    {"joint_names", rt.joint_names},
                    {"name", rt.name},
                    {"runtime_prefix", rt.runtime_prefix},
            });
        }
        Json art_controls = Json::array();
        for (const auto& ct : a.controls) {
            art_controls.push_back(Json{
                    {"index", ct.index},
                    {"joint", ct.joint},
                    {"mode", ct.mode},
                    {"name", ct.name},
                    {"robot", ct.robot},
            });
        }
        artifact_json = Json{
                {"backend", a.backend},
                {"content_digest", a.content_digest},
                {"controls", std::move(art_controls)},
                {"dimensions", {
                        {"nbody", a.nbody},
                        {"ngeom", a.ngeom},
                        {"nhfield", a.nhfield},
                        {"njoint", a.njoint},
                        {"nq", a.nq},
                        {"nsensor", a.nsensor},
                        {"nu", a.nu},
                        {"nv", a.nv},
                }},
                {"dynamic_connect_slot_count", a.dynamic_connect_slot_count},
                {"dynamic_weld_slot_count", a.dynamic_weld_slot_count},
                {"robots", std::move(art_robots)},
                {"schema_version", a.schema_version},
                {"xml_relpath", a.xml_relpath},
                {"xml_sha256", a.xml_sha256},
        };
    }

    Json root_doc = {
            {"cameras", std::move(cameras_json)},
            {"compiled_physics_artifact", std::move(artifact_json)},
            {"conventions", std::move(conventions)},
            {"diagnostics", std::move(diagnostics_json)},
            {"initial_state", std::move(initial_state)},
            {"loose_collision_shapes", std::move(loose_shapes_json)},
            {"physics_settings", std::move(physics_settings)},
            {"provenance", std::move(provenance)},
            {"robots", std::move(robots_json)},
            {"schema_version", d.schema_version},
            {"terrains", std::move(terrains_json)},
    };
    if (!d.loose_sensors.empty()) {
        Json loose_sensors_json = Json::array();
        for (const SensorDescriptor& s : d.loose_sensors) {
            loose_sensors_json.push_back(SensorDescriptorToJson(s));
        }
        root_doc["loose_sensors"] = std::move(loose_sensors_json);
    }
    return root_doc;
}

namespace {

bool ParseStableIdentitySource(std::string_view text, StableIdentitySource* out_source) {
    if (text == "path_fallback") {
        *out_source = StableIdentitySource::PathFallback;
        return true;
    }
    if (text == "authored") {
        *out_source = StableIdentitySource::Authored;
        return true;
    }
    if (text == "instance_scoped") {
        *out_source = StableIdentitySource::InstanceScoped;
        return true;
    }
    return false;
}

bool RequireObject(const Json& parent, const char* key, const Json** out_obj,
                   const std::string& ctx, std::string* out_error) {
    if (!parent.is_object() || !parent.contains(key) || !parent[key].is_object()) {
        if (out_error) *out_error = ctx + ": missing or non-object field '" + key + "'.";
        return false;
    }
    *out_obj = &parent[key];
    return true;
}

bool RequireArray(const Json& parent, const char* key, const Json** out_arr,
                  const std::string& ctx, std::string* out_error) {
    if (!parent.is_object() || !parent.contains(key) || !parent[key].is_array()) {
        if (out_error) *out_error = ctx + ": missing or non-array field '" + key + "'.";
        return false;
    }
    *out_arr = &parent[key];
    return true;
}

bool RequireString(const Json& parent, const char* key, std::string* out_val,
                   const std::string& ctx, std::string* out_error) {
    if (!parent.is_object() || !parent.contains(key) || !parent[key].is_string()) {
        if (out_error) *out_error = ctx + ": missing or non-string field '" + key + "'.";
        return false;
    }
    *out_val = parent[key].get<std::string>();
    return true;
}

bool OptionalString(const Json& parent, const char* key, std::string* out_val,
                    const std::string& ctx, std::string* out_error) {
    if (!parent.contains(key)) {
        return true;
    }
    if (!parent[key].is_string()) {
        if (out_error) *out_error = ctx + ": field '" + key + "' must be a string.";
        return false;
    }
    *out_val = parent[key].get<std::string>();
    return true;
}

bool RequireBool(const Json& parent, const char* key, bool* out_val,
                 const std::string& ctx, std::string* out_error) {
    if (!parent.is_object() || !parent.contains(key) || !parent[key].is_boolean()) {
        if (out_error) *out_error = ctx + ": missing or non-boolean field '" + key + "'.";
        return false;
    }
    *out_val = parent[key].get<bool>();
    return true;
}

bool OptionalBool(const Json& parent, const char* key, bool* out_val,
                  const std::string& ctx, std::string* out_error) {
    if (!parent.contains(key)) {
        return true;
    }
    if (!parent[key].is_boolean()) {
        if (out_error) *out_error = ctx + ": field '" + key + "' must be a boolean.";
        return false;
    }
    *out_val = parent[key].get<bool>();
    return true;
}

bool RequireFiniteDouble(const Json& parent, const char* key, double* out_val,
                         const std::string& ctx, std::string* out_error) {
    if (!parent.is_object() || !parent.contains(key) || !parent[key].is_number()) {
        if (out_error) *out_error = ctx + ": missing or non-numeric field '" + key + "'.";
        return false;
    }
    const double v = parent[key].get<double>();
    if (!std::isfinite(v)) {
        if (out_error) *out_error = ctx + ": field '" + key + "' must be finite.";
        return false;
    }
    *out_val = v;
    return true;
}

bool OptionalFiniteDouble(const Json& parent, const char* key, double* out_val,
                          const std::string& ctx, std::string* out_error) {
    if (!parent.contains(key)) {
        return true;
    }
    return RequireFiniteDouble(parent, key, out_val, ctx, out_error);
}

bool RequireUint64(const Json& parent, const char* key, std::uint64_t* out_val,
                   const std::string& ctx, std::string* out_error) {
    if (!parent.is_object() || !parent.contains(key) || !parent[key].is_number_unsigned()) {
        if (out_error) *out_error = ctx + ": missing or non-unsigned-integer field '" + key + "'.";
        return false;
    }
    *out_val = parent[key].get<std::uint64_t>();
    return true;
}

bool OptionalUint64(const Json& parent, const char* key, std::uint64_t* out_val,
                    const std::string& ctx, std::string* out_error) {
    if (!parent.contains(key)) {
        return true;
    }
    return RequireUint64(parent, key, out_val, ctx, out_error);
}

bool RequireUint32(const Json& parent, const char* key, std::uint32_t* out_val,
                   const std::string& ctx, std::string* out_error) {
    std::uint64_t raw = 0;
    if (!RequireUint64(parent, key, &raw, ctx, out_error)) {
        return false;
    }
    if (raw > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
        if (out_error) *out_error = ctx + ": field '" + key + "' exceeds uint32 range.";
        return false;
    }
    *out_val = static_cast<std::uint32_t>(raw);
    return true;
}

bool RequireInt(const Json& parent, const char* key, int* out_val,
                const std::string& ctx, std::string* out_error) {
    if (!parent.is_object() || !parent.contains(key) || !parent[key].is_number_integer()) {
        if (out_error) *out_error = ctx + ": missing or non-integer field '" + key + "'.";
        return false;
    }
    const std::int64_t raw = parent[key].get<std::int64_t>();
    if (raw < static_cast<std::int64_t>(std::numeric_limits<int>::min()) ||
        raw > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
        if (out_error) *out_error = ctx + ": field '" + key + "' exceeds int32 range.";
        return false;
    }
    *out_val = static_cast<int>(raw);
    return true;
}

template <std::size_t N>
bool ParseFixedDoubleArrayValue(const Json& val, std::array<double, N>* out_arr,
                                const std::string& ctx, std::string* out_error) {
    if (!val.is_array() || val.size() != N) {
        if (out_error) {
            *out_error = ctx + ": expected numeric array of length " + std::to_string(N) + ".";
        }
        return false;
    }
    for (std::size_t i = 0; i < N; ++i) {
        if (!val[i].is_number()) {
            if (out_error) *out_error = ctx + "[" + std::to_string(i) + "] must be numeric.";
            return false;
        }
        const double v = val[i].get<double>();
        if (!std::isfinite(v)) {
            if (out_error) *out_error = ctx + "[" + std::to_string(i) + "] must be finite.";
            return false;
        }
        (*out_arr)[i] = v;
    }
    return true;
}

template <std::size_t N>
bool RequireFixedDoubleArray(const Json& parent, const char* key, std::array<double, N>* out_arr,
                             const std::string& ctx, std::string* out_error) {
    if (!parent.is_object() || !parent.contains(key)) {
        if (out_error) *out_error = ctx + ": missing array field '" + key + "'.";
        return false;
    }
    return ParseFixedDoubleArrayValue(parent[key], out_arr, ctx + "." + key, out_error);
}

template <std::size_t N>
bool OptionalFixedDoubleArray(const Json& parent, const char* key, std::array<double, N>* out_arr,
                              const std::string& ctx, std::string* out_error) {
    if (!parent.contains(key)) {
        return true;
    }
    return ParseFixedDoubleArrayValue(parent[key], out_arr, ctx + "." + key, out_error);
}

bool ValidateUnitQuaternionArray(const std::array<double, 4>& q, const std::string& ctx, std::string* out_error) {
    const double norm = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (!std::isfinite(norm) || std::abs(norm - 1.0) > kQuaternionNormTolerance) {
        if (out_error) *out_error = ctx + ": quaternion must be unit length.";
        return false;
    }
    return true;
}

bool ParsePoseFromJson(const Json& obj, PoseDescriptor* out_pose, const std::string& ctx, std::string* out_error) {
    if (!obj.is_object()) {
        if (out_error) *out_error = ctx + ": pose must be an object.";
        return false;
    }
    if (!RequireFixedDoubleArray(obj, "position_m", &out_pose->position_m, ctx, out_error) ||
        !RequireFixedDoubleArray(obj, "quaternion_wxyz", &out_pose->quaternion_wxyz, ctx, out_error)) {
        return false;
    }
    return ValidateUnitQuaternionArray(out_pose->quaternion_wxyz, ctx + ".quaternion_wxyz", out_error);
}

bool ParseStringVector(const Json& val, std::vector<std::string>* out_vec,
                       const std::string& ctx, std::string* out_error) {
    if (!val.is_array()) {
        if (out_error) *out_error = ctx + ": expected string array.";
        return false;
    }
    out_vec->clear();
    out_vec->reserve(val.size());
    for (std::size_t i = 0; i < val.size(); ++i) {
        if (!val[i].is_string()) {
            if (out_error) *out_error = ctx + "[" + std::to_string(i) + "] must be a string.";
            return false;
        }
        out_vec->push_back(val[i].get<std::string>());
    }
    return true;
}

bool ParseIdentityFromJson(const Json& obj, EntityIdentityDescriptor* out_id,
                           const std::string& ctx,
                           std::unordered_set<std::uint64_t>* seen_ids,
                           std::unordered_set<std::string>* seen_keys,
                           bool register_unique,
                           std::string* out_error) {
    std::string src_str;
    if (!RequireUint64(obj, "stable_id", &out_id->stable_id, ctx, out_error) ||
        !RequireString(obj, "stable_key", &out_id->stable_key, ctx, out_error) ||
        !RequireString(obj, "stable_id_source", &src_str, ctx, out_error) ||
        !RequireString(obj, "name", &out_id->name, ctx, out_error) ||
        !RequireString(obj, "scene_path", &out_id->scene_path, ctx, out_error) ||
        !OptionalString(obj, "semantic_label", &out_id->semantic_label, ctx, out_error)) {
        return false;
    }
    if (out_id->stable_id == 0 || out_id->stable_key.empty()) {
        if (out_error) *out_error = ctx + ": zero stable_id or empty stable_key.";
        return false;
    }
    if (!ParseStableIdentitySource(src_str, &out_id->stable_id_source)) {
        if (out_error) *out_error = ctx + ": unknown stable_id_source '" + src_str + "'.";
        return false;
    }
    if (obj.contains("persistent_groups")) {
        if (!ParseStringVector(obj["persistent_groups"], &out_id->persistent_groups,
                               ctx + ".persistent_groups", out_error)) {
            return false;
        }
    }
    if (register_unique) {
        if (!seen_ids->insert(out_id->stable_id).second) {
            if (out_error) {
                *out_error = ctx + ": duplicate stable_id " + std::to_string(out_id->stable_id) + ".";
            }
            return false;
        }
        if (!seen_keys->insert(out_id->stable_key).second) {
            if (out_error) {
                *out_error = ctx + ": duplicate stable_key '" + out_id->stable_key + "'.";
            }
            return false;
        }
    }
    return true;
}

bool ParseMaterialFromJson(const Json& obj, PhysicsMaterialDescriptor* out_mat,
                           const std::string& ctx, std::string* out_error) {
    if (!obj.is_object()) {
        if (out_error) *out_error = ctx + ": material must be an object.";
        return false;
    }
    if (!RequireFiniteDouble(obj, "sliding_friction", &out_mat->sliding_friction, ctx, out_error) ||
        !RequireFiniteDouble(obj, "torsional_friction", &out_mat->torsional_friction, ctx, out_error) ||
        !RequireFiniteDouble(obj, "rolling_friction", &out_mat->rolling_friction, ctx, out_error) ||
        !RequireFiniteDouble(obj, "restitution", &out_mat->restitution, ctx, out_error) ||
        !RequireFiniteDouble(obj, "contact_compliance", &out_mat->contact_compliance, ctx, out_error) ||
        !RequireFiniteDouble(obj, "contact_damping", &out_mat->contact_damping, ctx, out_error) ||
        !RequireString(obj, "contact_friction_mode", &out_mat->contact_friction_mode, ctx, out_error) ||
        !RequireInt(obj, "contact_priority", &out_mat->contact_priority, ctx, out_error) ||
        !RequireFixedDoubleArray(obj, "contact_impedance", &out_mat->contact_impedance, ctx, out_error)) {
        return false;
    }
    std::string mat_err;
    if (!ValidateMaterial(*out_mat, &mat_err)) {
        if (out_error) *out_error = ctx + ": " + mat_err;
        return false;
    }
    return true;
}

bool ParseCollisionShapeFromJson(const Json& obj, CollisionShapeDescriptor* out_shape,
                                 const std::string& ctx,
                                 std::unordered_set<std::uint64_t>* seen_ids,
                                 std::unordered_set<std::string>* seen_keys,
                                 std::string* out_error) {
    if (!ParseIdentityFromJson(obj, &out_shape->identity, ctx, seen_ids, seen_keys, true, out_error) ||
        !RequireString(obj, "type", &out_shape->type, ctx, out_error) ||
        !OptionalBool(obj, "convex", &out_shape->convex, ctx, out_error) ||
        !OptionalBool(obj, "disabled", &out_shape->disabled, ctx, out_error)) {
        return false;
    }
    const Json* local_pose_json = nullptr;
    const Json* world_pose_json = nullptr;
    const Json* mat_json = nullptr;
    if (!RequireObject(obj, "local_pose", &local_pose_json, ctx, out_error) ||
        !ParsePoseFromJson(*local_pose_json, &out_shape->local_pose, ctx + ".local_pose", out_error) ||
        !RequireObject(obj, "world_pose", &world_pose_json, ctx, out_error) ||
        !ParsePoseFromJson(*world_pose_json, &out_shape->world_pose, ctx + ".world_pose", out_error) ||
        !OptionalFixedDoubleArray(obj, "box_size_m", &out_shape->box_size_m, ctx, out_error) ||
        !OptionalFiniteDouble(obj, "radius_m", &out_shape->radius_m, ctx, out_error) ||
        !OptionalFiniteDouble(obj, "height_m", &out_shape->height_m, ctx, out_error) ||
        !OptionalString(obj, "mesh_asset_relpath", &out_shape->mesh_asset_relpath, ctx, out_error) ||
        !OptionalString(obj, "mesh_asset_sha256", &out_shape->mesh_asset_sha256, ctx, out_error) ||
        !OptionalUint64(obj, "mesh_vertex_count", &out_shape->mesh_vertex_count, ctx, out_error) ||
        !OptionalUint64(obj, "mesh_index_count", &out_shape->mesh_index_count, ctx, out_error) ||
        !RequireUint32(obj, "collision_layer", &out_shape->collision_layer, ctx, out_error) ||
        !RequireUint32(obj, "collision_mask", &out_shape->collision_mask, ctx, out_error) ||
        !RequireFiniteDouble(obj, "contact_offset_m", &out_shape->contact_offset_m, ctx, out_error) ||
        !RequireFiniteDouble(obj, "rest_offset_m", &out_shape->rest_offset_m, ctx, out_error) ||
        !RequireObject(obj, "material", &mat_json, ctx, out_error) ||
        !ParseMaterialFromJson(*mat_json, &out_shape->material, ctx + ".material", out_error)) {
        return false;
    }

    const std::string& st = out_shape->type;
    if (st == "box") {
        if (out_shape->box_size_m[0] <= 0.0 || out_shape->box_size_m[1] <= 0.0 || out_shape->box_size_m[2] <= 0.0) {
            if (out_error) *out_error = ctx + ": box_size_m must be strictly positive.";
            return false;
        }
    } else if (st == "sphere") {
        if (out_shape->radius_m <= 0.0) {
            if (out_error) *out_error = ctx + ": sphere radius_m must be strictly positive.";
            return false;
        }
    } else if (st == "cylinder" || st == "capsule") {
        if (out_shape->radius_m <= 0.0 || out_shape->height_m <= 0.0) {
            if (out_error) *out_error = ctx + ": cylinder/capsule radius_m and height_m must be strictly positive.";
            return false;
        }
    } else if (st == "mesh") {
        if (!out_shape->mesh_asset_relpath.empty() && !IsSafeBundleRelativePath(out_shape->mesh_asset_relpath)) {
            if (out_error) *out_error = ctx + ": unsafe mesh_asset_relpath.";
            return false;
        }
        if (!out_shape->mesh_asset_sha256.empty() && !IsValidSha256HexString(out_shape->mesh_asset_sha256)) {
            if (out_error) *out_error = ctx + ": invalid mesh_asset_sha256.";
            return false;
        }
    } else if (st != "plane") {
        if (out_error) *out_error = ctx + ": unknown collision shape type '" + st + "'.";
        return false;
    }
    return true;
}

bool ValidateRowMajorSo3Matrix4(const std::array<double, 16>& m, const std::string& ctx, std::string* out_error) {
    Matrix4d mat;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            mat(r, c) = m[static_cast<std::size_t>(r * 4 + c)];
        }
    }
    std::string reason;
    if (!ValidateMatrix4dRigid(mat, &reason)) {
        if (out_error) *out_error = ctx + ": " + reason;
        return false;
    }
    return true;
}

bool IsSupportedV1JointTypeString(std::string_view jt) {
    return jt == "fixed" || jt == "revolute" || jt == "continuous" || jt == "prismatic" || jt == "floating";
}

bool IsSupportedDriveModeString(std::string_view dm) {
    return dm == "passive" || dm == "position" || dm == "velocity" || dm == "effort";
}

bool IsSupportedSolverString(std::string_view solver) {
    return solver == "pgs" || solver == "cg" || solver == "newton";
}

bool IsSupportedIntegratorString(std::string_view integrator) {
    return integrator == "euler" || integrator == "rk4" ||
           integrator == "implicit" || integrator == "implicitfast";
}

bool IsSupportedConeString(std::string_view cone) {
    return cone == "pyramidal" || cone == "elliptic";
}

bool IsSupportedJacobianString(std::string_view jacobian) {
    return jacobian == "dense" || jacobian == "sparse" || jacobian == "auto";
}

bool ValidateDescriptorSemanticConsistency(const ReadOnlySceneDescriptor& d, std::string* out_error) {
    auto fail = [&](std::string msg) -> bool {
        if (out_error != nullptr) {
            *out_error = std::move(msg);
        }
        return false;
    };

    // 0. Validate physics_settings solver/integrator enums and bounds.
    {
        const PhysicsSettingsDescriptor& ps = d.physics_settings;
        if (!IsSupportedSolverString(ps.solver)) {
            return fail("physics_settings.mujoco_solver.solver has unsupported value '" + ps.solver + "'.");
        }
        if (!IsSupportedIntegratorString(ps.integrator)) {
            return fail("physics_settings.mujoco_solver.integrator has unsupported value '" + ps.integrator + "'.");
        }
        if (!IsSupportedConeString(ps.cone)) {
            return fail("physics_settings.mujoco_solver.cone has unsupported value '" + ps.cone + "'.");
        }
        if (!IsSupportedJacobianString(ps.jacobian)) {
            return fail("physics_settings.mujoco_solver.jacobian has unsupported value '" + ps.jacobian + "'.");
        }
        if (ps.iterations < 0 || ps.line_search_iterations < 0 ||
            ps.no_slip_iterations < 0 || ps.convex_collision_iterations < 0 ||
            !std::isfinite(ps.tolerance) || ps.tolerance < 0.0 ||
            !std::isfinite(ps.line_search_tolerance) || ps.line_search_tolerance < 0.0 ||
            !std::isfinite(ps.no_slip_tolerance) || ps.no_slip_tolerance < 0.0 ||
            !std::isfinite(ps.convex_collision_tolerance) || ps.convex_collision_tolerance < 0.0 ||
            !std::isfinite(ps.impedance_ratio) || ps.impedance_ratio < 0.0) {
            return fail("physics_settings.mujoco_solver contains negative or non-finite solver parameters.");
        }
        for (const std::string& feat : d.provenance.required_features) {
            if (!IsSupportedBundleV1FeatureImpl(feat)) {
                return fail("provenance.required_features declares unsupported v1 feature '" + feat +
                            "'; upgrade Gobot SceneBundleReader to consume this bundle safely.");
            }
        }
    }

    // 1. Validate per-robot names, link/joint references, parent-child topology, drive modes, and joint axes.
    std::unordered_map<std::string, const RobotDescriptor*> robots_by_name;
    std::unordered_map<std::string, std::unordered_map<std::string, const LinkDescriptor*>> links_by_robot;
    std::unordered_map<std::string, std::unordered_map<std::string, const JointDescriptor*>> joints_by_robot;

    for (std::size_t ri = 0; ri < d.robots.size(); ++ri) {
        const RobotDescriptor& r = d.robots[ri];
        if (r.identity.name.empty()) {
            return fail("robots[" + std::to_string(ri) + "]: robot name must not be empty.");
        }
        if (!robots_by_name.emplace(r.identity.name, &r).second) {
            return fail("Duplicate robot name '" + r.identity.name + "' in descriptor.");
        }
        auto& link_map = links_by_robot[r.identity.name];
        for (std::size_t li = 0; li < r.links.size(); ++li) {
            const LinkDescriptor& l = r.links[li];
            if (l.identity.name.empty()) {
                return fail("Robot '" + r.identity.name + "' links[" + std::to_string(li) +
                            "]: link name must not be empty.");
            }
            if (l.role != "physical" && l.role != "virtual_root") {
                return fail("Robot '" + r.identity.name + "' link '" + l.identity.name +
                            "' has unsupported role '" + l.role + "'.");
            }
            if (!link_map.emplace(l.identity.name, &l).second) {
                return fail("Robot '" + r.identity.name + "' contains duplicate link name '" +
                            l.identity.name + "'.");
            }
        }
        for (std::size_t si = 0; si < r.sensors.size(); ++si) {
            const SensorDescriptor& s = r.sensors[si];
            const std::string sctx = "Robot '" + r.identity.name + "' sensors[" + std::to_string(si) + "]";
            if (s.identity.name.empty()) {
                return fail(sctx + ": sensor name must not be empty.");
            }
            if (s.link_name.empty() || link_map.find(s.link_name) == link_map.end()) {
                return fail(sctx + " ('" + s.identity.name + "') references unknown link_name '" +
                            s.link_name + "'.");
            }
            std::string sensor_err;
            if (!ValidateSensorDescriptorFields(s, sctx + " ('" + s.identity.name + "')", &sensor_err)) {
                return fail(std::move(sensor_err));
            }
        }
        if (r.standalone_rigid_body) {
            if (r.links.size() != 1 || !r.joints.empty() || r.links.front().role != "physical") {
                return fail("Standalone RigidBody3D '" + r.identity.name +
                            "' must have exactly one physical link and zero joints.");
            }
            if (r.identity.stable_id != r.links.front().identity.stable_id) {
                return fail("Standalone RigidBody3D '" + r.identity.name +
                            "' stable_id (" + std::to_string(r.identity.stable_id) +
                            ") disagrees with its sole link stable_id (" +
                            std::to_string(r.links.front().identity.stable_id) + ").");
            }
            continue;
        }
        auto& joint_map = joints_by_robot[r.identity.name];
        std::unordered_map<std::string, std::vector<const JointDescriptor*>> parent_joints_by_child;
        for (std::size_t ji = 0; ji < r.joints.size(); ++ji) {
            const JointDescriptor& j = r.joints[ji];
            if (j.identity.name.empty()) {
                return fail("Robot '" + r.identity.name + "' joints[" + std::to_string(ji) +
                            "]: joint name must not be empty.");
            }
            if (!joint_map.emplace(j.identity.name, &j).second) {
                return fail("Robot '" + r.identity.name + "' contains duplicate joint name '" +
                            j.identity.name + "'.");
            }
            if (!IsSupportedDriveModeString(j.actuator.drive_mode)) {
                return fail("Joint '" + r.identity.name + "::" + j.identity.name +
                            "' has invalid actuator.drive_mode '" + j.actuator.drive_mode + "'.");
            }
            const auto child_it = link_map.find(j.child_link);
            if (child_it == link_map.end() || child_it->second == nullptr) {
                return fail("Joint '" + r.identity.name + "::" + j.identity.name +
                            "' references unknown child_link '" + j.child_link + "'.");
            }
            if (j.joint_type != "fixed" && child_it->second->role != "physical") {
                return fail("Movable joint '" + r.identity.name + "::" + j.identity.name +
                            "' child_link '" + j.child_link + "' must have role 'physical'.");
            }
            if (!j.parent_link.empty()) {
                if (j.parent_link == j.child_link) {
                    return fail("Joint '" + r.identity.name + "::" + j.identity.name +
                                "' cannot connect link '" + j.child_link + "' to itself.");
                }
                const auto parent_it = link_map.find(j.parent_link);
                if (parent_it == link_map.end() || parent_it->second == nullptr) {
                    return fail("Joint '" + r.identity.name + "::" + j.identity.name +
                                "' references unknown parent_link '" + j.parent_link + "'.");
                }
                if (j.joint_type == "floating" && parent_it->second->role != "virtual_root") {
                    return fail("Floating joint '" + r.identity.name + "::" + j.identity.name +
                                "' cannot attach to physical parent_link '" + j.parent_link + "'.");
                }
            }
            if (j.joint_type == "revolute" || j.joint_type == "continuous" || j.joint_type == "prismatic") {
                const double axis_norm = std::sqrt(
                        j.axis[0] * j.axis[0] + j.axis[1] * j.axis[1] + j.axis[2] * j.axis[2]);
                if (!std::isfinite(axis_norm) || axis_norm <= 1.0e-8) {
                    return fail("Scalar joint '" + r.identity.name + "::" + j.identity.name +
                                "' must have a finite non-zero axis.");
                }
            }
            parent_joints_by_child[j.child_link].push_back(&j);
        }

        // Validate physical parent-child tree invariants for every physical link in this robot.
        std::unordered_map<std::string, std::string> physical_parent_by_link;
        for (const LinkDescriptor& l : r.links) {
            if (l.role != "physical") {
                continue;
            }
            const auto pjit = parent_joints_by_child.find(l.identity.name);
            if (pjit == parent_joints_by_child.end() || pjit->second.empty()) {
                physical_parent_by_link.emplace(l.identity.name, std::string{});
                continue;
            }
            const auto& pjoints = pjit->second;
            const std::string& resolved_parent = pjoints.front()->parent_link;
            std::size_t movable_count = 0;
            bool has_floating = false;
            for (const JointDescriptor* pj : pjoints) {
                if (pj->parent_link != resolved_parent) {
                    return fail("Physical link '" + r.identity.name + "::" + l.identity.name +
                                "' has parent joints with conflicting parent_link ('" +
                                resolved_parent + "' vs '" + pj->parent_link + "').");
                }
                if (pj->joint_type != "fixed") {
                    ++movable_count;
                    if (pj->joint_type == "floating") {
                        has_floating = true;
                    }
                }
            }
            if (movable_count > 0 && movable_count != pjoints.size()) {
                return fail("Physical link '" + r.identity.name + "::" + l.identity.name +
                            "' mixes fixed and movable parent joints.");
            }
            if (has_floating && movable_count > 1) {
                return fail("Physical link '" + r.identity.name + "::" + l.identity.name +
                            "' combines a floating joint with additional parent joints.");
            }
            std::string physical_parent;
            if (!resolved_parent.empty()) {
                const auto pit = link_map.find(resolved_parent);
                if (pit != link_map.end() && pit->second != nullptr && pit->second->role == "physical") {
                    physical_parent = resolved_parent;
                }
            }
            physical_parent_by_link.emplace(l.identity.name, std::move(physical_parent));
        }

        // Verify the physical link parent-child graph is acyclic.
        for (const auto& [link_name, _parent] : physical_parent_by_link) {
            std::unordered_set<std::string> visited{link_name};
            std::string cursor = _parent;
            while (!cursor.empty()) {
                if (!visited.insert(cursor).second) {
                    return fail("Cyclic physical parent-child topology detected in robot '" +
                                r.identity.name + "' involving link '" + link_name + "'.");
                }
                const auto next_it = physical_parent_by_link.find(cursor);
                if (next_it == physical_parent_by_link.end()) {
                    break;
                }
                cursor = next_it->second;
            }
        }
    }

    // 2. Validate compiled_physics_artifact robot/control topology completeness & unique ownership.
    std::unordered_map<std::string, std::string> prefix_by_robot;
    std::unordered_map<std::int32_t, const PhysicsArtifactControlTopology*> artifact_controls_by_index;
    const bool has_artifact = d.compiled_physics_artifact.has_value();
    if (has_artifact) {
        const CompiledPhysicsArtifactDescriptor& art = *d.compiled_physics_artifact;
        if (art.robots.size() != d.robots.size()) {
            return fail("compiled_physics_artifact.robots count (" + std::to_string(art.robots.size()) +
                        ") disagrees with descriptor robots count (" + std::to_string(d.robots.size()) + ").");
        }
        std::unordered_set<std::string> seen_prefixes;
        for (const PhysicsArtifactRobotTopology& rt : art.robots) {
            if (robots_by_name.find(rt.name) == robots_by_name.end()) {
                return fail("compiled_physics_artifact.robots references unknown robot '" + rt.name + "'.");
            }
            if (rt.runtime_prefix.empty()) {
                return fail("compiled_physics_artifact.robots['" + rt.name +
                            "'] has empty runtime_prefix.");
            }
            if (!prefix_by_robot.emplace(rt.name, rt.runtime_prefix).second) {
                return fail("compiled_physics_artifact.robots contains duplicate robot '" + rt.name + "'.");
            }
            if (!seen_prefixes.insert(rt.runtime_prefix).second) {
                return fail("compiled_physics_artifact.robots contains duplicate runtime_prefix '" +
                            rt.runtime_prefix + "'.");
            }
        }
        if (art.controls.size() != static_cast<std::size_t>(art.nu)) {
            return fail("compiled_physics_artifact.controls count (" + std::to_string(art.controls.size()) +
                        ") disagrees with dimensions.nu (" + std::to_string(art.nu) + ").");
        }
        std::unordered_map<std::string, std::size_t> expected_ctrl_count_by_robot;
        for (const PhysicsArtifactControlTopology& ct : art.controls) {
            if (ct.index < 0 || static_cast<std::uint64_t>(ct.index) >= art.nu) {
                return fail("compiled_physics_artifact.controls index " + std::to_string(ct.index) +
                            " is out of range [0, " + std::to_string(art.nu) + ").");
            }
            if (!artifact_controls_by_index.emplace(ct.index, &ct).second) {
                return fail("compiled_physics_artifact.controls contains duplicate index " +
                            std::to_string(ct.index) + ".");
            }
            if (robots_by_name.find(ct.robot) == robots_by_name.end()) {
                return fail("compiled_physics_artifact.controls[" + std::to_string(ct.index) +
                            "] references unknown robot '" + ct.robot + "'.");
            }
            ++expected_ctrl_count_by_robot[ct.robot];
        }

        std::unordered_set<std::string> seen_robot_body_names;
        std::unordered_set<std::string> seen_robot_joint_names;
        std::unordered_set<std::int32_t> seen_robot_ctrl_indices;
        for (const PhysicsArtifactRobotTopology& rt : art.robots) {
            const RobotDescriptor& rd = *robots_by_name.at(rt.name);

            std::unordered_set<std::string> expected_body_names;
            for (const LinkDescriptor& l : rd.links) {
                if (l.role != "virtual_root") {
                    expected_body_names.insert(rt.runtime_prefix + l.identity.name);
                }
            }
            std::unordered_set<std::string> expected_joint_names;
            if (rd.standalone_rigid_body) {
                expected_joint_names.insert(rt.runtime_prefix + "free_joint");
            } else {
                for (const JointDescriptor& j : rd.joints) {
                    if (j.joint_type != "fixed") {
                        expected_joint_names.insert(rt.runtime_prefix + j.identity.name);
                    }
                }
            }

            if (rt.body_names.size() != expected_body_names.size()) {
                return fail("compiled_physics_artifact.robots['" + rt.name +
                            "'].body_names count (" + std::to_string(rt.body_names.size()) +
                            ") disagrees with expected physical link count (" +
                            std::to_string(expected_body_names.size()) + ").");
            }
            for (const std::string& bname : rt.body_names) {
                if (bname.empty()) {
                    return fail("compiled_physics_artifact.robots['" + rt.name +
                                "'].body_names contains an empty body name.");
                }
                if (!seen_robot_body_names.insert(bname).second) {
                    return fail("compiled_physics_artifact.robots contains duplicate or shared body_name '" +
                                bname + "'.");
                }
                if (expected_body_names.find(bname) == expected_body_names.end()) {
                    return fail("compiled_physics_artifact.robots['" + rt.name +
                                "'].body_names contains unexpected body '" + bname + "'.");
                }
            }

            if (rt.joint_names.size() != expected_joint_names.size()) {
                return fail("compiled_physics_artifact.robots['" + rt.name +
                            "'].joint_names count (" + std::to_string(rt.joint_names.size()) +
                            ") disagrees with expected movable joint count (" +
                            std::to_string(expected_joint_names.size()) + ").");
            }
            for (const std::string& jname : rt.joint_names) {
                if (jname.empty()) {
                    return fail("compiled_physics_artifact.robots['" + rt.name +
                                "'].joint_names contains an empty joint name.");
                }
                if (!seen_robot_joint_names.insert(jname).second) {
                    return fail("compiled_physics_artifact.robots contains duplicate or shared joint_name '" +
                                jname + "'.");
                }
                if (expected_joint_names.find(jname) == expected_joint_names.end()) {
                    return fail("compiled_physics_artifact.robots['" + rt.name +
                                "'].joint_names contains unexpected joint '" + jname + "'.");
                }
            }

            const std::size_t expected_ctrl_count =
                    expected_ctrl_count_by_robot.count(rt.name) ? expected_ctrl_count_by_robot.at(rt.name) : 0u;
            if (rt.control_indices.size() != expected_ctrl_count) {
                return fail("compiled_physics_artifact.robots['" + rt.name +
                            "'].control_indices count (" + std::to_string(rt.control_indices.size()) +
                            ") disagrees with controls owned by robot (" +
                            std::to_string(expected_ctrl_count) + ").");
            }
            for (const std::int32_t cidx : rt.control_indices) {
                const auto cit = artifact_controls_by_index.find(cidx);
                if (cit == artifact_controls_by_index.end() || cit->second == nullptr) {
                    return fail("compiled_physics_artifact.robots['" + rt.name +
                                "'].control_indices references missing control index " + std::to_string(cidx) + ".");
                }
                if (!seen_robot_ctrl_indices.insert(cidx).second) {
                    return fail("compiled_physics_artifact.robots contains duplicate control index " +
                                std::to_string(cidx) + ".");
                }
                if (cit->second->robot != rt.name) {
                    return fail("compiled_physics_artifact.robots['" + rt.name +
                                "'].control_indices includes control " + std::to_string(cidx) +
                                " owned by '" + cit->second->robot + "'.");
                }
            }
        }

        if (seen_robot_body_names.size() + 1u != static_cast<std::size_t>(art.nbody)) {
            return fail("compiled_physics_artifact.robots body_names total (" +
                        std::to_string(seen_robot_body_names.size()) +
                        " + world) disagrees with dimensions.nbody (" +
                        std::to_string(art.nbody) + ").");
        }
        if (seen_robot_joint_names.size() != static_cast<std::size_t>(art.njoint)) {
            return fail("compiled_physics_artifact.robots joint_names total (" +
                        std::to_string(seen_robot_joint_names.size()) +
                        ") disagrees with dimensions.njoint (" +
                        std::to_string(art.njoint) + ").");
        }
        if (seen_robot_ctrl_indices.size() != art.controls.size()) {
            return fail("compiled_physics_artifact.robots control_indices total (" +
                        std::to_string(seen_robot_ctrl_indices.size()) +
                        ") disagrees with compiled_physics_artifact.controls count (" +
                        std::to_string(art.controls.size()) + ").");
        }
    }

    auto runtime_prefix_for = [&](const std::string& robot_name) -> std::string {
        const auto it = prefix_by_robot.find(robot_name);
        return it != prefix_by_robot.end() ? it->second : std::string{};
    };

    // 3. Cross-check 1:1 bijection & stable identity linkage for floating bases and scalar joints.
    struct ExpectedFloatingBase {
        std::string link_name;
        std::string runtime_joint_name;
        bool standalone_rigid_body{false};
        std::uint64_t stable_id{0};
        bool matched{false};
    };
    struct ExpectedScalarJoint {
        std::string runtime_joint_name;
        std::uint64_t stable_id{0};
        std::string joint_type;
        std::string drive_mode;
        double reference_position{0.0};
        const JointDescriptor* descriptor{nullptr};
        bool matched{false};
    };

    std::unordered_map<std::string, ExpectedFloatingBase> expected_fbs;
    std::unordered_map<std::string, ExpectedScalarJoint> expected_joints;
    for (const RobotDescriptor& r : d.robots) {
        const std::string prefix = runtime_prefix_for(r.identity.name);
        if (r.standalone_rigid_body) {
            const LinkDescriptor& link = r.links.front();
            const std::string key = r.identity.name + "::free_joint";
            expected_fbs.emplace(key, ExpectedFloatingBase{
                    link.identity.name,
                    prefix + "free_joint",
                    true,
                    link.identity.stable_id,
                    false});
            continue;
        }
        for (const JointDescriptor& j : r.joints) {
            const std::string key = r.identity.name + "::" + j.identity.name;
            if (j.joint_type == "floating") {
                expected_fbs.emplace(key, ExpectedFloatingBase{
                        j.child_link,
                        prefix + j.identity.name,
                        false,
                        j.identity.stable_id,
                        false});
            } else if (j.joint_type == "revolute" || j.joint_type == "continuous" || j.joint_type == "prismatic") {
                expected_joints.emplace(key, ExpectedScalarJoint{
                        prefix + j.identity.name,
                        j.identity.stable_id,
                        j.joint_type,
                        j.actuator.drive_mode,
                        j.state_separation.reference_position,
                        &j,
                        false});
            }
        }
    }

    std::unordered_set<std::uint64_t> seen_initial_state_stable_ids;
    std::unordered_set<std::string> seen_initial_state_runtime_joints;

    if (d.initial_state.floating_bases.size() != expected_fbs.size()) {
        return fail("initial_state.floating_bases count (" +
                    std::to_string(d.initial_state.floating_bases.size()) +
                    ") disagrees with descriptor floating-base count (" +
                    std::to_string(expected_fbs.size()) + ").");
    }
    for (std::size_t i = 0; i < d.initial_state.floating_bases.size(); ++i) {
        const InitialFloatingBaseStateDescriptor& fb = d.initial_state.floating_bases[i];
        const std::string ctx = "initial_state.floating_bases[" + std::to_string(i) + "]";
        const std::string key = fb.robot_name + "::" + fb.joint_name;
        const auto it = expected_fbs.find(key);
        if (it == expected_fbs.end()) {
            return fail(ctx + ": unknown floating-base '" + key + "'.");
        }
        ExpectedFloatingBase& exp = it->second;
        if (exp.matched) {
            return fail(ctx + ": duplicate floating-base mapping '" + key + "'.");
        }
        if (fb.stable_id == 0 || fb.stable_id != exp.stable_id) {
            return fail(ctx + ": stable_id (" + std::to_string(fb.stable_id) +
                        ") disagrees with authoritative entity stable_id (" +
                        std::to_string(exp.stable_id) + ") for '" + key + "'.");
        }
        if (fb.link_name != exp.link_name) {
            return fail(ctx + ": link_name '" + fb.link_name + "' disagrees with '" + exp.link_name + "'.");
        }
        if (fb.standalone_rigid_body != exp.standalone_rigid_body) {
            return fail(ctx + ": standalone_rigid_body disagrees with robot descriptor for '" + key + "'.");
        }
        if (fb.runtime_joint_name != exp.runtime_joint_name) {
            return fail(ctx + ": runtime_joint_name '" + fb.runtime_joint_name +
                        "' disagrees with expected '" + exp.runtime_joint_name + "'.");
        }
        if (!seen_initial_state_stable_ids.insert(fb.stable_id).second) {
            return fail(ctx + ": duplicate initial_state stable_id " + std::to_string(fb.stable_id) + ".");
        }
        if (has_artifact && !seen_initial_state_runtime_joints.insert(fb.runtime_joint_name).second) {
            return fail(ctx + ": duplicate initial_state runtime_joint_name '" + fb.runtime_joint_name + "'.");
        }
        exp.matched = true;
    }

    if (d.initial_state.joints.size() != expected_joints.size()) {
        return fail("initial_state.joints count (" + std::to_string(d.initial_state.joints.size()) +
                    ") disagrees with descriptor scalar joint count (" +
                    std::to_string(expected_joints.size()) + ").");
    }
    for (std::size_t i = 0; i < d.initial_state.joints.size(); ++i) {
        const InitialJointStateDescriptor& ij = d.initial_state.joints[i];
        const std::string ctx = "initial_state.joints[" + std::to_string(i) + "]";
        const std::string key = ij.robot_name + "::" + ij.joint_name;
        const auto it = expected_joints.find(key);
        if (it == expected_joints.end()) {
            return fail(ctx + ": unknown or non-scalar joint '" + key + "'.");
        }
        ExpectedScalarJoint& exp = it->second;
        if (exp.matched) {
            return fail(ctx + ": duplicate scalar joint mapping '" + key + "'.");
        }
        if (ij.stable_id == 0 || ij.stable_id != exp.stable_id) {
            return fail(ctx + ": stable_id (" + std::to_string(ij.stable_id) +
                        ") disagrees with joint descriptor stable_id (" +
                        std::to_string(exp.stable_id) + ") for '" + key + "'.");
        }
        if (ij.runtime_joint_name != exp.runtime_joint_name) {
            return fail(ctx + ": runtime_joint_name '" + ij.runtime_joint_name +
                        "' disagrees with expected '" + exp.runtime_joint_name + "'.");
        }
        if (ij.joint_type != exp.joint_type) {
            return fail(ctx + ": joint_type '" + ij.joint_type +
                        "' disagrees with joint descriptor '" + exp.joint_type + "'.");
        }
        if (!IsSupportedDriveModeString(ij.drive_mode) || ij.drive_mode != exp.drive_mode) {
            return fail(ctx + ": drive_mode '" + ij.drive_mode +
                        "' disagrees with joint descriptor actuator.drive_mode '" + exp.drive_mode + "'.");
        }
        if (!std::isfinite(ij.reference_position) || !std::isfinite(exp.reference_position) ||
            std::abs(ij.reference_position - exp.reference_position) > 1.0e-12) {
            return fail(ctx + ": reference_position disagrees with joint descriptor state_separation.reference_position.");
        }
        if (!seen_initial_state_stable_ids.insert(ij.stable_id).second) {
            return fail(ctx + ": duplicate initial_state stable_id " + std::to_string(ij.stable_id) + ".");
        }
        if (has_artifact && !seen_initial_state_runtime_joints.insert(ij.runtime_joint_name).second) {
            return fail(ctx + ": duplicate initial_state runtime_joint_name '" + ij.runtime_joint_name + "'.");
        }
        exp.matched = true;
    }

    // 4. Cross-check initial_state.actuators against joint drive_mode, affine_enabled, and artifact controls.
    if (has_artifact) {
        struct ExpectedCompiledActuator {
            std::string robot_name;
            std::string joint_name;
            std::string runtime_joint_name;
            bool is_affine{false};
            std::string expected_mode;
            bool matched{false};
        };
        std::unordered_map<std::string, ExpectedCompiledActuator> expected_actuators;
        for (const auto& [scoped_key, ej] : expected_joints) {
            const JointDescriptor& jd = *ej.descriptor;
            const std::size_t sep = scoped_key.find("::");
            const std::string robot_name = scoped_key.substr(0, sep);
            const std::string joint_name = scoped_key.substr(sep + 2);
            if (jd.actuator.drive_mode == "position") {
                expected_actuators.emplace(
                        ej.runtime_joint_name + "_position",
                        ExpectedCompiledActuator{robot_name, joint_name, ej.runtime_joint_name, false, "position", false});
            } else if (jd.actuator.drive_mode == "velocity") {
                expected_actuators.emplace(
                        ej.runtime_joint_name + "_velocity",
                        ExpectedCompiledActuator{robot_name, joint_name, ej.runtime_joint_name, false, "velocity", false});
            } else if (jd.actuator.drive_mode == "effort") {
                expected_actuators.emplace(
                        ej.runtime_joint_name + "_motor",
                        ExpectedCompiledActuator{robot_name, joint_name, ej.runtime_joint_name, false, "direct", false});
            }
            if (jd.actuator.affine_enabled) {
                expected_actuators.emplace(
                        ej.runtime_joint_name + "_affine",
                        ExpectedCompiledActuator{robot_name, joint_name, ej.runtime_joint_name, true, "direct", false});
            }
        }

        if (d.initial_state.actuators.size() != expected_actuators.size() ||
            artifact_controls_by_index.size() != expected_actuators.size()) {
            return fail("Actuator count mismatch: initial_state.actuators=" +
                        std::to_string(d.initial_state.actuators.size()) +
                        ", compiled_physics_artifact.controls=" +
                        std::to_string(artifact_controls_by_index.size()) +
                        ", descriptor expected=" + std::to_string(expected_actuators.size()) + ".");
        }

        std::unordered_set<std::int32_t> seen_ctrl_indices;
        for (std::size_t i = 0; i < d.initial_state.actuators.size(); ++i) {
            const InitialActuatorStateDescriptor& act = d.initial_state.actuators[i];
            const std::string ctx = "initial_state.actuators[" + std::to_string(i) + "]";
            if (!seen_ctrl_indices.insert(act.control_index).second) {
                return fail(ctx + ": duplicate control_index " + std::to_string(act.control_index) + ".");
            }
            const auto cit = artifact_controls_by_index.find(act.control_index);
            if (cit == artifact_controls_by_index.end() || cit->second == nullptr) {
                return fail(ctx + ": control_index " + std::to_string(act.control_index) +
                            " is absent from compiled_physics_artifact.controls.");
            }
            const PhysicsArtifactControlTopology& ct = *cit->second;
            if (ct.name != act.actuator_name || ct.robot != act.robot_name || ct.mode != act.mode) {
                return fail(ctx + ": actuator metadata (name='" + act.actuator_name + "', robot='" +
                            act.robot_name + "', mode='" + act.mode +
                            "') disagrees with compiled_physics_artifact.controls[" +
                            std::to_string(act.control_index) + "] (name='" + ct.name + "', robot='" +
                            ct.robot + "', mode='" + ct.mode + "').");
            }
            const auto eit = expected_actuators.find(act.actuator_name);
            if (eit == expected_actuators.end()) {
                return fail(ctx + ": unexpected actuator '" + act.actuator_name +
                            "' does not match any joint drive_mode or affine_enabled channel.");
            }
            ExpectedCompiledActuator& exp = eit->second;
            if (exp.matched) {
                return fail(ctx + ": duplicate actuator channel '" + act.actuator_name + "'.");
            }
            if (act.robot_name != exp.robot_name || act.joint_name != exp.joint_name) {
                return fail(ctx + ": actuator '" + act.actuator_name + "' targets '" +
                            act.robot_name + "::" + act.joint_name + "', expected '" +
                            exp.robot_name + "::" + exp.joint_name + "'.");
            }
            if (ct.joint != exp.runtime_joint_name) {
                return fail(ctx + ": artifact control joint '" + ct.joint +
                            "' disagrees with expected runtime joint '" + exp.runtime_joint_name + "'.");
            }
            const bool mode_ok = exp.is_affine
                                         ? (act.mode == "direct" || act.mode == "affine")
                                         : (act.mode == exp.expected_mode);
            if (!mode_ok) {
                return fail(ctx + ": actuator '" + act.actuator_name + "' mode '" + act.mode +
                            "' disagrees with expected '" + exp.expected_mode + "'.");
            }
            exp.matched = true;
        }
    } else {
        std::unordered_set<std::string> matched_primary_joints;
        std::unordered_set<std::string> seen_actuator_keys;
        for (std::size_t i = 0; i < d.initial_state.actuators.size(); ++i) {
            const InitialActuatorStateDescriptor& act = d.initial_state.actuators[i];
            const std::string ctx = "initial_state.actuators[" + std::to_string(i) + "]";
            const std::string key = act.robot_name + "::" + act.joint_name;
            const auto jit = expected_joints.find(key);
            if (jit == expected_joints.end()) {
                return fail(ctx + ": references unknown or non-scalar joint '" + key + "'.");
            }
            if (!seen_actuator_keys.insert(key + "::" + act.actuator_name).second) {
                return fail(ctx + ": duplicate actuator entry for '" + key + "' ('" + act.actuator_name + "').");
            }
            const JointDescriptor& jd = *jit->second.descriptor;
            const bool is_affine_entry =
                    jd.actuator.affine_enabled &&
                    (act.mode == "affine" || act.mode == "direct") &&
                    (act.actuator_name == act.joint_name + "_affine");
            if (is_affine_entry) {
                continue;
            }
            if (jd.actuator.drive_mode == "passive") {
                return fail(ctx + ": passive joint '" + key + "' must not have a primary actuator.");
            }
            if (act.mode != jd.actuator.drive_mode) {
                return fail(ctx + ": actuator mode '" + act.mode +
                            "' disagrees with joint drive_mode '" + jd.actuator.drive_mode + "'.");
            }
            if (!matched_primary_joints.insert(key).second) {
                return fail(ctx + ": duplicate primary actuator for joint '" + key + "'.");
            }
        }
        for (const auto& [key, ej] : expected_joints) {
            if (ej.drive_mode != "passive" && matched_primary_joints.find(key) == matched_primary_joints.end()) {
                return fail("initial_state.actuators is missing actuator entry for non-passive joint '" + key + "'.");
            }
        }
    }

    for (std::size_t si = 0; si < d.loose_sensors.size(); ++si) {
        const SensorDescriptor& s = d.loose_sensors[si];
        const std::string sctx = "loose_sensors[" + std::to_string(si) + "]";
        if (s.identity.name.empty()) {
            return fail(sctx + ": sensor name must not be empty.");
        }
        if (!s.link_name.empty()) {
            return fail(sctx + " ('" + s.identity.name + "') must have empty link_name.");
        }
        std::string sensor_err;
        if (!ValidateSensorDescriptorFields(s, sctx + " ('" + s.identity.name + "')", &sensor_err)) {
            return fail(std::move(sensor_err));
        }
    }

    // Ensure provenance.required_features explicitly declares every v1 sensor extension used.
    {
        std::set<std::string> used_features;
        auto inspect_sensor_features = [&](const SensorDescriptor& s) {
            if (s.noise_model.has_value()) used_features.insert("sensor_noise_model_v1");
            if (s.contact.has_value()) used_features.insert("sensor_contact_v1");
            if (s.raycast.has_value()) used_features.insert("sensor_raycast_v1");
        };
        for (const RobotDescriptor& r : d.robots) {
            for (const SensorDescriptor& s : r.sensors) {
                inspect_sensor_features(s);
            }
        }
        if (!d.loose_sensors.empty()) {
            used_features.insert("loose_sensors_v1");
            for (const SensorDescriptor& s : d.loose_sensors) {
                inspect_sensor_features(s);
            }
        }
        std::set<std::string> declared_features(
                d.provenance.required_features.begin(),
                d.provenance.required_features.end());
        for (const std::string& needed : used_features) {
            if (declared_features.find(needed) == declared_features.end()) {
                return fail("provenance.required_features must declare '" + needed +
                            "' when the descriptor carries the corresponding v1 sensor extension.");
            }
        }
    }

    return true;
}

} // namespace

bool ReadOnlySceneExtractor::FromJson(const Json& json,
                                      ReadOnlySceneDescriptor* out_descriptor,
                                      std::string* out_error) {
    if (out_error != nullptr) {
        out_error->clear();
    }
    if (out_descriptor == nullptr) {
        if (out_error) *out_error = "Output ReadOnlySceneDescriptor pointer must not be null.";
        return false;
    }
    if (!json.is_object()) {
        if (out_error) *out_error = "scene_descriptor.v1.json root must be a JSON object.";
        return false;
    }

    ReadOnlySceneDescriptor d;
    if (!RequireUint32(json, "schema_version", &d.schema_version, "descriptor", out_error)) {
        return false;
    }
    if (d.schema_version != kReadOnlySceneDescriptorSchemaVersion) {
        if (out_error) {
            *out_error = "Unsupported scene_descriptor schema_version " + std::to_string(d.schema_version) +
                         " (expected " + std::to_string(kReadOnlySceneDescriptorSchemaVersion) + ").";
        }
        return false;
    }

    // 1. Provenance
    {
        const Json* prov = nullptr;
        if (!RequireObject(json, "provenance", &prov, "descriptor", out_error)) {
            return false;
        }
        if (!RequireUint32(*prov, "schema_version", &d.provenance.schema_version, "provenance", out_error) ||
            d.provenance.schema_version != kReadOnlySceneDescriptorSchemaVersion) {
            if (out_error && out_error->empty()) {
                *out_error = "provenance.schema_version does not match v1.";
            }
            return false;
        }
        if (!RequireString(*prov, "gobot_version", &d.provenance.gobot_version, "provenance", out_error) ||
            !RequireString(*prov, "gobot_commit", &d.provenance.gobot_commit, "provenance", out_error) ||
            !RequireString(*prov, "build_real_precision", &d.provenance.build_real_precision, "provenance", out_error) ||
            !RequireBool(*prov, "allow_f32_preview", &d.provenance.allow_f32_preview, "provenance", out_error) ||
            !RequireString(*prov, "source_scene_path", &d.provenance.source_scene_path, "provenance", out_error)) {
            return false;
        }
        if (d.provenance.build_real_precision != "f64" && d.provenance.build_real_precision != "f32") {
            if (out_error) {
                *out_error = "provenance.build_real_precision must be 'f64' or 'f32'.";
            }
            return false;
        }
        const Json* ref_scenes = nullptr;
        if (!RequireArray(*prov, "referenced_scenes", &ref_scenes, "provenance", out_error)) {
            return false;
        }
        d.provenance.referenced_scenes.reserve(ref_scenes->size());
        for (std::size_t i = 0; i < ref_scenes->size(); ++i) {
            const std::string ctx = "provenance.referenced_scenes[" + std::to_string(i) + "]";
            ReferencedSceneProvenance entry;
            if (!RequireString((*ref_scenes)[i], "path", &entry.path, ctx, out_error) ||
                !RequireString((*ref_scenes)[i], "sha256", &entry.sha256, ctx, out_error)) {
                return false;
            }
            if (!IsValidSha256HexString(entry.sha256)) {
                if (out_error) *out_error = ctx + ": invalid sha256.";
                return false;
            }
            d.provenance.referenced_scenes.push_back(std::move(entry));
        }
        if (prov->contains("referenced_resources")) {
            const Json* ref_res = nullptr;
            if (!RequireArray(*prov, "referenced_resources", &ref_res, "provenance", out_error)) {
                return false;
            }
            d.provenance.referenced_resources.reserve(ref_res->size());
            for (std::size_t i = 0; i < ref_res->size(); ++i) {
                const std::string ctx = "provenance.referenced_resources[" + std::to_string(i) + "]";
                ReferencedResourceProvenance entry;
                if (!RequireString((*ref_res)[i], "path", &entry.path, ctx, out_error) ||
                    !RequireString((*ref_res)[i], "sha256", &entry.sha256, ctx, out_error) ||
                    !OptionalString((*ref_res)[i], "type", &entry.type, ctx, out_error) ||
                    !OptionalUint64((*ref_res)[i], "bytes", &entry.bytes, ctx, out_error)) {
                    return false;
                }
                if (!IsValidSha256HexString(entry.sha256)) {
                    if (out_error) *out_error = ctx + ": invalid sha256.";
                    return false;
                }
                d.provenance.referenced_resources.push_back(std::move(entry));
            }
        }
        if (prov->contains("scene_instances")) {
            const Json* insts = nullptr;
            if (!RequireArray(*prov, "scene_instances", &insts, "provenance", out_error)) {
                return false;
            }
            d.provenance.scene_instances.reserve(insts->size());
            for (std::size_t i = 0; i < insts->size(); ++i) {
                const std::string ctx = "provenance.scene_instances[" + std::to_string(i) + "]";
                SceneInstanceProvenance entry;
                std::string src_str;
                if (!RequireUint64((*insts)[i], "stable_id", &entry.stable_id, ctx, out_error) ||
                    !RequireString((*insts)[i], "stable_key", &entry.stable_key, ctx, out_error) ||
                    !RequireString((*insts)[i], "stable_id_source", &src_str, ctx, out_error) ||
                    !RequireString((*insts)[i], "name", &entry.name, ctx, out_error) ||
                    !RequireString((*insts)[i], "scene_path", &entry.scene_path, ctx, out_error) ||
                    !RequireString((*insts)[i], "parent_scene_path", &entry.parent_scene_path, ctx, out_error) ||
                    !RequireString((*insts)[i], "source_scene_path", &entry.source_scene_path, ctx, out_error)) {
                    return false;
                }
                if (!ParseStableIdentitySource(src_str, &entry.stable_id_source)) {
                    if (out_error) *out_error = ctx + ": unknown stable_id_source '" + src_str + "'.";
                    return false;
                }
                d.provenance.scene_instances.push_back(std::move(entry));
            }
        }
        const Json* staged = nullptr;
        if (!RequireArray(*prov, "staged_assets", &staged, "provenance", out_error)) {
            return false;
        }
        d.provenance.staged_assets.reserve(staged->size());
        for (std::size_t i = 0; i < staged->size(); ++i) {
            const std::string ctx = "provenance.staged_assets[" + std::to_string(i) + "]";
            StagedAssetProvenance entry;
            if (!RequireString((*staged)[i], "relpath", &entry.relpath, ctx, out_error) ||
                !RequireString((*staged)[i], "sha256", &entry.sha256, ctx, out_error) ||
                !RequireUint64((*staged)[i], "bytes", &entry.bytes, ctx, out_error)) {
                return false;
            }
            if (!IsSafeBundleRelativePath(entry.relpath) || !IsValidSha256HexString(entry.sha256)) {
                if (out_error) *out_error = ctx + ": invalid relpath or sha256.";
                return false;
            }
            d.provenance.staged_assets.push_back(std::move(entry));
        }
        if (prov->contains("required_features") && !(*prov)["required_features"].is_null()) {
            if (!ParseStringVector((*prov)["required_features"],
                                   &d.provenance.required_features,
                                   "provenance.required_features",
                                   out_error)) {
                return false;
            }
            for (const std::string& feat : d.provenance.required_features) {
                if (feat.empty() || !IsSupportedBundleV1FeatureImpl(feat)) {
                    if (out_error) {
                        *out_error = "provenance.required_features contains unsupported v1 feature '" + feat +
                                     "'; upgrade Gobot Reader to consume this bundle safely.";
                    }
                    return false;
                }
            }
            std::sort(d.provenance.required_features.begin(), d.provenance.required_features.end());
            d.provenance.required_features.erase(
                    std::unique(d.provenance.required_features.begin(), d.provenance.required_features.end()),
                    d.provenance.required_features.end());
        }
    }

    // 2. Conventions
    {
        const Json* conv = nullptr;
        if (!RequireObject(json, "conventions", &conv, "descriptor", out_error)) {
            return false;
        }
        if (!RequireString(*conv, "units", &d.conventions.units, "conventions", out_error) ||
            !RequireString(*conv, "up_axis", &d.conventions.up_axis, "conventions", out_error) ||
            !RequireString(*conv, "quaternion_order", &d.conventions.quaternion_order, "conventions", out_error) ||
            !RequireString(*conv, "first_step_control_contract", &d.conventions.first_step_control_contract,
                           "conventions", out_error)) {
            return false;
        }
    }

    // 3. Physics settings
    {
        const Json* ps_json = nullptr;
        if (!RequireObject(json, "physics_settings", &ps_json, "descriptor", out_error)) {
            return false;
        }
        auto& ps = d.physics_settings;
        const Json* gains = nullptr;
        const Json* mj = nullptr;
        const Json* pool = nullptr;
        if (!RequireBool(*ps_json, "has_scene_authored_settings", &ps.has_scene_authored_settings, "physics_settings", out_error) ||
            !RequireString(*ps_json, "source_scene_path", &ps.source_scene_path, "physics_settings", out_error) ||
            !RequireFixedDoubleArray(*ps_json, "gravity_mps2", &ps.gravity_mps2, "physics_settings", out_error) ||
            !RequireFiniteDouble(*ps_json, "fixed_time_step_s", &ps.fixed_time_step_s, "physics_settings", out_error) ||
            !RequireObject(*ps_json, "default_joint_gains", &gains, "physics_settings", out_error) ||
            !RequireObject(*ps_json, "mujoco_solver", &mj, "physics_settings", out_error) ||
            !RequireObject(*ps_json, "dynamic_attachment_pool", &pool, "physics_settings", out_error)) {
            return false;
        }
        if (ps.fixed_time_step_s <= 0.0) {
            if (out_error) *out_error = "physics_settings.fixed_time_step_s must be strictly positive.";
            return false;
        }
        if (!RequireFiniteDouble(*gains, "stiffness", &ps.default_joint_stiffness, "physics_settings.default_joint_gains", out_error) ||
            !RequireFiniteDouble(*gains, "damping", &ps.default_joint_damping, "physics_settings.default_joint_gains", out_error) ||
            !RequireFiniteDouble(*gains, "effort_limit", &ps.default_joint_effort_limit, "physics_settings.default_joint_gains", out_error) ||
            !RequireFiniteDouble(*gains, "velocity_limit", &ps.default_joint_velocity_limit, "physics_settings.default_joint_gains", out_error)) {
            return false;
        }
        if (!RequireString(*mj, "solver", &ps.solver, "physics_settings.mujoco_solver", out_error) ||
            !RequireString(*mj, "integrator", &ps.integrator, "physics_settings.mujoco_solver", out_error) ||
            !RequireString(*mj, "cone", &ps.cone, "physics_settings.mujoco_solver", out_error) ||
            !RequireString(*mj, "jacobian", &ps.jacobian, "physics_settings.mujoco_solver", out_error) ||
            !RequireInt(*mj, "iterations", &ps.iterations, "physics_settings.mujoco_solver", out_error) ||
            !RequireInt(*mj, "line_search_iterations", &ps.line_search_iterations, "physics_settings.mujoco_solver", out_error) ||
            !RequireInt(*mj, "no_slip_iterations", &ps.no_slip_iterations, "physics_settings.mujoco_solver", out_error) ||
            !RequireInt(*mj, "convex_collision_iterations", &ps.convex_collision_iterations, "physics_settings.mujoco_solver", out_error) ||
            !RequireFiniteDouble(*mj, "tolerance", &ps.tolerance, "physics_settings.mujoco_solver", out_error) ||
            !RequireFiniteDouble(*mj, "line_search_tolerance", &ps.line_search_tolerance, "physics_settings.mujoco_solver", out_error) ||
            !RequireFiniteDouble(*mj, "no_slip_tolerance", &ps.no_slip_tolerance, "physics_settings.mujoco_solver", out_error) ||
            !RequireFiniteDouble(*mj, "convex_collision_tolerance", &ps.convex_collision_tolerance, "physics_settings.mujoco_solver", out_error) ||
            !RequireFiniteDouble(*mj, "impedance_ratio", &ps.impedance_ratio, "physics_settings.mujoco_solver", out_error) ||
            !RequireBool(*mj, "enable_multiccd", &ps.enable_multiccd, "physics_settings.mujoco_solver", out_error) ||
            !RequireBool(*mj, "disable_nativeccd", &ps.disable_nativeccd, "physics_settings.mujoco_solver", out_error) ||
            !RequireBool(*mj, "disable_gravity", &ps.disable_gravity, "physics_settings.mujoco_solver", out_error) ||
            !RequireBool(*mj, "enable_sleep", &ps.enable_sleep, "physics_settings.mujoco_solver", out_error) ||
            !RequireBool(*mj, "enable_contact_override", &ps.enable_contact_override, "physics_settings.mujoco_solver", out_error) ||
            !RequireFiniteDouble(*mj, "override_margin", &ps.override_margin, "physics_settings.mujoco_solver", out_error) ||
            !RequireFixedDoubleArray(*mj, "override_solref", &ps.override_solref, "physics_settings.mujoco_solver", out_error) ||
            !RequireFixedDoubleArray(*mj, "override_solimp", &ps.override_solimp, "physics_settings.mujoco_solver", out_error) ||
            !RequireFixedDoubleArray(*mj, "override_friction", &ps.override_friction, "physics_settings.mujoco_solver", out_error) ||
            !RequireInt(*mj, "memory_size_mb", &ps.memory_size_mb, "physics_settings.mujoco_solver", out_error)) {
            return false;
        }
        if (!RequireString(*pool, "mode", &ps.dynamic_attachment_pool_mode, "physics_settings.dynamic_attachment_pool", out_error) ||
            !RequireUint64(*pool, "weld_slot_capacity", &ps.dynamic_attachment_weld_slot_capacity, "physics_settings.dynamic_attachment_pool", out_error) ||
            !RequireUint64(*pool, "connect_slot_capacity", &ps.dynamic_attachment_connect_slot_capacity, "physics_settings.dynamic_attachment_pool", out_error) ||
            !RequireUint64(*pool, "resolved_weld_slots", &ps.resolved_dynamic_weld_slots, "physics_settings.dynamic_attachment_pool", out_error) ||
            !RequireUint64(*pool, "resolved_connect_slots", &ps.resolved_dynamic_connect_slots, "physics_settings.dynamic_attachment_pool", out_error)) {
            return false;
        }
    }

    std::unordered_set<std::uint64_t> seen_ids;
    std::unordered_set<std::string> seen_keys;

    auto parse_sensor_from_json = [&](const Json& sj,
                                      SensorDescriptor* out_sensor,
                                      const std::string& sctx) -> bool {
        SensorDescriptor s;
        const Json* s_local = nullptr;
        const Json* s_world = nullptr;
        if (!ParseIdentityFromJson(sj, &s.identity, sctx, &seen_ids, &seen_keys, true, out_error) ||
            !RequireString(sj, "type", &s.type, sctx, out_error) ||
            !RequireString(sj, "link_name", &s.link_name, sctx, out_error) ||
            !RequireObject(sj, "local_pose", &s_local, sctx, out_error) ||
            !ParsePoseFromJson(*s_local, &s.local_pose, sctx + ".local_pose", out_error) ||
            !RequireObject(sj, "world_pose", &s_world, sctx, out_error) ||
            !ParsePoseFromJson(*s_world, &s.world_pose, sctx + ".world_pose", out_error) ||
            !RequireBool(sj, "enabled", &s.enabled, sctx, out_error) ||
            !RequireFiniteDouble(sj, "sensor_period_s", &s.sensor_period_s, sctx, out_error) ||
            !RequireFiniteDouble(sj, "noise_stddev", &s.noise_stddev, sctx, out_error) ||
            !RequireBool(sj, "has_noise_model", &s.has_noise_model, sctx, out_error)) {
            return false;
        }
        if (sj.contains("channel_names") && !sj["channel_names"].is_null()) {
            if (!ParseStringVector(sj["channel_names"], &s.channel_names, sctx + ".channel_names", out_error)) {
                return false;
            }
        }
        if (sj.contains("noise_model") && !sj["noise_model"].is_null()) {
            const Json* nm_obj = nullptr;
            if (!RequireObject(sj, "noise_model", &nm_obj, sctx, out_error)) {
                return false;
            }
            SensorNoiseModelDescriptor nm;
            const std::string nmctx = sctx + ".noise_model";
            if (!RequireFiniteDouble(*nm_obj, "white_noise_stddev", &nm.white_noise_stddev, nmctx, out_error) ||
                !RequireFiniteDouble(*nm_obj, "bias_mean", &nm.bias_mean, nmctx, out_error) ||
                !RequireFiniteDouble(*nm_obj, "bias_stddev", &nm.bias_stddev, nmctx, out_error) ||
                !RequireFiniteDouble(*nm_obj, "random_walk_stddev", &nm.random_walk_stddev, nmctx, out_error) ||
                !RequireFiniteDouble(*nm_obj, "quantization_step", &nm.quantization_step, nmctx, out_error) ||
                !RequireUint32(*nm_obj, "seed_offset", &nm.seed_offset, nmctx, out_error)) {
                return false;
            }
            if (nm_obj->contains("clip_min") && !(*nm_obj)["clip_min"].is_null()) {
                double v = 0.0;
                if (!RequireFiniteDouble(*nm_obj, "clip_min", &v, nmctx, out_error)) {
                    return false;
                }
                nm.clip_min = v;
            }
            if (nm_obj->contains("clip_max") && !(*nm_obj)["clip_max"].is_null()) {
                double v = 0.0;
                if (!RequireFiniteDouble(*nm_obj, "clip_max", &v, nmctx, out_error)) {
                    return false;
                }
                nm.clip_max = v;
            }
            s.noise_model = nm;
        }
        if (sj.contains("contact") && !sj["contact"].is_null()) {
            const Json* c_obj = nullptr;
            if (!RequireObject(sj, "contact", &c_obj, sctx, out_error)) {
                return false;
            }
            ContactSensorDescriptor c;
            const std::string cctx = sctx + ".contact";
            if (!RequireFiniteDouble(*c_obj, "radius_m", &c.radius_m, cctx, out_error) ||
                !RequireFiniteDouble(*c_obj, "min_threshold_n", &c.min_threshold_n, cctx, out_error) ||
                !RequireFiniteDouble(*c_obj, "max_threshold_n", &c.max_threshold_n, cctx, out_error)) {
                return false;
            }
            s.contact = c;
        }
        if (sj.contains("raycast") && !sj["raycast"].is_null()) {
            const Json* rc_obj = nullptr;
            if (!RequireObject(sj, "raycast", &rc_obj, sctx, out_error)) {
                return false;
            }
            RaycastSensorDescriptor rc;
            const std::string rcctx = sctx + ".raycast";
            const Json* offsets_arr = nullptr;
            if (!RequireArray(*rc_obj, "sample_offsets_m", &offsets_arr, rcctx, out_error) ||
                !RequireFixedDoubleArray(*rc_obj, "ray_direction", &rc.ray_direction, rcctx, out_error) ||
                !RequireBool(*rc_obj, "ray_direction_world_space", &rc.ray_direction_world_space, rcctx, out_error) ||
                !RequireFiniteDouble(*rc_obj, "max_distance_m", &rc.max_distance_m, rcctx, out_error) ||
                !RequireString(*rc_obj, "reduction_mode", &rc.reduction_mode, rcctx, out_error) ||
                !RequireString(*rc_obj, "pattern_mode", &rc.pattern_mode, rcctx, out_error) ||
                !RequireFixedDoubleArray(*rc_obj, "grid_size_m", &rc.grid_size_m, rcctx, out_error) ||
                !RequireFiniteDouble(*rc_obj, "grid_resolution_m", &rc.grid_resolution_m, rcctx, out_error) ||
                !RequireString(*rc_obj, "ray_alignment", &rc.ray_alignment, rcctx, out_error)) {
                return false;
            }
            rc.sample_offsets_m.reserve(offsets_arr->size());
            for (std::size_t oi = 0; oi < offsets_arr->size(); ++oi) {
                std::array<double, 3> pt{0.0, 0.0, 0.0};
                if (!ParseFixedDoubleArrayValue((*offsets_arr)[oi], &pt,
                                                rcctx + ".sample_offsets_m[" + std::to_string(oi) + "]",
                                                out_error)) {
                    return false;
                }
                rc.sample_offsets_m.push_back(pt);
            }
            s.raycast = std::move(rc);
        }
        if (!ValidateSensorDescriptorFields(s, sctx, out_error)) {
            return false;
        }
        *out_sensor = std::move(s);
        return true;
    };

    // 4. Robots
    {
        const Json* robots_arr = nullptr;
        if (!RequireArray(json, "robots", &robots_arr, "descriptor", out_error)) {
            return false;
        }
        d.robots.reserve(robots_arr->size());
        for (std::size_t ri = 0; ri < robots_arr->size(); ++ri) {
            const Json& rj = (*robots_arr)[ri];
            const std::string rctx = "robots[" + std::to_string(ri) + "]";
            RobotDescriptor r;
            if (!RequireBool(rj, "standalone_rigid_body", &r.standalone_rigid_body, rctx, out_error) ||
                !ParseIdentityFromJson(rj, &r.identity, rctx, &seen_ids, &seen_keys, !r.standalone_rigid_body, out_error) ||
                !OptionalString(rj, "source_scene_path", &r.source_scene_path, rctx, out_error)) {
                return false;
            }
            const Json* rpose = nullptr;
            if (!RequireObject(rj, "world_pose", &rpose, rctx, out_error) ||
                !ParsePoseFromJson(*rpose, &r.world_pose, rctx + ".world_pose", out_error)) {
                return false;
            }

            // Links
            const Json* links_arr = nullptr;
            if (!RequireArray(rj, "links", &links_arr, rctx, out_error)) {
                return false;
            }
            r.links.reserve(links_arr->size());
            for (std::size_t li = 0; li < links_arr->size(); ++li) {
                const Json& lj = (*links_arr)[li];
                const std::string lctx = rctx + ".links[" + std::to_string(li) + "]";
                LinkDescriptor l;
                const Json* l_local = nullptr;
                const Json* l_world = nullptr;
                const Json* l_in = nullptr;
                const Json* l_shapes = nullptr;
                if (!ParseIdentityFromJson(lj, &l.identity, lctx, &seen_ids, &seen_keys, true, out_error) ||
                    !RequireString(lj, "role", &l.role, lctx, out_error) ||
                    !RequireObject(lj, "local_pose", &l_local, lctx, out_error) ||
                    !ParsePoseFromJson(*l_local, &l.local_pose, lctx + ".local_pose", out_error) ||
                    !RequireObject(lj, "world_pose", &l_world, lctx, out_error) ||
                    !ParsePoseFromJson(*l_world, &l.world_pose, lctx + ".world_pose", out_error) ||
                    !RequireObject(lj, "inertial", &l_in, lctx, out_error) ||
                    !RequireFixedDoubleArray(lj, "initial_linear_velocity_world_mps",
                                             &l.initial_linear_velocity_world_mps, lctx, out_error) ||
                    !RequireFixedDoubleArray(lj, "initial_angular_velocity_world_radps",
                                             &l.initial_angular_velocity_world_radps, lctx, out_error) ||
                    !RequireArray(lj, "collision_shapes", &l_shapes, lctx, out_error)) {
                    return false;
                }
                if (l.role != "physical" && l.role != "virtual_root") {
                    if (out_error) *out_error = lctx + ": invalid link role '" + l.role + "'.";
                    return false;
                }
                if (!RequireBool(*l_in, "has_inertial", &l.inertial.has_inertial, lctx + ".inertial", out_error) ||
                    !RequireFiniteDouble(*l_in, "mass_kg", &l.inertial.mass_kg, lctx + ".inertial", out_error) ||
                    !RequireFixedDoubleArray(*l_in, "com_m", &l.inertial.com_m, lctx + ".inertial", out_error) ||
                    !RequireFixedDoubleArray(*l_in, "inertia_quat_wxyz", &l.inertial.inertia_quat_wxyz, lctx + ".inertial", out_error) ||
                    !RequireFixedDoubleArray(*l_in, "diagonal", &l.inertial.diagonal, lctx + ".inertial", out_error) ||
                    !RequireFixedDoubleArray(*l_in, "off_diagonal", &l.inertial.off_diagonal, lctx + ".inertial", out_error) ||
                    !RequireFiniteDouble(*l_in, "gravity_compensation", &l.inertial.gravity_compensation, lctx + ".inertial", out_error)) {
                    return false;
                }
                if (l.inertial.mass_kg < 0.0 ||
                    !ValidateUnitQuaternionArray(l.inertial.inertia_quat_wxyz, lctx + ".inertial.inertia_quat_wxyz", out_error)) {
                    if (out_error && out_error->empty()) {
                        *out_error = lctx + ".inertial.mass_kg must be non-negative.";
                    }
                    return false;
                }
                l.collision_shapes.reserve(l_shapes->size());
                for (std::size_t si = 0; si < l_shapes->size(); ++si) {
                    CollisionShapeDescriptor s;
                    if (!ParseCollisionShapeFromJson((*l_shapes)[si], &s,
                                                     lctx + ".collision_shapes[" + std::to_string(si) + "]",
                                                     &seen_ids, &seen_keys, out_error)) {
                        return false;
                    }
                    l.collision_shapes.push_back(std::move(s));
                }
                r.links.push_back(std::move(l));
            }

            // Joints
            const Json* joints_arr = nullptr;
            if (!RequireArray(rj, "joints", &joints_arr, rctx, out_error)) {
                return false;
            }
            r.joints.reserve(joints_arr->size());
            for (std::size_t ji = 0; ji < joints_arr->size(); ++ji) {
                const Json& jj = (*joints_arr)[ji];
                const std::string jctx = rctx + ".joints[" + std::to_string(ji) + "]";
                JointDescriptor j;
                const Json* j_local = nullptr;
                const Json* j_world = nullptr;
                const Json* j_lim = nullptr;
                const Json* j_dyn = nullptr;
                const Json* j_sep = nullptr;
                const Json* j_act = nullptr;
                if (!ParseIdentityFromJson(jj, &j.identity, jctx, &seen_ids, &seen_keys, true, out_error) ||
                    !RequireString(jj, "joint_type", &j.joint_type, jctx, out_error) ||
                    !RequireString(jj, "parent_link", &j.parent_link, jctx, out_error) ||
                    !RequireString(jj, "child_link", &j.child_link, jctx, out_error) ||
                    !RequireFixedDoubleArray(jj, "axis", &j.axis, jctx, out_error) ||
                    !RequireObject(jj, "local_pose", &j_local, jctx, out_error) ||
                    !ParsePoseFromJson(*j_local, &j.local_pose, jctx + ".local_pose", out_error) ||
                    !RequireObject(jj, "world_pose", &j_world, jctx, out_error) ||
                    !ParsePoseFromJson(*j_world, &j.world_pose, jctx + ".world_pose", out_error) ||
                    !RequireObject(jj, "limits", &j_lim, jctx, out_error) ||
                    !RequireObject(jj, "dynamics", &j_dyn, jctx, out_error) ||
                    !RequireObject(jj, "state_separation", &j_sep, jctx, out_error) ||
                    !RequireObject(jj, "actuator", &j_act, jctx, out_error)) {
                    return false;
                }
                if (!IsSupportedV1JointTypeString(j.joint_type)) {
                    if (out_error) *out_error = jctx + ": unsupported v1 joint_type '" + j.joint_type + "'.";
                    return false;
                }
                if (!RequireFiniteDouble(*j_lim, "lower", &j.limits.lower, jctx + ".limits", out_error) ||
                    !RequireFiniteDouble(*j_lim, "upper", &j.limits.upper, jctx + ".limits", out_error) ||
                    !RequireFiniteDouble(*j_lim, "effort", &j.limits.effort, jctx + ".limits", out_error) ||
                    !RequireFiniteDouble(*j_lim, "velocity", &j.limits.velocity, jctx + ".limits", out_error) ||
                    !RequireFiniteDouble(*j_lim, "stiffness", &j.limits.stiffness, jctx + ".limits", out_error) ||
                    !RequireFiniteDouble(*j_lim, "damping", &j.limits.damping, jctx + ".limits", out_error) ||
                    !RequireFiniteDouble(*j_lim, "compliance", &j.limits.compliance, jctx + ".limits", out_error) ||
                    !RequireFiniteDouble(*j_lim, "damping_ratio", &j.limits.damping_ratio, jctx + ".limits", out_error) ||
                    !RequireFixedDoubleArray(*j_lim, "impedance", &j.limits.impedance, jctx + ".limits", out_error)) {
                    return false;
                }
                if (!RequireFiniteDouble(*j_dyn, "damping", &j.dynamics.damping, jctx + ".dynamics", out_error) ||
                    !RequireFiniteDouble(*j_dyn, "armature", &j.dynamics.armature, jctx + ".dynamics", out_error) ||
                    !RequireFiniteDouble(*j_dyn, "friction_loss", &j.dynamics.friction_loss, jctx + ".dynamics", out_error)) {
                    return false;
                }
                if (!RequireFiniteDouble(*j_sep, "reference_position", &j.state_separation.reference_position, jctx + ".state_separation", out_error) ||
                    !RequireFiniteDouble(*j_sep, "initial_position", &j.state_separation.initial_position, jctx + ".state_separation", out_error) ||
                    !RequireFiniteDouble(*j_sep, "authored_initial_position", &j.state_separation.authored_initial_position, jctx + ".state_separation", out_error) ||
                    !RequireBool(*j_sep, "has_authored_initial_position", &j.state_separation.has_authored_initial_position, jctx + ".state_separation", out_error) ||
                    !RequireFiniteDouble(*j_sep, "initial_velocity", &j.state_separation.initial_velocity, jctx + ".state_separation", out_error)) {
                    return false;
                }
                if (!RequireString(*j_act, "drive_mode", &j.actuator.drive_mode, jctx + ".actuator", out_error) ||
                    !RequireFiniteDouble(*j_act, "initial_target_position", &j.actuator.initial_target_position, jctx + ".actuator", out_error) ||
                    !RequireFiniteDouble(*j_act, "initial_target_velocity", &j.actuator.initial_target_velocity, jctx + ".actuator", out_error) ||
                    !RequireFiniteDouble(*j_act, "initial_target_effort", &j.actuator.initial_target_effort, jctx + ".actuator", out_error) ||
                    !RequireFiniteDouble(*j_act, "stiffness", &j.actuator.stiffness, jctx + ".actuator", out_error) ||
                    !RequireFiniteDouble(*j_act, "damping", &j.actuator.damping, jctx + ".actuator", out_error) ||
                    !RequireFiniteDouble(*j_act, "control_lower_limit", &j.actuator.control_lower_limit, jctx + ".actuator", out_error) ||
                    !RequireFiniteDouble(*j_act, "control_upper_limit", &j.actuator.control_upper_limit, jctx + ".actuator", out_error) ||
                    !RequireFiniteDouble(*j_act, "force_lower_limit", &j.actuator.force_lower_limit, jctx + ".actuator", out_error) ||
                    !RequireFiniteDouble(*j_act, "force_upper_limit", &j.actuator.force_upper_limit, jctx + ".actuator", out_error) ||
                    !RequireFixedDoubleArray(*j_act, "gear", &j.actuator.gear, jctx + ".actuator", out_error) ||
                    !RequireBool(*j_act, "affine_enabled", &j.actuator.affine_enabled, jctx + ".actuator", out_error) ||
                    !RequireFiniteDouble(*j_act, "affine_control_gain", &j.actuator.affine_control_gain, jctx + ".actuator", out_error) ||
                    !RequireFiniteDouble(*j_act, "affine_force_offset", &j.actuator.affine_force_offset, jctx + ".actuator", out_error) ||
                    !RequireFiniteDouble(*j_act, "affine_position_gain", &j.actuator.affine_position_gain, jctx + ".actuator", out_error) ||
                    !RequireFiniteDouble(*j_act, "affine_velocity_gain", &j.actuator.affine_velocity_gain, jctx + ".actuator", out_error) ||
                    !RequireFiniteDouble(*j_act, "affine_inherit_range", &j.actuator.affine_inherit_range, jctx + ".actuator", out_error) ||
                    !RequireInt(*j_act, "command_delay_steps", &j.actuator.command_delay_steps, jctx + ".actuator", out_error) ||
                    !RequireFiniteDouble(*j_act, "command_deadband", &j.actuator.command_deadband, jctx + ".actuator", out_error) ||
                    !RequireFiniteDouble(*j_act, "command_slew_rate", &j.actuator.command_slew_rate, jctx + ".actuator", out_error) ||
                    !RequireFiniteDouble(*j_act, "strength_scale", &j.actuator.strength_scale, jctx + ".actuator", out_error) ||
                    !RequireFiniteDouble(*j_act, "motor_velocity_limit", &j.actuator.motor_velocity_limit, jctx + ".actuator", out_error) ||
                    !RequireFiniteDouble(*j_act, "motor_stall_effort", &j.actuator.motor_stall_effort, jctx + ".actuator", out_error)) {
                    return false;
                }
                if (jj.contains("mimic") && !jj["mimic"].is_null()) {
                    const Json& mj_mimic = jj["mimic"];
                    if (!mj_mimic.is_object()) {
                        if (out_error) *out_error = jctx + ".mimic must be an object or null.";
                        return false;
                    }
                    JointMimicDescriptor m;
                    if (!RequireString(mj_mimic, "mimic_joint", &m.mimic_joint, jctx + ".mimic", out_error) ||
                        !RequireFiniteDouble(mj_mimic, "multiplier", &m.multiplier, jctx + ".mimic", out_error) ||
                        !RequireFiniteDouble(mj_mimic, "offset", &m.offset, jctx + ".mimic", out_error) ||
                        !RequireFiniteDouble(mj_mimic, "stiffness", &m.stiffness, jctx + ".mimic", out_error) ||
                        !RequireFiniteDouble(mj_mimic, "damping", &m.damping, jctx + ".mimic", out_error) ||
                        !RequireFiniteDouble(mj_mimic, "compliance", &m.compliance, jctx + ".mimic", out_error) ||
                        !RequireFiniteDouble(mj_mimic, "damping_ratio", &m.damping_ratio, jctx + ".mimic", out_error) ||
                        !RequireFixedDoubleArray(mj_mimic, "impedance", &m.impedance, jctx + ".mimic", out_error)) {
                        return false;
                    }
                    j.mimic = std::move(m);
                }
                r.joints.push_back(std::move(j));
            }

            // Attachment pads
            const Json* pads_arr = nullptr;
            if (!RequireArray(rj, "attachment_pads", &pads_arr, rctx, out_error)) {
                return false;
            }
            r.attachment_pads.reserve(pads_arr->size());
            for (std::size_t pi = 0; pi < pads_arr->size(); ++pi) {
                const Json& pj = (*pads_arr)[pi];
                const std::string pctx = rctx + ".attachment_pads[" + std::to_string(pi) + "]";
                AttachmentPadDescriptor p;
                const Json* p_local = nullptr;
                const Json* p_world = nullptr;
                const Json* p_offsets = nullptr;
                const Json* p_lim = nullptr;
                const Json* p_comp = nullptr;
                if (!ParseIdentityFromJson(pj, &p.identity, pctx, &seen_ids, &seen_keys, true, out_error) ||
                    !RequireString(pj, "host_link_name", &p.host_link_name, pctx, out_error) ||
                    !RequireBool(pj, "enabled", &p.enabled, pctx, out_error) ||
                    !RequireObject(pj, "local_pose", &p_local, pctx, out_error) ||
                    !ParsePoseFromJson(*p_local, &p.local_pose, pctx + ".local_pose", out_error) ||
                    !RequireObject(pj, "world_pose", &p_world, pctx, out_error) ||
                    !ParsePoseFromJson(*p_world, &p.world_pose, pctx + ".world_pose", out_error) ||
                    !RequireString(pj, "mechanism", &p.mechanism, pctx, out_error) ||
                    !RequireString(pj, "constraint_type", &p.constraint_type, pctx, out_error) ||
                    !RequireFixedDoubleArray(pj, "pad_normal_local", &p.pad_normal_local, pctx, out_error) ||
                    !RequireFiniteDouble(pj, "pad_radius_m", &p.pad_radius_m, pctx, out_error) ||
                    !RequireArray(pj, "contact_point_offsets_m", &p_offsets, pctx, out_error) ||
                    !RequireFiniteDouble(pj, "engagement_distance_m", &p.engagement_distance_m, pctx, out_error) ||
                    !RequireFiniteDouble(pj, "max_alignment_angle_deg", &p.max_alignment_angle_deg, pctx, out_error) ||
                    !RequireUint32(pj, "min_engaged_points", &p.min_engaged_points, pctx, out_error) ||
                    !RequireObject(pj, "overload_limits", &p_lim, pctx, out_error) ||
                    !RequireObject(pj, "compliance", &p_comp, pctx, out_error)) {
                    return false;
                }
                p.contact_point_offsets_m.reserve(p_offsets->size());
                for (std::size_t oi = 0; oi < p_offsets->size(); ++oi) {
                    std::array<double, 3> pt{};
                    if (!ParseFixedDoubleArrayValue((*p_offsets)[oi], &pt,
                                                    pctx + ".contact_point_offsets_m[" + std::to_string(oi) + "]",
                                                    out_error)) {
                        return false;
                    }
                    p.contact_point_offsets_m.push_back(pt);
                }
                if (!RequireFiniteDouble(*p_lim, "max_normal_tension_n", &p.overload_limits.max_normal_tension_n, pctx + ".overload_limits", out_error) ||
                    !RequireFiniteDouble(*p_lim, "max_tangential_shear_n", &p.overload_limits.max_tangential_shear_n, pctx + ".overload_limits", out_error) ||
                    !RequireFiniteDouble(*p_lim, "max_peel_moment_nm", &p.overload_limits.max_peel_moment_nm, pctx + ".overload_limits", out_error) ||
                    !RequireFiniteDouble(*p_lim, "max_twist_moment_nm", &p.overload_limits.max_twist_moment_nm, pctx + ".overload_limits", out_error) ||
                    !RequireFiniteDouble(*p_lim, "overload_break_time_s", &p.overload_limits.overload_break_time_s, pctx + ".overload_limits", out_error) ||
                    !OptionalFiniteDouble(*p_lim, "max_total_force_n", &p.overload_limits.max_total_force_n, pctx + ".overload_limits", out_error) ||
                    !OptionalFiniteDouble(*p_lim, "max_total_torque_nm", &p.overload_limits.max_total_torque_nm, pctx + ".overload_limits", out_error)) {
                    return false;
                }
                if (p.overload_limits.max_normal_tension_n <= 0.0 ||
                    p.overload_limits.max_tangential_shear_n <= 0.0 ||
                    p.overload_limits.max_peel_moment_nm <= 0.0 ||
                    p.overload_limits.max_twist_moment_nm <= 0.0 ||
                    p.overload_limits.overload_break_time_s < 0.0 ||
                    p.overload_limits.max_total_force_n < 0.0 ||
                    p.overload_limits.max_total_torque_nm < 0.0) {
                    if (out_error) *out_error = pctx + ".overload_limits contains non-positive or negative limits.";
                    return false;
                }
                if (!RequireFixedDoubleArray(*p_comp, "solref", &p.compliance.solref, pctx + ".compliance", out_error) ||
                    !RequireFixedDoubleArray(*p_comp, "solimp", &p.compliance.solimp, pctx + ".compliance", out_error) ||
                    !RequireFiniteDouble(*p_comp, "torquescale", &p.compliance.torquescale, pctx + ".compliance", out_error)) {
                    return false;
                }
                r.attachment_pads.push_back(std::move(p));
            }

            // Sensors
            const Json* sensors_arr = nullptr;
            if (!RequireArray(rj, "sensors", &sensors_arr, rctx, out_error)) {
                return false;
            }
            r.sensors.reserve(sensors_arr->size());
            for (std::size_t si = 0; si < sensors_arr->size(); ++si) {
                SensorDescriptor s;
                if (!parse_sensor_from_json((*sensors_arr)[si], &s, rctx + ".sensors[" + std::to_string(si) + "]")) {
                    return false;
                }
                r.sensors.push_back(std::move(s));
            }

            // Collision exclusions
            const Json* excl_arr = nullptr;
            if (!RequireArray(rj, "collision_exclusions", &excl_arr, rctx, out_error)) {
                return false;
            }
            r.collision_exclusions.reserve(excl_arr->size());
            for (std::size_t ei = 0; ei < excl_arr->size(); ++ei) {
                const Json& pair = (*excl_arr)[ei];
                if (!pair.is_array() || pair.size() != 2 || !pair[0].is_string() || !pair[1].is_string()) {
                    if (out_error) *out_error = rctx + ".collision_exclusions[" + std::to_string(ei) + "] must be a 2-string array.";
                    return false;
                }
                r.collision_exclusions.push_back({pair[0].get<std::string>(), pair[1].get<std::string>()});
            }

            d.robots.push_back(std::move(r));
        }
    }

    // 5. Cameras
    {
        const Json* cams_arr = nullptr;
        if (!RequireArray(json, "cameras", &cams_arr, "descriptor", out_error)) {
            return false;
        }
        d.cameras.reserve(cams_arr->size());
        for (std::size_t ci = 0; ci < cams_arr->size(); ++ci) {
            const Json& cj = (*cams_arr)[ci];
            const std::string cctx = "cameras[" + std::to_string(ci) + "]";
            CameraDescriptor c;
            const Json* c_world = nullptr;
            const Json* c_intr = nullptr;
            const Json* c_extr = nullptr;
            if (!ParseIdentityFromJson(cj, &c.identity, cctx, &seen_ids, &seen_keys, true, out_error) ||
                !RequireString(cj, "frame_id", &c.frame_id, cctx, out_error) ||
                !RequireString(cj, "parent_robot_name", &c.parent_robot_name, cctx, out_error) ||
                !RequireString(cj, "parent_link_name", &c.parent_link_name, cctx, out_error) ||
                !RequireObject(cj, "world_pose", &c_world, cctx, out_error) ||
                !ParsePoseFromJson(*c_world, &c.world_pose, cctx + ".world_pose", out_error) ||
                !RequireObject(cj, "intrinsics", &c_intr, cctx, out_error) ||
                !RequireObject(cj, "extrinsics", &c_extr, cctx, out_error) ||
                !RequireFiniteDouble(cj, "stereo_baseline_m", &c.stereo_baseline_m, cctx, out_error)) {
                return false;
            }
            if (cj.contains("local_pose_in_parent_link") && !cj["local_pose_in_parent_link"].is_null()) {
                PoseDescriptor lp;
                if (!ParsePoseFromJson(cj["local_pose_in_parent_link"], &lp,
                                       cctx + ".local_pose_in_parent_link", out_error)) {
                    return false;
                }
                c.local_pose_in_parent_link = lp;
            }
            if (!RequireInt(*c_intr, "width", &c.intrinsics.width, cctx + ".intrinsics", out_error) ||
                !RequireInt(*c_intr, "height", &c.intrinsics.height, cctx + ".intrinsics", out_error) ||
                !RequireFiniteDouble(*c_intr, "fx", &c.intrinsics.fx, cctx + ".intrinsics", out_error) ||
                !RequireFiniteDouble(*c_intr, "fy", &c.intrinsics.fy, cctx + ".intrinsics", out_error) ||
                !RequireFiniteDouble(*c_intr, "cx", &c.intrinsics.cx, cctx + ".intrinsics", out_error) ||
                !RequireFiniteDouble(*c_intr, "cy", &c.intrinsics.cy, cctx + ".intrinsics", out_error) ||
                !RequireFiniteDouble(*c_intr, "z_near", &c.intrinsics.z_near, cctx + ".intrinsics", out_error) ||
                !RequireFiniteDouble(*c_intr, "z_far", &c.intrinsics.z_far, cctx + ".intrinsics", out_error) ||
                !RequireFiniteDouble(*c_intr, "fov_y_deg", &c.intrinsics.fov_y_deg, cctx + ".intrinsics", out_error) ||
                !RequireString(*c_intr, "optical_frame", &c.intrinsics.optical_frame, cctx + ".intrinsics", out_error) ||
                !RequireString(*c_intr, "intrinsics_mode", &c.intrinsics.intrinsics_mode, cctx + ".intrinsics", out_error)) {
                return false;
            }
            if (!RequireString(*c_extr, "optical_frame", &c.extrinsics.optical_frame, cctx + ".extrinsics", out_error) ||
                !RequireFixedDoubleArray(*c_extr, "world_position_m", &c.extrinsics.world_position_m, cctx + ".extrinsics", out_error) ||
                !RequireFixedDoubleArray(*c_extr, "world_from_camera_gl", &c.extrinsics.world_from_camera_gl, cctx + ".extrinsics", out_error) ||
                !RequireFixedDoubleArray(*c_extr, "world_from_optical", &c.extrinsics.world_from_optical, cctx + ".extrinsics", out_error) ||
                !RequireFixedDoubleArray(*c_extr, "world_from_opencv", &c.extrinsics.world_from_opencv, cctx + ".extrinsics", out_error)) {
                return false;
            }
            if (!ValidateRowMajorSo3Matrix4(c.extrinsics.world_from_camera_gl, cctx + ".world_from_camera_gl", out_error) ||
                !ValidateRowMajorSo3Matrix4(c.extrinsics.world_from_optical, cctx + ".world_from_optical", out_error) ||
                !ValidateRowMajorSo3Matrix4(c.extrinsics.world_from_opencv, cctx + ".world_from_opencv", out_error)) {
                return false;
            }
            d.cameras.push_back(std::move(c));
        }
    }

    // 6. Terrains
    {
        const Json* terrains_arr = nullptr;
        if (!RequireArray(json, "terrains", &terrains_arr, "descriptor", out_error)) {
            return false;
        }
        d.terrains.reserve(terrains_arr->size());
        for (std::size_t ti = 0; ti < terrains_arr->size(); ++ti) {
            const Json& tj = (*terrains_arr)[ti];
            const std::string tctx = "terrains[" + std::to_string(ti) + "]";
            TerrainDescriptor t;
            const Json* t_mat = nullptr;
            const Json* t_boxes = nullptr;
            if (!ParseIdentityFromJson(tj, &t.identity, tctx, &seen_ids, &seen_keys, true, out_error) ||
                !RequireUint32(tj, "collision_layer", &t.collision_layer, tctx, out_error) ||
                !RequireUint32(tj, "collision_mask", &t.collision_mask, tctx, out_error) ||
                !RequireFiniteDouble(tj, "contact_offset_m", &t.contact_offset_m, tctx, out_error) ||
                !RequireFiniteDouble(tj, "rest_offset_m", &t.rest_offset_m, tctx, out_error) ||
                !RequireObject(tj, "material", &t_mat, tctx, out_error) ||
                !ParseMaterialFromJson(*t_mat, &t.material, tctx + ".material", out_error) ||
                !RequireArray(tj, "boxes", &t_boxes, tctx, out_error) ||
                !RequireUint64(tj, "heightfield_count", &t.heightfield_count, tctx, out_error) ||
                !RequireUint64(tj, "mesh_patch_count", &t.mesh_patch_count, tctx, out_error)) {
                return false;
            }
            t.boxes.reserve(t_boxes->size());
            for (std::size_t bi = 0; bi < t_boxes->size(); ++bi) {
                const Json& bj = (*t_boxes)[bi];
                const std::string bctx = tctx + ".boxes[" + std::to_string(bi) + "]";
                TerrainBoxDescriptor tb;
                const Json* b_pose = nullptr;
                if (!RequireObject(bj, "world_pose", &b_pose, bctx, out_error) ||
                    !ParsePoseFromJson(*b_pose, &tb.world_pose, bctx + ".world_pose", out_error) ||
                    !RequireFixedDoubleArray(bj, "size_m", &tb.size_m, bctx, out_error)) {
                    return false;
                }
                if (tb.size_m[0] <= 0.0 || tb.size_m[1] <= 0.0 || tb.size_m[2] <= 0.0) {
                    if (out_error) *out_error = bctx + ": box size_m must be strictly positive.";
                    return false;
                }
                t.boxes.push_back(std::move(tb));
            }
            d.terrains.push_back(std::move(t));
        }
    }

    // 7. Loose collision shapes
    {
        const Json* shapes_arr = nullptr;
        if (!RequireArray(json, "loose_collision_shapes", &shapes_arr, "descriptor", out_error)) {
            return false;
        }
        d.loose_collision_shapes.reserve(shapes_arr->size());
        for (std::size_t si = 0; si < shapes_arr->size(); ++si) {
            CollisionShapeDescriptor s;
            if (!ParseCollisionShapeFromJson((*shapes_arr)[si], &s,
                                             "loose_collision_shapes[" + std::to_string(si) + "]",
                                             &seen_ids, &seen_keys, out_error)) {
                return false;
            }
            d.loose_collision_shapes.push_back(std::move(s));
        }
    }

    // 7b. Optional loose (world-attached) sensors
    if (json.contains("loose_sensors") && !json["loose_sensors"].is_null()) {
        const Json* loose_sensors_arr = nullptr;
        if (!RequireArray(json, "loose_sensors", &loose_sensors_arr, "descriptor", out_error)) {
            return false;
        }
        d.loose_sensors.reserve(loose_sensors_arr->size());
        for (std::size_t si = 0; si < loose_sensors_arr->size(); ++si) {
            SensorDescriptor s;
            if (!parse_sensor_from_json((*loose_sensors_arr)[si], &s,
                                        "loose_sensors[" + std::to_string(si) + "]")) {
                return false;
            }
            d.loose_sensors.push_back(std::move(s));
        }
    }

    // 8. Authoritative initial_state
    {
        const Json* init_obj = nullptr;
        if (!RequireObject(json, "initial_state", &init_obj, "descriptor", out_error)) {
            return false;
        }
        const Json* fbs_arr = nullptr;
        const Json* jnts_arr = nullptr;
        const Json* acts_arr = nullptr;
        if (!RequireString(*init_obj, "first_step_control_contract", &d.initial_state.first_step_control_contract,
                           "initial_state", out_error) ||
            !RequireArray(*init_obj, "floating_bases", &fbs_arr, "initial_state", out_error) ||
            !RequireArray(*init_obj, "joints", &jnts_arr, "initial_state", out_error) ||
            !RequireArray(*init_obj, "actuators", &acts_arr, "initial_state", out_error)) {
            return false;
        }

        d.initial_state.floating_bases.reserve(fbs_arr->size());
        for (std::size_t i = 0; i < fbs_arr->size(); ++i) {
            const Json& fbj = (*fbs_arr)[i];
            const std::string ctx = "initial_state.floating_bases[" + std::to_string(i) + "]";
            InitialFloatingBaseStateDescriptor fb;
            if (!RequireString(fbj, "robot_name", &fb.robot_name, ctx, out_error) ||
                !RequireString(fbj, "link_name", &fb.link_name, ctx, out_error) ||
                !RequireString(fbj, "joint_name", &fb.joint_name, ctx, out_error) ||
                !RequireString(fbj, "runtime_joint_name", &fb.runtime_joint_name, ctx, out_error) ||
                !RequireBool(fbj, "standalone_rigid_body", &fb.standalone_rigid_body, ctx, out_error) ||
                !RequireUint64(fbj, "stable_id", &fb.stable_id, ctx, out_error) ||
                !RequireFixedDoubleArray(fbj, "position_m", &fb.position_m, ctx, out_error) ||
                !RequireFixedDoubleArray(fbj, "quaternion_wxyz", &fb.quaternion_wxyz, ctx, out_error) ||
                !RequireFixedDoubleArray(fbj, "linear_velocity_world_mps", &fb.linear_velocity_world_mps, ctx, out_error) ||
                !RequireFixedDoubleArray(fbj, "angular_velocity_world_radps", &fb.angular_velocity_world_radps, ctx, out_error)) {
                return false;
            }
            if (!ValidateUnitQuaternionArray(fb.quaternion_wxyz, ctx + ".quaternion_wxyz", out_error)) {
                return false;
            }
            d.initial_state.floating_bases.push_back(std::move(fb));
        }

        d.initial_state.joints.reserve(jnts_arr->size());
        for (std::size_t i = 0; i < jnts_arr->size(); ++i) {
            const Json& jj = (*jnts_arr)[i];
            const std::string ctx = "initial_state.joints[" + std::to_string(i) + "]";
            InitialJointStateDescriptor ij;
            if (!RequireString(jj, "robot_name", &ij.robot_name, ctx, out_error) ||
                !RequireString(jj, "joint_name", &ij.joint_name, ctx, out_error) ||
                !RequireString(jj, "runtime_joint_name", &ij.runtime_joint_name, ctx, out_error) ||
                !RequireUint64(jj, "stable_id", &ij.stable_id, ctx, out_error) ||
                !RequireString(jj, "joint_type", &ij.joint_type, ctx, out_error) ||
                !RequireFiniteDouble(jj, "reference_position", &ij.reference_position, ctx, out_error) ||
                !RequireFiniteDouble(jj, "initial_position", &ij.initial_position, ctx, out_error) ||
                !RequireFiniteDouble(jj, "initial_velocity", &ij.initial_velocity, ctx, out_error) ||
                !RequireString(jj, "drive_mode", &ij.drive_mode, ctx, out_error) ||
                !RequireFiniteDouble(jj, "initial_target_position", &ij.initial_target_position, ctx, out_error) ||
                !RequireFiniteDouble(jj, "initial_target_velocity", &ij.initial_target_velocity, ctx, out_error) ||
                !RequireFiniteDouble(jj, "initial_target_effort", &ij.initial_target_effort, ctx, out_error)) {
                return false;
            }
            if (ij.joint_type != "revolute" && ij.joint_type != "continuous" && ij.joint_type != "prismatic") {
                if (out_error) *out_error = ctx + ": unsupported scalar joint_type '" + ij.joint_type + "'.";
                return false;
            }
            d.initial_state.joints.push_back(std::move(ij));
        }

        d.initial_state.actuators.reserve(acts_arr->size());
        for (std::size_t i = 0; i < acts_arr->size(); ++i) {
            const Json& aj = (*acts_arr)[i];
            const std::string ctx = "initial_state.actuators[" + std::to_string(i) + "]";
            InitialActuatorStateDescriptor act;
            int cidx = -1;
            if (!RequireInt(aj, "control_index", &cidx, ctx, out_error) ||
                !RequireString(aj, "actuator_name", &act.actuator_name, ctx, out_error) ||
                !RequireString(aj, "robot_name", &act.robot_name, ctx, out_error) ||
                !RequireString(aj, "joint_name", &act.joint_name, ctx, out_error) ||
                !RequireString(aj, "mode", &act.mode, ctx, out_error) ||
                !RequireFiniteDouble(aj, "initial_ctrl", &act.initial_ctrl, ctx, out_error)) {
                return false;
            }
            act.control_index = static_cast<std::int32_t>(cidx);
            d.initial_state.actuators.push_back(std::move(act));
        }
    }

    // 9. Diagnostics (optional)
    if (json.contains("diagnostics") && !json["diagnostics"].is_null()) {
        const Json* diags_arr = nullptr;
        if (!RequireArray(json, "diagnostics", &diags_arr, "descriptor", out_error)) {
            return false;
        }
        d.diagnostics.reserve(diags_arr->size());
        for (std::size_t i = 0; i < diags_arr->size(); ++i) {
            const Json& dj = (*diags_arr)[i];
            const std::string ctx = "diagnostics[" + std::to_string(i) + "]";
            PhysicsSceneCompileDiagnostic diag;
            std::string sev;
            if (!RequireString(dj, "message", &diag.message, ctx, out_error) ||
                !RequireString(dj, "path", &diag.path, ctx, out_error) ||
                !RequireString(dj, "severity", &sev, ctx, out_error)) {
                return false;
            }
            diag.severity = (sev == "error") ? PhysicsSceneCompileSeverity::Error
                                             : PhysicsSceneCompileSeverity::Warning;
            d.diagnostics.push_back(std::move(diag));
        }
    }

    // 10. Compiled physics artifact (nullable)
    if (json.contains("compiled_physics_artifact") && !json["compiled_physics_artifact"].is_null()) {
        const Json* art_obj = nullptr;
        if (!RequireObject(json, "compiled_physics_artifact", &art_obj, "descriptor", out_error)) {
            return false;
        }
        CompiledPhysicsArtifactDescriptor art;
        const Json* dims = nullptr;
        const Json* art_robots = nullptr;
        const Json* art_controls = nullptr;
        if (!RequireString(*art_obj, "backend", &art.backend, "compiled_physics_artifact", out_error) ||
            !RequireUint32(*art_obj, "schema_version", &art.schema_version, "compiled_physics_artifact", out_error) ||
            !RequireString(*art_obj, "xml_relpath", &art.xml_relpath, "compiled_physics_artifact", out_error) ||
            !RequireString(*art_obj, "xml_sha256", &art.xml_sha256, "compiled_physics_artifact", out_error) ||
            !RequireString(*art_obj, "content_digest", &art.content_digest, "compiled_physics_artifact", out_error) ||
            !RequireObject(*art_obj, "dimensions", &dims, "compiled_physics_artifact", out_error) ||
            !RequireUint64(*art_obj, "dynamic_weld_slot_count", &art.dynamic_weld_slot_count, "compiled_physics_artifact", out_error) ||
            !RequireUint64(*art_obj, "dynamic_connect_slot_count", &art.dynamic_connect_slot_count, "compiled_physics_artifact", out_error) ||
            !RequireArray(*art_obj, "robots", &art_robots, "compiled_physics_artifact", out_error) ||
            !RequireArray(*art_obj, "controls", &art_controls, "compiled_physics_artifact", out_error)) {
            return false;
        }
        if (!IsSafeBundleRelativePath(art.xml_relpath) || !IsValidSha256HexString(art.xml_sha256)) {
            if (out_error) *out_error = "compiled_physics_artifact has unsafe xml_relpath or invalid xml_sha256.";
            return false;
        }
        if (!RequireUint64(*dims, "nq", &art.nq, "compiled_physics_artifact.dimensions", out_error) ||
            !RequireUint64(*dims, "nv", &art.nv, "compiled_physics_artifact.dimensions", out_error) ||
            !RequireUint64(*dims, "nu", &art.nu, "compiled_physics_artifact.dimensions", out_error) ||
            !RequireUint64(*dims, "nbody", &art.nbody, "compiled_physics_artifact.dimensions", out_error) ||
            !RequireUint64(*dims, "njoint", &art.njoint, "compiled_physics_artifact.dimensions", out_error) ||
            !RequireUint64(*dims, "ngeom", &art.ngeom, "compiled_physics_artifact.dimensions", out_error) ||
            !RequireUint64(*dims, "nsensor", &art.nsensor, "compiled_physics_artifact.dimensions", out_error) ||
            !RequireUint64(*dims, "nhfield", &art.nhfield, "compiled_physics_artifact.dimensions", out_error)) {
            return false;
        }
        art.robots.reserve(art_robots->size());
        for (std::size_t i = 0; i < art_robots->size(); ++i) {
            const Json& rtj = (*art_robots)[i];
            const std::string ctx = "compiled_physics_artifact.robots[" + std::to_string(i) + "]";
            PhysicsArtifactRobotTopology rt;
            const Json* ctrl_arr = nullptr;
            if (!RequireString(rtj, "name", &rt.name, ctx, out_error) ||
                !RequireString(rtj, "runtime_prefix", &rt.runtime_prefix, ctx, out_error) ||
                !rtj.contains("body_names") || !ParseStringVector(rtj["body_names"], &rt.body_names, ctx + ".body_names", out_error) ||
                !rtj.contains("joint_names") || !ParseStringVector(rtj["joint_names"], &rt.joint_names, ctx + ".joint_names", out_error) ||
                !RequireArray(rtj, "control_indices", &ctrl_arr, ctx, out_error)) {
                return false;
            }
            rt.control_indices.reserve(ctrl_arr->size());
            for (std::size_t ci = 0; ci < ctrl_arr->size(); ++ci) {
                if (!(*ctrl_arr)[ci].is_number_integer()) {
                    if (out_error) *out_error = ctx + ".control_indices[" + std::to_string(ci) + "] must be an integer.";
                    return false;
                }
                rt.control_indices.push_back((*ctrl_arr)[ci].get<std::int32_t>());
            }
            art.robots.push_back(std::move(rt));
        }
        art.controls.reserve(art_controls->size());
        for (std::size_t i = 0; i < art_controls->size(); ++i) {
            const Json& ctj = (*art_controls)[i];
            const std::string ctx = "compiled_physics_artifact.controls[" + std::to_string(i) + "]";
            PhysicsArtifactControlTopology ct;
            int idx = -1;
            if (!RequireInt(ctj, "index", &idx, ctx, out_error) ||
                !RequireString(ctj, "name", &ct.name, ctx, out_error) ||
                !RequireString(ctj, "joint", &ct.joint, ctx, out_error) ||
                !RequireString(ctj, "mode", &ct.mode, ctx, out_error) ||
                !RequireString(ctj, "robot", &ct.robot, ctx, out_error)) {
                return false;
            }
            ct.index = static_cast<std::int32_t>(idx);
            art.controls.push_back(std::move(ct));
        }
        d.compiled_physics_artifact = std::move(art);
    }

    if (!ValidateDescriptorSemanticConsistency(d, out_error)) {
        return false;
    }

    *out_descriptor = std::move(d);
    return true;
}

Json ReadOnlySceneExtractor::ToJson(const InitialSelfContactCheckReport& report) {
    Json pairs_json = Json::array();
    for (const InitialSelfContactPair& p : report.pairs) {
        Json joints_json = Json::array();
        for (const InitialSelfContactJointInfo& j : p.relevant_joints) {
            joints_json.push_back(Json{
                    {"initial_position", j.initial_position},
                    {"joint_name", j.joint_name},
                    {"joint_type", j.joint_type},
                    {"reference_position", j.reference_position},
                    {"scene_path", j.scene_path},
                    {"stable_id", j.stable_id},
                    {"stable_key", j.stable_key},
            });
        }
        pairs_json.push_back(Json{
                {"contact_point_count", p.contact_point_count},
                {"contact_position_m", p.contact_position_m},
                {"link_a_name", p.link_a_name},
                {"link_a_scene_path", p.link_a_scene_path},
                {"link_a_stable_id", p.link_a_stable_id},
                {"link_a_stable_key", p.link_a_stable_key},
                {"link_b_name", p.link_b_name},
                {"link_b_scene_path", p.link_b_scene_path},
                {"link_b_stable_id", p.link_b_stable_id},
                {"link_b_stable_key", p.link_b_stable_key},
                {"max_penetration_m", p.max_penetration_m},
                {"relevant_joints", std::move(joints_json)},
                {"robot_name", p.robot_name},
                {"robot_scene_path", p.robot_scene_path},
                {"robot_stable_id", p.robot_stable_id},
                {"robot_stable_key", p.robot_stable_key},
                {"shape_a_name", p.shape_a_name},
                {"shape_a_scene_path", p.shape_a_scene_path},
                {"shape_a_stable_id", p.shape_a_stable_id},
                {"shape_a_stable_key", p.shape_a_stable_key},
                {"shape_b_name", p.shape_b_name},
                {"shape_b_scene_path", p.shape_b_scene_path},
                {"shape_b_stable_id", p.shape_b_stable_id},
                {"shape_b_stable_key", p.shape_b_stable_key},
        });
    }
    return Json{
            {"backend", report.backend},
            {"checked_robot_count", report.checked_robot_count},
            {"enabled", report.enabled},
            {"executed", report.executed},
            {"max_penetration_m", report.max_penetration_m},
            {"pair_count", report.pairs.size()},
            {"pairs", std::move(pairs_json)},
            {"penetration_threshold_m", report.penetration_threshold_m},
            {"reason", report.reason},
            {"status", report.status},
            {"total_self_contact_points", report.total_self_contact_points},
    };
}

bool ReadOnlySceneExtractor::CaptureTargetPreflightSnapshot(
        const std::string& output_dir,
        SceneBundleTargetPreflightSnapshot* out_snapshot,
        std::string* out_error,
        const SceneBundleProgressCallback& progress_callback,
        const SceneBundleCancelCheck& is_cancelled,
        bool* out_cancelled) {
    if (out_cancelled != nullptr) {
        *out_cancelled = false;
    }
    if (out_error != nullptr) {
        out_error->clear();
    }
    if (out_snapshot == nullptr) {
        if (out_error) *out_error = "Preflight snapshot output pointer must not be null.";
        return false;
    }
    *out_snapshot = {};

    if (is_cancelled && is_cancelled()) {
        if (out_cancelled != nullptr) *out_cancelled = true;
        if (out_error != nullptr) *out_error = "Scene Bundle preflight cancelled.";
        return false;
    }

    std::filesystem::path abs_out;
    if (!NormalizeBundleOutputPath(output_dir, &abs_out, out_error)) {
        return false;
    }

    std::error_code ec;
    const auto target_status = std::filesystem::symlink_status(abs_out, ec);
    const bool target_exists = (target_status.type() != std::filesystem::file_type::not_found);
    if (ec && target_exists) {
        if (out_error) {
            *out_error = "Failed to inspect bundle output path '" + output_dir + "': " + ec.message();
        }
        return false;
    }
    ec.clear();

    if (!target_exists) {
        out_snapshot->kind = SceneBundleTargetStateKind::NotFound;
        return true;
    }
    if (target_status.type() == std::filesystem::file_type::symlink) {
        if (out_error) {
            *out_error = "Bundle output path '" + output_dir + "' must not be a symlink.";
        }
        return false;
    }
    if (target_status.type() != std::filesystem::file_type::directory) {
        if (out_error) {
            *out_error = "Bundle output path '" + output_dir + "' exists and is not a directory.";
        }
        return false;
    }

    auto dir_it = std::filesystem::directory_iterator(abs_out, ec);
    if (ec) {
        if (out_error) {
            *out_error = "Failed to inspect bundle output directory '" + output_dir + "': " + ec.message();
        }
        return false;
    }
    if (dir_it == std::filesystem::directory_iterator()) {
        out_snapshot->kind = SceneBundleTargetStateKind::ExistingEmptyDir;
        return true;
    }

    ExistingBundleSnapshot existing_snapshot;
    std::string reason;
    bool validate_cancelled = false;
    if (!ValidateExistingGobotBundleDirectory(
                abs_out,
                &existing_snapshot,
                &reason,
                progress_callback,
                is_cancelled,
                &validate_cancelled)) {
        if (validate_cancelled) {
            if (out_cancelled != nullptr) *out_cancelled = true;
            if (out_error != nullptr) *out_error = "Scene Bundle preflight cancelled.";
            return false;
        }
        if (out_error != nullptr) {
            *out_error = "Refusing to overwrite non-bundle or modified directory '" + output_dir +
                         "': " + reason + ".";
        }
        return false;
    }

    *out_snapshot = ToTargetPreflightSnapshot(existing_snapshot);
    return true;
}

bool ReadOnlySceneExtractor::WriteBundle(const ReadOnlySceneExportResult& extracted,
                                         const std::string& output_dir,
                                         std::string* out_error,
                                         const ReadOnlySceneBundleWriteOptions& write_options,
                                         bool* out_cancelled,
                                         std::string* out_error_code) {
    if (out_cancelled != nullptr) {
        *out_cancelled = false;
    }
    if (out_error_code != nullptr) {
        out_error_code->clear();
    }
    auto fail_code = [&](const char* code, std::string msg) -> bool {
        if (out_error_code != nullptr) {
            *out_error_code = code;
        }
        if (out_error != nullptr) {
            *out_error = std::move(msg);
        }
        return false;
    };
    const bool has_expected_preflight = write_options.expected_target_snapshot.has_value();
    const char* concurrent_change_code =
            has_expected_preflight ? "target_changed_since_preflight" : "io_error";
    auto check_cancelled = [&]() -> bool {
        if (write_options.is_cancelled && write_options.is_cancelled()) {
            if (out_cancelled != nullptr) {
                *out_cancelled = true;
            }
            if (out_error_code != nullptr) {
                *out_error_code = "cancelled";
            }
            if (out_error != nullptr) {
                *out_error = "Scene Bundle export cancelled before publication.";
            }
            return true;
        }
        return false;
    };
    auto report_progress = [&](const char* stage,
                               std::uint64_t completed,
                               std::uint64_t total,
                               const std::string& current_path) {
        if (write_options.progress_callback) {
            write_options.progress_callback(SceneBundleProgressInfo{stage, completed, total, current_path});
        }
    };

    if (check_cancelled()) {
        return false;
    }
    if (!extracted.ok) {
        return fail_code("invalid_argument",
                         "Cannot write bundle from failed extraction result: " + extracted.error);
    }

    std::filesystem::path abs_out;
    std::string norm_err;
    if (!NormalizeBundleOutputPath(output_dir, &abs_out, &norm_err)) {
        return fail_code("invalid_argument", std::move(norm_err));
    }

    std::error_code ec;
    const auto target_status = std::filesystem::symlink_status(abs_out, ec);
    const bool target_exists = (target_status.type() != std::filesystem::file_type::not_found);
    if (ec && target_exists) {
        return fail_code("io_error",
                         "Failed to inspect bundle output path '" + output_dir + "': " + ec.message());
    }
    ec.clear();

    enum class PreStageTargetKind {
        NotFound,
        ExistingEmptyDir,
        ExistingVerifiedBundle,
    };
    PreStageTargetKind pre_stage_kind = PreStageTargetKind::NotFound;
    ExistingBundleSnapshot pre_stage_bundle_snapshot;

    if (has_expected_preflight) {
        const SceneBundleTargetPreflightSnapshot& expected = *write_options.expected_target_snapshot;
        if (expected.kind == SceneBundleTargetStateKind::NotFound) {
            if (target_exists) {
                return fail_code(
                        "target_changed_since_preflight",
                        "Bundle output path '" + output_dir +
                                "' changed since preflight (expected nonexistent target, but path now exists); "
                                "refresh Pre-Overwrite Diff preview and confirm before retrying.");
            }
            pre_stage_kind = PreStageTargetKind::NotFound;
        } else if (expected.kind == SceneBundleTargetStateKind::ExistingEmptyDir) {
            if (!target_exists) {
                return fail_code(
                        "target_changed_since_preflight",
                        "Bundle output directory '" + output_dir +
                                "' changed since preflight (expected existing empty directory, but path no longer exists); "
                                "refresh preview and retry.");
            }
            if (target_status.type() != std::filesystem::file_type::directory) {
                return fail_code(
                        "target_changed_since_preflight",
                        "Bundle output path '" + output_dir +
                                "' changed since preflight (expected existing empty directory, but path is no longer a directory); "
                                "refresh preview and retry.");
            }
            auto dir_it = std::filesystem::directory_iterator(abs_out, ec);
            if (ec) {
                return fail_code("io_error",
                                 "Failed to inspect bundle output directory '" + output_dir + "': " + ec.message());
            }
            if (dir_it != std::filesystem::directory_iterator()) {
                return fail_code(
                        "target_changed_since_preflight",
                        "Bundle output directory '" + output_dir +
                                "' changed since preflight (expected empty directory, but directory is now non-empty); "
                                "refresh Pre-Overwrite Diff preview and confirm before retrying.");
            }
            pre_stage_kind = PreStageTargetKind::ExistingEmptyDir;
        } else {
            // Expected ExistingVerifiedBundle: overwrite_existing MUST be enabled and target MUST still
            // verify identically to the exact preflight snapshot (including source_scene_path & digests).
            if (!write_options.overwrite_existing) {
                return fail_code(
                        "io_error",
                        "Bundle output directory '" + output_dir +
                                "' is not empty; refusing to overwrite existing contents without explicit "
                                "overwrite_existing=true (--overwrite).");
            }
            if (!target_exists) {
                return fail_code(
                        "target_changed_since_preflight",
                        "Bundle output directory '" + output_dir +
                                "' changed since preflight (expected existing verified bundle, but target no longer exists); "
                                "refresh preview and retry.");
            }
            if (target_status.type() != std::filesystem::file_type::directory) {
                return fail_code(
                        "target_changed_since_preflight",
                        "Bundle output path '" + output_dir +
                                "' changed since preflight (expected existing verified bundle, but path is no longer a directory); "
                                "refresh preview and retry.");
            }
            auto dir_it = std::filesystem::directory_iterator(abs_out, ec);
            if (ec) {
                return fail_code("io_error",
                                 "Failed to inspect bundle output directory '" + output_dir + "': " + ec.message());
            }
            if (dir_it == std::filesystem::directory_iterator()) {
                return fail_code(
                        "target_changed_since_preflight",
                        "Bundle output directory '" + output_dir +
                                "' changed since preflight (expected existing verified bundle, but directory is now empty); "
                                "refresh preview and retry.");
            }
            std::string existing_reason;
            bool pre_validate_cancelled = false;
            if (!ValidateExistingGobotBundleDirectory(
                        abs_out,
                        &pre_stage_bundle_snapshot,
                        &existing_reason,
                        write_options.progress_callback,
                        write_options.is_cancelled,
                        &pre_validate_cancelled)) {
                if (pre_validate_cancelled) {
                    if (out_cancelled != nullptr) {
                        *out_cancelled = true;
                    }
                    return fail_code("cancelled", "Scene Bundle export cancelled before publication.");
                }
                return fail_code(
                        "target_changed_since_preflight",
                        "Bundle output directory '" + output_dir +
                                "' changed since preflight (" + existing_reason +
                                "); refresh Pre-Overwrite Diff preview and confirm before retrying.");
            }
            if (ToTargetPreflightSnapshot(pre_stage_bundle_snapshot) != expected) {
                return fail_code(
                        "target_changed_since_preflight",
                        "Bundle output directory '" + output_dir +
                                "' changed since preflight (existing bundle digest or source scene no longer matches preflight snapshot); "
                                "refresh Pre-Overwrite Diff preview and confirm before retrying.");
            }
            pre_stage_kind = PreStageTargetKind::ExistingVerifiedBundle;
        }
    } else if (target_exists) {
        if (target_status.type() == std::filesystem::file_type::symlink) {
            return fail_code("io_error", "Bundle output path '" + output_dir + "' must not be a symlink.");
        }
        if (target_status.type() != std::filesystem::file_type::directory) {
            return fail_code("io_error", "Bundle output path '" + output_dir + "' exists and is not a directory.");
        }
        auto dir_it = std::filesystem::directory_iterator(abs_out, ec);
        if (ec) {
            return fail_code("io_error",
                             "Failed to inspect bundle output directory '" + output_dir + "': " + ec.message());
        }
        const bool target_is_empty = (dir_it == std::filesystem::directory_iterator());
        if (target_is_empty) {
            pre_stage_kind = PreStageTargetKind::ExistingEmptyDir;
        } else {
            if (!write_options.overwrite_existing) {
                return fail_code(
                        "io_error",
                        "Bundle output directory '" + output_dir +
                                "' is not empty; refusing to overwrite existing contents without explicit "
                                "overwrite_existing=true (--overwrite).");
            }
            std::string existing_reason;
            bool pre_validate_cancelled = false;
            if (!ValidateExistingGobotBundleDirectory(
                        abs_out,
                        &pre_stage_bundle_snapshot,
                        &existing_reason,
                        write_options.progress_callback,
                        write_options.is_cancelled,
                        &pre_validate_cancelled)) {
                if (pre_validate_cancelled) {
                    if (out_cancelled != nullptr) {
                        *out_cancelled = true;
                    }
                    return fail_code("cancelled", "Scene Bundle export cancelled before publication.");
                }
                return fail_code("io_error",
                                 "Refusing to overwrite non-bundle or modified directory '" + output_dir +
                                         "': " + existing_reason + ".");
            }
            pre_stage_kind = PreStageTargetKind::ExistingVerifiedBundle;
        }
    }

    // Collect all payload files deterministically in sorted relpath order.
    std::map<std::string, std::string> payload_files;

    const std::string descriptor_text = ToJson(extracted.descriptor).dump(2) + "\n";
    const std::string descriptor_sha = Sha256Hex(descriptor_text);
    payload_files["scene_descriptor.v1.json"] = descriptor_text;

    for (const auto& [relpath, bytes] : extracted.staged_asset_payloads) {
        if (!IsSafeBundleRelativePath(relpath)) {
            if (out_error) {
                *out_error = "Refusing to write unsafe staged asset relative path '" + relpath + "'.";
            }
            return false;
        }
        payload_files[relpath] = bytes;
    }

    std::string xml_relpath;
    std::string xml_sha;
    if (extracted.mujoco_artifact.has_value() && extracted.descriptor.compiled_physics_artifact.has_value()) {
        xml_relpath = extracted.descriptor.compiled_physics_artifact->xml_relpath;
        if (!IsSafeBundleRelativePath(xml_relpath)) {
            if (out_error) {
                *out_error = "Refusing to write unsafe compiled artifact relative path '" + xml_relpath + "'.";
            }
            return false;
        }
        xml_sha = Sha256Hex(extracted.mujoco_artifact->content);
        if (xml_sha != extracted.descriptor.compiled_physics_artifact->xml_sha256) {
            if (out_error) {
                *out_error = "Internal digest mismatch on compiled_model.xml before write.";
            }
            return false;
        }
        payload_files[xml_relpath] = extracted.mujoco_artifact->content;
    }

    // Build manifest.json listing every payload file (sorted by relpath).
    Json files_json = Json::array();
    std::map<std::string, std::string> sha256_inventory;
    for (const auto& [relpath, bytes] : payload_files) {
        const std::string sha = Sha256Hex(bytes);
        sha256_inventory[relpath] = sha;
        files_json.push_back(Json{
                {"bytes", static_cast<std::uint64_t>(bytes.size())},
                {"relpath", relpath},
                {"sha256", sha},
        });
    }

    Json manifest_doc = {
            {"allow_f32_preview", extracted.descriptor.provenance.allow_f32_preview},
            {"build_real_precision", extracted.descriptor.provenance.build_real_precision},
            {"compiled_mujoco_xml_relpath", xml_relpath},
            {"compiled_mujoco_xml_sha256", xml_sha},
            {"descriptor_relpath", "scene_descriptor.v1.json"},
            {"descriptor_sha256", descriptor_sha},
            {"files", std::move(files_json)},
            {"gobot_commit", extracted.descriptor.provenance.gobot_commit},
            {"gobot_version", extracted.descriptor.provenance.gobot_version},
            {"schema_version", kReadOnlySceneDescriptorSchemaVersion},
            {"source_scene_path", extracted.descriptor.provenance.source_scene_path},
    };
    if (!extracted.descriptor.provenance.required_features.empty()) {
        std::vector<std::string> sorted_features = extracted.descriptor.provenance.required_features;
        std::sort(sorted_features.begin(), sorted_features.end());
        sorted_features.erase(std::unique(sorted_features.begin(), sorted_features.end()), sorted_features.end());
        manifest_doc["required_features"] = std::move(sorted_features);
    }
    const std::string manifest_text = manifest_doc.dump(2) + "\n";
    sha256_inventory["manifest.json"] = Sha256Hex(manifest_text);

    // Build standard sha256sum-compatible manifest.sha256 covering all bundle files including manifest.json.
    std::ostringstream sha_file;
    for (const auto& [relpath, sha] : sha256_inventory) {
        sha_file << sha << "  " << relpath << "\n";
    }
    const std::string manifest_sha_text = sha_file.str();

    // Create parent directory and stage the complete bundle inside a unique sibling temporary directory.
    const std::filesystem::path parent_dir = abs_out.parent_path();
    std::filesystem::create_directories(parent_dir, ec);
    if (ec) {
        if (out_error) {
            *out_error = "Failed to create bundle parent directory '" + parent_dir.string() + "': " + ec.message();
        }
        return false;
    }

    std::filesystem::path stage_dir;
    bool stage_created = false;
    for (int attempt = 0; attempt < 32; ++attempt) {
        const std::filesystem::path candidate = parent_dir / MakeUniqueSiblingTag("gobot_bundle_stage");
        std::error_code mk_ec;
        if (std::filesystem::create_directory(candidate, mk_ec)) {
            stage_dir = candidate;
            stage_created = true;
            break;
        }
    }
    if (!stage_created) {
        if (out_error) {
            *out_error = "Failed to create temporary bundle staging directory under '" + parent_dir.string() + "'.";
        }
        return false;
    }

    struct StagingDirGuard {
        std::filesystem::path dir;
        bool active{true};
        ~StagingDirGuard() {
            if (active && !dir.empty()) {
                std::error_code cleanup_ec;
                std::filesystem::remove_all(dir, cleanup_ec);
            }
        }
    } stage_guard{stage_dir, true};

    if (check_cancelled()) {
        return false;
    }

    // Write every file cleanly into the isolated staging directory.
    const std::uint64_t total_stage_files = static_cast<std::uint64_t>(payload_files.size() + 2);
    std::uint64_t staged_files_done = 0;
    for (const auto& [relpath, bytes] : payload_files) {
        if (check_cancelled()) {
            return false;
        }
        report_progress("staging_bundle", staged_files_done, total_stage_files, relpath);
        if (!WriteTextFileStrict(stage_dir / relpath, bytes, out_error)) {
            return false;
        }
        ++staged_files_done;
    }
    if (check_cancelled()) {
        return false;
    }
    report_progress("staging_bundle", staged_files_done, total_stage_files, "manifest.json");
    if (!WriteTextFileStrict(stage_dir / "manifest.json", manifest_text, out_error)) {
        return false;
    }
    ++staged_files_done;
    if (check_cancelled()) {
        return false;
    }
    report_progress("staging_bundle", staged_files_done, total_stage_files, "manifest.sha256");
    if (!WriteTextFileStrict(stage_dir / "manifest.sha256", manifest_sha_text, out_error)) {
        return false;
    }
    ++staged_files_done;
    report_progress("staging_bundle", staged_files_done, total_stage_files, output_dir);

    // Verify all staged files back from disk (SHA-256 + manifest.sha256 exact match) before touching target.
    {
        if (check_cancelled()) {
            return false;
        }
        std::string disk_manifest_sha;
        {
            std::ifstream ifs(stage_dir / "manifest.sha256", std::ios::binary);
            if (!ifs.is_open()) {
                if (out_error) *out_error = "Failed to re-open staged manifest.sha256 for verification.";
                return false;
            }
            std::ostringstream oss;
            oss << ifs.rdbuf();
            disk_manifest_sha = oss.str();
        }
        if (disk_manifest_sha != manifest_sha_text) {
            if (out_error) *out_error = "Staged manifest.sha256 verification mismatch.";
            return false;
        }
        const std::uint64_t total_verify_files = static_cast<std::uint64_t>(sha256_inventory.size());
        std::uint64_t verified_files_done = 0;
        for (const auto& [relpath, expected_sha] : sha256_inventory) {
            if (check_cancelled()) {
                return false;
            }
            report_progress("verifying_staged", verified_files_done, total_verify_files, relpath);
            std::string actual_sha;
            std::string hash_err;
            if (!Sha256FileHex(stage_dir / relpath, &actual_sha, &hash_err)) {
                if (out_error) *out_error = "Staged bundle verification failed: " + hash_err;
                return false;
            }
            if (actual_sha != expected_sha) {
                if (out_error) {
                    *out_error = "Staged bundle SHA-256 verification mismatch for '" + relpath + "'.";
                }
                return false;
            }
            ++verified_files_done;
        }
        report_progress("verifying_staged", verified_files_done, total_verify_files, output_dir);
    }

    {
        WriteBundleStageHook pre_publish_hook;
        {
            std::lock_guard<std::mutex> lock(g_write_bundle_pre_publish_hook_mutex);
            pre_publish_hook = g_write_bundle_pre_publish_hook;
        }
        if (pre_publish_hook) {
            pre_publish_hook(stage_dir.string(), abs_out.string());
        }
    }

    // Final cancellation check BEFORE entering the non-cancellable atomic publish critical section.
    if (check_cancelled()) {
        return false;
    }

    struct PublishPhaseGuard {
        const std::function<void(bool)>& callback;
        explicit PublishPhaseGuard(const std::function<void(bool)>& cb) : callback(cb) {
            if (callback) {
                callback(true);
            }
        }
        ~PublishPhaseGuard() {
            if (callback) {
                callback(false);
            }
        }
    } publish_guard{write_options.on_publish_phase_changed};
    report_progress("publishing_bundle", 0, 1, output_dir);

    {
        WriteBundleInPublishHook in_publish_hook;
        {
            std::lock_guard<std::mutex> lock(g_write_bundle_in_publish_hook_mutex);
            in_publish_hook = g_write_bundle_in_publish_hook;
        }
        if (in_publish_hook) {
            in_publish_hook(abs_out.string());
        }
    }

    auto allocate_backup_dir = [&]() -> std::filesystem::path {
        for (int attempt = 0; attempt < 32; ++attempt) {
            const std::filesystem::path candidate = parent_dir / MakeUniqueSiblingTag("gobot_bundle_backup");
            std::error_code probe_ec;
            if (std::filesystem::symlink_status(candidate, probe_ec).type() ==
                std::filesystem::file_type::not_found) {
                return candidate;
            }
        }
        return {};
    };

    auto rollback_backup = [&](const std::filesystem::path& backup_dir,
                               const std::string& conflict_message,
                               const char* code = "io_error") -> bool {
        if (out_error_code != nullptr) {
            *out_error_code = code;
        }
        std::error_code rollback_ec;
        std::filesystem::rename(backup_dir, abs_out, rollback_ec);
        if (out_error) {
            if (rollback_ec) {
                *out_error = conflict_message + " (rollback to '" + abs_out.string() +
                             "' failed: " + rollback_ec.message() + "; preserved original data at '" +
                             backup_dir.string() + "')";
            } else {
                *out_error = conflict_message;
            }
        }
        return false;
    };

    // Safely publish verified staging directory into abs_out without any TOCTOU window that could
    // recursively delete concurrently added or modified user files.
    if (pre_stage_kind == PreStageTargetKind::NotFound) {
        std::error_code probe_ec;
        const auto current_st = std::filesystem::symlink_status(abs_out, probe_ec);
        if (current_st.type() != std::filesystem::file_type::not_found) {
            return fail_code(
                    concurrent_change_code,
                    "Bundle output path '" + output_dir +
                            "' was created concurrently during export; refusing to overwrite existing contents.");
        }
        std::filesystem::rename(stage_dir, abs_out, ec);
        if (ec) {
            return fail_code("io_error",
                             "Failed to publish staged bundle to '" + output_dir + "': " + ec.message());
        }
        stage_guard.active = false;
    } else if (pre_stage_kind == PreStageTargetKind::ExistingEmptyDir) {
        const std::filesystem::path backup_dir = allocate_backup_dir();
        if (backup_dir.empty()) {
            return fail_code("io_error", "Failed to allocate backup path for safe bundle replacement.");
        }

        std::filesystem::rename(abs_out, backup_dir, ec);
        if (ec) {
            std::error_code probe_ec;
            const bool now_missing =
                    (std::filesystem::symlink_status(abs_out, probe_ec).type() ==
                     std::filesystem::file_type::not_found);
            return fail_code(
                    now_missing ? concurrent_change_code : "io_error",
                    "Failed to move existing empty output directory aside for replacement: " + ec.message());
        }

        // Verify the moved directory is still a directory and strictly empty, then remove it using
        // ONLY non-recursive empty-directory removal (rmdir / RemoveDirectoryW). NEVER remove_all.
        std::error_code st_ec;
        const auto backup_st = std::filesystem::symlink_status(backup_dir, st_ec);
        if (st_ec || backup_st.type() != std::filesystem::file_type::directory) {
            return rollback_backup(
                    backup_dir,
                    "Bundle output path '" + output_dir +
                            "' changed concurrently during export and is no longer a directory; preserved existing entry.",
                    concurrent_change_code);
        }
        std::error_code it_ec;
        const auto backup_it = std::filesystem::directory_iterator(backup_dir, it_ec);
        if (it_ec || backup_it != std::filesystem::directory_iterator()) {
            return rollback_backup(
                    backup_dir,
                    "Bundle output directory '" + output_dir +
                            "' was modified concurrently during export (no longer empty); preserved existing contents.",
                    concurrent_change_code);
        }
        std::error_code rm_ec;
        if (!RemoveEmptyDirectoryOnly(backup_dir, rm_ec)) {
            return rollback_backup(
                    backup_dir,
                    "Bundle output directory '" + output_dir +
                            "' could not be removed as an empty directory during export (" + rm_ec.message() +
                            "); preserved existing contents.",
                    concurrent_change_code);
        }

        // backup_dir is proven empty and removed; verify nothing concurrently appeared at abs_out.
        std::error_code probe_ec;
        const auto current_st = std::filesystem::symlink_status(abs_out, probe_ec);
        if (current_st.type() != std::filesystem::file_type::not_found) {
            return fail_code(
                    concurrent_change_code,
                    "Bundle output path '" + output_dir +
                            "' was recreated concurrently during export; preserved existing contents.");
        }

        std::filesystem::rename(stage_dir, abs_out, ec);
        if (ec) {
            std::error_code restore_ec;
            std::filesystem::create_directory(abs_out, restore_ec);
            return fail_code("io_error",
                             "Failed to publish staged bundle to '" + output_dir + "': " + ec.message());
        }
        stage_guard.active = false;
    } else {
        // PreStageTargetKind::ExistingVerifiedBundle (overwrite_existing == true):
        // Move aside first, then re-verify backup_dir against the exact pre-staging bundle snapshot
        // (which is already bound to expected_target_snapshot when provided) before publishing.
        const std::filesystem::path backup_dir = allocate_backup_dir();
        if (backup_dir.empty()) {
            return fail_code("io_error", "Failed to allocate backup path for safe bundle replacement.");
        }

        std::filesystem::rename(abs_out, backup_dir, ec);
        if (ec) {
            std::error_code probe_ec;
            const bool now_missing =
                    (std::filesystem::symlink_status(abs_out, probe_ec).type() ==
                     std::filesystem::file_type::not_found);
            return fail_code(
                    now_missing ? concurrent_change_code : "io_error",
                    "Failed to move existing bundle directory aside for replacement: " + ec.message());
        }

        std::error_code st_ec;
        const auto backup_st = std::filesystem::symlink_status(backup_dir, st_ec);
        if (st_ec || backup_st.type() != std::filesystem::file_type::directory) {
            return rollback_backup(
                    backup_dir,
                    "Bundle output path '" + output_dir +
                            "' changed concurrently during export and is no longer a directory; preserved existing entry.",
                    concurrent_change_code);
        }

        ExistingBundleSnapshot post_move_snapshot;
        std::string post_reason;
        if (!ValidateExistingGobotBundleDirectory(backup_dir, &post_move_snapshot, &post_reason)) {
            return rollback_backup(
                    backup_dir,
                    "Bundle output directory '" + output_dir +
                            "' was modified concurrently during export (" + post_reason +
                            "); preserved existing contents.",
                    concurrent_change_code);
        }
        if (post_move_snapshot != pre_stage_bundle_snapshot) {
            return rollback_backup(
                    backup_dir,
                    "Bundle output directory '" + output_dir +
                            "' changed concurrently during export (manifest/content mismatch); preserved existing contents.",
                    concurrent_change_code);
        }

        std::error_code probe_ec;
        const auto current_st = std::filesystem::symlink_status(abs_out, probe_ec);
        if (current_st.type() != std::filesystem::file_type::not_found) {
            return rollback_backup(
                    backup_dir,
                    "Bundle output path '" + output_dir +
                            "' was recreated concurrently during export; preserved existing contents.",
                    concurrent_change_code);
        }

        std::filesystem::rename(stage_dir, abs_out, ec);
        if (ec) {
            return rollback_backup(
                    backup_dir,
                    "Failed to publish staged bundle to '" + output_dir + "': " + ec.message(),
                    "io_error");
        }

        stage_guard.active = false;
        // Remove ONLY the verified tracked files and empty tracked directories (never remove_all).
        RemoveVerifiedBundleBackupOnly(backup_dir, pre_stage_bundle_snapshot);
    }

    report_progress("publishing_bundle", 1, 1, output_dir);
    if (out_error != nullptr) {
        out_error->clear();
    }
    if (out_error_code != nullptr) {
        *out_error_code = "ok";
    }
    return true;
}

void ReadOnlySceneExtractor::SetWriteBundlePrePublishHookForTesting(WriteBundleStageHook hook) {
    std::lock_guard<std::mutex> lock(g_write_bundle_pre_publish_hook_mutex);
    g_write_bundle_pre_publish_hook = std::move(hook);
}

void ReadOnlySceneExtractor::SetWriteBundleInPublishHookForTesting(WriteBundleInPublishHook hook) {
    std::lock_guard<std::mutex> lock(g_write_bundle_in_publish_hook_mutex);
    g_write_bundle_in_publish_hook = std::move(hook);
}

} // namespace gobot
