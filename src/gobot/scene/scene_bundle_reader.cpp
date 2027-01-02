/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/scene_bundle_reader.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <Eigen/Geometry>

#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "gobot/physics/physics_server.hpp"

namespace gobot {
namespace {

std::mutex g_post_verify_hook_mutex;
SceneBundleReader::PostVerifyHook g_post_verify_hook;

bool IsValidSha256Hex(std::string_view s) {
    if (s.size() != 64) {
        return false;
    }
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) {
            return false;
        }
    }
    return true;
}

bool IsSafeBundleRelativePath(const std::string& rel) {
    if (rel.empty() || rel.front() == '/' || rel.front() == '\\') {
        return false;
    }
    if (rel.find('\0') != std::string::npos || rel.find('\\') != std::string::npos) {
        return false;
    }
    const std::filesystem::path p(rel);
    if (p.is_absolute()) {
        return false;
    }
    for (const auto& part : p) {
        const std::string s = part.string();
        if (s.empty() || s == "." || s == "..") {
            return false;
        }
    }
    return true;
}

// Reads a regular file once without following symlinks on POSIX (O_NOFOLLOW + fstat S_ISREG).
bool ReadRegularFileSinglePass(const std::filesystem::path& path,
                               std::string* out_bytes,
                               std::string* out_error) {
    if (out_bytes == nullptr) {
        if (out_error) *out_error = "Output buffer pointer must not be null.";
        return false;
    }
    out_bytes->clear();

#ifndef _WIN32
    int open_flags = O_RDONLY | O_NOFOLLOW;
#ifdef O_CLOEXEC
    open_flags |= O_CLOEXEC;
#endif
    const int fd = ::open(path.c_str(), open_flags);
    if (fd < 0) {
        if (out_error) {
            *out_error = "Failed to open regular bundle file '" + path.filename().string() +
                         "': " + std::strerror(errno);
        }
        return false;
    }
    struct FdGuard {
        int fd{-1};
        ~FdGuard() {
            if (fd >= 0) {
                ::close(fd);
            }
        }
    } guard{fd};

    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        if (out_error) {
            *out_error = "Failed to stat bundle file '" + path.filename().string() +
                         "': " + std::strerror(errno);
        }
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        if (out_error) {
            *out_error = "Bundle entry '" + path.filename().string() + "' is not a regular file.";
        }
        return false;
    }
    if (st.st_size > 0) {
        out_bytes->reserve(static_cast<std::size_t>(st.st_size));
    }
    char buf[16384];
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n > 0) {
            out_bytes->append(buf, static_cast<std::size_t>(n));
        } else if (n == 0) {
            break;
        } else if (errno == EINTR) {
            continue;
        } else {
            if (out_error) {
                *out_error = "I/O error reading bundle file '" + path.filename().string() +
                             "': " + std::strerror(errno);
            }
            return false;
        }
    }
    return true;
#else
    std::error_code ec;
    const auto st = std::filesystem::symlink_status(path, ec);
    if (ec || st.type() != std::filesystem::file_type::regular) {
        if (out_error) {
            *out_error = "Bundle entry '" + path.filename().string() + "' is missing or not a regular file.";
        }
        return false;
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        if (out_error) *out_error = "Failed to open bundle file '" + path.filename().string() + "'.";
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (ifs.bad()) {
        if (out_error) *out_error = "I/O error reading bundle file '" + path.filename().string() + "'.";
        return false;
    }
    *out_bytes = oss.str();
    return true;
#endif
}

bool ValidateStagedMeshJsonBytes(const std::string& relpath,
                                 const std::string& bytes,
                                 std::uint64_t expected_vertex_count,
                                 std::uint64_t expected_index_count,
                                 std::string* out_error) {
    Json mesh_doc;
    try {
        mesh_doc = Json::parse(bytes);
    } catch (const std::exception& e) {
        if (out_error) {
            *out_error = "Staged mesh asset '" + relpath + "' is not valid JSON: " + e.what();
        }
        return false;
    }
    if (!mesh_doc.is_object() ||
        !mesh_doc.contains("schema_version") || !mesh_doc["schema_version"].is_number_unsigned() ||
        mesh_doc["schema_version"].get<std::uint32_t>() != 1u ||
        !mesh_doc.contains("vertices_m") || !mesh_doc["vertices_m"].is_array() ||
        !mesh_doc.contains("indices") || !mesh_doc["indices"].is_array()) {
        if (out_error) {
            *out_error = "Staged mesh asset '" + relpath + "' does not match mesh v1 schema.";
        }
        return false;
    }
    const auto& verts = mesh_doc["vertices_m"];
    const auto& inds = mesh_doc["indices"];
    if (verts.empty() || inds.empty() || (inds.size() % 3u) != 0u) {
        if (out_error) {
            *out_error = "Staged mesh asset '" + relpath + "' has empty vertices or non-triangle indices.";
        }
        return false;
    }
    if (expected_vertex_count > 0 && verts.size() != expected_vertex_count) {
        if (out_error) {
            *out_error = "Staged mesh asset '" + relpath + "' vertex_count disagrees with descriptor.";
        }
        return false;
    }
    if (expected_index_count > 0 && inds.size() != expected_index_count) {
        if (out_error) {
            *out_error = "Staged mesh asset '" + relpath + "' index_count disagrees with descriptor.";
        }
        return false;
    }
    for (std::size_t i = 0; i < verts.size(); ++i) {
        const Json& v = verts[i];
        if (!v.is_array() || v.size() != 3 ||
            !v[0].is_number() || !v[1].is_number() || !v[2].is_number() ||
            !std::isfinite(v[0].get<double>()) ||
            !std::isfinite(v[1].get<double>()) ||
            !std::isfinite(v[2].get<double>())) {
            if (out_error) {
                *out_error = "Staged mesh asset '" + relpath + "' contains invalid or non-finite vertex.";
            }
            return false;
        }
    }
    for (std::size_t i = 0; i < inds.size(); ++i) {
        if (!inds[i].is_number_unsigned() || inds[i].get<std::uint64_t>() >= verts.size()) {
            if (out_error) {
                *out_error = "Staged mesh asset '" + relpath + "' contains out-of-range triangle index.";
            }
            return false;
        }
    }
    return true;
}

SceneBundleLoadErrorCode MapPhysicsVerificationError(std::string_view code) {
    if (code == "backend_unavailable") {
        return SceneBundleLoadErrorCode::BackendUnavailable;
    }
    if (code == "model_load_failed") {
        return SceneBundleLoadErrorCode::PhysicsModelLoadFailed;
    }
    if (code == "model_descriptor_mismatch") {
        return SceneBundleLoadErrorCode::ModelDescriptorMismatch;
    }
    if (code == "initial_state_mismatch") {
        return SceneBundleLoadErrorCode::InitialStateMismatch;
    }
    return SceneBundleLoadErrorCode::ValidationError;
}

} // namespace

const char* ToString(SceneBundleLoadErrorCode code) noexcept {
    switch (code) {
        case SceneBundleLoadErrorCode::Ok: return "ok";
        case SceneBundleLoadErrorCode::InvalidArgument: return "invalid_argument";
        case SceneBundleLoadErrorCode::MissingDirectoryOrFile: return "missing_directory_or_file";
        case SceneBundleLoadErrorCode::IntegrityMismatch: return "integrity_mismatch";
        case SceneBundleLoadErrorCode::UnsupportedSchemaVersion: return "unsupported_schema_version";
        case SceneBundleLoadErrorCode::JsonParseError: return "json_parse_error";
        case SceneBundleLoadErrorCode::ValidationError: return "validation_error";
        case SceneBundleLoadErrorCode::PrecisionMismatch: return "precision_mismatch";
        case SceneBundleLoadErrorCode::MissingCompiledPhysicsArtifact: return "missing_compiled_physics_artifact";
        case SceneBundleLoadErrorCode::BackendUnavailable: return "backend_unavailable";
        case SceneBundleLoadErrorCode::PhysicsModelLoadFailed: return "physics_model_load_failed";
        case SceneBundleLoadErrorCode::ModelDescriptorMismatch: return "model_descriptor_mismatch";
        case SceneBundleLoadErrorCode::InitialStateMismatch: return "initial_state_mismatch";
        case SceneBundleLoadErrorCode::Cancelled: return "cancelled";
    }
    return "unknown";
}

bool SceneBundleReader::BuildPhysicsBundleContract(
        const VerifiedSceneBundle& bundle,
        double keyframe_tolerance,
        PhysicsBundleContract* out_contract,
        std::string* out_error) {
    if (out_error != nullptr) {
        out_error->clear();
    }
    if (out_contract == nullptr) {
        if (out_error) *out_error = "Output PhysicsBundleContract pointer must not be null.";
        return false;
    }
    if (!bundle.HasCompiledPhysicsArtifact() || !bundle.descriptor.compiled_physics_artifact.has_value()) {
        if (out_error) *out_error = "Verified bundle does not contain a compiled physics XML artifact.";
        return false;
    }

    const ReadOnlySceneDescriptor& d = bundle.descriptor;
    const CompiledPhysicsArtifactDescriptor& art = *d.compiled_physics_artifact;

    PhysicsBundleContract c;
    c.compiled_xml_bytes = bundle.compiled_mujoco_xml_bytes;
    c.virtual_xml_name = std::filesystem::path(bundle.compiled_mujoco_xml_relpath).filename().string();
    if (c.virtual_xml_name.empty()) {
        c.virtual_xml_name = "compiled_model.xml";
    }

    c.nq = static_cast<std::size_t>(art.nq);
    c.nv = static_cast<std::size_t>(art.nv);
    c.nu = static_cast<std::size_t>(art.nu);
    c.nbody = static_cast<std::size_t>(art.nbody);
    c.njoint = static_cast<std::size_t>(art.njoint);
    c.ngeom = static_cast<std::size_t>(art.ngeom);
    c.nsensor = static_cast<std::size_t>(art.nsensor);
    c.nhfield = static_cast<std::size_t>(art.nhfield);
    c.dynamic_weld_slot_count = static_cast<std::size_t>(art.dynamic_weld_slot_count);
    c.dynamic_connect_slot_count = static_cast<std::size_t>(art.dynamic_connect_slot_count);

    c.fixed_time_step_s = d.physics_settings.fixed_time_step_s;
    c.gravity_mps2 = d.physics_settings.gravity_mps2;
    c.disable_gravity = d.physics_settings.disable_gravity;
    c.solver = d.physics_settings.solver;
    c.integrator = d.physics_settings.integrator;
    c.cone = d.physics_settings.cone;
    c.jacobian = d.physics_settings.jacobian;
    c.solver_iterations = d.physics_settings.iterations;
    c.line_search_iterations = d.physics_settings.line_search_iterations;
    c.no_slip_iterations = d.physics_settings.no_slip_iterations;
    c.convex_collision_iterations = d.physics_settings.convex_collision_iterations;
    c.solver_tolerance = d.physics_settings.tolerance;
    c.line_search_tolerance = d.physics_settings.line_search_tolerance;
    c.no_slip_tolerance = d.physics_settings.no_slip_tolerance;
    c.convex_collision_tolerance = d.physics_settings.convex_collision_tolerance;
    c.impedance_ratio = d.physics_settings.impedance_ratio;
    c.enable_multiccd = d.physics_settings.enable_multiccd;
    c.disable_nativeccd = d.physics_settings.disable_nativeccd;
    c.enable_sleep = d.physics_settings.enable_sleep;
    c.enable_contact_override = d.physics_settings.enable_contact_override;
    c.content_digest = art.content_digest;

    const double auto_tol = bundle.preview_f32 ? 1.0e-5 : 1.0e-12;
    c.numeric_tolerance = auto_tol;
    c.keyframe_tolerance = (std::isfinite(keyframe_tolerance) && keyframe_tolerance > 0.0)
                                   ? keyframe_tolerance
                                   : auto_tol;

    // Cross-index compiled artifact robot prefixes against descriptor robots.
    if (art.robots.size() != d.robots.size()) {
        if (out_error) {
            *out_error = "Compiled physics artifact robot count (" + std::to_string(art.robots.size()) +
                         ") disagrees with descriptor robots (" + std::to_string(d.robots.size()) + ").";
        }
        return false;
    }

    std::unordered_map<std::string, std::string> robot_prefix_by_name;
    for (const PhysicsArtifactRobotTopology& rt : art.robots) {
        if (!robot_prefix_by_name.emplace(rt.name, rt.runtime_prefix).second) {
            if (out_error) {
                *out_error = "Compiled physics artifact contains duplicate robot topology '" + rt.name + "'.";
            }
            return false;
        }
    }

    std::unordered_map<std::string, const RobotDescriptor*> robot_by_name;
    std::unordered_map<std::string, const LinkDescriptor*> link_by_scoped_name;
    std::unordered_map<std::string, const JointDescriptor*> joint_by_scoped_name;
    c.robots.reserve(d.robots.size());
    for (const RobotDescriptor& r : d.robots) {
        const auto pit = robot_prefix_by_name.find(r.identity.name);
        if (pit == robot_prefix_by_name.end()) {
            if (out_error) {
                *out_error = "Descriptor robot '" + r.identity.name +
                             "' is missing from compiled_physics_artifact.robots.";
            }
            return false;
        }
        if (!robot_by_name.emplace(r.identity.name, &r).second) {
            if (out_error) {
                *out_error = "Descriptor contains duplicate robot '" + r.identity.name + "'.";
            }
            return false;
        }
        PhysicsBundleRobotContract rc;
        rc.name = r.identity.name;
        rc.runtime_prefix = pit->second;
        rc.standalone_rigid_body = r.standalone_rigid_body;

        std::unordered_map<std::string, const LinkDescriptor*> robot_links_by_name;
        for (const LinkDescriptor& l : r.links) {
            link_by_scoped_name.emplace(r.identity.name + "::" + l.identity.name, &l);
            robot_links_by_name.emplace(l.identity.name, &l);
        }
        std::unordered_map<std::string, std::vector<const JointDescriptor*>> parent_joints_by_child;
        for (const JointDescriptor& j : r.joints) {
            joint_by_scoped_name.emplace(r.identity.name + "::" + j.identity.name, &j);
            parent_joints_by_child[j.child_link].push_back(&j);
        }

        for (const LinkDescriptor& l : r.links) {
            if (l.role == "virtual_root") {
                continue;
            }
            rc.physical_link_names.push_back(l.identity.name);

            std::string expected_parent_link;
            const LinkDescriptor* parent_link_ptr = nullptr;
            if (!r.standalone_rigid_body) {
                const auto pjit = parent_joints_by_child.find(l.identity.name);
                if (pjit != parent_joints_by_child.end() && !pjit->second.empty()) {
                    const std::string& resolved_parent = pjit->second.front()->parent_link;
                    for (std::size_t idx = 1; idx < pjit->second.size(); ++idx) {
                        if (pjit->second[idx]->parent_link != resolved_parent) {
                            if (out_error) {
                                *out_error = "Physical link '" + r.identity.name + "::" + l.identity.name +
                                             "' has conflicting parent_link entries across parent joints.";
                            }
                            return false;
                        }
                    }
                    if (!resolved_parent.empty()) {
                        const auto pl_it = robot_links_by_name.find(resolved_parent);
                        if (pl_it == robot_links_by_name.end() || pl_it->second == nullptr) {
                            if (out_error) {
                                *out_error = "Physical link '" + r.identity.name + "::" + l.identity.name +
                                             "' references unknown parent_link '" + resolved_parent + "'.";
                            }
                            return false;
                        }
                        if (pl_it->second->role == "physical") {
                            expected_parent_link = resolved_parent;
                            parent_link_ptr = pl_it->second;
                        }
                    }
                }
            }

            // Compute expected local pose in parent body frame mirroring MuJoCoSceneCompiler::AddAuthoredRobotToSpec:
            //   T_local = T_parent_world^{-1} * T_link_world
            const Eigen::Quaterniond q_link(
                    l.world_pose.quaternion_wxyz[0], l.world_pose.quaternion_wxyz[1],
                    l.world_pose.quaternion_wxyz[2], l.world_pose.quaternion_wxyz[3]);
            const Eigen::Vector3d p_link(
                    l.world_pose.position_m[0], l.world_pose.position_m[1], l.world_pose.position_m[2]);
            if (!q_link.coeffs().allFinite() || q_link.norm() <= 1.0e-8 || !p_link.allFinite()) {
                if (out_error) {
                    *out_error = "Physical link '" + r.identity.name + "::" + l.identity.name +
                                 "' has invalid world_pose.";
                }
                return false;
            }
            Eigen::Quaterniond q_local = q_link.normalized();
            Eigen::Vector3d p_local = p_link;
            if (parent_link_ptr != nullptr) {
                const Eigen::Quaterniond q_parent(
                        parent_link_ptr->world_pose.quaternion_wxyz[0],
                        parent_link_ptr->world_pose.quaternion_wxyz[1],
                        parent_link_ptr->world_pose.quaternion_wxyz[2],
                        parent_link_ptr->world_pose.quaternion_wxyz[3]);
                const Eigen::Vector3d p_parent(
                        parent_link_ptr->world_pose.position_m[0],
                        parent_link_ptr->world_pose.position_m[1],
                        parent_link_ptr->world_pose.position_m[2]);
                if (!q_parent.coeffs().allFinite() || q_parent.norm() <= 1.0e-8 || !p_parent.allFinite()) {
                    if (out_error) {
                        *out_error = "Parent link '" + r.identity.name + "::" + expected_parent_link +
                                     "' has invalid world_pose.";
                    }
                    return false;
                }
                const Eigen::Quaterniond q_parent_unit = q_parent.normalized();
                p_local = q_parent_unit.conjugate() * (p_link - p_parent);
                q_local = (q_parent_unit.conjugate() * q_local).normalized();
            }
            if (q_local.w() < 0.0 ||
                (q_local.w() == 0.0 && (q_local.x() < 0.0 ||
                    (q_local.x() == 0.0 && (q_local.y() < 0.0 || (q_local.y() == 0.0 && q_local.z() < 0.0)))))) {
                q_local.coeffs() = -q_local.coeffs();
            }

            PhysicsBundlePhysicalLinkContract plc;
            plc.link_name = l.identity.name;
            plc.runtime_body_name = pit->second + l.identity.name;
            plc.expected_parent_link_name = expected_parent_link;
            plc.expected_parent_runtime_body_name =
                    expected_parent_link.empty() ? std::string{} : (pit->second + expected_parent_link);
            plc.expected_local_pos_m = {p_local.x(), p_local.y(), p_local.z()};
            plc.expected_local_quat_wxyz = {q_local.w(), q_local.x(), q_local.y(), q_local.z()};
            rc.physical_links.push_back(std::move(plc));
        }
        for (const AttachmentPadDescriptor& pad : r.attachment_pads) {
            if (!pad.host_link_name.empty()) {
                rc.attachment_pad_host_links.push_back(pad.host_link_name);
            }
        }
        c.robots.push_back(std::move(rc));
    }

    std::unordered_set<std::string> seen_fb_keys;
    c.floating_bases.reserve(d.initial_state.floating_bases.size());
    for (const InitialFloatingBaseStateDescriptor& fb : d.initial_state.floating_bases) {
        const auto pit = robot_prefix_by_name.find(fb.robot_name);
        const auto rit = robot_by_name.find(fb.robot_name);
        if (pit == robot_prefix_by_name.end() || rit == robot_by_name.end() || rit->second == nullptr) {
            if (out_error) {
                *out_error = "initial_state.floating_bases references unknown robot '" + fb.robot_name + "'.";
            }
            return false;
        }
        const std::string fb_key = fb.robot_name + "::" + fb.joint_name;
        if (!seen_fb_keys.insert(fb_key).second) {
            if (out_error) {
                *out_error = "Duplicate initial_state.floating_bases entry '" + fb_key + "'.";
            }
            return false;
        }
        const RobotDescriptor& rd = *rit->second;
        const std::string expected_runtime_joint = pit->second + fb.joint_name;
        if (fb.runtime_joint_name != expected_runtime_joint) {
            if (out_error) {
                *out_error = "Floating base '" + fb_key + "' runtime_joint_name '" + fb.runtime_joint_name +
                             "' disagrees with expected '" + expected_runtime_joint + "'.";
            }
            return false;
        }
        if (rd.standalone_rigid_body) {
            if (!fb.standalone_rigid_body || fb.joint_name != "free_joint" || rd.links.size() != 1 ||
                fb.link_name != rd.links.front().identity.name ||
                fb.stable_id == 0 || fb.stable_id != rd.links.front().identity.stable_id) {
                if (out_error) {
                    *out_error = "Standalone floating base '" + fb_key + "' disagrees with RigidBody3D identity.";
                }
                return false;
            }
        } else {
            const auto jit = joint_by_scoped_name.find(fb_key);
            if (jit == joint_by_scoped_name.end() || jit->second == nullptr ||
                jit->second->joint_type != "floating" || fb.standalone_rigid_body ||
                fb.link_name != jit->second->child_link ||
                fb.stable_id == 0 || fb.stable_id != jit->second->identity.stable_id) {
                if (out_error) {
                    *out_error = "Floating base '" + fb_key + "' disagrees with floating joint descriptor identity.";
                }
                return false;
            }
        }
        PhysicsBundleFloatingBaseContract fbc;
        fbc.robot_name = fb.robot_name;
        fbc.link_name = fb.link_name;
        fbc.joint_name = fb.joint_name;
        fbc.runtime_joint_name = fb.runtime_joint_name;
        fbc.standalone_rigid_body = fb.standalone_rigid_body;
        fbc.position_m = fb.position_m;
        fbc.quaternion_wxyz = fb.quaternion_wxyz;
        fbc.linear_velocity_world_mps = fb.linear_velocity_world_mps;
        fbc.angular_velocity_world_radps = fb.angular_velocity_world_radps;
        fbc.expected_body_name = pit->second + fb.link_name;
        c.floating_bases.push_back(std::move(fbc));
    }

    std::unordered_set<std::string> seen_joint_keys;
    std::size_t expected_actuator_count = 0;
    c.joints.reserve(d.initial_state.joints.size());
    for (const InitialJointStateDescriptor& ij : d.initial_state.joints) {
        const std::string joint_key = ij.robot_name + "::" + ij.joint_name;
        if (!seen_joint_keys.insert(joint_key).second) {
            if (out_error) {
                *out_error = "Duplicate initial_state.joints entry '" + joint_key + "'.";
            }
            return false;
        }
        const auto pit = robot_prefix_by_name.find(ij.robot_name);
        const auto jit = joint_by_scoped_name.find(joint_key);
        if (pit == robot_prefix_by_name.end() || jit == joint_by_scoped_name.end() || jit->second == nullptr) {
            if (out_error) {
                *out_error = "initial_state.joints references unknown joint '" + joint_key + "'.";
            }
            return false;
        }
        const JointDescriptor& jd = *jit->second;
        const std::string expected_runtime_joint = pit->second + ij.joint_name;
        if (ij.stable_id == 0 || ij.stable_id != jd.identity.stable_id ||
            ij.runtime_joint_name != expected_runtime_joint ||
            ij.joint_type != jd.joint_type ||
            ij.drive_mode != jd.actuator.drive_mode) {
            if (out_error) {
                *out_error = "initial_state.joints entry '" + joint_key +
                             "' disagrees with joint descriptor identity, type, or drive_mode.";
            }
            return false;
        }
        const auto child_it = link_by_scoped_name.find(ij.robot_name + "::" + jd.child_link);
        if (child_it == link_by_scoped_name.end() || child_it->second == nullptr ||
            child_it->second->role != "physical") {
            if (out_error) {
                *out_error = "Scalar joint '" + joint_key + "' has missing or non-physical child_link '" +
                             jd.child_link + "'.";
            }
            return false;
        }
        const LinkDescriptor& child_link = *child_it->second;

        // Mirror MuJoCoSceneCompiler::AddJointToBody exact coordinate-frame transforms:
        //   world_axis = R_joint_world * joint.axis
        //   child_axis = normalize(R_child_world^T * world_axis)
        //   child_pos  = R_child_world^T * (p_joint_world - p_child_world)
        const Eigen::Quaterniond q_joint(
                jd.world_pose.quaternion_wxyz[0], jd.world_pose.quaternion_wxyz[1],
                jd.world_pose.quaternion_wxyz[2], jd.world_pose.quaternion_wxyz[3]);
        const Eigen::Quaterniond q_child(
                child_link.world_pose.quaternion_wxyz[0], child_link.world_pose.quaternion_wxyz[1],
                child_link.world_pose.quaternion_wxyz[2], child_link.world_pose.quaternion_wxyz[3]);
        const Eigen::Vector3d raw_axis(jd.axis[0], jd.axis[1], jd.axis[2]);
        if (!q_joint.coeffs().allFinite() || q_joint.norm() <= 1.0e-8 ||
            !q_child.coeffs().allFinite() || q_child.norm() <= 1.0e-8 ||
            !raw_axis.allFinite() || raw_axis.norm() <= 1.0e-8) {
            if (out_error) {
                *out_error = "Scalar joint '" + joint_key + "' has non-finite pose or zero axis.";
            }
            return false;
        }
        const Eigen::Matrix3d r_joint = q_joint.normalized().toRotationMatrix();
        const Eigen::Matrix3d r_child = q_child.normalized().toRotationMatrix();
        const Eigen::Vector3d child_axis = r_child.transpose() * (r_joint * raw_axis);
        if (!child_axis.allFinite() || child_axis.norm() <= 1.0e-8) {
            if (out_error) {
                *out_error = "Scalar joint '" + joint_key + "' transformed child-frame axis is invalid.";
            }
            return false;
        }
        const Eigen::Vector3d unit_child_axis = child_axis.normalized();
        const Eigen::Vector3d p_joint(
                jd.world_pose.position_m[0], jd.world_pose.position_m[1], jd.world_pose.position_m[2]);
        const Eigen::Vector3d p_child(
                child_link.world_pose.position_m[0], child_link.world_pose.position_m[1],
                child_link.world_pose.position_m[2]);
        const Eigen::Vector3d child_pos = r_child.transpose() * (p_joint - p_child);
        if (!child_pos.allFinite()) {
            if (out_error) {
                *out_error = "Scalar joint '" + joint_key + "' transformed child-frame position is non-finite.";
            }
            return false;
        }

        if (jd.actuator.drive_mode == "position" ||
            jd.actuator.drive_mode == "velocity" ||
            jd.actuator.drive_mode == "effort") {
            ++expected_actuator_count;
        } else if (jd.actuator.drive_mode != "passive") {
            if (out_error) {
                *out_error = "Scalar joint '" + joint_key + "' has unsupported drive_mode '" +
                             jd.actuator.drive_mode + "'.";
            }
            return false;
        }
        if (jd.actuator.affine_enabled) {
            ++expected_actuator_count;
        }

        PhysicsBundleJointContract jc;
        jc.robot_name = ij.robot_name;
        jc.joint_name = ij.joint_name;
        jc.runtime_joint_name = ij.runtime_joint_name;
        jc.joint_type = ij.joint_type;
        jc.drive_mode = jd.actuator.drive_mode;
        jc.expected_axis_in_child_frame = {unit_child_axis.x(), unit_child_axis.y(), unit_child_axis.z()};
        jc.expected_pos_in_child_frame = {child_pos.x(), child_pos.y(), child_pos.z()};
        jc.reference_position = ij.reference_position;
        jc.initial_position = ij.initial_position;
        jc.initial_velocity = ij.initial_velocity;
        jc.has_range_limits = (ij.joint_type == "revolute" || ij.joint_type == "prismatic") &&
                              (jd.limits.upper > jd.limits.lower);
        jc.lower_limit = jd.limits.lower;
        jc.upper_limit = jd.limits.upper;
        jc.has_force_range = jd.actuator.force_upper_limit > jd.actuator.force_lower_limit;
        jc.force_lower_limit = jd.actuator.force_lower_limit;
        jc.force_upper_limit = jd.actuator.force_upper_limit;
        jc.effort_limit = jd.limits.effort;
        jc.damping = jd.dynamics.damping;
        jc.armature = jd.dynamics.armature;
        jc.friction_loss = jd.dynamics.friction_loss;
        jc.child_link_name = jd.child_link;
        jc.expected_child_body_name = pit->second + jd.child_link;
        c.joints.push_back(std::move(jc));
    }

    // Cross-check initial_state.actuators against compiled_physics_artifact.controls and JointDescriptor semantics.
    if (d.initial_state.actuators.size() != art.controls.size() ||
        d.initial_state.actuators.size() != expected_actuator_count) {
        if (out_error) {
            *out_error = "Actuator count mismatch: initial_state.actuators=" +
                         std::to_string(d.initial_state.actuators.size()) +
                         ", compiled_physics_artifact.controls=" + std::to_string(art.controls.size()) +
                         ", expected from joint drive_mode/affine_enabled=" +
                         std::to_string(expected_actuator_count) + ".";
        }
        return false;
    }
    std::unordered_map<std::int32_t, const PhysicsArtifactControlTopology*> ctrl_by_index;
    for (const PhysicsArtifactControlTopology& ct : art.controls) {
        if (!ctrl_by_index.emplace(ct.index, &ct).second) {
            if (out_error) {
                *out_error = "compiled_physics_artifact.controls contains duplicate index " + std::to_string(ct.index) + ".";
            }
            return false;
        }
    }

    std::unordered_set<std::string> seen_actuator_names;
    c.actuators.reserve(d.initial_state.actuators.size());
    for (const InitialActuatorStateDescriptor& act : d.initial_state.actuators) {
        if (!seen_actuator_names.insert(act.actuator_name).second) {
            if (out_error) {
                *out_error = "Duplicate actuator name '" + act.actuator_name + "' in initial_state.actuators.";
            }
            return false;
        }
        const auto cit = ctrl_by_index.find(act.control_index);
        if (cit == ctrl_by_index.end() || cit->second == nullptr) {
            if (out_error) {
                *out_error = "initial_state.actuators control_index " + std::to_string(act.control_index) +
                             " is absent from compiled_physics_artifact.controls.";
            }
            return false;
        }
        const PhysicsArtifactControlTopology& ct = *cit->second;
        if (ct.name != act.actuator_name || ct.robot != act.robot_name || ct.mode != act.mode) {
            if (out_error) {
                *out_error = "initial_state.actuators[" + std::to_string(act.control_index) +
                             "] disagrees with compiled_physics_artifact.controls metadata.";
            }
            return false;
        }
        const auto pit = robot_prefix_by_name.find(act.robot_name);
        if (pit == robot_prefix_by_name.end()) {
            if (out_error) {
                *out_error = "initial_state.actuators references unknown robot '" + act.robot_name + "'.";
            }
            return false;
        }
        const auto jit = joint_by_scoped_name.find(act.robot_name + "::" + act.joint_name);
        if (jit == joint_by_scoped_name.end() || jit->second == nullptr) {
            if (out_error) {
                *out_error = "initial_state.actuators references unknown joint '" + act.robot_name + "::" + act.joint_name + "'.";
            }
            return false;
        }
        const std::string expected_runtime_joint = pit->second + act.joint_name;
        if (ct.joint != expected_runtime_joint) {
            if (out_error) {
                *out_error = "Actuator '" + act.actuator_name + "' runtime joint mismatch: artifact='" +
                             ct.joint + "', descriptor='" + expected_runtime_joint + "'.";
            }
            return false;
        }

        const JointDescriptor& jd = *jit->second;
        if (jd.joint_type != "revolute" && jd.joint_type != "continuous" && jd.joint_type != "prismatic") {
            if (out_error) {
                *out_error = "Actuator '" + act.actuator_name + "' targets non-scalar joint '" +
                             act.robot_name + "::" + act.joint_name + "' (type='" + jd.joint_type + "').";
            }
            return false;
        }

        PhysicsBundleActuatorContract ac;
        ac.control_index = act.control_index;
        ac.actuator_name = act.actuator_name;
        ac.robot_name = act.robot_name;
        ac.joint_name = act.joint_name;
        ac.runtime_joint_name = expected_runtime_joint;
        ac.mode = act.mode;
        ac.initial_ctrl = act.initial_ctrl;
        ac.gear = jd.actuator.gear;
        ac.has_control_range = jd.actuator.control_upper_limit > jd.actuator.control_lower_limit;
        ac.control_lower_limit = jd.actuator.control_lower_limit;
        ac.control_upper_limit = jd.actuator.control_upper_limit;
        ac.has_force_range = jd.actuator.force_upper_limit > jd.actuator.force_lower_limit;
        ac.force_lower_limit = jd.actuator.force_lower_limit;
        ac.force_upper_limit = jd.actuator.force_upper_limit;
        ac.effort_limit = jd.limits.effort;
        ac.affine_inherit_range = jd.actuator.affine_inherit_range;

        if (act.actuator_name == expected_runtime_joint + "_position") {
            if (jd.actuator.drive_mode != "position" || act.mode != "position") {
                if (out_error) {
                    *out_error = "Position actuator '" + act.actuator_name + "' disagrees with joint drive_mode='" +
                                 jd.actuator.drive_mode + "' or actuator mode='" + act.mode + "'.";
                }
                return false;
            }
            ac.kind = PhysicsBundleActuatorKind::Position;
            ac.expected_gain0 = jd.actuator.stiffness;
            const double kv = jd.actuator.damping > 0.0 ? jd.actuator.damping : 0.0;
            ac.expected_biasprm = {0.0, -jd.actuator.stiffness, -kv};
        } else if (act.actuator_name == expected_runtime_joint + "_velocity") {
            if (jd.actuator.drive_mode != "velocity" || act.mode != "velocity") {
                if (out_error) {
                    *out_error = "Velocity actuator '" + act.actuator_name + "' disagrees with joint drive_mode='" +
                                 jd.actuator.drive_mode + "' or actuator mode='" + act.mode + "'.";
                }
                return false;
            }
            ac.kind = PhysicsBundleActuatorKind::Velocity;
            ac.expected_gain0 = jd.actuator.damping;
            ac.expected_biasprm = {0.0, 0.0, -jd.actuator.damping};
        } else if (act.actuator_name == expected_runtime_joint + "_motor") {
            if (jd.actuator.drive_mode != "effort" || act.mode != "direct") {
                if (out_error) {
                    *out_error = "Motor actuator '" + act.actuator_name + "' disagrees with joint drive_mode='" +
                                 jd.actuator.drive_mode + "' or actuator mode='" + act.mode + "'.";
                }
                return false;
            }
            ac.kind = PhysicsBundleActuatorKind::Motor;
            ac.expected_gain0 = 1.0;
            ac.expected_biasprm = {0.0, 0.0, 0.0};
        } else if (act.actuator_name == expected_runtime_joint + "_affine") {
            if (!jd.actuator.affine_enabled || (act.mode != "direct" && act.mode != "affine")) {
                if (out_error) {
                    *out_error = "Affine actuator '" + act.actuator_name +
                                 "' requires affine_enabled=true and mode 'direct'/'affine'.";
                }
                return false;
            }
            ac.kind = PhysicsBundleActuatorKind::Affine;
            ac.expected_gain0 = jd.actuator.affine_control_gain;
            ac.expected_biasprm = {
                    jd.actuator.affine_force_offset,
                    jd.actuator.affine_position_gain,
                    jd.actuator.affine_velocity_gain};
        } else {
            if (out_error) {
                *out_error = "Actuator '" + act.actuator_name + "' does not match compiler naming contract for joint '" +
                             expected_runtime_joint + "'.";
            }
            return false;
        }
        c.actuators.push_back(std::move(ac));
    }

    // Build expected MJCF sensor & host body/site binding contracts for all enabled MuJoCo-backed robot sensors.
    for (const RobotDescriptor& r : d.robots) {
        const auto pit = robot_prefix_by_name.find(r.identity.name);
        if (pit == robot_prefix_by_name.end()) {
            continue;
        }
        const std::string& prefix = pit->second;
        for (const SensorDescriptor& s : r.sensors) {
            if (!s.enabled) {
                continue;
            }
            const bool is_imu = (s.type == "imu");
            const bool is_angmom = (s.type == "angular_momentum");
            const bool is_contact = (s.type == "contact");
            if (!is_imu && !is_angmom && !is_contact) {
                continue;
            }
            const auto link_it = link_by_scoped_name.find(r.identity.name + "::" + s.link_name);
            if (link_it == link_by_scoped_name.end() || link_it->second == nullptr) {
                if (out_error) {
                    *out_error = "Sensor '" + r.identity.name + "::" + s.identity.name +
                                 "' references unknown link '" + s.link_name + "'.";
                }
                return false;
            }
            if (link_it->second->role != "physical") {
                continue;
            }
            const LinkDescriptor& host_link = *link_it->second;
            const std::string host_body_name = prefix + s.link_name;
            const std::string site_name = prefix + s.link_name + "_" + s.identity.name + "_site";

            std::array<double, 3> rel_pos_m{0.0, 0.0, 0.0};
            std::array<double, 4> rel_quat_wxyz{1.0, 0.0, 0.0, 0.0};
            if (is_imu || is_contact) {
                const Eigen::Quaterniond q_link(
                        host_link.world_pose.quaternion_wxyz[0], host_link.world_pose.quaternion_wxyz[1],
                        host_link.world_pose.quaternion_wxyz[2], host_link.world_pose.quaternion_wxyz[3]);
                const Eigen::Vector3d p_link(
                        host_link.world_pose.position_m[0], host_link.world_pose.position_m[1],
                        host_link.world_pose.position_m[2]);
                const Eigen::Quaterniond q_sensor(
                        s.world_pose.quaternion_wxyz[0], s.world_pose.quaternion_wxyz[1],
                        s.world_pose.quaternion_wxyz[2], s.world_pose.quaternion_wxyz[3]);
                const Eigen::Vector3d p_sensor(
                        s.world_pose.position_m[0], s.world_pose.position_m[1],
                        s.world_pose.position_m[2]);
                if (!q_link.coeffs().allFinite() || q_link.norm() <= 1.0e-8 || !p_link.allFinite() ||
                    !q_sensor.coeffs().allFinite() || q_sensor.norm() <= 1.0e-8 || !p_sensor.allFinite()) {
                    if (out_error) {
                        *out_error = "Sensor '" + r.identity.name + "::" + s.identity.name +
                                     "' or host link has invalid world_pose.";
                    }
                    return false;
                }
                const Eigen::Quaterniond q_link_unit = q_link.normalized();
                const Eigen::Vector3d p_rel = q_link_unit.conjugate() * (p_sensor - p_link);
                Eigen::Quaterniond q_rel = (q_link_unit.conjugate() * q_sensor.normalized()).normalized();
                if (q_rel.w() < 0.0 ||
                    (q_rel.w() == 0.0 && (q_rel.x() < 0.0 ||
                        (q_rel.x() == 0.0 && (q_rel.y() < 0.0 || (q_rel.y() == 0.0 && q_rel.z() < 0.0)))))) {
                    q_rel.coeffs() = -q_rel.coeffs();
                }
                rel_pos_m = {p_rel.x(), p_rel.y(), p_rel.z()};
                rel_quat_wxyz = {q_rel.w(), q_rel.x(), q_rel.y(), q_rel.z()};
            }

            const double expected_period = std::max(0.0, s.sensor_period_s);
            auto add_component = [&](const char* suffix,
                                     PhysicsBundleSensorKind kind,
                                     PhysicsBundleSensorBindingTarget target,
                                     std::size_t dim,
                                     bool has_radius,
                                     double radius_m,
                                     bool has_cutoff,
                                     double cutoff) {
                PhysicsBundleSensorContract sc;
                sc.robot_name = r.identity.name;
                sc.link_name = s.link_name;
                sc.sensor_name = s.identity.name;
                sc.runtime_sensor_name = prefix + s.link_name + "_" + s.identity.name + "_" + suffix;
                sc.kind = kind;
                sc.binding_target = target;
                sc.expected_dim = dim;
                sc.expected_host_body_name = host_body_name;
                if (target == PhysicsBundleSensorBindingTarget::Site) {
                    sc.expected_site_name = site_name;
                    sc.expected_site_pos_m = rel_pos_m;
                    sc.expected_site_quat_wxyz = rel_quat_wxyz;
                    sc.has_expected_site_radius = has_radius;
                    sc.expected_site_radius_m = radius_m;
                }
                sc.expected_interval_period_s = expected_period;
                sc.has_expected_cutoff = has_cutoff;
                sc.expected_cutoff = cutoff;
                c.sensors.push_back(std::move(sc));
            };

            if (is_imu) {
                add_component("orientation", PhysicsBundleSensorKind::ImuOrientation,
                              PhysicsBundleSensorBindingTarget::Site, 4, true, 0.01, true, 0.0);
                add_component("angular_velocity", PhysicsBundleSensorKind::ImuAngularVelocity,
                              PhysicsBundleSensorBindingTarget::Site, 3, true, 0.01, true, 0.0);
                add_component("linear_velocity", PhysicsBundleSensorKind::ImuLinearVelocity,
                              PhysicsBundleSensorBindingTarget::Site, 3, true, 0.01, true, 0.0);
                add_component("linear_acceleration", PhysicsBundleSensorKind::ImuLinearAcceleration,
                              PhysicsBundleSensorBindingTarget::Site, 3, true, 0.01, true, 0.0);
            } else if (is_angmom) {
                add_component("angular_momentum", PhysicsBundleSensorKind::AngularMomentum,
                              PhysicsBundleSensorBindingTarget::Body, 3, false, 0.0, true, 0.0);
            } else if (is_contact) {
                const bool has_contact_desc = s.contact.has_value();
                const double expected_radius =
                        (has_contact_desc && s.contact->radius_m > 0.0) ? s.contact->radius_m : 0.01;
                const double expected_cutoff =
                        (has_contact_desc && s.contact->max_threshold_n > 0.0) ? s.contact->max_threshold_n : 0.0;
                add_component("contact", PhysicsBundleSensorKind::ContactTouch,
                              PhysicsBundleSensorBindingTarget::Site, 1,
                              has_contact_desc, expected_radius,
                              has_contact_desc, expected_cutoff);
            }
        }
    }

    if (c.sensors.size() != c.nsensor) {
        if (out_error) {
            *out_error = "Expected MJCF sensor component count (" + std::to_string(c.sensors.size()) +
                         ") disagrees with compiled_physics_artifact.dimensions.nsensor (" +
                         std::to_string(c.nsensor) + ").";
        }
        return false;
    }

    *out_contract = std::move(c);
    return true;
}

SceneBundleLoadResult SceneBundleReader::LoadVerified(
        const std::string& bundle_dir,
        const SceneBundleLoadOptions& options) {
    SceneBundleLoadResult result;
    auto fail = [&](SceneBundleLoadErrorCode code, std::string msg) -> SceneBundleLoadResult {
        result.ok = false;
        result.error_code = code;
        result.error = std::move(msg);
        return result;
    };
    auto check_cancel = [&]() -> bool {
        return options.is_cancelled && options.is_cancelled();
    };
    auto report_progress = [&](const char* stage, std::uint64_t done, std::uint64_t total, const std::string& path) {
        if (options.progress_callback) {
            options.progress_callback(SceneBundleProgressInfo{stage, done, total, path});
        }
    };

    if (bundle_dir.empty()) {
        return fail(SceneBundleLoadErrorCode::InvalidArgument, "Bundle directory path must not be empty.");
    }
    if (check_cancel()) {
        return fail(SceneBundleLoadErrorCode::Cancelled, "Scene bundle load cancelled.");
    }

    std::error_code ec;
    const std::filesystem::path abs_dir = std::filesystem::absolute(std::filesystem::path(bundle_dir), ec);
    if (ec) {
        return fail(SceneBundleLoadErrorCode::InvalidArgument,
                    "Failed to resolve bundle directory '" + bundle_dir + "': " + ec.message());
    }
    const auto dir_st = std::filesystem::symlink_status(abs_dir, ec);
    if (ec || dir_st.type() == std::filesystem::file_type::not_found) {
        return fail(SceneBundleLoadErrorCode::MissingDirectoryOrFile,
                    "Bundle directory '" + bundle_dir + "' does not exist.");
    }
    if (dir_st.type() == std::filesystem::file_type::symlink) {
        return fail(SceneBundleLoadErrorCode::IntegrityMismatch,
                    "Bundle directory '" + bundle_dir + "' must not be a symlink.");
    }
    if (dir_st.type() != std::filesystem::file_type::directory) {
        return fail(SceneBundleLoadErrorCode::MissingDirectoryOrFile,
                    "Bundle path '" + bundle_dir + "' is not a directory.");
    }

    // 1. Single-pass read of manifest.json and manifest.sha256 (no symlink following).
    std::string manifest_bytes;
    std::string io_err;
    if (!ReadRegularFileSinglePass(abs_dir / "manifest.json", &manifest_bytes, &io_err)) {
        return fail(SceneBundleLoadErrorCode::MissingDirectoryOrFile, io_err);
    }
    const std::string manifest_sha = ReadOnlySceneExtractor::ComputeSha256Hex(manifest_bytes);

    Json manifest_doc;
    try {
        manifest_doc = Json::parse(manifest_bytes);
    } catch (const std::exception& e) {
        return fail(SceneBundleLoadErrorCode::JsonParseError,
                    std::string("Failed to parse manifest.json: ") + e.what());
    }
    if (!manifest_doc.is_object() ||
        !manifest_doc.contains("schema_version") || !manifest_doc["schema_version"].is_number_unsigned() ||
        !manifest_doc.contains("build_real_precision") || !manifest_doc["build_real_precision"].is_string() ||
        !manifest_doc.contains("allow_f32_preview") || !manifest_doc["allow_f32_preview"].is_boolean() ||
        !manifest_doc.contains("descriptor_relpath") || !manifest_doc["descriptor_relpath"].is_string() ||
        !manifest_doc.contains("descriptor_sha256") || !manifest_doc["descriptor_sha256"].is_string() ||
        !manifest_doc.contains("files") || !manifest_doc["files"].is_array()) {
        return fail(SceneBundleLoadErrorCode::ValidationError,
                    "manifest.json is missing required Scene Bundle v1 fields.");
    }

    const std::uint32_t schema_version = manifest_doc["schema_version"].get<std::uint32_t>();
    if (schema_version != kReadOnlySceneDescriptorSchemaVersion) {
        return fail(SceneBundleLoadErrorCode::UnsupportedSchemaVersion,
                    "Unsupported bundle schema_version " + std::to_string(schema_version) +
                    " (expected " + std::to_string(kReadOnlySceneDescriptorSchemaVersion) + ").");
    }

    std::vector<std::string> manifest_required_features;
    if (manifest_doc.contains("required_features") && !manifest_doc["required_features"].is_null()) {
        if (!manifest_doc["required_features"].is_array()) {
            return fail(SceneBundleLoadErrorCode::ValidationError,
                        "manifest.json field 'required_features' must be a string array.");
        }
        for (const Json& entry : manifest_doc["required_features"]) {
            if (!entry.is_string()) {
                return fail(SceneBundleLoadErrorCode::ValidationError,
                            "manifest.json field 'required_features' must contain only strings.");
            }
            const std::string feat = entry.get<std::string>();
            if (feat.empty() || !ReadOnlySceneExtractor::IsSupportedBundleV1Feature(feat)) {
                return fail(SceneBundleLoadErrorCode::ValidationError,
                            "Bundle manifest requires unsupported v1 feature '" + feat +
                            "'; upgrade Gobot SceneBundleReader to consume this bundle safely.");
            }
            manifest_required_features.push_back(feat);
        }
        std::sort(manifest_required_features.begin(), manifest_required_features.end());
        manifest_required_features.erase(
                std::unique(manifest_required_features.begin(), manifest_required_features.end()),
                manifest_required_features.end());
    }

    const std::string build_precision = manifest_doc["build_real_precision"].get<std::string>();
    const bool manifest_allow_f32 = manifest_doc["allow_f32_preview"].get<bool>();
    if (build_precision != "f64" && build_precision != "f32") {
        return fail(SceneBundleLoadErrorCode::ValidationError,
                    "manifest.json has invalid build_real_precision '" + build_precision + "'.");
    }
    const bool is_preview_f32 = (build_precision != "f64" || manifest_allow_f32);
    if (!options.allow_f32_preview && is_preview_f32) {
        return fail(SceneBundleLoadErrorCode::PrecisionMismatch,
                    "Bundle was exported with build_real_precision='" + build_precision +
                    "' (allow_f32_preview=" + (manifest_allow_f32 ? "true" : "false") +
                    "); strict f64 bundle is required unless allow_f32_preview=true.");
    }

    const std::string descriptor_relpath = manifest_doc["descriptor_relpath"].get<std::string>();
    const std::string descriptor_sha_manifest = manifest_doc["descriptor_sha256"].get<std::string>();
    if (descriptor_relpath != "scene_descriptor.v1.json" || !IsValidSha256Hex(descriptor_sha_manifest)) {
        return fail(SceneBundleLoadErrorCode::ValidationError,
                    "manifest.json has invalid descriptor_relpath or descriptor_sha256.");
    }

    struct ManifestFileExpectation {
        std::string sha256;
        std::uint64_t bytes{0};
    };
    std::map<std::string, ManifestFileExpectation> manifest_files;
    std::map<std::string, std::string> expected_sha_inventory;
    std::set<std::string> allowed_files{"manifest.json", "manifest.sha256", "scene_descriptor.v1.json"};
    expected_sha_inventory["manifest.json"] = manifest_sha;

    for (const Json& entry : manifest_doc["files"]) {
        if (!entry.is_object() ||
            !entry.contains("relpath") || !entry["relpath"].is_string() ||
            !entry.contains("sha256") || !entry["sha256"].is_string() ||
            !entry.contains("bytes") || !entry["bytes"].is_number_unsigned()) {
            return fail(SceneBundleLoadErrorCode::ValidationError,
                        "manifest.json contains malformed files[] entry.");
        }
        const std::string rel = entry["relpath"].get<std::string>();
        const std::string sha = entry["sha256"].get<std::string>();
        const std::uint64_t bytes = entry["bytes"].get<std::uint64_t>();
        if (!IsSafeBundleRelativePath(rel) || !IsValidSha256Hex(sha)) {
            return fail(SceneBundleLoadErrorCode::IntegrityMismatch,
                        "manifest.json contains unsafe path or invalid sha256 for '" + rel + "'.");
        }
        if (rel == "manifest.json" || rel == "manifest.sha256") {
            return fail(SceneBundleLoadErrorCode::ValidationError,
                        "manifest.json files[] must not list meta-file '" + rel + "'.");
        }
        if (!manifest_files.emplace(rel, ManifestFileExpectation{sha, bytes}).second) {
            return fail(SceneBundleLoadErrorCode::ValidationError,
                        "manifest.json contains duplicate files[] entry '" + rel + "'.");
        }
        allowed_files.insert(rel);
        expected_sha_inventory[rel] = sha;
    }

    const auto desc_file_it = manifest_files.find(descriptor_relpath);
    if (desc_file_it == manifest_files.end() || desc_file_it->second.sha256 != descriptor_sha_manifest) {
        return fail(SceneBundleLoadErrorCode::IntegrityMismatch,
                    "manifest.json descriptor_sha256 disagrees with files[] entry.");
    }

    // Read & cross-check manifest.sha256 against manifest.json inventory.
    std::string sha_file_bytes;
    if (!ReadRegularFileSinglePass(abs_dir / "manifest.sha256", &sha_file_bytes, &io_err)) {
        return fail(SceneBundleLoadErrorCode::MissingDirectoryOrFile, io_err);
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
                return fail(SceneBundleLoadErrorCode::IntegrityMismatch,
                            "manifest.sha256 contains malformed line.");
            }
            const std::string sha = line.substr(0, 64);
            const std::string rel = line.substr(66);
            if (!IsValidSha256Hex(sha) || !IsSafeBundleRelativePath(rel)) {
                return fail(SceneBundleLoadErrorCode::IntegrityMismatch,
                            "manifest.sha256 contains invalid hash or unsafe path '" + rel + "'.");
            }
            if (!sha_file_entries.emplace(rel, sha).second) {
                return fail(SceneBundleLoadErrorCode::IntegrityMismatch,
                            "manifest.sha256 contains duplicate entry '" + rel + "'.");
            }
        }
    }
    if (sha_file_entries != expected_sha_inventory) {
        return fail(SceneBundleLoadErrorCode::IntegrityMismatch,
                    "manifest.sha256 does not match manifest.json inventory.");
    }

    // 2. Strict directory inventory scan: refuse ANY symlink, untracked file, or untracked directory.
    std::set<std::string> allowed_dirs;
    for (const std::string& rel : allowed_files) {
        std::filesystem::path p = std::filesystem::path(rel).parent_path();
        while (!p.empty() && p != ".") {
            allowed_dirs.insert(p.generic_string());
            p = p.parent_path();
        }
    }

    std::set<std::string> seen_regular_files;
    std::filesystem::recursive_directory_iterator it(abs_dir, std::filesystem::directory_options::none, ec);
    if (ec) {
        return fail(SceneBundleLoadErrorCode::IntegrityMismatch,
                    "Failed to scan bundle directory '" + bundle_dir + "': " + ec.message());
    }
    const std::filesystem::recursive_directory_iterator end;
    for (; it != end; it.increment(ec)) {
        if (check_cancel()) {
            return fail(SceneBundleLoadErrorCode::Cancelled, "Scene bundle load cancelled.");
        }
        if (ec) {
            return fail(SceneBundleLoadErrorCode::IntegrityMismatch,
                        "Failed scanning bundle directory: " + ec.message());
        }
        const auto entry_st = std::filesystem::symlink_status(it->path(), ec);
        if (ec) {
            return fail(SceneBundleLoadErrorCode::IntegrityMismatch,
                        "Failed inspecting bundle entry '" + it->path().string() + "': " + ec.message());
        }
        const std::string rel = it->path().lexically_relative(abs_dir).generic_string();
        if (entry_st.type() == std::filesystem::file_type::symlink) {
            return fail(SceneBundleLoadErrorCode::IntegrityMismatch,
                        "Bundle directory contains disallowed symlink '" + rel + "'.");
        }
        if (entry_st.type() == std::filesystem::file_type::directory) {
            if (allowed_dirs.find(rel) == allowed_dirs.end()) {
                return fail(SceneBundleLoadErrorCode::IntegrityMismatch,
                            "Bundle directory contains untracked subdirectory '" + rel + "'.");
            }
        } else if (entry_st.type() == std::filesystem::file_type::regular) {
            if (allowed_files.find(rel) == allowed_files.end()) {
                return fail(SceneBundleLoadErrorCode::IntegrityMismatch,
                            "Bundle directory contains untracked file '" + rel + "'.");
            }
            seen_regular_files.insert(rel);
        } else {
            return fail(SceneBundleLoadErrorCode::IntegrityMismatch,
                        "Bundle directory contains non-regular entry '" + rel + "'.");
        }
    }

    // 3. Single-read cryptographic verification of every payload file strictly into memory.
    std::map<std::string, std::string> verified_payloads;
    const std::uint64_t total_files = static_cast<std::uint64_t>(manifest_files.size());
    std::uint64_t verified_count = 0;
    for (const auto& [rel, exp] : manifest_files) {
        if (check_cancel()) {
            return fail(SceneBundleLoadErrorCode::Cancelled, "Scene bundle load cancelled.");
        }
        if (seen_regular_files.find(rel) == seen_regular_files.end()) {
            return fail(SceneBundleLoadErrorCode::MissingDirectoryOrFile,
                        "Bundle is missing tracked file '" + rel + "'.");
        }
        std::string payload;
        if (!ReadRegularFileSinglePass(abs_dir / rel, &payload, &io_err)) {
            return fail(SceneBundleLoadErrorCode::IntegrityMismatch, io_err);
        }
        if (static_cast<std::uint64_t>(payload.size()) != exp.bytes) {
            return fail(SceneBundleLoadErrorCode::IntegrityMismatch,
                        "Tracked bundle file '" + rel + "' size mismatch (actual=" +
                        std::to_string(payload.size()) + ", manifest=" + std::to_string(exp.bytes) + ").");
        }
        const std::string actual_sha = ReadOnlySceneExtractor::ComputeSha256Hex(payload);
        if (actual_sha != exp.sha256) {
            return fail(SceneBundleLoadErrorCode::IntegrityMismatch,
                        "Tracked bundle file '" + rel + "' SHA-256 mismatch.");
        }
        verified_payloads.emplace(rel, std::move(payload));
        ++verified_count;
        report_progress("verify_bundle_files", verified_count, total_files, rel);
    }

    // --- ALL DISK READS COMPLETE; ZERO FURTHER FILESYSTEM READS PERMITTED BELOW THIS POINT ---
    {
        PostVerifyHook hook;
        {
            std::lock_guard<std::mutex> lock(g_post_verify_hook_mutex);
            hook = g_post_verify_hook;
        }
        if (hook) {
            hook(abs_dir.string());
        }
    }

    if (check_cancel()) {
        return fail(SceneBundleLoadErrorCode::Cancelled, "Scene bundle load cancelled.");
    }

    // 4. Parse scene_descriptor.v1.json strictly from the verified in-memory bytes.
    const auto desc_payload_it = verified_payloads.find(descriptor_relpath);
    if (desc_payload_it == verified_payloads.end()) {
        return fail(SceneBundleLoadErrorCode::IntegrityMismatch,
                    "Internal error: verified descriptor bytes missing.");
    }
    Json desc_json;
    try {
        desc_json = Json::parse(desc_payload_it->second);
    } catch (const std::exception& e) {
        return fail(SceneBundleLoadErrorCode::JsonParseError,
                    std::string("Failed to parse scene_descriptor.v1.json: ") + e.what());
    }

    VerifiedSceneBundle bundle;
    bundle.bundle_dir = abs_dir.string();
    bundle.schema_version = schema_version;
    bundle.build_real_precision = build_precision;
    bundle.manifest_allow_f32_preview = manifest_allow_f32;
    bundle.preview_f32 = is_preview_f32;
    bundle.gobot_version = manifest_doc.value("gobot_version", std::string{});
    bundle.gobot_commit = manifest_doc.value("gobot_commit", std::string{});
    bundle.source_scene_path = manifest_doc.value("source_scene_path", std::string{});
    bundle.checked_file_count = static_cast<std::uint64_t>(manifest_files.size());
    bundle.manifest_sha256 = manifest_sha;
    bundle.manifest_json_bytes = std::move(manifest_bytes);
    bundle.descriptor_sha256 = descriptor_sha_manifest;
    bundle.descriptor_json_bytes = desc_payload_it->second;
    bundle.required_features = manifest_required_features;

    std::string desc_err;
    if (!ReadOnlySceneExtractor::FromJson(desc_json, &bundle.descriptor, &desc_err)) {
        return fail(SceneBundleLoadErrorCode::ValidationError,
                    "scene_descriptor.v1.json validation failed: " + desc_err);
    }

    // 5. Cross-check manifest metadata vs parsed descriptor provenance & assets.
    if (bundle.descriptor.provenance.build_real_precision != bundle.build_real_precision ||
        bundle.descriptor.provenance.allow_f32_preview != bundle.manifest_allow_f32_preview) {
        return fail(SceneBundleLoadErrorCode::ValidationError,
                    "manifest.json and scene_descriptor.v1.json disagree on precision metadata.");
    }
    if (manifest_required_features != bundle.descriptor.provenance.required_features) {
        return fail(SceneBundleLoadErrorCode::ValidationError,
                    "manifest.json and scene_descriptor.v1.json disagree on required_features.");
    }
    if (!bundle.source_scene_path.empty() &&
        bundle.descriptor.provenance.source_scene_path != bundle.source_scene_path) {
        return fail(SceneBundleLoadErrorCode::ValidationError,
                    "manifest.json and scene_descriptor.v1.json disagree on source_scene_path.");
    }

    // Verify all staged assets & mesh shape references strictly against in-memory verified payloads.
    for (const StagedAssetProvenance& sa : bundle.descriptor.provenance.staged_assets) {
        const auto mf_it = manifest_files.find(sa.relpath);
        const auto pay_it = verified_payloads.find(sa.relpath);
        if (mf_it == manifest_files.end() || pay_it == verified_payloads.end() ||
            mf_it->second.sha256 != sa.sha256 || mf_it->second.bytes != sa.bytes) {
            return fail(SceneBundleLoadErrorCode::IntegrityMismatch,
                        "Descriptor staged_asset '" + sa.relpath + "' disagrees with verified manifest payload.");
        }
    }
    auto check_mesh_shape = [&](const CollisionShapeDescriptor& sh) -> bool {
        if (sh.type != "mesh" || sh.mesh_asset_relpath.empty()) {
            return true;
        }
        const auto mf_it = manifest_files.find(sh.mesh_asset_relpath);
        const auto pay_it = verified_payloads.find(sh.mesh_asset_relpath);
        if (mf_it == manifest_files.end() || pay_it == verified_payloads.end()) {
            desc_err = "Collision shape '" + sh.identity.scene_path + "' references mesh asset '" +
                       sh.mesh_asset_relpath + "' absent from verified bundle.";
            return false;
        }
        if (!sh.mesh_asset_sha256.empty() && mf_it->second.sha256 != sh.mesh_asset_sha256) {
            desc_err = "Collision shape '" + sh.identity.scene_path + "' mesh_asset_sha256 disagrees with manifest.";
            return false;
        }
        return ValidateStagedMeshJsonBytes(
                sh.mesh_asset_relpath, pay_it->second, sh.mesh_vertex_count, sh.mesh_index_count, &desc_err);
    };
    for (const RobotDescriptor& r : bundle.descriptor.robots) {
        for (const LinkDescriptor& l : r.links) {
            for (const CollisionShapeDescriptor& sh : l.collision_shapes) {
                if (!check_mesh_shape(sh)) {
                    return fail(SceneBundleLoadErrorCode::ValidationError, desc_err);
                }
            }
        }
    }
    for (const CollisionShapeDescriptor& sh : bundle.descriptor.loose_collision_shapes) {
        if (!check_mesh_shape(sh)) {
            return fail(SceneBundleLoadErrorCode::ValidationError, desc_err);
        }
    }

    // Cross-check compiled_physics_artifact against manifest.json & verified in-memory XML payload.
    const std::string manifest_xml_rel = manifest_doc.value("compiled_mujoco_xml_relpath", std::string{});
    const std::string manifest_xml_sha = manifest_doc.value("compiled_mujoco_xml_sha256", std::string{});
    if (bundle.descriptor.compiled_physics_artifact.has_value()) {
        const CompiledPhysicsArtifactDescriptor& art = *bundle.descriptor.compiled_physics_artifact;
        if (art.backend != "mujoco_cpu") {
            return fail(SceneBundleLoadErrorCode::ValidationError,
                        "Unsupported compiled_physics_artifact backend '" + art.backend + "'.");
        }
        if (art.xml_relpath != manifest_xml_rel || art.xml_sha256 != manifest_xml_sha) {
            return fail(SceneBundleLoadErrorCode::IntegrityMismatch,
                        "compiled_physics_artifact XML relpath/sha256 disagrees with manifest.json.");
        }
        const auto xml_it = verified_payloads.find(art.xml_relpath);
        if (xml_it == verified_payloads.end()) {
            return fail(SceneBundleLoadErrorCode::IntegrityMismatch,
                        "compiled_physics_artifact XML '" + art.xml_relpath + "' is missing from verified bundle.");
        }
        bundle.compiled_mujoco_xml_relpath = art.xml_relpath;
        bundle.compiled_mujoco_xml_sha256 = art.xml_sha256;
        bundle.compiled_mujoco_xml_bytes = xml_it->second;
    } else {
        if (!manifest_xml_rel.empty() || !manifest_xml_sha.empty()) {
            return fail(SceneBundleLoadErrorCode::ValidationError,
                        "manifest.json references compiled XML absent from scene_descriptor.v1.json.");
        }
        if (options.require_compiled_physics_artifact || options.verify_physics_model_and_initial_state) {
            return fail(SceneBundleLoadErrorCode::MissingCompiledPhysicsArtifact,
                        "Scene bundle does not contain compiled_model.xml (re-export with --with-mujoco-artifact).");
        }
    }

    // Store remaining verified asset payloads (excluding descriptor & compiled XML stored explicitly).
    for (auto& [rel, payload] : verified_payloads) {
        if (rel != descriptor_relpath && rel != bundle.compiled_mujoco_xml_relpath) {
            bundle.verified_asset_payloads.emplace(rel, std::move(payload));
        }
    }

    // 6. Optional (default-on) physics model VFS verification, structural cross-check, and authoritative t=0 restore.
    if (options.verify_physics_model_and_initial_state) {
        if (check_cancel()) {
            return fail(SceneBundleLoadErrorCode::Cancelled, "Scene bundle load cancelled.");
        }
        report_progress("verify_physics_model", 0, 1, bundle.compiled_mujoco_xml_relpath);

        PhysicsBundleContract contract;
        std::string contract_err;
        if (!BuildPhysicsBundleContract(bundle, options.keyframe_tolerance, &contract, &contract_err)) {
            return fail(SceneBundleLoadErrorCode::ModelDescriptorMismatch, std::move(contract_err));
        }

        PhysicsBundleVerificationReport phys_report;
        if (!PhysicsServer::VerifyCompiledBundle(PhysicsBackendType::MuJoCoCpu, contract, &phys_report)) {
            const SceneBundleLoadErrorCode mapped = MapPhysicsVerificationError(phys_report.error_code);
            return fail(mapped,
                        phys_report.error.empty() ? "Compiled physics bundle verification failed." : phys_report.error);
        }

        bundle.physics_verification = std::move(phys_report);
        report_progress("verify_physics_model", 1, 1, bundle.compiled_mujoco_xml_relpath);
    }

    result.ok = true;
    result.error_code = SceneBundleLoadErrorCode::Ok;
    result.error.clear();
    result.bundle = std::move(bundle);
    return result;
}

void SceneBundleReader::SetPostVerifyHookForTesting(PostVerifyHook hook) {
    std::lock_guard<std::mutex> lock(g_post_verify_hook_mutex);
    g_post_verify_hook = std::move(hook);
}

} // namespace gobot
