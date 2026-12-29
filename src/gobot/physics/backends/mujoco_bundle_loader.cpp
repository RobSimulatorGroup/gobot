/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "mujoco_bundle_loader.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include <Eigen/Geometry>
#include <fmt/format.h>

namespace gobot::mujoco_detail {

#ifdef GOBOT_HAS_MUJOCO
namespace {

constexpr double kQuaternionNormTolerance = 1.0e-3;

bool EqualsAsciiCaseInsensitive(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

bool IsXmlNameChar(char c) {
    const unsigned char uc = static_cast<unsigned char>(c);
    return std::isalnum(uc) || c == '_' || c == '-' || c == ':' || c == '.';
}

// Rejects external filesystem references (<include ...>, file=..., meshdir=..., texturedir=...,
// assetdir=..., modelfile=...) so mj_loadXML(..., &vfs, ...) stays strictly hermetic in memory.
bool ValidateHermeticSelfContainedXml(std::string_view xml, std::string* out_error) {
    const std::size_t n = xml.size();
    std::size_t i = 0;
    while (i < n) {
        const std::size_t lt = xml.find('<', i);
        if (lt == std::string_view::npos) {
            break;
        }
        if (lt + 3 < n && xml.substr(lt, 4) == "<!--") {
            const std::size_t end_comment = xml.find("-->", lt + 4);
            if (end_comment == std::string_view::npos) {
                if (out_error) *out_error = "Unterminated XML comment in compiled_model.xml.";
                return false;
            }
            i = end_comment + 3;
            continue;
        }
        if (lt + 1 >= n) {
            break;
        }
        const char next = xml[lt + 1];
        if (next == '?' || next == '!' || next == '/') {
            const std::size_t gt = xml.find('>', lt + 2);
            if (gt == std::string_view::npos) {
                break;
            }
            i = gt + 1;
            continue;
        }

        // Parse opening tag name.
        std::size_t pos = lt + 1;
        while (pos < n && IsXmlNameChar(xml[pos])) {
            ++pos;
        }
        const std::string_view tag_name = xml.substr(lt + 1, pos - (lt + 1));
        if (EqualsAsciiCaseInsensitive(tag_name, "include")) {
            if (out_error) {
                *out_error = "Compiled bundle XML must be self-contained and must not contain <include> elements.";
            }
            return false;
        }

        // Scan attributes inside this tag respecting quoted attribute values.
        while (pos < n) {
            while (pos < n && std::isspace(static_cast<unsigned char>(xml[pos]))) {
                ++pos;
            }
            if (pos >= n) {
                break;
            }
            if (xml[pos] == '>') {
                ++pos;
                break;
            }
            if (xml[pos] == '/' && pos + 1 < n && xml[pos + 1] == '>') {
                pos += 2;
                break;
            }
            const std::size_t attr_start = pos;
            while (pos < n && IsXmlNameChar(xml[pos])) {
                ++pos;
            }
            const std::string_view attr_name = xml.substr(attr_start, pos - attr_start);
            while (pos < n && std::isspace(static_cast<unsigned char>(xml[pos]))) {
                ++pos;
            }
            if (pos < n && xml[pos] == '=') {
                ++pos;
                while (pos < n && std::isspace(static_cast<unsigned char>(xml[pos]))) {
                    ++pos;
                }
                if (pos < n && (xml[pos] == '"' || xml[pos] == '\'')) {
                    const char quote = xml[pos++];
                    const std::size_t val_start = pos;
                    while (pos < n && xml[pos] != quote) {
                        ++pos;
                    }
                    const std::string_view attr_val = xml.substr(val_start, pos - val_start);
                    if (pos < n && xml[pos] == quote) {
                        ++pos;
                    }
                    if (!attr_val.empty() &&
                        (EqualsAsciiCaseInsensitive(attr_name, "file") ||
                         EqualsAsciiCaseInsensitive(attr_name, "modelfile") ||
                         EqualsAsciiCaseInsensitive(attr_name, "meshdir") ||
                         EqualsAsciiCaseInsensitive(attr_name, "texturedir") ||
                         EqualsAsciiCaseInsensitive(attr_name, "assetdir"))) {
                        if (out_error) {
                            *out_error = fmt::format(
                                    "Compiled bundle XML must be self-contained; disallowed external reference "
                                    "attribute '{}={}' on <{}>.",
                                    attr_name, attr_val, tag_name);
                        }
                        return false;
                    }
                }
            } else if (pos == attr_start) {
                ++pos;
            }
        }
        i = pos;
    }
    return true;
}

bool ValidateVirtualFilename(std::string_view name) {
    if (name.empty() || name.size() > 128) {
        return false;
    }
    for (char c : name) {
        const unsigned char uc = static_cast<unsigned char>(c);
        const bool ok = std::isalnum(uc) || c == '_' || c == '-' || c == '.';
        if (!ok) {
            return false;
        }
    }
    return name != "." && name != "..";
}

bool AllFiniteArray(const double* data, int count) {
    if (count <= 0) {
        return true;
    }
    if (data == nullptr) {
        return false;
    }
    for (int i = 0; i < count; ++i) {
        if (!std::isfinite(data[i])) {
            return false;
        }
    }
    return true;
}

} // namespace

bool LoadAndVerifyBundleModel(const PhysicsBundleContract& contract,
                              std::unique_ptr<mjModel, ModelDeleter>* out_model,
                              std::unique_ptr<mjData, DataDeleter>* out_data,
                              PhysicsBundleVerificationReport* out_report) {
    PhysicsBundleVerificationReport report;
    auto fail = [&](const char* code, std::string msg) -> bool {
        report.ok = false;
        report.error_code = code;
        report.error = std::move(msg);
        if (out_report != nullptr) {
            *out_report = std::move(report);
        }
        return false;
    };

    if (contract.compiled_xml_bytes.empty()) {
        return fail("model_load_failed", "Compiled MuJoCo XML payload is empty.");
    }
    if (contract.compiled_xml_bytes.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return fail("model_load_failed", "Compiled MuJoCo XML payload exceeds MuJoCo VFS buffer size limit.");
    }
    if (!ValidateVirtualFilename(contract.virtual_xml_name)) {
        return fail("model_load_failed",
                    "Invalid virtual XML filename '" + contract.virtual_xml_name + "' for in-memory VFS.");
    }
    {
        std::string hermetic_err;
        if (!ValidateHermeticSelfContainedXml(contract.compiled_xml_bytes, &hermetic_err)) {
            return fail("model_load_failed", std::move(hermetic_err));
        }
    }

    const double num_tol =
            (std::isfinite(contract.numeric_tolerance) && contract.numeric_tolerance > 0.0)
                    ? contract.numeric_tolerance
                    : 1.0e-12;
    const double key_tol =
            (std::isfinite(contract.keyframe_tolerance) && contract.keyframe_tolerance > 0.0)
                    ? contract.keyframe_tolerance
                    : num_tol;

    // 1. Load exclusively from the already SHA-256-verified in-memory XML bytes via mjVFS.
    mjVFS vfs;
    mj_defaultVFS(&vfs);
    struct VfsGuard {
        mjVFS* ptr{nullptr};
        ~VfsGuard() {
            if (ptr != nullptr) {
                mj_deleteVFS(ptr);
            }
        }
    } vfs_guard{&vfs};

    const int add_rc = mj_addBufferVFS(
            &vfs,
            contract.virtual_xml_name.c_str(),
            contract.compiled_xml_bytes.data(),
            static_cast<int>(contract.compiled_xml_bytes.size()));
    if (add_rc != 0) {
        return fail("model_load_failed",
                    fmt::format("mj_addBufferVFS failed with code {} for '{}'.",
                                add_rc, contract.virtual_xml_name));
    }

    char mj_err[kMuJoCoErrorBufferSize] = {};
    std::unique_ptr<mjModel, ModelDeleter> model(
            mj_loadXML(contract.virtual_xml_name.c_str(), &vfs, mj_err, static_cast<int>(sizeof(mj_err))));
    if (!model) {
        return fail("model_load_failed",
                    fmt::format("mj_loadXML failed on verified in-memory bundle XML: {}",
                                mj_err[0] != '\0' ? mj_err : "unknown MuJoCo XML parse error"));
    }

    report.nq = static_cast<std::size_t>(model->nq);
    report.nv = static_cast<std::size_t>(model->nv);
    report.nu = static_cast<std::size_t>(model->nu);
    report.nbody = static_cast<std::size_t>(model->nbody);
    report.njoint = static_cast<std::size_t>(model->njnt);
    report.ngeom = static_cast<std::size_t>(model->ngeom);
    report.nsensor = static_cast<std::size_t>(model->nsensor);
    report.nhfield = static_cast<std::size_t>(model->nhfield);

    // 2. Strict structural cross-check: dimensions, options, pools, bodies, joints, DOFs, actuators.
    auto check_dim = [&](const char* name, std::size_t actual, std::size_t expected) -> bool {
        if (actual != expected) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Compiled MuJoCo model dimension '{}' mismatch: model={}, descriptor={}.",
                                    name, actual, expected));
        }
        return true;
    };
    if (!check_dim("nq", report.nq, contract.nq) ||
        !check_dim("nv", report.nv, contract.nv) ||
        !check_dim("nu", report.nu, contract.nu) ||
        !check_dim("nbody", report.nbody, contract.nbody) ||
        !check_dim("njoint", report.njoint, contract.njoint) ||
        !check_dim("ngeom", report.ngeom, contract.ngeom) ||
        !check_dim("nsensor", report.nsensor, contract.nsensor) ||
        !check_dim("nhfield", report.nhfield, contract.nhfield)) {
        return false;
    }

    if (!std::isfinite(contract.fixed_time_step_s) || contract.fixed_time_step_s <= 0.0 ||
        std::abs(model->opt.timestep - contract.fixed_time_step_s) > num_tol) {
        return fail("model_descriptor_mismatch",
                    fmt::format("Compiled MuJoCo timestep ({:.17g}) disagrees with descriptor fixed_time_step_s ({:.17g}).",
                                model->opt.timestep, contract.fixed_time_step_s));
    }
    for (int k = 0; k < 3; ++k) {
        if (!std::isfinite(contract.gravity_mps2[static_cast<std::size_t>(k)]) ||
            std::abs(model->opt.gravity[k] - contract.gravity_mps2[static_cast<std::size_t>(k)]) > num_tol) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Compiled MuJoCo gravity[{}] ({:.17g}) disagrees with descriptor ({:.17g}).",
                                    k, model->opt.gravity[k], contract.gravity_mps2[static_cast<std::size_t>(k)]));
        }
    }
    const bool model_disable_gravity = (model->opt.disableflags & mjDSBL_GRAVITY) != 0;
    if (model_disable_gravity != contract.disable_gravity) {
        return fail("model_descriptor_mismatch",
                    fmt::format("Compiled MuJoCo disable_gravity ({}) disagrees with descriptor ({}).",
                                model_disable_gravity ? "true" : "false",
                                contract.disable_gravity ? "true" : "false"));
    }

    std::vector<int> dynamic_eq_ids;
    dynamic_eq_ids.reserve(contract.dynamic_weld_slot_count + contract.dynamic_connect_slot_count);
    for (std::size_t i = 0; i < contract.dynamic_weld_slot_count; ++i) {
        const std::string eq_name = fmt::format("gobot_dyn_weld_{}", i);
        const int eq_id = mj_name2id(model.get(), mjOBJ_EQUALITY, eq_name.c_str());
        if (eq_id < 0 || model->eq_type[eq_id] != mjEQ_WELD) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Compiled MuJoCo model is missing dynamic Weld pool slot '{}'.", eq_name));
        }
        dynamic_eq_ids.push_back(eq_id);
    }
    for (std::size_t i = 0; i < contract.dynamic_connect_slot_count; ++i) {
        const std::string eq_name = fmt::format("gobot_dyn_connect_{}", i);
        const int eq_id = mj_name2id(model.get(), mjOBJ_EQUALITY, eq_name.c_str());
        if (eq_id < 0 || model->eq_type[eq_id] != mjEQ_CONNECT) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Compiled MuJoCo model is missing dynamic Connect pool slot '{}'.", eq_name));
        }
        dynamic_eq_ids.push_back(eq_id);
    }

    // Verify all physical robot bodies and attachment pad host bodies exist.
    std::vector<std::tuple<std::string, std::string, std::string, int>> verified_bodies;
    for (const PhysicsBundleRobotContract& robot : contract.robots) {
        for (const std::string& link_name : robot.physical_link_names) {
            const std::string runtime_body = robot.runtime_prefix + link_name;
            const int body_id = mj_name2id(model.get(), mjOBJ_BODY, runtime_body.c_str());
            if (body_id <= 0 || body_id >= model->nbody) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Compiled MuJoCo model is missing physical body '{}' for '{}::{}'.",
                                        runtime_body, robot.name, link_name));
            }
            verified_bodies.emplace_back(robot.name, link_name, runtime_body, body_id);
        }
        for (const std::string& host_link : robot.attachment_pad_host_links) {
            const std::string runtime_body = robot.runtime_prefix + host_link;
            const int body_id = mj_name2id(model.get(), mjOBJ_BODY, runtime_body.c_str());
            if (body_id <= 0 || body_id >= model->nbody) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Compiled MuJoCo model is missing attachment pad host body '{}' for '{}::{}'.",
                                        runtime_body, robot.name, host_link));
            }
        }
    }

    // Verify exact 1:1 coverage of all joints, qpos coordinates, and qvel DOFs.
    std::vector<std::uint8_t> covered_jnt(static_cast<std::size_t>(std::max<mjtSize>(0, model->njnt)), 0);
    std::vector<std::uint8_t> covered_qpos(static_cast<std::size_t>(std::max<mjtSize>(0, model->nq)), 0);
    std::vector<std::uint8_t> covered_qvel(static_cast<std::size_t>(std::max<mjtSize>(0, model->nv)), 0);

    struct ResolvedFloatingBase {
        int qadr{-1};
        int dadr{-1};
        const PhysicsBundleFloatingBaseContract* spec{nullptr};
        Eigen::Quaterniond canonical_quat{1.0, 0.0, 0.0, 0.0};
    };
    struct ResolvedScalarJoint {
        int qadr{-1};
        int dadr{-1};
        const PhysicsBundleJointContract* spec{nullptr};
    };
    std::vector<ResolvedFloatingBase> resolved_fbs;
    resolved_fbs.reserve(contract.floating_bases.size());
    std::vector<ResolvedScalarJoint> resolved_joints;
    resolved_joints.reserve(contract.joints.size());

    for (const PhysicsBundleFloatingBaseContract& fb : contract.floating_bases) {
        const int jid = mj_name2id(model.get(), mjOBJ_JOINT, fb.runtime_joint_name.c_str());
        if (jid < 0 || jid >= model->njnt) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Compiled MuJoCo model is missing floating-base joint '{}' for '{}::{}'.",
                                    fb.runtime_joint_name, fb.robot_name, fb.joint_name));
        }
        if (model->jnt_type[jid] != mjJNT_FREE) {
            return fail("model_descriptor_mismatch",
                        fmt::format("MuJoCo joint '{}' has type {}, expected mjJNT_FREE.",
                                    fb.runtime_joint_name, model->jnt_type[jid]));
        }
        if (covered_jnt[static_cast<std::size_t>(jid)] != 0) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Duplicate floating-base joint mapping '{}'.", fb.runtime_joint_name));
        }
        const int qadr = model->jnt_qposadr[jid];
        const int dadr = model->jnt_dofadr[jid];
        if (qadr < 0 || qadr + 6 >= model->nq || dadr < 0 || dadr + 5 >= model->nv) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Floating-base joint '{}' has out-of-range qpos/dof addresses ({}, {}).",
                                    fb.runtime_joint_name, qadr, dadr));
        }
        covered_jnt[static_cast<std::size_t>(jid)] = 1;
        for (int k = 0; k < 7; ++k) {
            if (covered_qpos[static_cast<std::size_t>(qadr + k)] != 0) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Overlapping qpos address {} on floating-base joint '{}'.",
                                        qadr + k, fb.runtime_joint_name));
            }
            covered_qpos[static_cast<std::size_t>(qadr + k)] = 1;
        }
        for (int k = 0; k < 6; ++k) {
            if (covered_qvel[static_cast<std::size_t>(dadr + k)] != 0) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Overlapping qvel address {} on floating-base joint '{}'.",
                                        dadr + k, fb.runtime_joint_name));
            }
            covered_qvel[static_cast<std::size_t>(dadr + k)] = 1;
        }

        for (int k = 0; k < 3; ++k) {
            if (!std::isfinite(fb.position_m[static_cast<std::size_t>(k)]) ||
                !std::isfinite(fb.linear_velocity_world_mps[static_cast<std::size_t>(k)]) ||
                !std::isfinite(fb.angular_velocity_world_radps[static_cast<std::size_t>(k)])) {
                return fail("initial_state_mismatch",
                            fmt::format("Floating-base '{}' has non-finite initial position or velocity.",
                                        fb.runtime_joint_name));
            }
        }
        Eigen::Quaterniond q(fb.quaternion_wxyz[0], fb.quaternion_wxyz[1],
                             fb.quaternion_wxyz[2], fb.quaternion_wxyz[3]);
        const double qnorm = q.norm();
        if (!q.coeffs().allFinite() || !std::isfinite(qnorm) ||
            std::abs(qnorm - 1.0) > kQuaternionNormTolerance) {
            return fail("initial_state_mismatch",
                        fmt::format("Floating-base '{}' has non-unit initial quaternion (norm={:.17g}).",
                                    fb.runtime_joint_name, qnorm));
        }
        q.normalize();
        if (q.w() < 0.0 ||
            (q.w() == 0.0 && (q.x() < 0.0 || (q.x() == 0.0 && (q.y() < 0.0 || (q.y() == 0.0 && q.z() < 0.0)))))) {
            q.coeffs() = -q.coeffs();
        }
        resolved_fbs.push_back({qadr, dadr, &fb, q});
    }

    for (const PhysicsBundleJointContract& jc : contract.joints) {
        const int jid = mj_name2id(model.get(), mjOBJ_JOINT, jc.runtime_joint_name.c_str());
        if (jid < 0 || jid >= model->njnt) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Compiled MuJoCo model is missing scalar joint '{}' for '{}::{}'.",
                                    jc.runtime_joint_name, jc.robot_name, jc.joint_name));
        }
        const int expected_mj_type =
                (jc.joint_type == "prismatic")
                        ? mjJNT_SLIDE
                        : ((jc.joint_type == "revolute" || jc.joint_type == "continuous")
                                   ? mjJNT_HINGE
                                   : -1);
        if (expected_mj_type < 0 || model->jnt_type[jid] != expected_mj_type) {
            return fail("model_descriptor_mismatch",
                        fmt::format("MuJoCo joint '{}' type mismatch: model={}, descriptor='{}'.",
                                    jc.runtime_joint_name, model->jnt_type[jid], jc.joint_type));
        }
        if (covered_jnt[static_cast<std::size_t>(jid)] != 0) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Duplicate scalar joint mapping '{}'.", jc.runtime_joint_name));
        }
        const int qadr = model->jnt_qposadr[jid];
        const int dadr = model->jnt_dofadr[jid];
        if (qadr < 0 || qadr >= model->nq || dadr < 0 || dadr >= model->nv) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Scalar joint '{}' has out-of-range qpos/dof addresses ({}, {}).",
                                    jc.runtime_joint_name, qadr, dadr));
        }
        if (covered_qpos[static_cast<std::size_t>(qadr)] != 0 ||
            covered_qvel[static_cast<std::size_t>(dadr)] != 0) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Overlapping qpos/qvel address on scalar joint '{}'.", jc.runtime_joint_name));
        }
        covered_jnt[static_cast<std::size_t>(jid)] = 1;
        covered_qpos[static_cast<std::size_t>(qadr)] = 1;
        covered_qvel[static_cast<std::size_t>(dadr)] = 1;

        if (!std::isfinite(jc.reference_position) || !std::isfinite(jc.initial_position) ||
            !std::isfinite(jc.initial_velocity)) {
            return fail("initial_state_mismatch",
                        fmt::format("Scalar joint '{}' contains non-finite reference/initial state.",
                                    jc.runtime_joint_name));
        }
        // Invariant: model->qpos0 must preserve reference_position and never be mutated to initial_position.
        if (std::abs(model->qpos0[qadr] - jc.reference_position) > num_tol) {
            return fail("model_descriptor_mismatch",
                        fmt::format("MuJoCo joint '{}' qpos0 ({:.17g}) disagrees with descriptor reference_position ({:.17g}).",
                                    jc.runtime_joint_name, model->qpos0[qadr], jc.reference_position));
        }

        if (jc.joint_type == "continuous") {
            if (model->jnt_limited[jid] != 0) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Continuous joint '{}' is unexpectedly limited in compiled MuJoCo model.",
                                        jc.runtime_joint_name));
            }
        } else if (jc.has_range_limits) {
            if (model->jnt_limited[jid] == 0 ||
                std::abs(model->jnt_range[2 * jid + 0] - jc.lower_limit) > num_tol ||
                std::abs(model->jnt_range[2 * jid + 1] - jc.upper_limit) > num_tol) {
                return fail("model_descriptor_mismatch",
                            fmt::format("MuJoCo joint '{}' range limits mismatch descriptor [{:.17g}, {:.17g}].",
                                        jc.runtime_joint_name, jc.lower_limit, jc.upper_limit));
            }
        } else if (model->jnt_limited[jid] != 0) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Unbounded joint '{}' is unexpectedly limited in compiled MuJoCo model.",
                                    jc.runtime_joint_name));
        }

        resolved_joints.push_back({qadr, dadr, &jc});
    }

    for (int jid = 0; jid < model->njnt; ++jid) {
        if (covered_jnt[static_cast<std::size_t>(jid)] == 0) {
            const char* name = mj_id2name(model.get(), mjOBJ_JOINT, jid);
            return fail("model_descriptor_mismatch",
                        fmt::format("Compiled MuJoCo model contains extra joint '{}' (id={}) absent from descriptor initial_state.",
                                    name ? name : "<unnamed>", jid));
        }
    }
    for (int k = 0; k < model->nq; ++k) {
        if (covered_qpos[static_cast<std::size_t>(k)] == 0) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Compiled MuJoCo model has unaccounted qpos index {}.", k));
        }
    }
    for (int k = 0; k < model->nv; ++k) {
        if (covered_qvel[static_cast<std::size_t>(k)] == 0) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Compiled MuJoCo model has unaccounted qvel index {}.", k));
        }
    }

    // Verify exact 1:1 actuator control_index, name, target joint, and limit correspondence.
    if (contract.actuators.size() != static_cast<std::size_t>(model->nu)) {
        return fail("model_descriptor_mismatch",
                    fmt::format("Actuator count mismatch: model nu={}, descriptor actuators={}.",
                                model->nu, contract.actuators.size()));
    }
    std::vector<std::uint8_t> covered_ctrl(static_cast<std::size_t>(std::max<mjtSize>(0, model->nu)), 0);
    for (const PhysicsBundleActuatorContract& act : contract.actuators) {
        if (act.control_index < 0 || act.control_index >= model->nu) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Actuator '{}' control_index {} is out of range [0, {}).",
                                    act.actuator_name, act.control_index, model->nu));
        }
        const int idx = act.control_index;
        if (covered_ctrl[static_cast<std::size_t>(idx)] != 0) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Duplicate actuator control_index {} for '{}'.", idx, act.actuator_name));
        }
        covered_ctrl[static_cast<std::size_t>(idx)] = 1;

        const char* mj_act_name = mj_id2name(model.get(), mjOBJ_ACTUATOR, idx);
        const std::string actual_act_name = mj_act_name != nullptr ? mj_act_name : std::string{};
        if (actual_act_name != act.actuator_name) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Actuator[{}] name mismatch: model='{}', descriptor='{}'.",
                                    idx, actual_act_name, act.actuator_name));
        }
        if (model->actuator_trntype[idx] != mjTRN_JOINT &&
            model->actuator_trntype[idx] != mjTRN_JOINTINPARENT) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Actuator '{}' does not use joint transmission (trntype={}).",
                                    act.actuator_name, model->actuator_trntype[idx]));
        }
        const int target_jid = model->actuator_trnid[2 * idx];
        const char* mj_jname = (target_jid >= 0 && target_jid < model->njnt)
                                       ? mj_id2name(model.get(), mjOBJ_JOINT, target_jid)
                                       : nullptr;
        const std::string actual_jname = mj_jname != nullptr ? mj_jname : std::string{};
        if (actual_jname != act.runtime_joint_name) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Actuator '{}' targets joint '{}', expected '{}'.",
                                    act.actuator_name, actual_jname, act.runtime_joint_name));
        }

        const bool is_affine = EndsWith(act.actuator_name, "_affine");
        const bool is_position = EndsWith(act.actuator_name, "_position");
        if (is_affine) {
            if (model->actuator_forcelimited[idx] != 0) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Affine actuator '{}' unexpectedly has actuator force limits enabled.",
                                        act.actuator_name));
            }
            if (act.has_control_range) {
                if (model->actuator_ctrllimited[idx] == 0 ||
                    std::abs(model->actuator_ctrlrange[2 * idx + 0] - act.control_lower_limit) > num_tol ||
                    std::abs(model->actuator_ctrlrange[2 * idx + 1] - act.control_upper_limit) > num_tol) {
                    return fail("model_descriptor_mismatch",
                                fmt::format("Affine actuator '{}' ctrlrange disagrees with descriptor.",
                                            act.actuator_name));
                }
            } else if (act.affine_inherit_range <= 0.0 && model->actuator_ctrllimited[idx] != 0) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Unbounded affine actuator '{}' unexpectedly has ctrllimited enabled.",
                                        act.actuator_name));
            }
        } else {
            if (act.has_control_range) {
                if (model->actuator_ctrllimited[idx] == 0 ||
                    std::abs(model->actuator_ctrlrange[2 * idx + 0] - act.control_lower_limit) > num_tol ||
                    std::abs(model->actuator_ctrlrange[2 * idx + 1] - act.control_upper_limit) > num_tol) {
                    return fail("model_descriptor_mismatch",
                                fmt::format("Actuator '{}' ctrlrange disagrees with descriptor [{:.17g}, {:.17g}].",
                                            act.actuator_name, act.control_lower_limit, act.control_upper_limit));
                }
            } else if (!is_position && act.effort_limit > 0.0) {
                if (model->actuator_ctrllimited[idx] == 0 ||
                    std::abs(model->actuator_ctrlrange[2 * idx + 0] + act.effort_limit) > num_tol ||
                    std::abs(model->actuator_ctrlrange[2 * idx + 1] - act.effort_limit) > num_tol) {
                    return fail("model_descriptor_mismatch",
                                fmt::format("Actuator '{}' effort-derived ctrlrange disagrees with descriptor.",
                                            act.actuator_name));
                }
            } else if (model->actuator_ctrllimited[idx] != 0) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Unbounded actuator '{}' unexpectedly has ctrllimited enabled.",
                                        act.actuator_name));
            }

            if (act.has_force_range) {
                if (model->actuator_forcelimited[idx] == 0 ||
                    std::abs(model->actuator_forcerange[2 * idx + 0] - act.force_lower_limit) > num_tol ||
                    std::abs(model->actuator_forcerange[2 * idx + 1] - act.force_upper_limit) > num_tol) {
                    return fail("model_descriptor_mismatch",
                                fmt::format("Actuator '{}' forcerange disagrees with descriptor [{:.17g}, {:.17g}].",
                                            act.actuator_name, act.force_lower_limit, act.force_upper_limit));
                }
            } else if (act.effort_limit > 0.0) {
                if (model->actuator_forcelimited[idx] == 0 ||
                    std::abs(model->actuator_forcerange[2 * idx + 0] + act.effort_limit) > num_tol ||
                    std::abs(model->actuator_forcerange[2 * idx + 1] - act.effort_limit) > num_tol) {
                    return fail("model_descriptor_mismatch",
                                fmt::format("Actuator '{}' effort-derived forcerange disagrees with descriptor.",
                                            act.actuator_name));
                }
            } else if (model->actuator_forcelimited[idx] != 0) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Unbounded actuator '{}' unexpectedly has forcelimited enabled.",
                                        act.actuator_name));
            }
        }
        if (!std::isfinite(act.initial_ctrl)) {
            return fail("initial_state_mismatch",
                        fmt::format("Actuator '{}' has non-finite initial_ctrl.", act.actuator_name));
        }
    }

    // 3. Allocate mjData, preserve untouched qpos0, reset runtime state, and apply authoritative initial_state.
    std::unique_ptr<mjData, DataDeleter> data(mj_makeData(model.get()));
    if (!data) {
        return fail("model_load_failed", "MuJoCo failed to allocate mjData for verified bundle model.");
    }

    if (model->nq > 0 && model->qpos0 != nullptr) {
        report.qpos0.assign(model->qpos0, model->qpos0 + model->nq);
    }

    mj_resetData(model.get(), data.get());
    data->time = 0.0;
    for (int eq_id : dynamic_eq_ids) {
        data->eq_active[eq_id] = 0;
    }
    if (model->nbody > 0) {
        std::fill_n(data->xfrc_applied, static_cast<std::size_t>(6) * static_cast<std::size_t>(model->nbody), 0.0);
    }
    if (model->nv > 0) {
        std::fill_n(data->qfrc_applied, static_cast<std::size_t>(model->nv), 0.0);
    }
    if (model->nu > 0) {
        std::fill_n(data->ctrl, static_cast<std::size_t>(model->nu), 0.0);
    }
    if (model->na > 0) {
        std::fill_n(data->act, static_cast<std::size_t>(model->na), 0.0);
    }

    for (const ResolvedFloatingBase& fb : resolved_fbs) {
        const auto& s = *fb.spec;
        data->qpos[fb.qadr + 0] = s.position_m[0];
        data->qpos[fb.qadr + 1] = s.position_m[1];
        data->qpos[fb.qadr + 2] = s.position_m[2];
        data->qpos[fb.qadr + 3] = fb.canonical_quat.w();
        data->qpos[fb.qadr + 4] = fb.canonical_quat.x();
        data->qpos[fb.qadr + 5] = fb.canonical_quat.y();
        data->qpos[fb.qadr + 6] = fb.canonical_quat.z();
        data->qvel[fb.dadr + 0] = s.linear_velocity_world_mps[0];
        data->qvel[fb.dadr + 1] = s.linear_velocity_world_mps[1];
        data->qvel[fb.dadr + 2] = s.linear_velocity_world_mps[2];
        const Eigen::Vector3d ang_world(
                s.angular_velocity_world_radps[0],
                s.angular_velocity_world_radps[1],
                s.angular_velocity_world_radps[2]);
        const Eigen::Vector3d ang_body = fb.canonical_quat.conjugate() * ang_world;
        data->qvel[fb.dadr + 3] = ang_body.x();
        data->qvel[fb.dadr + 4] = ang_body.y();
        data->qvel[fb.dadr + 5] = ang_body.z();
    }
    for (const ResolvedScalarJoint& j : resolved_joints) {
        data->qpos[j.qadr] = j.spec->initial_position;
        data->qvel[j.dadr] = j.spec->initial_velocity;
    }
    for (const PhysicsBundleActuatorContract& act : contract.actuators) {
        data->ctrl[act.control_index] = act.initial_ctrl;
    }

    // 4. Defense-in-depth cross-check against MJCF <key name="initial_state"> when present.
    const int key_id = mj_name2id(model.get(), mjOBJ_KEY, "initial_state");
    if (key_id >= 0) {
        report.has_initial_state_keyframe = true;
        if (!std::isfinite(model->key_time[key_id]) || std::abs(model->key_time[key_id]) > key_tol) {
            return fail("initial_state_mismatch",
                        fmt::format("MJCF keyframe 'initial_state' time ({:.17g}) must be 0.0.",
                                    model->key_time[key_id]));
        }
        const mjtNum* kqpos = model->key_qpos + static_cast<std::size_t>(key_id) * static_cast<std::size_t>(model->nq);
        const mjtNum* kqvel = model->key_qvel + static_cast<std::size_t>(key_id) * static_cast<std::size_t>(model->nv);
        const mjtNum* kctrl = model->key_ctrl + static_cast<std::size_t>(key_id) * static_cast<std::size_t>(model->nu);
        double max_qpos_diff = 0.0;
        double max_qvel_diff = 0.0;
        double max_ctrl_diff = 0.0;
        for (int i = 0; i < model->nq; ++i) {
            if (!std::isfinite(kqpos[i])) {
                return fail("initial_state_mismatch",
                            fmt::format("MJCF keyframe 'initial_state' contains non-finite qpos[{}].", i));
            }
            max_qpos_diff = std::max(max_qpos_diff, std::abs(data->qpos[i] - kqpos[i]));
        }
        for (int i = 0; i < model->nv; ++i) {
            if (!std::isfinite(kqvel[i])) {
                return fail("initial_state_mismatch",
                            fmt::format("MJCF keyframe 'initial_state' contains non-finite qvel[{}].", i));
            }
            max_qvel_diff = std::max(max_qvel_diff, std::abs(data->qvel[i] - kqvel[i]));
        }
        for (int i = 0; i < model->nu; ++i) {
            if (!std::isfinite(kctrl[i])) {
                return fail("initial_state_mismatch",
                            fmt::format("MJCF keyframe 'initial_state' contains non-finite ctrl[{}].", i));
            }
            max_ctrl_diff = std::max(max_ctrl_diff, std::abs(data->ctrl[i] - kctrl[i]));
        }
        report.max_keyframe_qpos_diff = max_qpos_diff;
        report.max_keyframe_qvel_diff = max_qvel_diff;
        report.max_keyframe_ctrl_diff = max_ctrl_diff;
        if (max_qpos_diff > key_tol || max_qvel_diff > key_tol || max_ctrl_diff > key_tol) {
            return fail("initial_state_mismatch",
                        fmt::format("MJCF keyframe 'initial_state' disagrees with authoritative descriptor "
                                    "initial_state beyond tolerance {:.3e} (qpos_diff={:.3e}, qvel_diff={:.3e}, "
                                    "ctrl_diff={:.3e}).",
                                    key_tol, max_qpos_diff, max_qvel_diff, max_ctrl_diff));
        }
    }

    // 5. Run mj_forward() at t=0 without advancing simulation time.
    mj_forward(model.get(), data.get());
    if (data->time != 0.0 ||
        !AllFiniteArray(data->qpos, model->nq) ||
        !AllFiniteArray(data->qvel, model->nv) ||
        !AllFiniteArray(data->ctrl, model->nu) ||
        !AllFiniteArray(data->xpos, 3 * model->nbody) ||
        !AllFiniteArray(data->xquat, 4 * model->nbody)) {
        return fail("initial_state_mismatch",
                    "mj_forward() produced non-finite t=0 state or advanced simulation time.");
    }

    if (model->nq > 0 && data->qpos != nullptr) {
        report.initial_qpos.assign(data->qpos, data->qpos + model->nq);
    }
    if (model->nv > 0 && data->qvel != nullptr) {
        report.initial_qvel.assign(data->qvel, data->qvel + model->nv);
    }
    if (model->nu > 0 && data->ctrl != nullptr) {
        report.initial_ctrl.assign(data->ctrl, data->ctrl + model->nu);
    }
    report.contact_count = static_cast<std::uint64_t>(std::max<mjtSize>(0, data->ncon));

    report.link_world_poses.reserve(verified_bodies.size());
    for (const auto& [robot_name, link_name, runtime_body, body_id] : verified_bodies) {
        PhysicsBundleVerifiedLinkPose lp;
        lp.robot_name = robot_name;
        lp.link_name = link_name;
        lp.runtime_body_name = runtime_body;
        lp.position_m = {
                data->xpos[3 * body_id + 0],
                data->xpos[3 * body_id + 1],
                data->xpos[3 * body_id + 2]};
        lp.quaternion_wxyz = {
                data->xquat[4 * body_id + 0],
                data->xquat[4 * body_id + 1],
                data->xquat[4 * body_id + 2],
                data->xquat[4 * body_id + 3]};
        report.link_world_poses.push_back(std::move(lp));
    }

    report.ok = true;
    report.error_code = "ok";
    report.error.clear();
    if (out_model != nullptr) {
        *out_model = std::move(model);
    }
    if (out_data != nullptr) {
        *out_data = std::move(data);
    }
    if (out_report != nullptr) {
        *out_report = std::move(report);
    }
    return true;
}
#endif

bool VerifyCompiledBundle(const PhysicsBundleContract& contract,
                          PhysicsBundleVerificationReport* out_report) {
#ifdef GOBOT_HAS_MUJOCO
    return LoadAndVerifyBundleModel(contract, nullptr, nullptr, out_report);
#else
    (void)contract;
    if (out_report != nullptr) {
        *out_report = {};
        out_report->ok = false;
        out_report->error_code = "backend_unavailable";
        out_report->error = "MuJoCo CPU support is not compiled into this build.";
    }
    return false;
#endif
}

} // namespace gobot::mujoco_detail
