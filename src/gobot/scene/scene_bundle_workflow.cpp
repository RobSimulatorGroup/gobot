/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/scene_bundle_workflow.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#include "gobot/core/config/engine.hpp"
#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/sha256.hpp"

namespace gobot {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kQuatNormTolerance = 1e-4;
constexpr double kSo3Tolerance = 1e-3;

bool ReadWholeFileBinary(const std::filesystem::path& path,
                         std::string* out_bytes,
                         std::string* out_error) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        if (out_error) *out_error = "Failed to open '" + path.string() + "'.";
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (ifs.bad()) {
        if (out_error) *out_error = "I/O error while reading '" + path.string() + "'.";
        return false;
    }
    if (out_bytes) *out_bytes = oss.str();
    return true;
}

bool ParseJsonFileStrict(const std::filesystem::path& path,
                         Json* out_doc,
                         std::string* out_raw,
                         std::string* out_error) {
    std::string raw;
    if (!ReadWholeFileBinary(path, &raw, out_error)) {
        return false;
    }
    try {
        Json parsed = Json::parse(raw);
        if (out_doc) *out_doc = std::move(parsed);
        if (out_raw) *out_raw = std::move(raw);
        return true;
    } catch (const std::exception& e) {
        if (out_error) {
            *out_error = "Failed to parse JSON '" + path.string() + "': " + e.what();
        }
        return false;
    }
}

bool IsValidSha256Hex(std::string_view hex) noexcept {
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

bool IsSupportedV1JointTypeStr(std::string_view jt) noexcept {
    return jt == "fixed" || jt == "revolute" || jt == "continuous" ||
           jt == "prismatic" || jt == "floating";
}

bool ExtractFiniteDoubleArray(const Json& v, std::size_t expected_len, std::vector<double>* out) {
    if (!v.is_array() || v.size() != expected_len) {
        return false;
    }
    out->clear();
    out->reserve(expected_len);
    for (const auto& item : v) {
        if (!item.is_number()) {
            return false;
        }
        const double d = item.get<double>();
        if (!std::isfinite(d)) {
            return false;
        }
        out->push_back(d);
    }
    return true;
}

bool ValidatePoseJson(const Json& pose_json, const std::string& ctx, std::string* out_error) {
    if (!pose_json.is_object() ||
        !pose_json.contains("position_m") || !pose_json.contains("quaternion_wxyz")) {
        if (out_error) *out_error = ctx + ": missing position_m or quaternion_wxyz.";
        return false;
    }
    std::vector<double> pos;
    std::vector<double> q;
    if (!ExtractFiniteDoubleArray(pose_json["position_m"], 3, &pos)) {
        if (out_error) *out_error = ctx + ": invalid position_m.";
        return false;
    }
    if (!ExtractFiniteDoubleArray(pose_json["quaternion_wxyz"], 4, &q)) {
        if (out_error) *out_error = ctx + ": invalid quaternion_wxyz.";
        return false;
    }
    const double norm = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (!std::isfinite(norm) || std::abs(norm - 1.0) > kQuatNormTolerance) {
        if (out_error) *out_error = ctx + ": quaternion is not unit length.";
        return false;
    }
    return true;
}

bool ValidateSo3Matrix4Json(const Json& mat_json, const std::string& ctx, std::string* out_error) {
    std::vector<double> m;
    if (!ExtractFiniteDoubleArray(mat_json, 16, &m)) {
        if (out_error) *out_error = ctx + ": expected 16 finite doubles.";
        return false;
    }
    if (std::abs(m[12]) > 1e-6 || std::abs(m[13]) > 1e-6 ||
        std::abs(m[14]) > 1e-6 || std::abs(m[15] - 1.0) > 1e-6) {
        if (out_error) *out_error = ctx + ": invalid homogeneous bottom row.";
        return false;
    }
    const double r[3][3] = {
            {m[0], m[1], m[2]},
            {m[4], m[5], m[6]},
            {m[8], m[9], m[10]},
    };
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double dot = r[0][i] * r[0][j] + r[1][i] * r[1][j] + r[2][i] * r[2][j];
            const double target = (i == j) ? 1.0 : 0.0;
            if (!std::isfinite(dot) || std::abs(dot - target) > kSo3Tolerance) {
                if (out_error) *out_error = ctx + ": rotation block is not orthonormal.";
                return false;
            }
        }
    }
    const double det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1]) -
                       r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0]) +
                       r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    if (!std::isfinite(det) || std::abs(det - 1.0) > kSo3Tolerance) {
        if (out_error) *out_error = ctx + ": rotation determinant is not +1.";
        return false;
    }
    return true;
}

bool ValidateDescriptorJsonSemantics(const Json& desc,
                                     const std::map<std::string, std::pair<std::string, std::uint64_t>>& manifest_files,
                                     std::string* out_error) {
    auto fail = [&](const std::string& msg) -> bool {
        if (out_error) *out_error = msg;
        return false;
    };

    if (!desc.is_object()) {
        return fail("scene_descriptor.v1.json root must be an object.");
    }
    for (const char* req : {"schema_version", "provenance", "conventions", "physics_settings",
                            "robots", "cameras", "terrains", "loose_collision_shapes", "initial_state"}) {
        if (!desc.contains(req)) {
            return fail(std::string("scene_descriptor.v1.json missing required field '") + req + "'.");
        }
    }
    if (!desc["schema_version"].is_number_unsigned() ||
        desc["schema_version"].get<std::uint32_t>() != kReadOnlySceneDescriptorSchemaVersion) {
        return fail("scene_descriptor.v1.json has unsupported schema_version.");
    }
    if (!desc["robots"].is_array() || !desc["cameras"].is_array() ||
        !desc["terrains"].is_array() || !desc["loose_collision_shapes"].is_array()) {
        return fail("scene_descriptor.v1.json entity collections must be arrays.");
    }

    std::unordered_set<std::uint64_t> seen_ids;
    std::unordered_set<std::string> seen_keys;
    auto check_identity = [&](const Json& obj, const std::string& ctx, bool register_id = true) -> bool {
        if (!obj.is_object() ||
            !obj.contains("stable_id") || !obj["stable_id"].is_number_unsigned() ||
            !obj.contains("stable_key") || !obj["stable_key"].is_string() ||
            !obj.contains("stable_id_source") || !obj["stable_id_source"].is_string() ||
            !obj.contains("name") || !obj["name"].is_string() ||
            !obj.contains("scene_path") || !obj["scene_path"].is_string()) {
            return fail(ctx + ": malformed entity identity.");
        }
        const std::uint64_t sid = obj["stable_id"].get<std::uint64_t>();
        const std::string skey = obj["stable_key"].get<std::string>();
        const std::string src = obj["stable_id_source"].get<std::string>();
        if (sid == 0 || skey.empty()) {
            return fail(ctx + ": zero stable_id or empty stable_key.");
        }
        if (src != "path_fallback" && src != "authored" && src != "instance_scoped") {
            return fail(ctx + ": unknown stable_id_source '" + src + "'.");
        }
        if (register_id) {
            if (!seen_ids.insert(sid).second) {
                return fail(ctx + ": duplicate stable_id " + std::to_string(sid) + ".");
            }
            if (!seen_keys.insert(skey).second) {
                return fail(ctx + ": duplicate stable_key '" + skey + "'.");
            }
        }
        return true;
    };

    auto check_shape = [&](const Json& sh, const std::string& ctx) -> bool {
        if (!check_identity(sh, ctx)) return false;
        if (!sh.contains("type") || !sh["type"].is_string()) {
            return fail(ctx + ": missing shape type.");
        }
        const std::string stype = sh["type"].get<std::string>();
        if (sh.contains("local_pose") && !ValidatePoseJson(sh["local_pose"], ctx + ".local_pose", out_error)) {
            return false;
        }
        if (sh.contains("world_pose") && !ValidatePoseJson(sh["world_pose"], ctx + ".world_pose", out_error)) {
            return false;
        }
        if (stype == "box") {
            std::vector<double> sz;
            if (!sh.contains("box_size_m") || !ExtractFiniteDoubleArray(sh["box_size_m"], 3, &sz) ||
                sz[0] <= 0.0 || sz[1] <= 0.0 || sz[2] <= 0.0) {
                return fail(ctx + ": invalid box_size_m.");
            }
        } else if (stype == "sphere" || stype == "cylinder" || stype == "capsule") {
            if (!sh.contains("radius_m") || !sh["radius_m"].is_number() || sh["radius_m"].get<double>() <= 0.0) {
                return fail(ctx + ": invalid radius_m.");
            }
            if ((stype == "cylinder" || stype == "capsule") &&
                (!sh.contains("height_m") || !sh["height_m"].is_number() || sh["height_m"].get<double>() <= 0.0)) {
                return fail(ctx + ": invalid height_m.");
            }
        } else if (stype == "mesh") {
            if (sh.contains("mesh_asset_relpath") && sh["mesh_asset_relpath"].is_string()) {
                const std::string rel = sh["mesh_asset_relpath"].get<std::string>();
                if (!rel.empty()) {
                    const auto it = manifest_files.find(rel);
                    if (it == manifest_files.end()) {
                        return fail(ctx + ": mesh_asset_relpath '" + rel + "' missing from manifest.json.");
                    }
                    if (sh.contains("mesh_asset_sha256") && sh["mesh_asset_sha256"].is_string() &&
                        it->second.first != sh["mesh_asset_sha256"].get<std::string>()) {
                        return fail(ctx + ": mesh_asset_sha256 disagrees with manifest.json.");
                    }
                }
            }
        } else if (stype != "plane") {
            return fail(ctx + ": unknown shape type '" + stype + "'.");
        }
        return true;
    };

    for (std::size_t ri = 0; ri < desc["robots"].size(); ++ri) {
        const Json& r = desc["robots"][ri];
        const std::string rctx = "robots[" + std::to_string(ri) + "]";
        const bool standalone = r.value("standalone_rigid_body", false);
        if (!check_identity(r, rctx, !standalone)) return false;
        if (!r.contains("world_pose") || !ValidatePoseJson(r["world_pose"], rctx + ".world_pose", out_error)) {
            return false;
        }
        if (r.contains("links") && r["links"].is_array()) {
            for (std::size_t li = 0; li < r["links"].size(); ++li) {
                const Json& l = r["links"][li];
                const std::string lctx = rctx + ".links[" + std::to_string(li) + "]";
                if (!check_identity(l, lctx)) return false;
                if (!l.contains("local_pose") || !ValidatePoseJson(l["local_pose"], lctx + ".local_pose", out_error) ||
                    !l.contains("world_pose") || !ValidatePoseJson(l["world_pose"], lctx + ".world_pose", out_error)) {
                    return false;
                }
                if (l.contains("inertial")) {
                    if (!l["inertial"].is_object()) {
                        return fail(lctx + ".inertial must be an object.");
                    }
                    const Json& in = l["inertial"];
                    if (in.contains("mass_kg")) {
                        if (!in["mass_kg"].is_number() || !std::isfinite(in["mass_kg"].get<double>()) ||
                            in["mass_kg"].get<double>() < 0.0) {
                            return fail(lctx + ".inertial.mass_kg must be finite and non-negative.");
                        }
                    }
                    for (const char* vec_key : {"com_m", "diagonal", "off_diagonal"}) {
                        if (in.contains(vec_key)) {
                            std::vector<double> tmp;
                            if (!ExtractFiniteDoubleArray(in[vec_key], 3, &tmp)) {
                                return fail(lctx + ".inertial." + vec_key + " must contain 3 finite numbers.");
                            }
                        }
                    }
                    if (in.contains("inertia_quat_wxyz")) {
                        std::vector<double> iq;
                        if (!ExtractFiniteDoubleArray(in["inertia_quat_wxyz"], 4, &iq)) {
                            return fail(lctx + ".inertial.inertia_quat_wxyz must contain 4 finite numbers.");
                        }
                        const double norm =
                                std::sqrt(iq[0] * iq[0] + iq[1] * iq[1] + iq[2] * iq[2] + iq[3] * iq[3]);
                        if (!std::isfinite(norm) || std::abs(norm - 1.0) > kQuatNormTolerance) {
                            return fail(lctx + ".inertial.inertia_quat_wxyz must be unit length.");
                        }
                    }
                    if (in.contains("gravity_compensation") &&
                        (!in["gravity_compensation"].is_number() ||
                         !std::isfinite(in["gravity_compensation"].get<double>()))) {
                        return fail(lctx + ".inertial.gravity_compensation must be finite.");
                    }
                }
                if (l.contains("collision_shapes") && l["collision_shapes"].is_array()) {
                    for (std::size_t si = 0; si < l["collision_shapes"].size(); ++si) {
                        if (!check_shape(l["collision_shapes"][si], lctx + ".collision_shapes[" + std::to_string(si) + "]")) {
                            return false;
                        }
                    }
                }
            }
        }
        if (r.contains("joints") && r["joints"].is_array()) {
            for (std::size_t ji = 0; ji < r["joints"].size(); ++ji) {
                const Json& j = r["joints"][ji];
                const std::string jctx = rctx + ".joints[" + std::to_string(ji) + "]";
                if (!check_identity(j, jctx)) return false;
                if (!j.contains("joint_type") || !j["joint_type"].is_string() ||
                    !IsSupportedV1JointTypeStr(j["joint_type"].get<std::string>())) {
                    return fail(jctx + ": unsupported v1 joint_type.");
                }
                if (!j.contains("local_pose") || !ValidatePoseJson(j["local_pose"], jctx + ".local_pose", out_error) ||
                    !j.contains("world_pose") || !ValidatePoseJson(j["world_pose"], jctx + ".world_pose", out_error)) {
                    return false;
                }
                if (j.contains("axis")) {
                    std::vector<double> axis;
                    if (!ExtractFiniteDoubleArray(j["axis"], 3, &axis)) {
                        return fail(jctx + ".axis must contain 3 finite numbers.");
                    }
                }
                if (j.contains("limits")) {
                    if (!j["limits"].is_object()) {
                        return fail(jctx + ".limits must be an object.");
                    }
                    const Json& lim = j["limits"];
                    for (const char* k : {"lower", "upper", "effort", "velocity",
                                          "stiffness", "damping", "compliance", "damping_ratio"}) {
                        if (lim.contains(k) &&
                            (!lim[k].is_number() || !std::isfinite(lim[k].get<double>()))) {
                            return fail(jctx + ".limits." + k + " must be finite.");
                        }
                    }
                }
                if (j.contains("dynamics")) {
                    if (!j["dynamics"].is_object()) {
                        return fail(jctx + ".dynamics must be an object.");
                    }
                    const Json& dyn = j["dynamics"];
                    for (const char* k : {"damping", "armature", "friction_loss"}) {
                        if (dyn.contains(k) &&
                            (!dyn[k].is_number() || !std::isfinite(dyn[k].get<double>()))) {
                            return fail(jctx + ".dynamics." + k + " must be finite.");
                        }
                    }
                }
            }
        }
        if (r.contains("attachment_pads") && r["attachment_pads"].is_array()) {
            for (std::size_t pi = 0; pi < r["attachment_pads"].size(); ++pi) {
                const Json& p = r["attachment_pads"][pi];
                const std::string pctx = rctx + ".attachment_pads[" + std::to_string(pi) + "]";
                if (!check_identity(p, pctx)) return false;
                if (!p.contains("local_pose") || !ValidatePoseJson(p["local_pose"], pctx + ".local_pose", out_error) ||
                    !p.contains("world_pose") || !ValidatePoseJson(p["world_pose"], pctx + ".world_pose", out_error)) {
                    return false;
                }
                if (p.contains("overload_limits") && p["overload_limits"].is_object()) {
                    const Json& lim = p["overload_limits"];
                    for (const char* k : {"max_normal_tension_n", "max_tangential_shear_n",
                                          "max_peel_moment_nm", "max_twist_moment_nm"}) {
                        if (!lim.contains(k) || !lim[k].is_number() || lim[k].get<double>() <= 0.0) {
                            return fail(pctx + ".overload_limits." + k + " must be positive.");
                        }
                    }
                    for (const char* k : {"max_total_force_n", "max_total_torque_nm"}) {
                        if (lim.contains(k)) {
                            if (!lim[k].is_number() || !std::isfinite(lim[k].get<double>()) ||
                                lim[k].get<double>() < 0.0) {
                                return fail(pctx + ".overload_limits." + k + " must be finite and non-negative.");
                            }
                        }
                    }
                    if (!lim.contains("overload_break_time_s") || !lim["overload_break_time_s"].is_number() ||
                        lim["overload_break_time_s"].get<double>() < 0.0) {
                        return fail(pctx + ".overload_limits.overload_break_time_s must be non-negative.");
                    }
                }
            }
        }
        if (r.contains("sensors") && r["sensors"].is_array()) {
            for (std::size_t si = 0; si < r["sensors"].size(); ++si) {
                const Json& s = r["sensors"][si];
                const std::string sctx = rctx + ".sensors[" + std::to_string(si) + "]";
                if (!check_identity(s, sctx)) return false;
            }
        }
    }

    for (std::size_t ti = 0; ti < desc["terrains"].size(); ++ti) {
        if (!check_identity(desc["terrains"][ti], "terrains[" + std::to_string(ti) + "]")) {
            return false;
        }
    }

    for (std::size_t si = 0; si < desc["loose_collision_shapes"].size(); ++si) {
        if (!check_shape(desc["loose_collision_shapes"][si],
                         "loose_collision_shapes[" + std::to_string(si) + "]")) {
            return false;
        }
    }
    if (desc.contains("loose_sensors") && desc["loose_sensors"].is_array()) {
        for (std::size_t si = 0; si < desc["loose_sensors"].size(); ++si) {
            if (!check_identity(desc["loose_sensors"][si], "loose_sensors[" + std::to_string(si) + "]")) {
                return false;
            }
        }
    }

    for (std::size_t ci = 0; ci < desc["cameras"].size(); ++ci) {
        const Json& c = desc["cameras"][ci];
        const std::string cctx = "cameras[" + std::to_string(ci) + "]";
        if (!check_identity(c, cctx)) return false;
        if (!c.contains("world_pose") || !ValidatePoseJson(c["world_pose"], cctx + ".world_pose", out_error)) {
            return false;
        }
        if (!c.contains("extrinsics") || !c["extrinsics"].is_object()) {
            return fail(cctx + ": missing extrinsics.");
        }
        const Json& ext = c["extrinsics"];
        for (const char* mat_key : {"world_from_camera_gl", "world_from_optical", "world_from_opencv"}) {
            if (!ext.contains(mat_key) || !ValidateSo3Matrix4Json(ext[mat_key], cctx + "." + mat_key, out_error)) {
                return false;
            }
        }
    }

    return true;
}

SceneValidationReport BuildValidationReportFromExtract(const ReadOnlySceneExportResult& extracted) {
    SceneValidationReport report;
    report.ok = extracted.ok;
    report.error_code = extracted.error_code;
    report.error = extracted.error;
    report.build_real_precision = ReadOnlySceneExtractor::GetBuildRealPrecision();
    report.allow_f32_preview = false;
    report.diagnostics = extracted.diagnostics;
    report.initial_self_contact_check = extracted.initial_self_contact_check;

    for (const auto& diag : extracted.diagnostics) {
        if (diag.severity == PhysicsSceneCompileSeverity::Error) {
            ++report.error_count;
        } else {
            ++report.warning_count;
        }
    }

    if (!extracted.ok) {
        return report;
    }

    const ReadOnlySceneDescriptor& d = extracted.descriptor;
    report.build_real_precision = d.provenance.build_real_precision;
    report.allow_f32_preview = d.provenance.allow_f32_preview;
    report.source_scene_path = d.provenance.source_scene_path;
    const std::string desc_text = ReadOnlySceneExtractor::ToJson(d).dump(2) + "\n";
    report.descriptor_sha256 = Sha256Hex(desc_text);
    report.robot_count = d.robots.size();
    report.camera_count = d.cameras.size();
    report.terrain_count = d.terrains.size();
    report.loose_collision_shape_count = d.loose_collision_shapes.size();
    report.referenced_scene_count = d.provenance.referenced_scenes.size();
    report.referenced_resource_count = d.provenance.referenced_resources.size();
    report.has_compiled_mujoco_artifact = d.compiled_physics_artifact.has_value();

    std::set<std::string> fallback_paths;
    auto inspect_id = [&](const EntityIdentityDescriptor& id) {
        if (id.stable_id_source == StableIdentitySource::PathFallback) {
            fallback_paths.insert(id.scene_path);
        }
    };

    for (const auto& r : d.robots) {
        if (!r.standalone_rigid_body) {
            inspect_id(r.identity);
        }
        report.link_count += r.links.size();
        report.joint_count += r.joints.size();
        report.attachment_pad_count += r.attachment_pads.size();
        for (const auto& l : r.links) {
            inspect_id(l.identity);
            for (const auto& s : l.collision_shapes) {
                inspect_id(s.identity);
            }
        }
        for (const auto& j : r.joints) {
            inspect_id(j.identity);
        }
        for (const auto& p : r.attachment_pads) {
            inspect_id(p.identity);
        }
        for (const auto& s : r.sensors) {
            inspect_id(s.identity);
        }
    }
    for (const auto& c : d.cameras) {
        inspect_id(c.identity);
    }
    for (const auto& t : d.terrains) {
        inspect_id(t.identity);
    }
    for (const auto& s : d.loose_collision_shapes) {
        inspect_id(s.identity);
    }
    for (const auto& s : d.loose_sensors) {
        inspect_id(s.identity);
    }

    report.path_fallback_entity_paths.assign(fallback_paths.begin(), fallback_paths.end());
    return report;
}

SceneBundleExportReport FinalizeExportReport(ReadOnlySceneExportResult extracted,
                                             const std::string& output_dir,
                                             const ReadOnlySceneBundleWriteOptions& write_options) {
    SceneBundleExportReport report;
    report.build_real_precision = ReadOnlySceneExtractor::GetBuildRealPrecision();
    report.allow_f32_preview = false;
    report.output_dir = output_dir;
    report.initial_self_contact_check = extracted.initial_self_contact_check;

    if (!extracted.ok) {
        report.ok = false;
        report.error_code = extracted.error_code;
        report.error = extracted.error;
        report.extracted = std::move(extracted);
        return report;
    }

    if (!output_dir.empty()) {
        std::string write_err;
        bool write_cancelled = false;
        if (!ReadOnlySceneExtractor::WriteBundle(
                    extracted, output_dir, &write_err, write_options, &write_cancelled)) {
            report.ok = false;
            report.error_code = write_cancelled ? ReadOnlySceneExportErrorCode::Cancelled
                                                : ReadOnlySceneExportErrorCode::IoError;
            report.error = std::move(write_err);
            report.extracted = std::move(extracted);
            return report;
        }
    }

    const ReadOnlySceneDescriptor& d = extracted.descriptor;
    const std::string desc_text = ReadOnlySceneExtractor::ToJson(d).dump(2) + "\n";
    report.ok = true;
    report.error_code = ReadOnlySceneExportErrorCode::Ok;
    report.schema_version = d.schema_version;
    report.build_real_precision = d.provenance.build_real_precision;
    report.allow_f32_preview = d.provenance.allow_f32_preview;
    report.source_scene_path = d.provenance.source_scene_path;
    report.descriptor_sha256 = Sha256Hex(desc_text);
    report.robot_count = d.robots.size();
    report.camera_count = d.cameras.size();
    report.loose_collision_shape_count = d.loose_collision_shapes.size();
    report.referenced_scene_count = d.provenance.referenced_scenes.size();
    report.referenced_resource_count = d.provenance.referenced_resources.size();
    report.has_compiled_mujoco_artifact = d.compiled_physics_artifact.has_value();
    report.extracted = std::move(extracted);
    return report;
}

double PositionDistanceMeters(const Json& pose_a, const Json& pose_b) {
    std::vector<double> pa;
    std::vector<double> pb;
    if (!pose_a.is_object() || !pose_b.is_object() ||
        !pose_a.contains("position_m") || !pose_b.contains("position_m") ||
        !ExtractFiniteDoubleArray(pose_a["position_m"], 3, &pa) ||
        !ExtractFiniteDoubleArray(pose_b["position_m"], 3, &pb)) {
        return std::numeric_limits<double>::infinity();
    }
    const double dx = pa[0] - pb[0];
    const double dy = pa[1] - pb[1];
    const double dz = pa[2] - pb[2];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

double QuaternionAngleDeg(const Json& q_a_json, const Json& q_b_json) {
    std::vector<double> qa;
    std::vector<double> qb;
    if (!ExtractFiniteDoubleArray(q_a_json, 4, &qa) || !ExtractFiniteDoubleArray(q_b_json, 4, &qb)) {
        return std::numeric_limits<double>::infinity();
    }
    const double na = std::sqrt(qa[0] * qa[0] + qa[1] * qa[1] + qa[2] * qa[2] + qa[3] * qa[3]);
    const double nb = std::sqrt(qb[0] * qb[0] + qb[1] * qb[1] + qb[2] * qb[2] + qb[3] * qb[3]);
    if (na < 1e-12 || nb < 1e-12) {
        return std::numeric_limits<double>::infinity();
    }
    double dot = (qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3]) / (na * nb);
    dot = std::clamp(std::abs(dot), 0.0, 1.0);
    return 2.0 * std::acos(dot) * (180.0 / kPi);
}

double PoseAngleDeg(const Json& pose_a, const Json& pose_b) {
    if (!pose_a.is_object() || !pose_b.is_object() ||
        !pose_a.contains("quaternion_wxyz") || !pose_b.contains("quaternion_wxyz")) {
        return std::numeric_limits<double>::infinity();
    }
    return QuaternionAngleDeg(pose_a["quaternion_wxyz"], pose_b["quaternion_wxyz"]);
}

void CompareScalarField(const std::string& field_name,
                        const Json& a,
                        const Json& b,
                        double tol,
                        std::vector<SceneBundleFieldDelta>* deltas) {
    if (a.is_number() && b.is_number()) {
        const double va = a.get<double>();
        const double vb = b.get<double>();
        const double diff = std::abs(va - vb);
        if (!std::isfinite(diff) || diff > tol) {
            deltas->push_back(SceneBundleFieldDelta{field_name, a, b, diff});
        }
        return;
    }
    if (a != b) {
        deltas->push_back(SceneBundleFieldDelta{field_name, a, b, std::nullopt});
    }
}

void CompareNumericArrayField(const std::string& field_name,
                              const Json& a,
                              const Json& b,
                              double tol,
                              std::vector<SceneBundleFieldDelta>* deltas) {
    if (!a.is_array() || !b.is_array() || a.size() != b.size()) {
        if (a != b) {
            deltas->push_back(SceneBundleFieldDelta{field_name, a, b, std::nullopt});
        }
        return;
    }
    double max_diff = 0.0;
    bool all_numeric = true;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!a[i].is_number() || !b[i].is_number()) {
            all_numeric = false;
            break;
        }
        max_diff = std::max(max_diff, std::abs(a[i].get<double>() - b[i].get<double>()));
    }
    if (!all_numeric) {
        if (a != b) {
            deltas->push_back(SceneBundleFieldDelta{field_name, a, b, std::nullopt});
        }
        return;
    }
    if (!std::isfinite(max_diff) || max_diff > tol) {
        deltas->push_back(SceneBundleFieldDelta{field_name, a, b, max_diff});
    }
}

void ComparePoseField(const std::string& field_name,
                      const Json& a,
                      const Json& b,
                      const SceneBundleDiffOptions& opts,
                      bool* out_moved,
                      std::vector<SceneBundleFieldDelta>* deltas) {
    if (a.is_null() && b.is_null()) {
        return;
    }
    if (a.is_null() != b.is_null()) {
        *out_moved = true;
        deltas->push_back(SceneBundleFieldDelta{field_name, a, b, std::nullopt});
        return;
    }
    const double pos_delta = PositionDistanceMeters(a, b);
    const double ang_delta = PoseAngleDeg(a, b);
    if (!std::isfinite(pos_delta) || pos_delta > opts.position_tolerance_m) {
        *out_moved = true;
        deltas->push_back(SceneBundleFieldDelta{
                field_name + ".position_m", a["position_m"], b["position_m"], pos_delta});
    }
    if (!std::isfinite(ang_delta) || ang_delta > opts.angle_tolerance_deg) {
        *out_moved = true;
        deltas->push_back(SceneBundleFieldDelta{
                field_name + ".quaternion_wxyz", a["quaternion_wxyz"], b["quaternion_wxyz"], ang_delta});
    }
}

void CompareMaterialFields(const std::string& prefix,
                           const Json& a,
                           const Json& b,
                           const SceneBundleDiffOptions& opts,
                           std::vector<SceneBundleFieldDelta>* deltas) {
    if (!a.is_object() || !b.is_object()) {
        if (a != b) {
            deltas->push_back(SceneBundleFieldDelta{prefix, a, b, std::nullopt});
        }
        return;
    }
    for (const char* k : {"sliding_friction", "torsional_friction", "rolling_friction",
                          "restitution", "contact_compliance", "contact_damping"}) {
        CompareScalarField(prefix + "." + k, a.value(k, Json()), b.value(k, Json()), opts.param_tolerance, deltas);
    }
    for (const char* k : {"contact_friction_mode", "contact_priority"}) {
        if (a.value(k, Json()) != b.value(k, Json())) {
            deltas->push_back(SceneBundleFieldDelta{prefix + "." + k, a.value(k, Json()), b.value(k, Json()), std::nullopt});
        }
    }
    CompareNumericArrayField(prefix + ".contact_impedance",
                             a.value("contact_impedance", Json::array()),
                             b.value("contact_impedance", Json::array()),
                             opts.param_tolerance,
                             deltas);
}

struct DescriptorNameResolver {
    std::unordered_map<std::string, std::string> robot_name_to_key;
    // robot_stable_key + "\n" + link_name -> link_stable_key
    std::unordered_map<std::string, std::string> link_name_to_key;
    // robot_stable_key + "\n" + joint_name -> joint_stable_key
    std::unordered_map<std::string, std::string> joint_name_to_key;

    static DescriptorNameResolver Build(const Json& desc) {
        DescriptorNameResolver res;
        if (!desc.contains("robots") || !desc["robots"].is_array()) {
            return res;
        }
        for (const auto& r : desc["robots"]) {
            const std::string rname = r.value("name", std::string{});
            const std::string rkey = r.value("stable_key", std::string{});
            if (!rname.empty() && !rkey.empty()) {
                res.robot_name_to_key[rname] = rkey;
            }
            if (r.contains("links") && r["links"].is_array()) {
                for (const auto& l : r["links"]) {
                    const std::string lname = l.value("name", std::string{});
                    const std::string lkey = l.value("stable_key", std::string{});
                    if (!lname.empty() && !lkey.empty()) {
                        res.link_name_to_key[rkey + "\n" + lname] = lkey;
                    }
                }
            }
            if (r.contains("joints") && r["joints"].is_array()) {
                for (const auto& j : r["joints"]) {
                    const std::string jname = j.value("name", std::string{});
                    const std::string jkey = j.value("stable_key", std::string{});
                    if (!jname.empty() && !jkey.empty()) {
                        res.joint_name_to_key[rkey + "\n" + jname] = jkey;
                    }
                }
            }
        }
        return res;
    }

    std::string ResolveRobotKey(const std::string& robot_name) const {
        if (robot_name.empty()) return {};
        const auto it = robot_name_to_key.find(robot_name);
        return it != robot_name_to_key.end() ? it->second : robot_name;
    }

    std::string ResolveLinkKey(const std::string& robot_key, const std::string& link_name) const {
        if (link_name.empty()) return {};
        const auto it = link_name_to_key.find(robot_key + "\n" + link_name);
        return it != link_name_to_key.end() ? it->second : link_name;
    }

    std::string ResolveJointKey(const std::string& robot_key, const std::string& joint_name) const {
        if (joint_name.empty()) return {};
        const auto it = joint_name_to_key.find(robot_key + "\n" + joint_name);
        return it != joint_name_to_key.end() ? it->second : joint_name;
    }
};

struct FlattenedEntity {
    std::string kind;
    std::string stable_key;
    std::uint64_t stable_id{0};
    std::string stable_id_source;
    std::string name;
    std::string scene_path;
    std::string semantic_label;
    std::vector<std::string> persistent_groups;
    std::string owner_robot_key;
    std::string owner_link_key;
    Json payload;
};

using EntityMapKey = std::pair<std::string, std::string>; // (kind, stable_key)

FlattenedEntity MakeFlatEntity(const std::string& kind,
                               const Json& obj,
                               const std::string& owner_robot_key = {},
                               const std::string& owner_link_key = {}) {
    FlattenedEntity e;
    e.kind = kind;
    e.stable_key = obj.value("stable_key", std::string{});
    e.stable_id = obj.value("stable_id", static_cast<std::uint64_t>(0));
    e.stable_id_source = obj.value("stable_id_source", std::string{"path_fallback"});
    e.name = obj.value("name", std::string{});
    e.scene_path = obj.value("scene_path", std::string{});
    e.semantic_label = obj.value("semantic_label", std::string{});
    if (obj.contains("persistent_groups") && obj["persistent_groups"].is_array()) {
        for (const auto& g : obj["persistent_groups"]) {
            if (g.is_string()) {
                e.persistent_groups.push_back(g.get<std::string>());
            }
        }
    }
    e.owner_robot_key = owner_robot_key;
    e.owner_link_key = owner_link_key;
    e.payload = obj;
    return e;
}

std::map<EntityMapKey, FlattenedEntity> ExtractFlattenedEntities(const Json& desc) {
    std::map<EntityMapKey, FlattenedEntity> out;
    if (desc.contains("robots") && desc["robots"].is_array()) {
        for (const auto& r : desc["robots"]) {
            const std::string rkey = r.value("stable_key", std::string{});
            out.emplace(EntityMapKey{"robot", rkey}, MakeFlatEntity("robot", r));
            if (r.contains("links") && r["links"].is_array()) {
                for (const auto& l : r["links"]) {
                    const std::string lkey = l.value("stable_key", std::string{});
                    out.emplace(EntityMapKey{"link", lkey}, MakeFlatEntity("link", l, rkey));
                    if (l.contains("collision_shapes") && l["collision_shapes"].is_array()) {
                        for (const auto& s : l["collision_shapes"]) {
                            const std::string skey = s.value("stable_key", std::string{});
                            out.emplace(EntityMapKey{"collision_shape", skey},
                                        MakeFlatEntity("collision_shape", s, rkey, lkey));
                        }
                    }
                }
            }
            if (r.contains("joints") && r["joints"].is_array()) {
                for (const auto& j : r["joints"]) {
                    const std::string jkey = j.value("stable_key", std::string{});
                    out.emplace(EntityMapKey{"joint", jkey}, MakeFlatEntity("joint", j, rkey));
                }
            }
            if (r.contains("attachment_pads") && r["attachment_pads"].is_array()) {
                for (const auto& p : r["attachment_pads"]) {
                    const std::string pkey = p.value("stable_key", std::string{});
                    out.emplace(EntityMapKey{"attachment_pad", pkey}, MakeFlatEntity("attachment_pad", p, rkey));
                }
            }
            if (r.contains("sensors") && r["sensors"].is_array()) {
                for (const auto& s : r["sensors"]) {
                    const std::string skey = s.value("stable_key", std::string{});
                    out.emplace(EntityMapKey{"sensor", skey}, MakeFlatEntity("sensor", s, rkey));
                }
            }
        }
    }
    if (desc.contains("cameras") && desc["cameras"].is_array()) {
        for (const auto& c : desc["cameras"]) {
            const std::string ckey = c.value("stable_key", std::string{});
            out.emplace(EntityMapKey{"camera", ckey}, MakeFlatEntity("camera", c));
        }
    }
    if (desc.contains("terrains") && desc["terrains"].is_array()) {
        for (const auto& t : desc["terrains"]) {
            const std::string tkey = t.value("stable_key", std::string{});
            out.emplace(EntityMapKey{"terrain", tkey}, MakeFlatEntity("terrain", t));
        }
    }
    if (desc.contains("loose_collision_shapes") && desc["loose_collision_shapes"].is_array()) {
        for (const auto& s : desc["loose_collision_shapes"]) {
            const std::string skey = s.value("stable_key", std::string{});
            out.emplace(EntityMapKey{"collision_shape", skey}, MakeFlatEntity("collision_shape", s));
        }
    }
    if (desc.contains("loose_sensors") && desc["loose_sensors"].is_array()) {
        for (const auto& s : desc["loose_sensors"]) {
            const std::string skey = s.value("stable_key", std::string{});
            out.emplace(EntityMapKey{"sensor", skey}, MakeFlatEntity("sensor", s));
        }
    }
    return out;
}

std::string ParentPathOf(const std::string& scene_path) {
    const std::size_t pos = scene_path.rfind('/');
    if (pos == std::string::npos || pos == 0) {
        return {};
    }
    return scene_path.substr(0, pos);
}

std::string FindMatchingReplacedScope(const std::string& stable_key,
                                      const std::string& scene_path,
                                      const std::vector<SceneBundleInstanceReplacement>& replacements) {
    for (const auto& rep : replacements) {
        if (!rep.before_stable_key.empty() &&
            (stable_key == rep.before_stable_key ||
             stable_key.rfind(rep.before_stable_key + "::", 0) == 0)) {
            return rep.before_stable_key;
        }
        if (!rep.after_stable_key.empty() &&
            (stable_key == rep.after_stable_key ||
             stable_key.rfind(rep.after_stable_key + "::", 0) == 0)) {
            return rep.after_stable_key;
        }
        if (!rep.scene_path.empty() &&
            (scene_path == rep.scene_path || scene_path.rfind(rep.scene_path + "/", 0) == 0)) {
            return !rep.stable_key.empty() ? rep.stable_key : rep.scene_path;
        }
    }
    return {};
}

std::vector<SceneBundleInstanceReplacement> DetectInstanceReplacements(const Json& before_desc,
                                                                       const Json& after_desc) {
    struct InstRecord {
        std::string stable_key;
        std::string name;
        std::string scene_path;
        std::string parent_scene_path;
        std::string source_scene_path;
    };

    auto collect = [](const Json& desc) -> std::vector<InstRecord> {
        std::vector<InstRecord> list;
        if (desc.contains("provenance") && desc["provenance"].is_object() &&
            desc["provenance"].contains("scene_instances") &&
            desc["provenance"]["scene_instances"].is_array()) {
            for (const auto& item : desc["provenance"]["scene_instances"]) {
                if (!item.is_object()) continue;
                InstRecord rec;
                rec.stable_key = item.value("stable_key", std::string{});
                rec.name = item.value("name", std::string{});
                rec.scene_path = item.value("scene_path", std::string{});
                rec.parent_scene_path = item.value("parent_scene_path", std::string{});
                rec.source_scene_path = item.value("source_scene_path", std::string{});
                if (!rec.source_scene_path.empty()) {
                    list.push_back(std::move(rec));
                }
            }
        }
        // Fallback for legacy S4.2 bundles without provenance.scene_instances: collect Robot3D source_scene_path.
        if (list.empty() && desc.contains("robots") && desc["robots"].is_array()) {
            for (const auto& r : desc["robots"]) {
                const std::string src = r.value("source_scene_path", std::string{});
                if (!src.empty()) {
                    InstRecord rec;
                    rec.stable_key = r.value("stable_key", std::string{});
                    rec.name = r.value("name", std::string{});
                    rec.scene_path = r.value("scene_path", std::string{});
                    rec.parent_scene_path = ParentPathOf(rec.scene_path);
                    rec.source_scene_path = src;
                    list.push_back(std::move(rec));
                }
            }
        }
        return list;
    };

    const std::vector<InstRecord> before_list = collect(before_desc);
    const std::vector<InstRecord> after_list = collect(after_desc);

    std::vector<bool> before_matched(before_list.size(), false);
    std::vector<bool> after_matched(after_list.size(), false);
    std::vector<SceneBundleInstanceReplacement> replacements;

    // 1. Primary match by instance-scoped stable_key.
    std::unordered_map<std::string, std::size_t> after_by_key;
    for (std::size_t j = 0; j < after_list.size(); ++j) {
        if (!after_list[j].stable_key.empty()) {
            after_by_key.emplace(after_list[j].stable_key, j);
        }
    }
    for (std::size_t i = 0; i < before_list.size(); ++i) {
        const auto it = after_by_key.find(before_list[i].stable_key);
        if (it != after_by_key.end() && !after_matched[it->second]) {
            const std::size_t j = it->second;
            before_matched[i] = true;
            after_matched[j] = true;
            if (before_list[i].source_scene_path != after_list[j].source_scene_path) {
                replacements.push_back(SceneBundleInstanceReplacement{
                        before_list[i].stable_key,
                        before_list[i].stable_key,
                        after_list[j].stable_key,
                        after_list[j].scene_path,
                        after_list[j].parent_scene_path,
                        before_list[i].source_scene_path,
                        after_list[j].source_scene_path,
                });
            }
        }
    }

    // 2. Secondary match for in-place replacement where the swapped sub-scene had a different root stable_id
    //    at the exact same parent_scene_path + name (or unique unmatched mount slot under same parent_scene_path).
    for (std::size_t i = 0; i < before_list.size(); ++i) {
        if (before_matched[i]) continue;
        for (std::size_t j = 0; j < after_list.size(); ++j) {
            if (after_matched[j]) continue;
            if (before_list[i].parent_scene_path == after_list[j].parent_scene_path &&
                before_list[i].name == after_list[j].name) {
                before_matched[i] = true;
                after_matched[j] = true;
                if (before_list[i].source_scene_path != after_list[j].source_scene_path) {
                    replacements.push_back(SceneBundleInstanceReplacement{
                            after_list[j].stable_key,
                            before_list[i].stable_key,
                            after_list[j].stable_key,
                            after_list[j].scene_path,
                            after_list[j].parent_scene_path,
                            before_list[i].source_scene_path,
                            after_list[j].source_scene_path,
                    });
                }
                break;
            }
        }
    }

    std::map<std::string, std::vector<std::size_t>> unmatched_before_by_parent;
    std::map<std::string, std::vector<std::size_t>> unmatched_after_by_parent;
    for (std::size_t i = 0; i < before_list.size(); ++i) {
        if (!before_matched[i] && !before_list[i].parent_scene_path.empty()) {
            unmatched_before_by_parent[before_list[i].parent_scene_path].push_back(i);
        }
    }
    for (std::size_t j = 0; j < after_list.size(); ++j) {
        if (!after_matched[j] && !after_list[j].parent_scene_path.empty()) {
            unmatched_after_by_parent[after_list[j].parent_scene_path].push_back(j);
        }
    }
    for (const auto& [parent, b_indices] : unmatched_before_by_parent) {
        const auto ait = unmatched_after_by_parent.find(parent);
        if (ait != unmatched_after_by_parent.end() && b_indices.size() == 1 && ait->second.size() == 1) {
            const InstRecord& b = before_list[b_indices[0]];
            const InstRecord& a = after_list[ait->second[0]];
            if (b.source_scene_path != a.source_scene_path) {
                replacements.push_back(SceneBundleInstanceReplacement{
                        a.stable_key,
                        b.stable_key,
                        a.stable_key,
                        a.scene_path,
                        parent,
                        b.source_scene_path,
                        a.source_scene_path,
                });
            }
        }
    }

    std::sort(replacements.begin(), replacements.end(),
              [](const SceneBundleInstanceReplacement& x, const SceneBundleInstanceReplacement& y) {
                  if (x.scene_path != y.scene_path) return x.scene_path < y.scene_path;
                  return x.stable_key < y.stable_key;
              });
    return replacements;
}

void DiffPhysicsSettings(const Json& a,
                         const Json& b,
                         const SceneBundleDiffOptions& opts,
                         std::vector<SceneBundleFieldDelta>* deltas) {
    if (!a.is_object() || !b.is_object()) {
        if (a != b) deltas->push_back(SceneBundleFieldDelta{"physics_settings", a, b, std::nullopt});
        return;
    }
    CompareScalarField("fixed_time_step_s", a.value("fixed_time_step_s", Json()),
                       b.value("fixed_time_step_s", Json()), opts.param_tolerance, deltas);
    CompareNumericArrayField("gravity_mps2", a.value("gravity_mps2", Json::array()),
                             b.value("gravity_mps2", Json::array()), opts.param_tolerance, deltas);
    if (a.value("has_scene_authored_settings", false) != b.value("has_scene_authored_settings", false)) {
        deltas->push_back(SceneBundleFieldDelta{
                "has_scene_authored_settings",
                a.value("has_scene_authored_settings", false),
                b.value("has_scene_authored_settings", false),
                std::nullopt});
    }
    if (a.contains("default_joint_gains") && b.contains("default_joint_gains")) {
        for (const char* k : {"stiffness", "damping", "effort_limit", "velocity_limit"}) {
            CompareScalarField(std::string("default_joint_gains.") + k,
                               a["default_joint_gains"].value(k, Json()),
                               b["default_joint_gains"].value(k, Json()),
                               opts.param_tolerance, deltas);
        }
    }
    if (a.contains("dynamic_attachment_pool") && b.contains("dynamic_attachment_pool")) {
        for (const char* k : {"mode", "weld_slot_capacity", "connect_slot_capacity",
                              "resolved_weld_slots", "resolved_connect_slots"}) {
            if (a["dynamic_attachment_pool"].value(k, Json()) != b["dynamic_attachment_pool"].value(k, Json())) {
                deltas->push_back(SceneBundleFieldDelta{
                        std::string("dynamic_attachment_pool.") + k,
                        a["dynamic_attachment_pool"].value(k, Json()),
                        b["dynamic_attachment_pool"].value(k, Json()),
                        std::nullopt});
            }
        }
    }
    if (a.contains("mujoco_solver") && b.contains("mujoco_solver")) {
        const Json& ma = a["mujoco_solver"];
        const Json& mb = b["mujoco_solver"];
        for (const char* k : {"solver", "integrator", "cone", "jacobian", "iterations",
                              "line_search_iterations", "no_slip_iterations", "convex_collision_iterations",
                              "enable_multiccd", "disable_nativeccd", "disable_gravity", "enable_sleep",
                              "enable_contact_override", "memory_size_mb"}) {
            if (ma.value(k, Json()) != mb.value(k, Json())) {
                deltas->push_back(SceneBundleFieldDelta{
                        std::string("mujoco_solver.") + k,
                        ma.value(k, Json()), mb.value(k, Json()), std::nullopt});
            }
        }
        for (const char* k : {"tolerance", "line_search_tolerance", "no_slip_tolerance",
                              "convex_collision_tolerance", "impedance_ratio", "override_margin"}) {
            CompareScalarField(std::string("mujoco_solver.") + k,
                               ma.value(k, Json()), mb.value(k, Json()), opts.param_tolerance, deltas);
        }
        for (const char* k : {"override_solref", "override_solimp", "override_friction"}) {
            CompareNumericArrayField(std::string("mujoco_solver.") + k,
                                     ma.value(k, Json::array()), mb.value(k, Json::array()),
                                     opts.param_tolerance, deltas);
        }
    }
}

void DiffInitialState(const Json& a,
                      const Json& b,
                      const SceneBundleDiffOptions& opts,
                      std::vector<SceneBundleFieldDelta>* deltas) {
    if (!a.is_object() || !b.is_object()) {
        if (a != b) deltas->push_back(SceneBundleFieldDelta{"initial_state", a, b, std::nullopt});
        return;
    }
    if (a.value("first_step_control_contract", std::string{}) !=
        b.value("first_step_control_contract", std::string{})) {
        deltas->push_back(SceneBundleFieldDelta{
                "first_step_control_contract",
                a.value("first_step_control_contract", Json()),
                b.value("first_step_control_contract", Json()),
                std::nullopt});
    }

    auto index_by_sid = [](const Json& arr) -> std::map<std::uint64_t, Json> {
        std::map<std::uint64_t, Json> m;
        if (arr.is_array()) {
            for (const auto& item : arr) {
                if (item.is_object() && item.contains("stable_id") && item["stable_id"].is_number_unsigned()) {
                    m.emplace(item["stable_id"].get<std::uint64_t>(), item);
                }
            }
        }
        return m;
    };

    const auto fb_a = index_by_sid(a.value("floating_bases", Json::array()));
    const auto fb_b = index_by_sid(b.value("floating_bases", Json::array()));
    for (const auto& [sid, va] : fb_a) {
        const auto it = fb_b.find(sid);
        const std::string pfx = "floating_bases[stable_id=" + std::to_string(sid) + "]";
        if (it == fb_b.end()) {
            deltas->push_back(SceneBundleFieldDelta{pfx, va, nullptr, std::nullopt});
            continue;
        }
        const Json& vb = it->second;
        bool moved_dummy = false;
        ComparePoseField(pfx, va, vb, opts, &moved_dummy, deltas);
        CompareNumericArrayField(pfx + ".linear_velocity_world_mps",
                                 va.value("linear_velocity_world_mps", Json::array()),
                                 vb.value("linear_velocity_world_mps", Json::array()),
                                 opts.param_tolerance, deltas);
        CompareNumericArrayField(pfx + ".angular_velocity_world_radps",
                                 va.value("angular_velocity_world_radps", Json::array()),
                                 vb.value("angular_velocity_world_radps", Json::array()),
                                 opts.param_tolerance, deltas);
    }
    for (const auto& [sid, vb] : fb_b) {
        if (!fb_a.contains(sid)) {
            deltas->push_back(SceneBundleFieldDelta{
                    "floating_bases[stable_id=" + std::to_string(sid) + "]", nullptr, vb, std::nullopt});
        }
    }

    const auto j_a = index_by_sid(a.value("joints", Json::array()));
    const auto j_b = index_by_sid(b.value("joints", Json::array()));
    for (const auto& [sid, va] : j_a) {
        const auto it = j_b.find(sid);
        const std::string pfx = "joints[stable_id=" + std::to_string(sid) + "]";
        if (it == j_b.end()) {
            deltas->push_back(SceneBundleFieldDelta{pfx, va, nullptr, std::nullopt});
            continue;
        }
        const Json& vb = it->second;
        for (const char* k : {"joint_type", "drive_mode"}) {
            if (va.value(k, Json()) != vb.value(k, Json())) {
                deltas->push_back(SceneBundleFieldDelta{pfx + "." + k, va.value(k, Json()), vb.value(k, Json()), std::nullopt});
            }
        }
        for (const char* k : {"reference_position", "initial_position", "initial_velocity",
                              "initial_target_position", "initial_target_velocity", "initial_target_effort"}) {
            CompareScalarField(pfx + "." + k, va.value(k, Json()), vb.value(k, Json()), opts.param_tolerance, deltas);
        }
    }
    for (const auto& [sid, vb] : j_b) {
        if (!j_a.contains(sid)) {
            deltas->push_back(SceneBundleFieldDelta{
                    "joints[stable_id=" + std::to_string(sid) + "]", nullptr, vb, std::nullopt});
        }
    }
}

void DiffCompiledArtifact(const Json& a,
                          const Json& b,
                          bool* out_changed,
                          bool* out_dimensions_changed,
                          std::vector<SceneBundleFieldDelta>* deltas) {
    if (a.is_null() && b.is_null()) {
        return;
    }
    if (a.is_null() != b.is_null()) {
        *out_changed = true;
        *out_dimensions_changed = true;
        deltas->push_back(SceneBundleFieldDelta{"compiled_physics_artifact", a.is_null() ? "absent" : "present",
                                                b.is_null() ? "absent" : "present", std::nullopt});
        return;
    }
    for (const char* k : {"backend", "xml_sha256", "content_digest"}) {
        if (a.value(k, Json()) != b.value(k, Json())) {
            *out_changed = true;
            deltas->push_back(SceneBundleFieldDelta{k, a.value(k, Json()), b.value(k, Json()), std::nullopt});
        }
    }
    for (const char* k : {"dynamic_weld_slot_count", "dynamic_connect_slot_count"}) {
        if (a.value(k, Json()) != b.value(k, Json())) {
            *out_changed = true;
            *out_dimensions_changed = true;
            deltas->push_back(SceneBundleFieldDelta{k, a.value(k, Json()), b.value(k, Json()), std::nullopt});
        }
    }
    const Json da = a.value("dimensions", Json::object());
    const Json db = b.value("dimensions", Json::object());
    for (const char* k : {"nq", "nv", "nu", "nbody", "njoint", "ngeom", "nsensor", "nhfield"}) {
        if (da.value(k, Json()) != db.value(k, Json())) {
            *out_changed = true;
            *out_dimensions_changed = true;
            deltas->push_back(SceneBundleFieldDelta{
                    std::string("dimensions.") + k, da.value(k, Json()), db.value(k, Json()), std::nullopt});
        }
    }
}

void DiffProvenanceDependencies(const Json& before_prov,
                                const Json& after_prov,
                                std::vector<StaleDependencyEntry>* out_changes) {
    auto extract_map = [](const Json& prov, const char* key) -> std::map<std::string, std::pair<std::string, std::string>> {
        std::map<std::string, std::pair<std::string, std::string>> m;
        if (prov.is_object() && prov.contains(key) && prov[key].is_array()) {
            for (const auto& item : prov[key]) {
                if (item.is_object() && item.contains("path") && item["path"].is_string() &&
                    item.contains("sha256") && item["sha256"].is_string()) {
                    m.emplace(item["path"].get<std::string>(),
                              std::make_pair(item["sha256"].get<std::string>(),
                                             item.value("type", std::string{})));
                }
            }
        }
        return m;
    };

    auto diff_kind = [&](const char* key, const char* kind_label) {
        const auto ba = extract_map(before_prov, key);
        const auto bb = extract_map(after_prov, key);
        for (const auto& [path, info] : ba) {
            const auto it = bb.find(path);
            if (it == bb.end()) {
                out_changes->push_back(StaleDependencyEntry{kind_label, path, "removed", info.first, "", info.second});
            } else if (it->second.first != info.first) {
                out_changes->push_back(StaleDependencyEntry{
                        kind_label, path, "modified", info.first, it->second.first, it->second.second});
            }
        }
        for (const auto& [path, info] : bb) {
            if (!ba.contains(path)) {
                out_changes->push_back(StaleDependencyEntry{kind_label, path, "added", "", info.first, info.second});
            }
        }
    };

    diff_kind("referenced_scenes", "scene");
    diff_kind("referenced_resources", "resource");
}

void CompareMatchedEntity(const FlattenedEntity& before,
                          const FlattenedEntity& after,
                          const DescriptorNameResolver& before_res,
                          const DescriptorNameResolver& after_res,
                          const SceneBundleDiffOptions& opts,
                          std::vector<SceneBundleEntityDiff>* out_diffs) {
    bool renamed = false;
    bool moved = false;
    bool physics_changed = false;
    bool instance_replaced = false;
    bool metadata_changed = false;
    bool stable_id_changed = false;
    std::vector<SceneBundleFieldDelta> deltas;

    if (before.stable_id != after.stable_id) {
        stable_id_changed = true;
        metadata_changed = true;
        deltas.push_back(SceneBundleFieldDelta{"stable_id", before.stable_id, after.stable_id, std::nullopt});
    }
    if (before.stable_id_source != after.stable_id_source) {
        metadata_changed = true;
        deltas.push_back(SceneBundleFieldDelta{
                "stable_id_source", before.stable_id_source, after.stable_id_source, std::nullopt});
    }
    if (before.name != after.name || before.scene_path != after.scene_path) {
        renamed = true;
    }
    if (before.semantic_label != after.semantic_label) {
        metadata_changed = true;
        deltas.push_back(SceneBundleFieldDelta{"semantic_label", before.semantic_label, after.semantic_label, std::nullopt});
    }
    if (before.persistent_groups != after.persistent_groups) {
        metadata_changed = true;
        deltas.push_back(SceneBundleFieldDelta{"persistent_groups", before.persistent_groups, after.persistent_groups, std::nullopt});
    }

    const Json& a = before.payload;
    const Json& b = after.payload;

    if (before.kind == "robot") {
        const std::string src_a = a.value("source_scene_path", std::string{});
        const std::string src_b = b.value("source_scene_path", std::string{});
        if (src_a != src_b) {
            instance_replaced = true;
            deltas.push_back(SceneBundleFieldDelta{"source_scene_path", src_a, src_b, std::nullopt});
        }
        if (a.value("standalone_rigid_body", false) != b.value("standalone_rigid_body", false)) {
            physics_changed = true;
            deltas.push_back(SceneBundleFieldDelta{
                    "standalone_rigid_body",
                    a.value("standalone_rigid_body", false),
                    b.value("standalone_rigid_body", false),
                    std::nullopt});
        }
        ComparePoseField("world_pose", a.value("world_pose", Json()), b.value("world_pose", Json()), opts, &moved, &deltas);

        // Compare collision_exclusions resolved through link stable_keys so pure link renames emit 0 noise.
        auto canonical_exclusions = [](const Json& r_json, const std::string& rkey, const DescriptorNameResolver& res) {
            std::set<std::pair<std::string, std::string>> pairs;
            if (r_json.contains("collision_exclusions") && r_json["collision_exclusions"].is_array()) {
                for (const auto& pair_json : r_json["collision_exclusions"]) {
                    if (pair_json.is_array() && pair_json.size() == 2 &&
                        pair_json[0].is_string() && pair_json[1].is_string()) {
                        std::string k0 = res.ResolveLinkKey(rkey, pair_json[0].get<std::string>());
                        std::string k1 = res.ResolveLinkKey(rkey, pair_json[1].get<std::string>());
                        if (k1 < k0) std::swap(k0, k1);
                        pairs.emplace(std::move(k0), std::move(k1));
                    }
                }
            }
            return pairs;
        };
        const auto ex_a = canonical_exclusions(a, before.stable_key, before_res);
        const auto ex_b = canonical_exclusions(b, after.stable_key, after_res);
        if (ex_a != ex_b) {
            physics_changed = true;
            deltas.push_back(SceneBundleFieldDelta{
                    "collision_exclusions",
                    a.value("collision_exclusions", Json::array()),
                    b.value("collision_exclusions", Json::array()),
                    std::nullopt});
        }
    } else if (before.kind == "link") {
        if (before.owner_robot_key != after.owner_robot_key) {
            moved = true;
            deltas.push_back(SceneBundleFieldDelta{"owner_robot", before.owner_robot_key, after.owner_robot_key, std::nullopt});
        }
        ComparePoseField("local_pose", a.value("local_pose", Json()), b.value("local_pose", Json()), opts, &moved, &deltas);
        ComparePoseField("world_pose", a.value("world_pose", Json()), b.value("world_pose", Json()), opts, &moved, &deltas);

        std::vector<SceneBundleFieldDelta> phys_deltas;
        if (a.value("role", std::string{}) != b.value("role", std::string{})) {
            phys_deltas.push_back(SceneBundleFieldDelta{"role", a.value("role", Json()), b.value("role", Json()), std::nullopt});
        }
        const Json ia = a.value("inertial", Json::object());
        const Json ib = b.value("inertial", Json::object());
        if (ia.value("has_inertial", false) != ib.value("has_inertial", false)) {
            phys_deltas.push_back(SceneBundleFieldDelta{
                    "inertial.has_inertial", ia.value("has_inertial", false), ib.value("has_inertial", false), std::nullopt});
        }
        CompareScalarField("inertial.mass_kg", ia.value("mass_kg", 0.0), ib.value("mass_kg", 0.0),
                           opts.mass_tolerance_kg, &phys_deltas);
        CompareNumericArrayField("inertial.com_m", ia.value("com_m", Json::array()), ib.value("com_m", Json::array()),
                                 opts.position_tolerance_m, &phys_deltas);
        if (ia.contains("inertia_quat_wxyz") && ib.contains("inertia_quat_wxyz")) {
            const double ang = QuaternionAngleDeg(ia["inertia_quat_wxyz"], ib["inertia_quat_wxyz"]);
            if (!std::isfinite(ang) || ang > opts.angle_tolerance_deg) {
                phys_deltas.push_back(SceneBundleFieldDelta{
                        "inertial.inertia_quat_wxyz", ia["inertia_quat_wxyz"], ib["inertia_quat_wxyz"], ang});
            }
        }
        CompareNumericArrayField("inertial.diagonal", ia.value("diagonal", Json::array()),
                                 ib.value("diagonal", Json::array()), opts.param_tolerance, &phys_deltas);
        CompareNumericArrayField("inertial.off_diagonal", ia.value("off_diagonal", Json::array()),
                                 ib.value("off_diagonal", Json::array()), opts.param_tolerance, &phys_deltas);
        CompareScalarField("inertial.gravity_compensation", ia.value("gravity_compensation", 0.0),
                           ib.value("gravity_compensation", 0.0), opts.param_tolerance, &phys_deltas);
        CompareNumericArrayField("initial_linear_velocity_world_mps",
                                 a.value("initial_linear_velocity_world_mps", Json::array()),
                                 b.value("initial_linear_velocity_world_mps", Json::array()),
                                 opts.param_tolerance, &phys_deltas);
        CompareNumericArrayField("initial_angular_velocity_world_radps",
                                 a.value("initial_angular_velocity_world_radps", Json::array()),
                                 b.value("initial_angular_velocity_world_radps", Json::array()),
                                 opts.param_tolerance, &phys_deltas);
        if (!phys_deltas.empty()) {
            physics_changed = true;
            deltas.insert(deltas.end(), phys_deltas.begin(), phys_deltas.end());
        }
    } else if (before.kind == "joint") {
        if (before.owner_robot_key != after.owner_robot_key) {
            moved = true;
            deltas.push_back(SceneBundleFieldDelta{"owner_robot", before.owner_robot_key, after.owner_robot_key, std::nullopt});
        }
        const std::string p_key_a = before_res.ResolveLinkKey(before.owner_robot_key, a.value("parent_link", std::string{}));
        const std::string p_key_b = after_res.ResolveLinkKey(after.owner_robot_key, b.value("parent_link", std::string{}));
        const std::string c_key_a = before_res.ResolveLinkKey(before.owner_robot_key, a.value("child_link", std::string{}));
        const std::string c_key_b = after_res.ResolveLinkKey(after.owner_robot_key, b.value("child_link", std::string{}));
        if (p_key_a != p_key_b) {
            moved = true;
            deltas.push_back(SceneBundleFieldDelta{"parent_link_stable_key", p_key_a, p_key_b, std::nullopt});
        }
        if (c_key_a != c_key_b) {
            moved = true;
            deltas.push_back(SceneBundleFieldDelta{"child_link_stable_key", c_key_a, c_key_b, std::nullopt});
        }
        ComparePoseField("local_pose", a.value("local_pose", Json()), b.value("local_pose", Json()), opts, &moved, &deltas);
        ComparePoseField("world_pose", a.value("world_pose", Json()), b.value("world_pose", Json()), opts, &moved, &deltas);

        std::vector<SceneBundleFieldDelta> phys_deltas;
        if (a.value("joint_type", std::string{}) != b.value("joint_type", std::string{})) {
            phys_deltas.push_back(SceneBundleFieldDelta{"joint_type", a.value("joint_type", Json()), b.value("joint_type", Json()), std::nullopt});
        }
        CompareNumericArrayField("axis", a.value("axis", Json::array()), b.value("axis", Json::array()),
                                 opts.param_tolerance, &phys_deltas);
        const Json la = a.value("limits", Json::object());
        const Json lb = b.value("limits", Json::object());
        for (const char* k : {"lower", "upper", "effort", "velocity", "stiffness", "damping", "compliance", "damping_ratio"}) {
            CompareScalarField(std::string("limits.") + k, la.value(k, 0.0), lb.value(k, 0.0), opts.param_tolerance, &phys_deltas);
        }
        CompareNumericArrayField("limits.impedance", la.value("impedance", Json::array()),
                                 lb.value("impedance", Json::array()), opts.param_tolerance, &phys_deltas);
        const Json da = a.value("dynamics", Json::object());
        const Json db = b.value("dynamics", Json::object());
        for (const char* k : {"damping", "armature", "friction_loss"}) {
            CompareScalarField(std::string("dynamics.") + k, da.value(k, 0.0), db.value(k, 0.0), opts.param_tolerance, &phys_deltas);
        }
        const Json sa = a.value("state_separation", Json::object());
        const Json sb = b.value("state_separation", Json::object());
        for (const char* k : {"reference_position", "initial_position", "initial_velocity"}) {
            CompareScalarField(std::string("state_separation.") + k, sa.value(k, 0.0), sb.value(k, 0.0),
                               opts.param_tolerance, &phys_deltas);
        }
        const Json aa = a.value("actuator", Json::object());
        const Json ab = b.value("actuator", Json::object());
        for (const char* k : {"drive_mode", "affine_enabled", "command_delay_steps"}) {
            if (aa.value(k, Json()) != ab.value(k, Json())) {
                phys_deltas.push_back(SceneBundleFieldDelta{
                        std::string("actuator.") + k, aa.value(k, Json()), ab.value(k, Json()), std::nullopt});
            }
        }
        for (const char* k : {"stiffness", "damping", "control_lower_limit", "control_upper_limit",
                              "force_lower_limit", "force_upper_limit", "affine_control_gain", "affine_force_offset",
                              "affine_position_gain", "affine_velocity_gain", "affine_inherit_range",
                              "command_deadband", "command_slew_rate", "strength_scale",
                              "motor_velocity_limit", "motor_stall_effort"}) {
            CompareScalarField(std::string("actuator.") + k, aa.value(k, 0.0), ab.value(k, 0.0),
                               opts.param_tolerance, &phys_deltas);
        }
        CompareNumericArrayField("actuator.gear", aa.value("gear", Json::array()), ab.value("gear", Json::array()),
                                 opts.param_tolerance, &phys_deltas);

        const Json ma = a.value("mimic", Json());
        const Json mb = b.value("mimic", Json());
        if (ma.is_null() != mb.is_null()) {
            phys_deltas.push_back(SceneBundleFieldDelta{"mimic", ma, mb, std::nullopt});
        } else if (ma.is_object() && mb.is_object()) {
            const std::string m_key_a = before_res.ResolveJointKey(before.owner_robot_key, ma.value("mimic_joint", std::string{}));
            const std::string m_key_b = after_res.ResolveJointKey(after.owner_robot_key, mb.value("mimic_joint", std::string{}));
            if (m_key_a != m_key_b) {
                phys_deltas.push_back(SceneBundleFieldDelta{"mimic.mimic_joint_stable_key", m_key_a, m_key_b, std::nullopt});
            }
            for (const char* k : {"multiplier", "offset", "stiffness", "damping", "compliance", "damping_ratio"}) {
                CompareScalarField(std::string("mimic.") + k, ma.value(k, 0.0), mb.value(k, 0.0), opts.param_tolerance, &phys_deltas);
            }
            CompareNumericArrayField("mimic.impedance", ma.value("impedance", Json::array()),
                                     mb.value("impedance", Json::array()), opts.param_tolerance, &phys_deltas);
        }
        if (!phys_deltas.empty()) {
            physics_changed = true;
            deltas.insert(deltas.end(), phys_deltas.begin(), phys_deltas.end());
        }
    } else if (before.kind == "collision_shape") {
        if (before.owner_robot_key != after.owner_robot_key || before.owner_link_key != after.owner_link_key) {
            moved = true;
            deltas.push_back(SceneBundleFieldDelta{
                    "owner_link_stable_key",
                    before.owner_link_key.empty() ? "world" : before.owner_link_key,
                    after.owner_link_key.empty() ? "world" : after.owner_link_key,
                    std::nullopt});
        }
        ComparePoseField("local_pose", a.value("local_pose", Json()), b.value("local_pose", Json()), opts, &moved, &deltas);
        ComparePoseField("world_pose", a.value("world_pose", Json()), b.value("world_pose", Json()), opts, &moved, &deltas);

        std::vector<SceneBundleFieldDelta> phys_deltas;
        for (const char* k : {"type", "convex", "disabled", "collision_layer", "collision_mask",
                              "mesh_asset_sha256", "mesh_vertex_count", "mesh_index_count"}) {
            if (a.value(k, Json()) != b.value(k, Json())) {
                phys_deltas.push_back(SceneBundleFieldDelta{k, a.value(k, Json()), b.value(k, Json()), std::nullopt});
            }
        }
        CompareNumericArrayField("box_size_m", a.value("box_size_m", Json::array()),
                                 b.value("box_size_m", Json::array()), opts.position_tolerance_m, &phys_deltas);
        CompareScalarField("radius_m", a.value("radius_m", 0.0), b.value("radius_m", 0.0),
                           opts.position_tolerance_m, &phys_deltas);
        CompareScalarField("height_m", a.value("height_m", 0.0), b.value("height_m", 0.0),
                           opts.position_tolerance_m, &phys_deltas);
        CompareScalarField("contact_offset_m", a.value("contact_offset_m", 0.0), b.value("contact_offset_m", 0.0),
                           opts.position_tolerance_m, &phys_deltas);
        CompareScalarField("rest_offset_m", a.value("rest_offset_m", 0.0), b.value("rest_offset_m", 0.0),
                           opts.position_tolerance_m, &phys_deltas);
        CompareMaterialFields("material", a.value("material", Json::object()), b.value("material", Json::object()),
                              opts, &phys_deltas);
        if (!phys_deltas.empty()) {
            physics_changed = true;
            deltas.insert(deltas.end(), phys_deltas.begin(), phys_deltas.end());
        }
    } else if (before.kind == "attachment_pad") {
        const std::string h_key_a = before_res.ResolveLinkKey(before.owner_robot_key, a.value("host_link_name", std::string{}));
        const std::string h_key_b = after_res.ResolveLinkKey(after.owner_robot_key, b.value("host_link_name", std::string{}));
        if (before.owner_robot_key != after.owner_robot_key || h_key_a != h_key_b) {
            moved = true;
            deltas.push_back(SceneBundleFieldDelta{"host_link_stable_key", h_key_a, h_key_b, std::nullopt});
        }
        ComparePoseField("local_pose", a.value("local_pose", Json()), b.value("local_pose", Json()), opts, &moved, &deltas);
        ComparePoseField("world_pose", a.value("world_pose", Json()), b.value("world_pose", Json()), opts, &moved, &deltas);

        std::vector<SceneBundleFieldDelta> phys_deltas;
        for (const char* k : {"enabled", "mechanism", "constraint_type", "min_engaged_points"}) {
            if (a.value(k, Json()) != b.value(k, Json())) {
                phys_deltas.push_back(SceneBundleFieldDelta{k, a.value(k, Json()), b.value(k, Json()), std::nullopt});
            }
        }
        CompareNumericArrayField("pad_normal_local", a.value("pad_normal_local", Json::array()),
                                 b.value("pad_normal_local", Json::array()), opts.param_tolerance, &phys_deltas);
        CompareScalarField("pad_radius_m", a.value("pad_radius_m", 0.0), b.value("pad_radius_m", 0.0),
                           opts.position_tolerance_m, &phys_deltas);
        CompareScalarField("engagement_distance_m", a.value("engagement_distance_m", 0.0),
                           b.value("engagement_distance_m", 0.0), opts.position_tolerance_m, &phys_deltas);
        CompareScalarField("max_alignment_angle_deg", a.value("max_alignment_angle_deg", 0.0),
                           b.value("max_alignment_angle_deg", 0.0), opts.angle_tolerance_deg, &phys_deltas);
        const Json pts_a = a.value("contact_point_offsets_m", Json::array());
        const Json pts_b = b.value("contact_point_offsets_m", Json::array());
        if (pts_a.size() != pts_b.size()) {
            phys_deltas.push_back(SceneBundleFieldDelta{"contact_point_offsets_m", pts_a, pts_b, std::nullopt});
        } else {
            for (std::size_t i = 0; i < pts_a.size(); ++i) {
                CompareNumericArrayField("contact_point_offsets_m[" + std::to_string(i) + "]",
                                         pts_a[i], pts_b[i], opts.position_tolerance_m, &phys_deltas);
            }
        }
        const Json la = a.value("overload_limits", Json::object());
        const Json lb = b.value("overload_limits", Json::object());
        for (const char* k : {"max_normal_tension_n", "max_tangential_shear_n", "max_total_force_n",
                              "max_peel_moment_nm", "max_twist_moment_nm", "max_total_torque_nm",
                              "overload_break_time_s"}) {
            CompareScalarField(std::string("overload_limits.") + k, la.value(k, 0.0), lb.value(k, 0.0),
                               opts.param_tolerance, &phys_deltas);
        }
        const Json ca = a.value("compliance", Json::object());
        const Json cb = b.value("compliance", Json::object());
        CompareNumericArrayField("compliance.solref", ca.value("solref", Json::array()),
                                 cb.value("solref", Json::array()), opts.param_tolerance, &phys_deltas);
        CompareNumericArrayField("compliance.solimp", ca.value("solimp", Json::array()),
                                 cb.value("solimp", Json::array()), opts.param_tolerance, &phys_deltas);
        CompareScalarField("compliance.torquescale", ca.value("torquescale", 1.0),
                           cb.value("torquescale", 1.0), opts.param_tolerance, &phys_deltas);
        if (!phys_deltas.empty()) {
            physics_changed = true;
            deltas.insert(deltas.end(), phys_deltas.begin(), phys_deltas.end());
        }
    } else if (before.kind == "sensor") {
        const std::string l_key_a = before_res.ResolveLinkKey(before.owner_robot_key, a.value("link_name", std::string{}));
        const std::string l_key_b = after_res.ResolveLinkKey(after.owner_robot_key, b.value("link_name", std::string{}));
        if (before.owner_robot_key != after.owner_robot_key || l_key_a != l_key_b) {
            moved = true;
            deltas.push_back(SceneBundleFieldDelta{"link_stable_key", l_key_a, l_key_b, std::nullopt});
        }
        ComparePoseField("local_pose", a.value("local_pose", Json()), b.value("local_pose", Json()), opts, &moved, &deltas);
        ComparePoseField("world_pose", a.value("world_pose", Json()), b.value("world_pose", Json()), opts, &moved, &deltas);

        std::vector<SceneBundleFieldDelta> phys_deltas;
        for (const char* k : {"type", "enabled", "has_noise_model", "channel_names", "noise_model", "contact", "raycast"}) {
            if (a.value(k, Json()) != b.value(k, Json())) {
                phys_deltas.push_back(SceneBundleFieldDelta{k, a.value(k, Json()), b.value(k, Json()), std::nullopt});
            }
        }
        CompareScalarField("sensor_period_s", a.value("sensor_period_s", 0.0), b.value("sensor_period_s", 0.0),
                           opts.param_tolerance, &phys_deltas);
        CompareScalarField("noise_stddev", a.value("noise_stddev", 0.0), b.value("noise_stddev", 0.0),
                           opts.param_tolerance, &phys_deltas);
        if (!phys_deltas.empty()) {
            physics_changed = true;
            deltas.insert(deltas.end(), phys_deltas.begin(), phys_deltas.end());
        }
    } else if (before.kind == "camera") {
        const std::string pr_a = before_res.ResolveRobotKey(a.value("parent_robot_name", std::string{}));
        const std::string pr_b = after_res.ResolveRobotKey(b.value("parent_robot_name", std::string{}));
        const std::string pl_a = before_res.ResolveLinkKey(pr_a, a.value("parent_link_name", std::string{}));
        const std::string pl_b = after_res.ResolveLinkKey(pr_b, b.value("parent_link_name", std::string{}));
        if (pr_a != pr_b || pl_a != pl_b) {
            moved = true;
            deltas.push_back(SceneBundleFieldDelta{"parent_link_stable_key", pr_a + "::" + pl_a, pr_b + "::" + pl_b, std::nullopt});
        }
        ComparePoseField("local_pose_in_parent_link",
                         a.value("local_pose_in_parent_link", Json()),
                         b.value("local_pose_in_parent_link", Json()), opts, &moved, &deltas);
        ComparePoseField("world_pose", a.value("world_pose", Json()), b.value("world_pose", Json()), opts, &moved, &deltas);

        std::vector<SceneBundleFieldDelta> phys_deltas;
        if (a.value("frame_id", std::string{}) != b.value("frame_id", std::string{})) {
            phys_deltas.push_back(SceneBundleFieldDelta{"frame_id", a.value("frame_id", Json()), b.value("frame_id", Json()), std::nullopt});
        }
        CompareScalarField("stereo_baseline_m", a.value("stereo_baseline_m", 0.0), b.value("stereo_baseline_m", 0.0),
                           opts.position_tolerance_m, &phys_deltas);
        const Json ia = a.value("intrinsics", Json::object());
        const Json ib = b.value("intrinsics", Json::object());
        for (const char* k : {"width", "height", "optical_frame", "intrinsics_mode"}) {
            if (ia.value(k, Json()) != ib.value(k, Json())) {
                phys_deltas.push_back(SceneBundleFieldDelta{
                        std::string("intrinsics.") + k, ia.value(k, Json()), ib.value(k, Json()), std::nullopt});
            }
        }
        for (const char* k : {"fx", "fy", "cx", "cy", "z_near", "z_far", "fov_y_deg"}) {
            CompareScalarField(std::string("intrinsics.") + k, ia.value(k, 0.0), ib.value(k, 0.0),
                               opts.param_tolerance, &phys_deltas);
        }
        if (!phys_deltas.empty()) {
            physics_changed = true;
            deltas.insert(deltas.end(), phys_deltas.begin(), phys_deltas.end());
        }
    } else if (before.kind == "terrain") {
        std::vector<SceneBundleFieldDelta> phys_deltas;
        for (const char* k : {"collision_layer", "collision_mask", "heightfield_count", "mesh_patch_count"}) {
            if (a.value(k, Json()) != b.value(k, Json())) {
                phys_deltas.push_back(SceneBundleFieldDelta{k, a.value(k, Json()), b.value(k, Json()), std::nullopt});
            }
        }
        CompareScalarField("contact_offset_m", a.value("contact_offset_m", 0.0), b.value("contact_offset_m", 0.0),
                           opts.position_tolerance_m, &phys_deltas);
        CompareScalarField("rest_offset_m", a.value("rest_offset_m", 0.0), b.value("rest_offset_m", 0.0),
                           opts.position_tolerance_m, &phys_deltas);
        CompareMaterialFields("material", a.value("material", Json::object()), b.value("material", Json::object()),
                              opts, &phys_deltas);
        const Json ba = a.value("boxes", Json::array());
        const Json bb = b.value("boxes", Json::array());
        if (ba.size() != bb.size()) {
            phys_deltas.push_back(SceneBundleFieldDelta{"boxes.count", ba.size(), bb.size(), std::nullopt});
        } else {
            for (std::size_t i = 0; i < ba.size(); ++i) {
                CompareNumericArrayField("boxes[" + std::to_string(i) + "].size_m",
                                         ba[i].value("size_m", Json::array()), bb[i].value("size_m", Json::array()),
                                         opts.position_tolerance_m, &phys_deltas);
                bool box_moved = false;
                ComparePoseField("boxes[" + std::to_string(i) + "].world_pose",
                                 ba[i].value("world_pose", Json()), bb[i].value("world_pose", Json()),
                                 opts, &box_moved, &phys_deltas);
            }
        }
        if (!phys_deltas.empty()) {
            physics_changed = true;
            deltas.insert(deltas.end(), phys_deltas.begin(), phys_deltas.end());
        }
    }

    if (!renamed && !moved && !physics_changed && !instance_replaced && !metadata_changed) {
        return;
    }

    SceneBundleEntityDiff diff;
    diff.entity_kind = before.kind;
    diff.stable_key = before.stable_key;
    diff.stable_id = before.stable_id;
    diff.stable_id_source = after.stable_id_source;
    diff.before_name = before.name;
    diff.after_name = after.name;
    diff.before_scene_path = before.scene_path;
    diff.after_scene_path = after.scene_path;
    diff.path_fallback_identity = (before.stable_id_source == "path_fallback" ||
                                   after.stable_id_source == "path_fallback");
    if (renamed) diff.categories.push_back("renamed");
    if (moved) diff.categories.push_back("moved");
    if (physics_changed) diff.categories.push_back("physics_changed");
    if (instance_replaced) diff.categories.push_back("instance_replaced");
    if (metadata_changed) diff.categories.push_back("metadata_changed");
    diff.breaking = (moved || physics_changed || instance_replaced || stable_id_changed);
    diff.field_deltas = std::move(deltas);
    out_diffs->push_back(std::move(diff));
}

Json StaleEntryToJson(const StaleDependencyEntry& e) {
    return Json{
            {"actual_sha256", e.actual_sha256},
            {"expected_sha256", e.expected_sha256},
            {"kind", e.kind},
            {"path", e.path},
            {"reason", e.reason},
            {"resource_type", e.resource_type},
    };
}

Json FieldDeltaToJson(const SceneBundleFieldDelta& d) {
    Json j = {
            {"after", d.after},
            {"before", d.before},
            {"field", d.field},
    };
    if (d.max_abs_delta.has_value()) {
        j["max_abs_delta"] = *d.max_abs_delta;
    }
    return j;
}

} // namespace

const char* ToString(SceneCatalogBatchMode mode) noexcept {
    switch (mode) {
        case SceneCatalogBatchMode::Validate: return "validate";
        case SceneCatalogBatchMode::Export: return "export";
        case SceneCatalogBatchMode::Verify: return "verify";
    }
    return "validate";
}

SceneWorkflowInfoReport SceneBundleWorkflow::GetWorkflowInfo() {
    SceneWorkflowInfoReport report;
    const bool mujoco_ok = ReadOnlySceneExtractor::IsMuJoCoArtifactSupported();

    report.schema_version = kSceneWorkflowToolSchemaVersion;
    report.ok = true;
    report.gobot_version = Engine::GetVersionString();
    report.gobot_version_commit = Engine::GetBuildCommit();
    report.bundle_format_version = kReadOnlySceneDescriptorSchemaVersion;
    report.descriptor_schema_version = kReadOnlySceneDescriptorSchemaVersion;
    report.workflow_schema_version = kSceneWorkflowToolSchemaVersion;
    report.build_real_precision = ReadOnlySceneExtractor::GetBuildRealPrecision();
    report.is_double_precision_build = true;
    report.real_t_bytes = static_cast<std::uint32_t>(sizeof(RealType));
    report.mujoco_enabled = mujoco_ok;
    report.strict_export_default_precision = "f64";

    report.capabilities.info = true;
    report.capabilities.strict_f64_export = true;
    report.capabilities.strict_f64_validate = true;
    report.capabilities.f32_preview_export = false;
    report.capabilities.f32_preview_validate = false;
    report.capabilities.verify_bundle = true;
    report.capabilities.verify_bundle_against_project = true;
    report.capabilities.verify_f64_bundle = true;
    report.capabilities.diff_bundles = true;
    report.capabilities.diff_f64_bundle = true;
    report.capabilities.batch_verify = true;
    report.capabilities.batch_strict_f64_export = true;
    report.capabilities.batch_strict_f64_validate = true;
    report.capabilities.mujoco_artifact_export = mujoco_ok;
    return report;
}

SceneValidationReport SceneBundleWorkflow::ValidateSceneFromPath(
        const std::string& scene_path,
        const ReadOnlySceneExportOptions& options) {
    // Relax require_authored_stable_ids during extraction so validation collects the complete list
    // of all PathFallback entity paths and scene counts, then enforces the strict gate below.
    ReadOnlySceneExportOptions extract_opts = options;
    extract_opts.require_authored_stable_ids = false;
    const ReadOnlySceneExportResult extracted =
            ReadOnlySceneExtractor::LoadAndExtractFromPath(scene_path, extract_opts);
    SceneValidationReport report = BuildValidationReportFromExtract(extracted);
    if (report.ok && options.require_authored_stable_ids && !report.path_fallback_entity_paths.empty()) {
        report.ok = false;
        report.error_code = ReadOnlySceneExportErrorCode::PathFallbackIdentityNotAllowed;
        report.error = "Scene contains " + std::to_string(report.path_fallback_entity_paths.size()) +
                       " entity(s) using PathFallback identity (e.g. '" +
                       report.path_fallback_entity_paths.front() +
                       "') when require_authored_stable_ids is enabled.";
    }
    return report;
}

SceneValidationReport SceneBundleWorkflow::ValidateSceneFromNode(
        const Node* scene_root,
        const std::string& source_scene_path,
        const ReadOnlySceneExportOptions& options) {
    ReadOnlySceneExportOptions extract_opts = options;
    extract_opts.require_authored_stable_ids = false;
    ReadOnlySceneExportResult extracted =
            ReadOnlySceneExtractor::Extract(scene_root, source_scene_path, extract_opts);
    if (extracted.ok && !source_scene_path.empty()) {
        std::filesystem::path fs_path;
        if (source_scene_path.rfind("res://", 0) == 0 && ProjectSettings::HasInstance()) {
            fs_path = ProjectSettings::GetInstance()->GlobalizePath(source_scene_path);
        } else {
            fs_path = source_scene_path;
        }
        std::error_code ec;
        if (std::filesystem::is_regular_file(fs_path, ec) && !ec) {
            ReadOnlySceneExtractor::PopulateOnDiskDependencyProvenance(source_scene_path, &extracted);
        }
    }
    SceneValidationReport report = BuildValidationReportFromExtract(extracted);
    if (report.ok && options.require_authored_stable_ids && !report.path_fallback_entity_paths.empty()) {
        report.ok = false;
        report.error_code = ReadOnlySceneExportErrorCode::PathFallbackIdentityNotAllowed;
        report.error = "Scene contains " + std::to_string(report.path_fallback_entity_paths.size()) +
                       " entity(s) using PathFallback identity (e.g. '" +
                       report.path_fallback_entity_paths.front() +
                       "') when require_authored_stable_ids is enabled.";
    }
    return report;
}

SceneBundleExportReport SceneBundleWorkflow::ExportSceneBundleFromPath(
        const std::string& scene_path,
        const std::string& output_dir,
        const ReadOnlySceneExportOptions& export_options,
        const ReadOnlySceneBundleWriteOptions& write_options) {
    ReadOnlySceneExportResult extracted =
            ReadOnlySceneExtractor::LoadAndExtractFromPath(scene_path, export_options);
    return FinalizeExportReport(std::move(extracted), output_dir, write_options);
}

SceneBundleExportReport SceneBundleWorkflow::ExportSceneBundleFromNode(
        const Node* scene_root,
        const std::string& source_scene_path,
        const std::string& output_dir,
        const ReadOnlySceneExportOptions& export_options,
        const ReadOnlySceneBundleWriteOptions& write_options) {
    ReadOnlySceneExportResult extracted =
            ReadOnlySceneExtractor::Extract(scene_root, source_scene_path, export_options);
    if (extracted.ok && !source_scene_path.empty()) {
        std::filesystem::path fs_path;
        if (source_scene_path.rfind("res://", 0) == 0 && ProjectSettings::HasInstance()) {
            fs_path = ProjectSettings::GetInstance()->GlobalizePath(source_scene_path);
        } else {
            fs_path = source_scene_path;
        }
        std::error_code ec;
        if (std::filesystem::is_regular_file(fs_path, ec) && !ec) {
            ReadOnlySceneExtractor::PopulateOnDiskDependencyProvenance(source_scene_path, &extracted);
        }
    }
    return FinalizeExportReport(std::move(extracted), output_dir, write_options);
}

SceneBundleVerifyReport SceneBundleWorkflow::VerifySceneBundle(
        const std::string& bundle_dir,
        const SceneBundleVerifyOptions& options) {
    SceneBundleVerifyReport report;
    report.bundle_dir = bundle_dir;
    auto fail = [&](std::string code, std::string msg) -> SceneBundleVerifyReport {
        report.ok = false;
        report.error_code = std::move(code);
        report.error = std::move(msg);
        return report;
    };

    if (bundle_dir.empty()) {
        return fail("invalid_argument", "Bundle directory path must not be empty.");
    }

    std::error_code ec;
    const std::filesystem::path dir(bundle_dir);
    const auto st = std::filesystem::symlink_status(dir, ec);
    if (ec || st.type() != std::filesystem::file_type::directory) {
        return fail("missing_file", "Bundle directory '" + bundle_dir + "' does not exist or is not a directory.");
    }

    if (options.is_cancelled && options.is_cancelled()) {
        return fail("cancelled", "Bundle verification cancelled.");
    }

    // 1. Cryptographic directory & inventory check (no untracked files, no symlinks, exact SHA-256).
    if (options.verify_sha256) {
        bool cancelled = false;
        std::string integrity_err;
        if (!ReadOnlySceneExtractor::VerifyBundleDirectoryIntegrityWithProgress(
                    bundle_dir, options.progress_callback, options.is_cancelled, &cancelled, &integrity_err)) {
            return fail(cancelled ? "cancelled" : "integrity_mismatch", integrity_err);
        }
    }

    // 2. Parse manifest.json and check schema/precision gate.
    Json manifest;
    std::string parse_err;
    if (!ParseJsonFileStrict(dir / "manifest.json", &manifest, nullptr, &parse_err)) {
        return fail("json_parse_error", parse_err);
    }
    if (!manifest.is_object() ||
        !manifest.contains("schema_version") || !manifest["schema_version"].is_number_unsigned() ||
        !manifest.contains("build_real_precision") || !manifest["build_real_precision"].is_string() ||
        !manifest.contains("allow_f32_preview") || !manifest["allow_f32_preview"].is_boolean() ||
        !manifest.contains("descriptor_relpath") || !manifest["descriptor_relpath"].is_string() ||
        !manifest.contains("descriptor_sha256") || !manifest["descriptor_sha256"].is_string() ||
        !manifest.contains("files") || !manifest["files"].is_array()) {
        return fail("validation_error", "manifest.json is missing required v1 fields.");
    }

    report.descriptor_schema_version = manifest["schema_version"].get<std::uint32_t>();
    if (report.descriptor_schema_version != kReadOnlySceneDescriptorSchemaVersion) {
        return fail("unsupported_schema_version",
                    "Unsupported bundle schema_version " + std::to_string(report.descriptor_schema_version) + ".");
    }
    report.build_real_precision = manifest["build_real_precision"].get<std::string>();
    report.allow_f32_preview = manifest["allow_f32_preview"].get<bool>();
    report.source_scene_path = manifest.value("source_scene_path", std::string{});
    report.descriptor_sha256 = manifest["descriptor_sha256"].get<std::string>();

    if (options.require_double_precision &&
        (report.build_real_precision != "f64" || report.allow_f32_preview)) {
        return fail("precision_mismatch",
                    "Bundle was exported with build_real_precision='" + report.build_real_precision +
                    "' (allow_f32_preview=" + (report.allow_f32_preview ? "true" : "false") +
                    "); f64 bundle is required (pass --allow-f32 to verify preview bundles).");
    }

    std::map<std::string, std::pair<std::string, std::uint64_t>> manifest_files;
    for (const auto& entry : manifest["files"]) {
        if (!entry.is_object() || !entry.contains("relpath") || !entry["relpath"].is_string() ||
            !entry.contains("sha256") || !entry["sha256"].is_string() ||
            !entry.contains("bytes") || !entry["bytes"].is_number_unsigned()) {
            return fail("validation_error", "manifest.json contains malformed files[] entry.");
        }
        const std::string rel = entry["relpath"].get<std::string>();
        const std::string sha = entry["sha256"].get<std::string>();
        const std::uint64_t bytes = entry["bytes"].get<std::uint64_t>();
        if (!IsValidSha256Hex(sha)) {
            return fail("validation_error", "manifest.json contains invalid sha256 for '" + rel + "'.");
        }
        if (options.verify_sha256) {
            std::error_code sz_ec;
            const std::uint64_t actual_bytes = static_cast<std::uint64_t>(std::filesystem::file_size(dir / rel, sz_ec));
            if (sz_ec || actual_bytes != bytes) {
                return fail("integrity_mismatch", "File size mismatch for '" + rel + "'.");
            }
        }
        manifest_files.emplace(rel, std::make_pair(sha, bytes));
    }
    report.checked_file_count = manifest_files.size();

    // 3. Parse and validate scene_descriptor.v1.json against manifest.json.
    const std::string desc_rel = manifest["descriptor_relpath"].get<std::string>();
    Json desc;
    std::string desc_raw;
    if (!ParseJsonFileStrict(dir / desc_rel, &desc, &desc_raw, &parse_err)) {
        return fail("json_parse_error", parse_err);
    }
    if (options.verify_sha256 && Sha256Hex(desc_raw) != report.descriptor_sha256) {
        return fail("integrity_mismatch", "scene_descriptor.v1.json SHA-256 disagrees with manifest.json.");
    }
    if (!desc.contains("provenance") || !desc["provenance"].is_object()) {
        return fail("validation_error", "scene_descriptor.v1.json missing provenance object.");
    }
    const Json& prov = desc["provenance"];
    if (prov.value("build_real_precision", std::string{}) != report.build_real_precision ||
        prov.value("allow_f32_preview", !report.allow_f32_preview) != report.allow_f32_preview) {
        return fail("validation_error", "manifest.json and scene_descriptor.v1.json disagree on precision metadata.");
    }

    const std::string manifest_xml_rel = manifest.value("compiled_mujoco_xml_relpath", std::string{});
    const std::string manifest_xml_sha = manifest.value("compiled_mujoco_xml_sha256", std::string{});
    const bool desc_has_art = desc.contains("compiled_physics_artifact") && !desc["compiled_physics_artifact"].is_null();
    report.has_compiled_mujoco_artifact = desc_has_art;
    if (desc_has_art) {
        const Json& art = desc["compiled_physics_artifact"];
        if (!art.is_object() ||
            art.value("xml_relpath", std::string{}) != manifest_xml_rel ||
            art.value("xml_sha256", std::string{}) != manifest_xml_sha ||
            !manifest_files.contains(manifest_xml_rel)) {
            return fail("integrity_mismatch", "compiled_physics_artifact disagrees with manifest.json.");
        }
    } else if (!manifest_xml_rel.empty()) {
        return fail("validation_error", "manifest.json references compiled XML absent from descriptor.");
    }

    std::string sem_err;
    if (!ValidateDescriptorJsonSemantics(desc, manifest_files, &sem_err)) {
        return fail("validation_error", sem_err);
    }

    // 4. Optional full-closure staleness verification against a live project (P1-1: scenes + external resources).
    if (!options.against_project_dir.empty()) {
        std::error_code proj_ec;
        if (!std::filesystem::is_directory(options.against_project_dir, proj_ec) || proj_ec) {
            return fail("invalid_argument",
                        "Invalid --against-project directory '" + options.against_project_dir + "'.");
        }
        const std::string scene_to_check =
                !options.source_scene_override.empty() ? options.source_scene_override : report.source_scene_path;
        if (scene_to_check.empty()) {
            return fail("validation_error",
                        "Bundle has empty source_scene_path; pass --scene to verify against project.");
        }

        ProjectSettings project_settings(/*register_singleton=*/false);
        ProjectSettings::Scope project_scope(&project_settings);
        if (!project_settings.SetProjectPath(options.against_project_dir)) {
            return fail("invalid_argument",
                        "Failed to initialize ProjectSettings for '" + options.against_project_dir + "'.");
        }

        // Load recorded provenance maps from bundle descriptor.
        std::map<std::string, std::string> expected_scenes;
        if (prov.contains("referenced_scenes") && prov["referenced_scenes"].is_array()) {
            for (const auto& item : prov["referenced_scenes"]) {
                if (item.is_object() && item.contains("path") && item["path"].is_string() &&
                    item.contains("sha256") && item["sha256"].is_string()) {
                    expected_scenes.emplace(item["path"].get<std::string>(), item["sha256"].get<std::string>());
                }
            }
        }

        const bool has_recorded_resources = prov.contains("referenced_resources") && prov["referenced_resources"].is_array();
        std::map<std::string, std::pair<std::string, std::string>> expected_resources;
        if (has_recorded_resources) {
            for (const auto& item : prov["referenced_resources"]) {
                if (item.is_object() && item.contains("path") && item["path"].is_string() &&
                    item.contains("sha256") && item["sha256"].is_string()) {
                    expected_resources.emplace(
                            item["path"].get<std::string>(),
                            std::make_pair(item["sha256"].get<std::string>(), item.value("type", std::string{})));
                }
            }
        }

        if (options.is_cancelled && options.is_cancelled()) {
            return fail("cancelled", "Bundle verification cancelled.");
        }
        SceneDependencyClosure live_closure;
        ReadOnlySceneExportErrorCode audit_code = ReadOnlySceneExportErrorCode::Ok;
        std::string audit_err;
        std::string offending_path;
        bool offending_is_scene = false;
        if (!ReadOnlySceneExtractor::CollectSceneDependencyClosureWithProgress(
                    scene_to_check,
                    &live_closure,
                    options.progress_callback,
                    options.is_cancelled,
                    &audit_code,
                    &audit_err,
                    &offending_path,
                    &offending_is_scene)) {
            if (audit_code == ReadOnlySceneExportErrorCode::Cancelled) {
                return fail("cancelled", "Bundle verification cancelled.");
            }
            if (audit_code == ReadOnlySceneExportErrorCode::MissingDependency) {
                report.stale = true;
                report.stale_dependencies.push_back(StaleDependencyEntry{
                        offending_is_scene ? "scene" : "resource",
                        offending_path.empty() ? scene_to_check : offending_path,
                        "missing",
                        "",
                        "",
                        "",
                });
                return fail("stale_bundle", "Live project dependency is missing: " + audit_err);
            }
            return fail(ToString(audit_code), audit_err);
        }

        std::map<std::string, std::string> live_scenes;
        for (const auto& s : live_closure.referenced_scenes) {
            live_scenes.emplace(s.path, s.sha256);
        }
        std::map<std::string, std::pair<std::string, std::string>> live_resources;
        for (const auto& r : live_closure.referenced_resources) {
            live_resources.emplace(r.path, std::make_pair(r.sha256, r.type));
        }

        report.checked_scene_count = live_scenes.size();
        report.checked_resource_count = live_resources.size();

        // Compare .jscn scene closure.
        for (const auto& [path, expected_sha] : expected_scenes) {
            const auto it = live_scenes.find(path);
            if (it == live_scenes.end()) {
                report.stale_dependencies.push_back(StaleDependencyEntry{"scene", path, "removed", expected_sha, "", "PackedScene"});
            } else if (it->second != expected_sha) {
                report.stale_dependencies.push_back(StaleDependencyEntry{"scene", path, "modified", expected_sha, it->second, "PackedScene"});
            }
        }
        for (const auto& [path, live_sha] : live_scenes) {
            if (!expected_scenes.contains(path)) {
                report.stale_dependencies.push_back(StaleDependencyEntry{"scene", path, "added", "", live_sha, "PackedScene"});
            }
        }

        // Compare full external resource closure (STL/OBJ/PLY/GLB/GLTF/MTL/BIN/JRES/textures/configs).
        if (!has_recorded_resources) {
            // Fail-closed for legacy S4.2 bundles whenever the live project actually compiles external resources.
            for (const auto& [path, info] : live_resources) {
                report.stale_dependencies.push_back(StaleDependencyEntry{
                        "resource", path, "missing_resource_provenance", "", info.first, info.second});
            }
        } else {
            for (const auto& [path, info] : expected_resources) {
                const auto it = live_resources.find(path);
                if (it == live_resources.end()) {
                    report.stale_dependencies.push_back(StaleDependencyEntry{"resource", path, "removed", info.first, "", info.second});
                } else if (it->second.first != info.first) {
                    report.stale_dependencies.push_back(StaleDependencyEntry{
                            "resource", path, "modified", info.first, it->second.first, it->second.second});
                }
            }
            for (const auto& [path, info] : live_resources) {
                if (!expected_resources.contains(path)) {
                    report.stale_dependencies.push_back(StaleDependencyEntry{"resource", path, "added", "", info.first, info.second});
                }
            }
        }

        std::sort(report.stale_dependencies.begin(), report.stale_dependencies.end(),
                  [](const StaleDependencyEntry& a, const StaleDependencyEntry& b) {
                      if (a.kind != b.kind) return a.kind < b.kind;
                      if (a.path != b.path) return a.path < b.path;
                      return a.reason < b.reason;
                  });

        if (!report.stale_dependencies.empty()) {
            report.stale = true;
            return fail("stale_bundle",
                        "Scene bundle is stale relative to project '" + options.against_project_dir +
                        "': " + std::to_string(report.stale_dependencies.size()) +
                        " scene/resource dependency change(s) detected.");
        }
    } else {
        if (prov.contains("referenced_scenes") && prov["referenced_scenes"].is_array()) {
            report.checked_scene_count = prov["referenced_scenes"].size();
        }
        if (prov.contains("referenced_resources") && prov["referenced_resources"].is_array()) {
            report.checked_resource_count = prov["referenced_resources"].size();
        }
    }

    report.ok = true;
    report.stale = false;
    report.error_code = "ok";
    report.error.clear();
    return report;
}

bool SceneBundleWorkflow::CaptureVerifiedBundleSnapshot(
        const std::string& bundle_dir,
        const SceneBundleVerifyOptions& verify_options,
        SceneBundleDescriptorSnapshot* out_snapshot,
        SceneBundleVerifyReport* out_verify_report) {
    const SceneBundleVerifyReport verify = VerifySceneBundle(bundle_dir, verify_options);
    if (out_verify_report != nullptr) {
        *out_verify_report = verify;
    }
    if (!verify.ok) {
        return false;
    }

    Json desc;
    std::string desc_raw;
    std::string err;
    if (!ParseJsonFileStrict(std::filesystem::path(bundle_dir) / "scene_descriptor.v1.json",
                             &desc, &desc_raw, &err)) {
        if (out_verify_report != nullptr) {
            out_verify_report->ok = false;
            out_verify_report->error_code = "json_parse_error";
            out_verify_report->error = err;
        }
        return false;
    }
    if (verify_options.verify_sha256 && Sha256Hex(desc_raw) != verify.descriptor_sha256) {
        if (out_verify_report != nullptr) {
            out_verify_report->ok = false;
            out_verify_report->error_code = "integrity_mismatch";
            out_verify_report->error = "scene_descriptor.v1.json changed while capturing verified bundle snapshot.";
        }
        return false;
    }

    if (out_snapshot != nullptr) {
        out_snapshot->label = bundle_dir;
        out_snapshot->descriptor_sha256 = verify.descriptor_sha256;
        out_snapshot->descriptor_json = std::move(desc);
        out_snapshot->build_real_precision = verify.build_real_precision;
        out_snapshot->allow_f32_preview = verify.allow_f32_preview;
        out_snapshot->source_scene_path = verify.source_scene_path;
        out_snapshot->has_compiled_mujoco_artifact = verify.has_compiled_mujoco_artifact;
    }
    return true;
}

SceneBundleDiffReport SceneBundleWorkflow::DiffSceneDescriptorSnapshots(
        const SceneBundleDescriptorSnapshot& before_snapshot,
        const SceneBundleDescriptorSnapshot& after_snapshot,
        const SceneBundleDiffOptions& options) {
    SceneBundleDiffReport report;
    report.before_bundle_dir = before_snapshot.label;
    report.after_bundle_dir = after_snapshot.label;
    report.before_source_scene_path = before_snapshot.source_scene_path;
    report.after_source_scene_path = after_snapshot.source_scene_path;
    report.source_scene_changed =
            (before_snapshot.source_scene_path != after_snapshot.source_scene_path) &&
            !(before_snapshot.source_scene_path.empty() && after_snapshot.source_scene_path.empty());
    report.before_descriptor_sha256 = before_snapshot.descriptor_sha256;
    report.after_descriptor_sha256 = after_snapshot.descriptor_sha256;
    auto fail = [&](std::string code, std::string msg) -> SceneBundleDiffReport {
        report.ok = false;
        report.error_code = std::move(code);
        report.error = std::move(msg);
        return report;
    };

    if (options.is_cancelled && options.is_cancelled()) {
        return fail("cancelled", "Scene bundle diff cancelled.");
    }
    if (!before_snapshot.descriptor_json.is_object() || !after_snapshot.descriptor_json.is_object()) {
        return fail("invalid_argument", "Both before and after descriptor snapshots must be valid JSON objects.");
    }
    if (options.require_double_precision) {
        if (before_snapshot.build_real_precision != "f64" || before_snapshot.allow_f32_preview) {
            return fail("precision_mismatch",
                        "Before snapshot was exported with precision '" + before_snapshot.build_real_precision +
                        "'; f64 snapshot is required.");
        }
        if (after_snapshot.build_real_precision != "f64" || after_snapshot.allow_f32_preview) {
            return fail("precision_mismatch",
                        "After snapshot was exported with precision '" + after_snapshot.build_real_precision +
                        "'; f64 snapshot is required.");
        }
    }

    if (options.progress_callback) {
        options.progress_callback(SceneBundleProgressInfo{"diff_descriptors", 0, 3, before_snapshot.label});
    }

    const Json& before_desc = before_snapshot.descriptor_json;
    const Json& after_desc = after_snapshot.descriptor_json;

    // 1. Detect modular instance replacements (both top-level Robot3D and mounted sub-scenes).
    report.instance_replacements = DetectInstanceReplacements(before_desc, after_desc);
    report.instance_replaced_count = report.instance_replacements.size();

    if (options.is_cancelled && options.is_cancelled()) {
        return fail("cancelled", "Scene bundle diff cancelled.");
    }
    if (options.progress_callback) {
        options.progress_callback(SceneBundleProgressInfo{"diff_descriptors", 1, 3, after_snapshot.label});
    }

    // 2. Compare global PhysicsSettings, InitialState, CompiledPhysicsArtifact, and Provenance deps.
    DiffPhysicsSettings(before_desc.value("physics_settings", Json::object()),
                        after_desc.value("physics_settings", Json::object()),
                        options,
                        &report.physics_settings_deltas);
    report.physics_settings_changed = !report.physics_settings_deltas.empty();

    DiffInitialState(before_desc.value("initial_state", Json::object()),
                     after_desc.value("initial_state", Json::object()),
                     options,
                     &report.initial_state_deltas);
    report.initial_state_changed = !report.initial_state_deltas.empty();

    bool artifact_dims_changed = false;
    DiffCompiledArtifact(before_desc.value("compiled_physics_artifact", Json()),
                         after_desc.value("compiled_physics_artifact", Json()),
                         &report.compiled_artifact_changed,
                         &artifact_dims_changed,
                         &report.compiled_artifact_deltas);

    DiffProvenanceDependencies(before_desc.value("provenance", Json::object()),
                               after_desc.value("provenance", Json::object()),
                               &report.provenance_changes);

    if (options.is_cancelled && options.is_cancelled()) {
        return fail("cancelled", "Scene bundle diff cancelled.");
    }
    if (options.progress_callback) {
        options.progress_callback(SceneBundleProgressInfo{"diff_descriptors", 2, 3, after_snapshot.label});
    }

    // 3. Match all entities primarily by (entity_kind, instance-scoped stable_key).
    const DescriptorNameResolver before_resolver = DescriptorNameResolver::Build(before_desc);
    const DescriptorNameResolver after_resolver = DescriptorNameResolver::Build(after_desc);
    const auto before_entities = ExtractFlattenedEntities(before_desc);
    const auto after_entities = ExtractFlattenedEntities(after_desc);

    for (const auto& [key, before_ent] : before_entities) {
        const auto it = after_entities.find(key);
        if (it == after_entities.end()) {
            SceneBundleEntityDiff diff;
            diff.entity_kind = before_ent.kind;
            diff.stable_key = before_ent.stable_key;
            diff.stable_id = before_ent.stable_id;
            diff.stable_id_source = before_ent.stable_id_source;
            diff.before_name = before_ent.name;
            diff.before_scene_path = before_ent.scene_path;
            diff.categories.push_back("removed");
            diff.breaking = true;
            diff.path_fallback_identity = (before_ent.stable_id_source == "path_fallback");
            diff.replaced_instance_scope = FindMatchingReplacedScope(
                    before_ent.stable_key, before_ent.scene_path, report.instance_replacements);
            report.entity_diffs.push_back(std::move(diff));
        } else {
            CompareMatchedEntity(before_ent, it->second, before_resolver, after_resolver, options, &report.entity_diffs);
        }
    }

    for (const auto& [key, after_ent] : after_entities) {
        if (!before_entities.contains(key)) {
            SceneBundleEntityDiff diff;
            diff.entity_kind = after_ent.kind;
            diff.stable_key = after_ent.stable_key;
            diff.stable_id = after_ent.stable_id;
            diff.stable_id_source = after_ent.stable_id_source;
            diff.after_name = after_ent.name;
            diff.after_scene_path = after_ent.scene_path;
            diff.categories.push_back("added");
            diff.breaking = false;
            diff.path_fallback_identity = (after_ent.stable_id_source == "path_fallback");
            diff.replaced_instance_scope = FindMatchingReplacedScope(
                    after_ent.stable_key, after_ent.scene_path, report.instance_replacements);
            report.entity_diffs.push_back(std::move(diff));
        }
    }

    std::sort(report.entity_diffs.begin(), report.entity_diffs.end(),
              [](const SceneBundleEntityDiff& x, const SceneBundleEntityDiff& y) {
                  if (x.entity_kind != y.entity_kind) return x.entity_kind < y.entity_kind;
                  return x.stable_key < y.stable_key;
              });

    // 4. Aggregate counts and breaking verdict.
    std::set<std::string> already_counted_replaced_keys;
    for (const auto& rep : report.instance_replacements) {
        already_counted_replaced_keys.insert(rep.stable_key);
    }
    for (const auto& diff : report.entity_diffs) {
        for (const std::string& cat : diff.categories) {
            if (cat == "renamed") ++report.renamed_count;
            else if (cat == "moved") ++report.moved_count;
            else if (cat == "physics_changed") ++report.physics_changed_count;
            else if (cat == "metadata_changed") ++report.metadata_changed_count;
            else if (cat == "added") ++report.added_count;
            else if (cat == "removed") ++report.removed_count;
            else if (cat == "instance_replaced") {
                if (already_counted_replaced_keys.insert(diff.stable_key).second) {
                    ++report.instance_replaced_count;
                }
            }
        }
        if (diff.breaking) {
            ++report.breaking_change_count;
        }
    }
    if (report.physics_settings_changed) ++report.breaking_change_count;
    if (report.initial_state_changed) ++report.breaking_change_count;
    if (report.instance_replacements.size() > 0) {
        std::set<std::string> entity_replaced_keys;
        for (const auto& diff : report.entity_diffs) {
            if (std::find(diff.categories.begin(), diff.categories.end(), "instance_replaced") != diff.categories.end()) {
                entity_replaced_keys.insert(diff.stable_key);
            }
        }
        for (const auto& rep : report.instance_replacements) {
            if (!entity_replaced_keys.contains(rep.stable_key)) {
                ++report.breaking_change_count;
            }
        }
    }
    const bool pure_rename_or_metadata_only =
            (report.moved_count == 0 && report.physics_changed_count == 0 &&
             report.instance_replaced_count == 0 && report.added_count == 0 &&
             report.removed_count == 0 && !report.physics_settings_changed &&
             !report.initial_state_changed && !artifact_dims_changed &&
             (report.renamed_count > 0 || report.metadata_changed_count > 0));
    if (report.compiled_artifact_changed && !pure_rename_or_metadata_only) {
        ++report.breaking_change_count;
    }

    report.has_changes =
            (!report.entity_diffs.empty() || !report.instance_replacements.empty() ||
             report.physics_settings_changed || report.initial_state_changed ||
             report.compiled_artifact_changed || !report.provenance_changes.empty());
    report.has_breaking_changes = (report.breaking_change_count > 0);
    report.ok = true;
    report.error_code = "ok";
    report.error.clear();
    if (options.progress_callback) {
        options.progress_callback(SceneBundleProgressInfo{"diff_descriptors", 3, 3, after_snapshot.label});
    }
    return report;
}

SceneBundleDiffHighlights SceneBundleWorkflow::SummarizeDiffHighlights(const SceneBundleDiffReport& report) {
    SceneBundleDiffHighlights out;
    auto has_cat = [](const SceneBundleEntityDiff& d, std::string_view cat) {
        return std::find(d.categories.begin(), d.categories.end(), cat) != d.categories.end();
    };
    auto join_fields = [](const std::vector<SceneBundleFieldDelta>& deltas,
                          const std::function<bool(const std::string&)>& pred) {
        std::string s;
        for (const auto& d : deltas) {
            if (!pred || pred(d.field)) {
                if (!s.empty()) s += ", ";
                s += d.field;
            }
        }
        return s;
    };

    std::set<std::string> listed_replacements;
    for (const auto& rep : report.instance_replacements) {
        listed_replacements.insert(rep.stable_key);
        out.robot_instance_replacements.push_back(
                rep.scene_path + " (" + rep.stable_key + "): " +
                rep.before_source_scene + " -> " + rep.after_source_scene);
    }

    for (const auto& delta : report.physics_settings_deltas) {
        out.physics_timestep_and_solver_changes.push_back(
                delta.field + ": " + delta.before.dump() + " -> " + delta.after.dump());
    }

    for (const auto& diff : report.entity_diffs) {
        const std::string entity_label =
                diff.entity_kind + " '" + diff.stable_key + "' (" +
                (!diff.after_scene_path.empty() ? diff.after_scene_path : diff.before_scene_path) + ")";

        if (has_cat(diff, "instance_replaced") && !listed_replacements.contains(diff.stable_key)) {
            const std::string f = join_fields(diff.field_deltas, [](const std::string& name) {
                return name == "source_scene_path";
            });
            out.robot_instance_replacements.push_back(entity_label + (f.empty() ? "" : (": " + f)));
        }

        if (has_cat(diff, "added")) {
            out.stable_id_changes.push_back("Added " + entity_label);
        } else if (has_cat(diff, "removed")) {
            out.stable_id_changes.push_back("Removed " + entity_label);
        } else {
            const std::string id_fields = join_fields(diff.field_deltas, [](const std::string& name) {
                return name == "stable_id" || name == "stable_id_source";
            });
            if (!id_fields.empty()) {
                out.stable_id_changes.push_back(entity_label + ": " + id_fields);
            }
        }

        if (diff.entity_kind == "joint" && has_cat(diff, "physics_changed")) {
            const std::string f = join_fields(diff.field_deltas, [](const std::string& name) {
                return name == "joint_type" || name == "axis" ||
                       name.rfind("limits.", 0) == 0 || name.rfind("dynamics.", 0) == 0 ||
                       name.rfind("actuator.", 0) == 0 || name.rfind("mimic", 0) == 0 ||
                       name.rfind("state_separation.", 0) == 0;
            });
            if (!f.empty()) {
                out.joint_and_actuator_changes.push_back(entity_label + ": " + f);
            }
        }

        if (diff.entity_kind == "collision_shape" || diff.entity_kind == "terrain") {
            if (has_cat(diff, "physics_changed") || has_cat(diff, "added") || has_cat(diff, "removed")) {
                const std::string f = join_fields(diff.field_deltas, nullptr);
                out.collision_geometry_changes.push_back(
                        entity_label + (f.empty() ? (" [" + diff.categories.front() + "]") : (": " + f)));
            }
        } else if (diff.entity_kind == "robot") {
            const std::string ex = join_fields(diff.field_deltas, [](const std::string& name) {
                return name == "collision_exclusions";
            });
            if (!ex.empty()) {
                out.collision_geometry_changes.push_back(entity_label + ": " + ex);
            }
        }

        if (diff.entity_kind == "attachment_pad") {
            if (has_cat(diff, "added") || has_cat(diff, "removed")) {
                out.attachment_pad_overload_changes.push_back(
                        entity_label + " [" + diff.categories.front() + "]");
            } else if (has_cat(diff, "physics_changed")) {
                const std::string f = join_fields(diff.field_deltas, [](const std::string& name) {
                    return name.rfind("overload_limits.", 0) == 0 ||
                           name.rfind("compliance.", 0) == 0 ||
                           name == "enabled" || name == "mechanism" || name == "constraint_type" ||
                           name == "pad_radius_m" || name == "engagement_distance_m" ||
                           name == "max_alignment_angle_deg" || name == "min_engaged_points" ||
                           name.rfind("contact_point_offsets_m", 0) == 0;
                });
                if (!f.empty()) {
                    out.attachment_pad_overload_changes.push_back(entity_label + ": " + f);
                }
            }
        }
    }

    for (const auto& delta : report.initial_state_deltas) {
        if (delta.field.rfind("joints[", 0) == 0) {
            out.joint_and_actuator_changes.push_back(
                    "initial_state." + delta.field + ": " + delta.before.dump() + " -> " + delta.after.dump());
        }
    }
    return out;
}

SceneBundleDiffReport SceneBundleWorkflow::DiffSceneBundles(
        const std::string& before_bundle_dir,
        const std::string& after_bundle_dir,
        const SceneBundleDiffOptions& options) {
    SceneBundleDiffReport report;
    report.before_bundle_dir = before_bundle_dir;
    report.after_bundle_dir = after_bundle_dir;
    auto fail = [&](std::string code, std::string msg) -> SceneBundleDiffReport {
        report.ok = false;
        report.error_code = std::move(code);
        report.error = std::move(msg);
        return report;
    };

    SceneBundleVerifyOptions verify_opts;
    verify_opts.require_double_precision = options.require_double_precision;
    verify_opts.verify_sha256 = true;
    verify_opts.progress_callback = options.progress_callback;
    verify_opts.is_cancelled = options.is_cancelled;

    SceneBundleDescriptorSnapshot before_snapshot;
    SceneBundleVerifyReport before_verify;
    if (!CaptureVerifiedBundleSnapshot(before_bundle_dir, verify_opts, &before_snapshot, &before_verify)) {
        return fail(before_verify.error_code, "Before bundle failed verification: " + before_verify.error);
    }

    SceneBundleDescriptorSnapshot after_snapshot;
    SceneBundleVerifyReport after_verify;
    if (!CaptureVerifiedBundleSnapshot(after_bundle_dir, verify_opts, &after_snapshot, &after_verify)) {
        return fail(after_verify.error_code, "After bundle failed verification: " + after_verify.error);
    }

    return DiffSceneDescriptorSnapshots(before_snapshot, after_snapshot, options);
}

SceneCatalogBatchReport SceneBundleWorkflow::RunSceneCatalogBatch(
        const std::string& catalog_path,
        const SceneCatalogBatchOptions& options) {
    SceneCatalogBatchReport report;
    report.mode = ToString(options.mode);
    report.catalog_path = catalog_path;

    auto fail_catalog = [&](std::string code, std::string msg) -> SceneCatalogBatchReport {
        report.ok = false;
        report.catalog_error = true;
        report.error_code = std::move(code);
        report.error = std::move(msg);
        return report;
    };

    if (catalog_path.empty()) {
        return fail_catalog("invalid_argument", "Catalog path must not be empty.");
    }

    const std::filesystem::path catalog_fs = std::filesystem::absolute(std::filesystem::path(catalog_path));
    const std::filesystem::path catalog_dir = catalog_fs.parent_path();

    Json catalog;
    std::string parse_err;
    if (!ParseJsonFileStrict(catalog_fs, &catalog, nullptr, &parse_err)) {
        return fail_catalog("json_parse_error", parse_err);
    }
    if (!catalog.is_object()) {
        return fail_catalog("validation_error", "Scene catalog root must be a JSON object.");
    }
    if (!catalog.contains("schema_version") || !catalog["schema_version"].is_number_unsigned() ||
        catalog["schema_version"].get<std::uint32_t>() != kSceneWorkflowToolSchemaVersion) {
        return fail_catalog("unsupported_schema_version",
                            "Scene catalog requires schema_version == 1.");
    }
    if (!catalog.contains("project_root") || !catalog["project_root"].is_string() ||
        catalog["project_root"].get<std::string>().empty()) {
        return fail_catalog("validation_error", "Scene catalog missing non-empty 'project_root'.");
    }
    if (!catalog.contains("scenes") || !catalog["scenes"].is_array()) {
        return fail_catalog("validation_error", "Scene catalog missing 'scenes' array.");
    }

    std::filesystem::path project_root_fs(catalog["project_root"].get<std::string>());
    if (project_root_fs.is_relative()) {
        project_root_fs = (catalog_dir / project_root_fs).lexically_normal();
    }
    report.project_root = project_root_fs.string();

    std::error_code ec;
    if (!std::filesystem::is_directory(project_root_fs, ec) || ec) {
        return fail_catalog("invalid_argument",
                            "Catalog project_root '" + report.project_root + "' is not an existing directory.");
    }

    // Parse default_export_options.
    ReadOnlySceneExportOptions default_opts;
    if (catalog.contains("default_export_options") && catalog["default_export_options"].is_object()) {
        const Json& d = catalog["default_export_options"];
        default_opts.require_double_precision = d.value("require_double_precision", true);
        default_opts.include_compiled_mujoco_artifact = d.value("with_mujoco_artifact", false);
        default_opts.fail_on_compile_warnings = d.value("fail_on_warnings", false);
        default_opts.fail_on_unresolved_overrides = d.value("fail_on_unresolved_overrides", true);
        default_opts.require_authored_stable_ids = d.value("require_authored_stable_ids", false);
        default_opts.check_initial_self_contacts = d.value("check_initial_self_contacts", true);
        default_opts.initial_self_contact_penetration_threshold_m =
                d.value("initial_self_contact_penetration_threshold_m", 0.001);
        default_opts.fail_on_initial_self_contact = d.value("fail_on_initial_self_contact", false);
    }

    struct ParsedCatalogEntry {
        std::string id;
        std::string scene;
        std::string bundle_dir;
        bool enabled{true};
        ReadOnlySceneExportOptions export_opts;
    };

    std::vector<ParsedCatalogEntry> entries;
    std::set<std::string> seen_ids;
    std::set<std::string> seen_export_dirs;

    for (std::size_t i = 0; i < catalog["scenes"].size(); ++i) {
        const Json& item = catalog["scenes"][i];
        if (!item.is_object()) {
            return fail_catalog("validation_error", "scenes[" + std::to_string(i) + "] must be an object.");
        }
        const std::string id = item.value("id", std::string{});
        const std::string scene = item.value("scene", std::string{});
        if (id.empty() || scene.empty()) {
            return fail_catalog("validation_error",
                                "scenes[" + std::to_string(i) + "] requires non-empty 'id' and 'scene'.");
        }
        if (!seen_ids.insert(id).second) {
            return fail_catalog("validation_error", "Duplicate scene id '" + id + "' in catalog.");
        }

        ParsedCatalogEntry entry;
        entry.id = id;
        entry.scene = scene;
        entry.enabled = item.value("enabled", true);
        const std::string raw_bundle = item.value("bundle_dir", std::string{});
        if (!raw_bundle.empty()) {
            std::filesystem::path bpath(raw_bundle);
            if (bpath.is_relative()) {
                bpath = (catalog_dir / bpath).lexically_normal();
            }
            entry.bundle_dir = bpath.string();
        }
        if (entry.enabled && options.mode != SceneCatalogBatchMode::Validate && entry.bundle_dir.empty()) {
            return fail_catalog("validation_error",
                                "Scene '" + id + "' requires 'bundle_dir' for batch mode '" + report.mode + "'.");
        }
        if (entry.enabled && options.mode == SceneCatalogBatchMode::Export) {
            std::error_code c_ec;
            const std::filesystem::path norm_dir =
                    std::filesystem::weakly_canonical(std::filesystem::path(entry.bundle_dir), c_ec);
            const std::string key = c_ec ? entry.bundle_dir : norm_dir.string();
            if (!seen_export_dirs.insert(key).second) {
                return fail_catalog("validation_error",
                                    "Duplicate bundle_dir '" + entry.bundle_dir + "' across scenes in batch export.");
            }
        }

        entry.export_opts = default_opts;
        if (item.contains("require_double_precision") && item["require_double_precision"].is_boolean()) {
            entry.export_opts.require_double_precision = item["require_double_precision"].get<bool>();
        }
        if (item.contains("with_mujoco_artifact") && item["with_mujoco_artifact"].is_boolean()) {
            entry.export_opts.include_compiled_mujoco_artifact = item["with_mujoco_artifact"].get<bool>();
        }
        if (item.contains("fail_on_warnings") && item["fail_on_warnings"].is_boolean()) {
            entry.export_opts.fail_on_compile_warnings = item["fail_on_warnings"].get<bool>();
        }
        if (item.contains("fail_on_unresolved_overrides") && item["fail_on_unresolved_overrides"].is_boolean()) {
            entry.export_opts.fail_on_unresolved_overrides = item["fail_on_unresolved_overrides"].get<bool>();
        }
        if (item.contains("require_authored_stable_ids") && item["require_authored_stable_ids"].is_boolean()) {
            entry.export_opts.require_authored_stable_ids = item["require_authored_stable_ids"].get<bool>();
        }
        if (item.contains("check_initial_self_contacts") && item["check_initial_self_contacts"].is_boolean()) {
            entry.export_opts.check_initial_self_contacts = item["check_initial_self_contacts"].get<bool>();
        }
        if (item.contains("initial_self_contact_penetration_threshold_m") &&
            item["initial_self_contact_penetration_threshold_m"].is_number()) {
            entry.export_opts.initial_self_contact_penetration_threshold_m =
                    item["initial_self_contact_penetration_threshold_m"].get<double>();
        }
        if (item.contains("fail_on_initial_self_contact") && item["fail_on_initial_self_contact"].is_boolean()) {
            entry.export_opts.fail_on_initial_self_contact = item["fail_on_initial_self_contact"].get<bool>();
        }
        if (options.allow_f32_override) {
            entry.export_opts.require_double_precision = false;
        }
        if (options.fail_on_warnings_override) {
            entry.export_opts.fail_on_compile_warnings = true;
        }
        if (options.require_authored_stable_ids_override) {
            entry.export_opts.require_authored_stable_ids = true;
        }
        if (options.fail_on_initial_self_contact_override) {
            entry.export_opts.fail_on_initial_self_contact = true;
        }
        entries.push_back(std::move(entry));
    }

    ProjectSettings project_settings(/*register_singleton=*/false);
    ProjectSettings::Scope project_scope(&project_settings);
    if (!project_settings.SetProjectPath(report.project_root)) {
        return fail_catalog("invalid_argument",
                            "Failed to initialize ProjectSettings for '" + report.project_root + "'.");
    }

    report.total_count = entries.size();
    report.results.reserve(entries.size());

    // P2 Failure Isolation: every entry executes independently; failures never abort remaining entries
    // or corrupt already-valid bundles on disk.
    for (const auto& entry : entries) {
        SceneCatalogBatchEntryReport er;
        er.id = entry.id;
        er.scene = entry.scene;
        er.bundle_dir = entry.bundle_dir;

        if (!entry.enabled) {
            er.ok = true;
            er.status = "skipped";
            ++report.skipped_count;
            report.results.push_back(std::move(er));
            continue;
        }

        try {
            if (options.mode == SceneCatalogBatchMode::Validate) {
                const SceneValidationReport vr = ValidateSceneFromPath(entry.scene, entry.export_opts);
                er.ok = vr.ok;
                er.status = vr.ok ? "passed" : "failed";
                er.error_code = ToString(vr.error_code);
                er.error = vr.error;
                er.descriptor_sha256 = vr.descriptor_sha256;
                er.warning_count = vr.warning_count;
                er.initial_self_contact_status = vr.initial_self_contact_check.status;
                er.initial_self_contact_pair_count = vr.initial_self_contact_check.pairs.size();
            } else if (options.mode == SceneCatalogBatchMode::Export) {
                ReadOnlySceneBundleWriteOptions wopts;
                wopts.overwrite_existing = options.overwrite_existing;
                const SceneBundleExportReport xr =
                        ExportSceneBundleFromPath(entry.scene, entry.bundle_dir, entry.export_opts, wopts);
                er.ok = xr.ok;
                er.status = xr.ok ? "passed" : "failed";
                er.error_code = ToString(xr.error_code);
                er.error = xr.error;
                er.descriptor_sha256 = xr.descriptor_sha256;
                er.initial_self_contact_status = xr.initial_self_contact_check.status;
                er.initial_self_contact_pair_count = xr.initial_self_contact_check.pairs.size();
            } else {
                SceneBundleVerifyOptions vopts;
                vopts.require_double_precision = entry.export_opts.require_double_precision;
                vopts.verify_sha256 = true;
                vopts.against_project_dir = report.project_root;
                vopts.source_scene_override = entry.scene;
                const SceneBundleVerifyReport br = VerifySceneBundle(entry.bundle_dir, vopts);
                er.ok = br.ok;
                er.stale = br.stale;
                er.status = br.ok ? "passed" : (br.stale ? "stale" : "failed");
                er.error_code = br.error_code;
                er.error = br.error;
                er.descriptor_sha256 = br.descriptor_sha256;
                er.stale_dependencies = br.stale_dependencies;
            }
        } catch (const std::exception& e) {
            er.ok = false;
            er.status = "failed";
            er.error_code = "exception";
            er.error = e.what();
        }

        if (er.ok) {
            ++report.passed_count;
        } else if (er.stale) {
            ++report.stale_count;
        } else {
            ++report.failed_count;
        }
        report.results.push_back(std::move(er));
    }

    report.ok = (report.failed_count == 0 && report.stale_count == 0);
    if (report.ok) {
        report.error_code = "ok";
    } else if (report.failed_count == 0 && report.stale_count > 0) {
        report.error_code = "stale_bundle";
        report.error = std::to_string(report.stale_count) + " bundle(s) are stale relative to project sources.";
    } else {
        report.error_code = "batch_failed";
        report.error = std::to_string(report.failed_count) + " scene(s) failed, " +
                       std::to_string(report.stale_count) + " stale.";
    }
    return report;
}

Json SceneBundleWorkflow::ToJson(const SceneWorkflowInfoReport& r) {
    return Json{
            {"build_real_precision", r.build_real_precision},
            {"bundle_format_version", r.bundle_format_version},
            {"capabilities", {
                    {"batch_strict_f64_export", r.capabilities.batch_strict_f64_export},
                    {"batch_strict_f64_validate", r.capabilities.batch_strict_f64_validate},
                    {"batch_verify", r.capabilities.batch_verify},
                    {"diff_bundles", r.capabilities.diff_bundles},
                    {"diff_f64_bundle", r.capabilities.diff_f64_bundle},
                    {"f32_preview_export", r.capabilities.f32_preview_export},
                    {"f32_preview_validate", r.capabilities.f32_preview_validate},
                    {"info", r.capabilities.info},
                    {"mujoco_artifact_export", r.capabilities.mujoco_artifact_export},
                    {"strict_f64_export", r.capabilities.strict_f64_export},
                    {"strict_f64_validate", r.capabilities.strict_f64_validate},
                    {"verify_bundle", r.capabilities.verify_bundle},
                    {"verify_bundle_against_project", r.capabilities.verify_bundle_against_project},
                    {"verify_f64_bundle", r.capabilities.verify_f64_bundle},
            }},
            {"descriptor_schema_version", r.descriptor_schema_version},
            {"gobot_version", r.gobot_version},
            {"gobot_version_commit", r.gobot_version_commit},
            {"is_double_precision_build", r.is_double_precision_build},
            {"mujoco_enabled", r.mujoco_enabled},
            {"ok", r.ok},
            {"real_t_bytes", r.real_t_bytes},
            {"schema_version", r.schema_version},
            {"strict_export_default_precision", r.strict_export_default_precision},
            {"workflow_schema_version", r.workflow_schema_version},
    };
}

Json SceneBundleWorkflow::ToJson(const SceneValidationReport& r) {
    Json diags = Json::array();
    for (const auto& d : r.diagnostics) {
        diags.push_back(Json{
                {"message", d.message},
                {"path", d.path},
                {"severity", d.severity == PhysicsSceneCompileSeverity::Error ? "error" : "warning"},
        });
    }
    return Json{
            {"allow_f32_preview", r.allow_f32_preview},
            {"attachment_pad_count", r.attachment_pad_count},
            {"build_real_precision", r.build_real_precision},
            {"camera_count", r.camera_count},
            {"descriptor_sha256", r.descriptor_sha256},
            {"diagnostics", std::move(diags)},
            {"error", r.error},
            {"error_code", ToString(r.error_code)},
            {"error_count", r.error_count},
            {"has_compiled_mujoco_artifact", r.has_compiled_mujoco_artifact},
            {"initial_self_contact_check", ReadOnlySceneExtractor::ToJson(r.initial_self_contact_check)},
            {"joint_count", r.joint_count},
            {"link_count", r.link_count},
            {"loose_collision_shape_count", r.loose_collision_shape_count},
            {"ok", r.ok},
            {"path_fallback_entity_count", r.path_fallback_entity_paths.size()},
            {"path_fallback_entity_paths", r.path_fallback_entity_paths},
            {"referenced_resource_count", r.referenced_resource_count},
            {"referenced_scene_count", r.referenced_scene_count},
            {"robot_count", r.robot_count},
            {"schema_version", r.schema_version},
            {"source_scene_path", r.source_scene_path},
            {"terrain_count", r.terrain_count},
            {"warning_count", r.warning_count},
    };
}

Json SceneBundleWorkflow::ToJson(const SceneBundleExportReport& r) {
    return Json{
            {"allow_f32_preview", r.allow_f32_preview},
            {"build_real_precision", r.build_real_precision},
            {"camera_count", r.camera_count},
            {"descriptor_sha256", r.descriptor_sha256},
            {"error", r.error},
            {"error_code", ToString(r.error_code)},
            {"has_compiled_mujoco_artifact", r.has_compiled_mujoco_artifact},
            {"initial_self_contact_check", ReadOnlySceneExtractor::ToJson(r.initial_self_contact_check)},
            {"loose_collision_shape_count", r.loose_collision_shape_count},
            {"ok", r.ok},
            {"output_dir", r.output_dir},
            {"referenced_resource_count", r.referenced_resource_count},
            {"referenced_scene_count", r.referenced_scene_count},
            {"robot_count", r.robot_count},
            {"schema_version", r.schema_version},
            {"source_scene_path", r.source_scene_path},
    };
}

Json SceneBundleWorkflow::ToJson(const SceneBundleVerifyReport& r) {
    Json stale_arr = Json::array();
    for (const auto& s : r.stale_dependencies) {
        stale_arr.push_back(StaleEntryToJson(s));
    }
    return Json{
            {"allow_f32_preview", r.allow_f32_preview},
            {"build_real_precision", r.build_real_precision},
            {"bundle_dir", r.bundle_dir},
            {"checked_file_count", r.checked_file_count},
            {"checked_resource_count", r.checked_resource_count},
            {"checked_scene_count", r.checked_scene_count},
            {"descriptor_schema_version", r.descriptor_schema_version},
            {"descriptor_sha256", r.descriptor_sha256},
            {"error", r.error},
            {"error_code", r.error_code},
            {"has_compiled_mujoco_artifact", r.has_compiled_mujoco_artifact},
            {"ok", r.ok},
            {"schema_version", r.schema_version},
            {"source_scene_path", r.source_scene_path},
            {"stale", r.stale},
            {"stale_dependencies", std::move(stale_arr)},
    };
}

Json SceneBundleWorkflow::ToJson(const SceneBundleDiffReport& r) {
    Json ps_deltas = Json::array();
    for (const auto& d : r.physics_settings_deltas) ps_deltas.push_back(FieldDeltaToJson(d));
    Json art_deltas = Json::array();
    for (const auto& d : r.compiled_artifact_deltas) art_deltas.push_back(FieldDeltaToJson(d));
    Json init_deltas = Json::array();
    for (const auto& d : r.initial_state_deltas) init_deltas.push_back(FieldDeltaToJson(d));
    Json prov_arr = Json::array();
    for (const auto& p : r.provenance_changes) prov_arr.push_back(StaleEntryToJson(p));

    Json inst_arr = Json::array();
    for (const auto& rep : r.instance_replacements) {
        inst_arr.push_back(Json{
                {"after_source_scene", rep.after_source_scene},
                {"after_stable_key", rep.after_stable_key},
                {"before_source_scene", rep.before_source_scene},
                {"before_stable_key", rep.before_stable_key},
                {"parent_scene_path", rep.parent_scene_path},
                {"scene_path", rep.scene_path},
                {"stable_key", rep.stable_key},
        });
    }

    Json ent_arr = Json::array();
    for (const auto& e : r.entity_diffs) {
        Json fd_arr = Json::array();
        for (const auto& d : e.field_deltas) fd_arr.push_back(FieldDeltaToJson(d));
        ent_arr.push_back(Json{
                {"after_name", e.after_name},
                {"after_scene_path", e.after_scene_path},
                {"before_name", e.before_name},
                {"before_scene_path", e.before_scene_path},
                {"breaking", e.breaking},
                {"categories", e.categories},
                {"entity_kind", e.entity_kind},
                {"field_deltas", std::move(fd_arr)},
                {"path_fallback_identity", e.path_fallback_identity},
                {"replaced_instance_scope", e.replaced_instance_scope},
                {"stable_id", e.stable_id},
                {"stable_id_source", e.stable_id_source},
                {"stable_key", e.stable_key},
        });
    }

    return Json{
            {"added_count", r.added_count},
            {"after_bundle_dir", r.after_bundle_dir},
            {"after_descriptor_sha256", r.after_descriptor_sha256},
            {"after_source_scene_path", r.after_source_scene_path},
            {"before_bundle_dir", r.before_bundle_dir},
            {"before_descriptor_sha256", r.before_descriptor_sha256},
            {"before_source_scene_path", r.before_source_scene_path},
            {"breaking_change_count", r.breaking_change_count},
            {"compiled_artifact_changed", r.compiled_artifact_changed},
            {"compiled_artifact_deltas", std::move(art_deltas)},
            {"entity_diffs", std::move(ent_arr)},
            {"error", r.error},
            {"error_code", r.error_code},
            {"has_breaking_changes", r.has_breaking_changes},
            {"has_changes", r.has_changes},
            {"initial_state_changed", r.initial_state_changed},
            {"initial_state_deltas", std::move(init_deltas)},
            {"instance_replaced_count", r.instance_replaced_count},
            {"instance_replacements", std::move(inst_arr)},
            {"metadata_changed_count", r.metadata_changed_count},
            {"moved_count", r.moved_count},
            {"ok", r.ok},
            {"physics_changed_count", r.physics_changed_count},
            {"physics_settings_changed", r.physics_settings_changed},
            {"physics_settings_deltas", std::move(ps_deltas)},
            {"provenance_changes", std::move(prov_arr)},
            {"removed_count", r.removed_count},
            {"renamed_count", r.renamed_count},
            {"schema_version", r.schema_version},
            {"source_scene_changed", r.source_scene_changed},
    };
}

Json SceneBundleWorkflow::ToJson(const SceneCatalogBatchReport& r) {
    Json res_arr = Json::array();
    for (const auto& e : r.results) {
        Json stale_arr = Json::array();
        for (const auto& s : e.stale_dependencies) {
            stale_arr.push_back(StaleEntryToJson(s));
        }
        res_arr.push_back(Json{
                {"bundle_dir", e.bundle_dir},
                {"descriptor_sha256", e.descriptor_sha256},
                {"error", e.error},
                {"error_code", e.error_code},
                {"id", e.id},
                {"initial_self_contact_pair_count", e.initial_self_contact_pair_count},
                {"initial_self_contact_status", e.initial_self_contact_status},
                {"ok", e.ok},
                {"scene", e.scene},
                {"stale", e.stale},
                {"stale_dependencies", std::move(stale_arr)},
                {"status", e.status},
                {"warning_count", e.warning_count},
        });
    }
    return Json{
            {"catalog_error", r.catalog_error},
            {"catalog_path", r.catalog_path},
            {"error", r.error},
            {"error_code", r.error_code},
            {"failed_count", r.failed_count},
            {"mode", r.mode},
            {"ok", r.ok},
            {"passed_count", r.passed_count},
            {"project_root", r.project_root},
            {"results", std::move(res_arr)},
            {"schema_version", r.schema_version},
            {"skipped_count", r.skipped_count},
            {"stale_count", r.stale_count},
            {"total_count", r.total_count},
    };
}

} // namespace gobot
