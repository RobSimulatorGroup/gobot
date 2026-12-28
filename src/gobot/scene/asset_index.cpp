/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/asset_index.hpp"

#include <algorithm>
#include <cctype>
#include <deque>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <unordered_set>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/scene_document_migration.hpp"
#include "gobot/core/types.hpp"

namespace gobot {
namespace {

std::string ToLowerAscii(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    for (unsigned char c : input) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string TrimAscii(std::string_view input) {
    std::size_t start = 0;
    while (start < input.size() && std::isspace(static_cast<unsigned char>(input[start]))) {
        ++start;
    }
    std::size_t end = input.size();
    while (end > start && std::isspace(static_cast<unsigned char>(input[end - 1]))) {
        --end;
    }
    return std::string(input.substr(start, end - start));
}

bool EndsWithAscii(std::string_view str, std::string_view suffix) {
    return str.size() >= suffix.size() &&
           str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool StartsWithAscii(std::string_view str, std::string_view prefix) {
    return str.size() >= prefix.size() && str.compare(0, prefix.size(), prefix) == 0;
}

bool ReadTextFileLimited(const std::filesystem::path& path,
                         std::size_t max_bytes,
                         std::string* out_text,
                         std::string* out_error) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        if (out_error) *out_error = "Failed to open file: " + path.string();
        return false;
    }
    if (max_bytes == 0) {
        std::ostringstream oss;
        oss << ifs.rdbuf();
        if (ifs.bad()) {
            if (out_error) *out_error = "I/O error reading file: " + path.string();
            return false;
        }
        *out_text = oss.str();
        return true;
    }
    std::string buffer(max_bytes, '\0');
    ifs.read(buffer.data(), static_cast<std::streamsize>(max_bytes));
    buffer.resize(static_cast<std::size_t>(ifs.gcount()));
    if (ifs.bad()) {
        if (out_error) *out_error = "I/O error reading file: " + path.string();
        return false;
    }
    *out_text = std::move(buffer);
    return true;
}

std::int64_t FileTimeToUnixNs(const std::filesystem::file_time_type& ft) {
    return static_cast<std::int64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(ft.time_since_epoch()).count());
}

bool IsMeshExtension(std::string_view ext_lower) {
    return ext_lower == ".obj" || ext_lower == ".stl" || ext_lower == ".ply" ||
           ext_lower == ".glb" || ext_lower == ".gltf" || ext_lower == ".dae" ||
           ext_lower == ".fbx";
}

bool IsImageExtension(std::string_view ext_lower) {
    return ext_lower == ".png" || ext_lower == ".jpg" || ext_lower == ".jpeg" ||
           ext_lower == ".tga" || ext_lower == ".bmp" || ext_lower == ".webp" ||
           ext_lower == ".hdr" || ext_lower == ".exr" || ext_lower == ".ktx" ||
           ext_lower == ".dds";
}

bool IsShaderExtension(std::string_view ext_lower) {
    return ext_lower == ".glsl" || ext_lower == ".vert" || ext_lower == ".frag" ||
           ext_lower == ".comp" || ext_lower == ".geom" || ext_lower == ".shader";
}

std::string NormalizeDirectoryResPath(std::string_view rel_path) {
    const std::size_t slash = rel_path.rfind('/');
    if (slash == std::string_view::npos) {
        return "res://";
    }
    return "res://" + std::string(rel_path.substr(0, slash));
}

bool IsFixedJointTypeJson(const Json& val) {
    if (val.is_string()) {
        return ToLowerAscii(val.get<std::string>()) == "fixed";
    }
    if (val.is_number_integer()) {
        return val.get<int>() == 0;
    }
    return false;
}

std::string ExtractXmlAttributeValue(std::string_view text,
                                     std::string_view tag_prefix,
                                     std::string_view attr_name) {
    const std::size_t tag_pos = text.find(tag_prefix);
    if (tag_pos == std::string_view::npos) {
        return {};
    }
    const std::size_t tag_end = text.find('>', tag_pos);
    if (tag_end == std::string_view::npos) {
        return {};
    }
    const std::string_view header = text.substr(tag_pos, tag_end - tag_pos);
    const std::string needle = std::string(attr_name) + "=";
    const std::size_t attr_pos = header.find(needle);
    if (attr_pos == std::string_view::npos) {
        return {};
    }
    std::size_t q = attr_pos + needle.size();
    while (q < header.size() && std::isspace(static_cast<unsigned char>(header[q]))) {
        ++q;
    }
    if (q >= header.size() || (header[q] != '"' && header[q] != '\'')) {
        return {};
    }
    const char quote = header[q++];
    const std::size_t close = header.find(quote, q);
    if (close == std::string_view::npos) {
        return {};
    }
    return std::string(header.substr(q, close - q));
}

std::uint32_t CountXmlTagOccurrences(std::string_view text, std::string_view tag_name) {
    std::uint32_t count = 0;
    const std::string needle = "<" + std::string(tag_name);
    std::size_t pos = 0;
    while ((pos = text.find(needle, pos)) != std::string_view::npos) {
        const std::size_t after = pos + needle.size();
        if (after < text.size()) {
            const char c = text[after];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '>' || c == '/') {
                ++count;
            }
        }
        pos = after;
    }
    return count;
}

void ExtractMountInterfaceTags(const std::vector<std::string>& groups,
                               std::vector<std::string>* out_tags) {
    std::set<std::string> unique_tags;
    for (const std::string& g : groups) {
        const std::string lower = ToLowerAscii(TrimAscii(g));
        if (StartsWithAscii(lower, "gobot:mount:")) {
            const std::string tag = lower.substr(std::string_view("gobot:mount:").size());
            if (!tag.empty()) unique_tags.insert(tag);
        } else if (StartsWithAscii(lower, "mount:")) {
            const std::string tag = lower.substr(std::string_view("mount:").size());
            if (!tag.empty()) unique_tags.insert(tag);
        }
    }
    out_tags->assign(unique_tags.begin(), unique_tags.end());
}

std::optional<RoboticsAssetCategory> TryCategoryFromExplicitGroups(const std::vector<std::string>& groups) {
    for (const std::string& g : groups) {
        const std::string lower = ToLowerAscii(TrimAscii(g));
        if (lower == "gobot:tool" || lower == "tool" || lower == "end_effector" ||
            lower == "gripper" || lower == "suction") {
            return RoboticsAssetCategory::EndEffectorTool;
        }
        if (lower == "gobot:robot" || lower == "robot") {
            return RoboticsAssetCategory::Robot;
        }
        if (lower == "gobot:sensor" || lower == "sensor" || lower == "camera") {
            return RoboticsAssetCategory::SensorAssembly;
        }
        if (lower == "gobot:workstation" || lower == "workstation" || lower == "workcell") {
            return RoboticsAssetCategory::WorkstationScene;
        }
        if (lower == "gobot:prop" || lower == "prop" || lower == "workpiece" ||
            lower == "fixture" || lower == "table" || lower == "conveyor") {
            return RoboticsAssetCategory::WorkpieceOrProp;
        }
    }
    return std::nullopt;
}

void FinalizeSearchHaystack(AssetMetadataEntry& entry) {
    std::ostringstream oss;
    auto append = [&](std::string_view sv) {
        if (!sv.empty()) {
            oss << ToLowerAscii(sv) << ' ';
        }
    };
    append(entry.file_name);
    append(entry.relative_path);
    append(entry.root_type);
    append(entry.root_name);
    append(entry.semantic_label);
    append(entry.stable_id);
    append(ToString(entry.category));
    append(ToString(entry.file_kind));
    append(entry.single_root_link_name);
    for (const auto& g : entry.groups) append(g);
    for (const auto& t : entry.mount_interface_tags) append(t);
    for (const auto& s : entry.open_mount_socket_names) append(s);
    if ((entry.tool_mechanism_flags & ToolMechanism_Vacuum) != 0u) append("vacuum suction pad");
    if ((entry.tool_mechanism_flags & ToolMechanism_Magnetic) != 0u) append("magnetic pad");
    if ((entry.tool_mechanism_flags & ToolMechanism_JawGripper) != 0u) append("gripper jaw");
    if ((entry.tool_mechanism_flags & ToolMechanism_Hybrid) != 0u) append("hybrid tool");
    if ((entry.sensor_flags & SensorCapability_MonoCamera) != 0u) append("mono camera");
    if ((entry.sensor_flags & SensorCapability_StereoCamera) != 0u) append("stereo camera");
    if ((entry.sensor_flags & SensorCapability_AttachmentPad) != 0u) append("attachment_pad");
    if ((entry.sensor_flags & SensorCapability_TactileSensor) != 0u) append("tactile sensor");
    if (entry.is_mountable_tool_candidate) append("mountable");
    if (!entry.open_mount_socket_names.empty()) append("mount_socket");
    entry.search_haystack_lower = oss.str();
}

void ParseJscnMetadata(const std::filesystem::path& abs_path, AssetMetadataEntry& entry) {
    entry.file_kind = AssetFileKind::SceneJscn;
    entry.default_drop_behavior = AssetDropBehavior::None;

    std::string raw_text;
    std::string io_err;
    if (!ReadTextFileLimited(abs_path, 0, &raw_text, &io_err)) {
        entry.parse_ok = false;
        entry.parse_error = io_err;
        entry.category = RoboticsAssetCategory::Other;
        return;
    }

    Json doc;
    try {
        doc = Json::parse(raw_text);
    } catch (const std::exception& e) {
        entry.parse_ok = false;
        entry.parse_error = std::string("Invalid JSON: ") + e.what();
        entry.category = RoboticsAssetCategory::Other;
        return;
    }

    SceneDocumentKind kind = SceneDocumentKind::Scene;
    int version = 0;
    std::string header_err;
    if (!ValidateSceneDocumentHeader(
                doc, entry.res_path, kSceneDocumentMinSupportedVersion,
                kSceneDocumentCurrentVersion, &kind, &version, &header_err)) {
        entry.parse_ok = false;
        entry.parse_error = header_err;
        entry.category = RoboticsAssetCategory::Other;
        return;
    }
    if (kind != SceneDocumentKind::Scene) {
        entry.parse_ok = false;
        entry.parse_error = "Expected SCENE document in .jscn file.";
        entry.category = RoboticsAssetCategory::Other;
        return;
    }

    std::vector<SceneDocumentExternalResourceEntry> ext_resources;
    std::string ext_err;
    if (ParseSceneDocumentExternalResources(doc, entry.res_path, &ext_resources, &ext_err)) {
        std::set<std::string> scene_refs;
        std::set<std::string> res_refs;
        for (const auto& ext : ext_resources) {
            const std::string resolved = ext.resolved_path.empty()
                                                 ? ProjectAssetIndex::NormalizeResPath(ext.raw_path)
                                                 : ProjectAssetIndex::NormalizeResPath(ext.resolved_path);
            if (resolved.empty()) continue;
            const std::string ext_lower = ToLowerAscii(std::filesystem::path(resolved).extension().string());
            if (ext.type == "PackedScene" || ext_lower == ".jscn") {
                scene_refs.insert(resolved);
            } else {
                res_refs.insert(resolved);
            }
        }
        entry.referenced_scene_paths.assign(scene_refs.begin(), scene_refs.end());
        entry.referenced_resource_paths.assign(res_refs.begin(), res_refs.end());
    }

    if (!doc.contains("__NODES__") || !doc["__NODES__"].is_array() || doc["__NODES__"].empty()) {
        entry.parse_ok = false;
        entry.parse_error = "Scene document has no __NODES__ array.";
        entry.category = RoboticsAssetCategory::Other;
        return;
    }

    const Json& nodes = doc["__NODES__"];
    const std::size_t n_nodes = nodes.size();
    entry.node_count = static_cast<std::uint32_t>(n_nodes);

    std::vector<int> parents(n_nodes, -1);
    std::vector<std::string> types(n_nodes);
    std::vector<std::string> names(n_nodes);
    std::vector<bool> is_instance(n_nodes, false);
    std::vector<std::vector<std::size_t>> children(n_nodes);

    for (std::size_t i = 0; i < n_nodes; ++i) {
        const Json& node = nodes[i];
        if (!node.is_object()) continue;
        if (node.contains("type") && node["type"].is_string()) {
            types[i] = node["type"].get<std::string>();
        }
        if (node.contains("name") && node["name"].is_string()) {
            names[i] = node["name"].get<std::string>();
        }
        if (node.contains("instance") && !node["instance"].is_null()) {
            is_instance[i] = true;
            ++entry.sub_scene_instance_count;
        }
        int parent_idx = -1;
        if (node.contains("parent") && ReadSceneDocumentParentIndex(node["parent"], n_nodes, parent_idx)) {
            parents[i] = parent_idx;
            if (parent_idx >= 0 && static_cast<std::size_t>(parent_idx) < n_nodes) {
                children[static_cast<std::size_t>(parent_idx)].push_back(i);
            }
        }
    }

    // Root node properties
    entry.root_type = types[0];
    entry.root_name = names[0];
    if (nodes[0].is_object() && nodes[0].contains("properties") && nodes[0]["properties"].is_object()) {
        const Json& props = nodes[0]["properties"];
        if (props.contains("semantic_label") && props["semantic_label"].is_string()) {
            entry.semantic_label = props["semantic_label"].get<std::string>();
        }
        if (props.contains("stable_id") && props["stable_id"].is_string()) {
            entry.stable_id = props["stable_id"].get<std::string>();
        }
        if (props.contains("groups") && props["groups"].is_array()) {
            for (const auto& g : props["groups"]) {
                if (g.is_string()) {
                    const std::string gs = g.get<std::string>();
                    if (!gs.empty()) entry.groups.push_back(gs);
                }
            }
        }
    }
    ExtractMountInterfaceTags(entry.groups, &entry.mount_interface_tags);

    bool has_vacuum_pad = false;
    bool has_magnetic_pad = false;
    bool has_mono_camera = false;
    bool has_stereo_camera = false;
    bool has_tactile = false;
    bool has_other_sensor = false;
    bool has_mimic_joint = false;

    for (std::size_t i = 0; i < n_nodes; ++i) {
        const std::string& t = types[i];
        const Json* props = (nodes[i].is_object() && nodes[i].contains("properties") &&
                             nodes[i]["properties"].is_object())
                                    ? &nodes[i]["properties"]
                                    : nullptr;

        if (t == "Robot3D") {
            ++entry.robot_count;
        } else if (t == "Link3D") {
            ++entry.link_count;
        } else if (t == "Joint3D") {
            ++entry.joint_count;
            bool is_fixed = false;
            if (props != nullptr) {
                if (props->contains("joint_type")) {
                    is_fixed = IsFixedJointTypeJson((*props)["joint_type"]);
                }
                if (props->contains("mimic_joint") && (*props)["mimic_joint"].is_string() &&
                    !(*props)["mimic_joint"].get<std::string>().empty()) {
                    has_mimic_joint = true;
                }
            }
            if (!is_fixed) {
                ++entry.actuated_dof_count;
            }
        } else if (t == "AttachmentPad3D") {
            ++entry.attachment_pad_count;
            entry.sensor_flags |= SensorCapability_AttachmentPad;
            bool is_magnetic = false;
            if (props != nullptr && props->contains("mechanism")) {
                const Json& m = (*props)["mechanism"];
                if ((m.is_string() && ToLowerAscii(m.get<std::string>()) == "magnetic") ||
                    (m.is_number_integer() && m.get<int>() == 1)) {
                    is_magnetic = true;
                }
            }
            if (is_magnetic) {
                has_magnetic_pad = true;
            } else {
                has_vacuum_pad = true;
            }
        } else if (t == "Camera3D") {
            ++entry.camera_count;
            double baseline = 0.0;
            if (props != nullptr && props->contains("stereo_baseline") &&
                (*props)["stereo_baseline"].is_number()) {
                baseline = (*props)["stereo_baseline"].get<double>();
            }
            if (baseline > 0.0) {
                has_stereo_camera = true;
            } else {
                has_mono_camera = true;
            }
        } else if (t == "TactileSensor3D") {
            ++entry.sensor_count;
            has_tactile = true;
        } else if (EndsWithAscii(t, "Sensor3D")) {
            ++entry.sensor_count;
            has_other_sensor = true;
        } else if (t == "MeshInstance3D") {
            ++entry.mesh_instance_count;
        } else if (t == "CollisionShape3D") {
            ++entry.collision_shape_count;
        } else if (t == "RigidBody3D") {
            ++entry.rigid_body_count;
        }
    }

    if (has_mono_camera) entry.sensor_flags |= SensorCapability_MonoCamera;
    if (has_stereo_camera || entry.camera_count >= 2u) {
        entry.sensor_flags |= SensorCapability_StereoCamera;
    }
    if (has_tactile) entry.sensor_flags |= SensorCapability_TactileSensor;
    if (has_other_sensor) entry.sensor_flags |= SensorCapability_OtherSensor;

    // Robot3D mountability & open terminal Joint3D mount socket analysis
    if (entry.root_type == "Robot3D") {
        std::vector<std::string> physical_root_links;
        for (std::size_t c : children[0]) {
            if (types[c] != "Link3D") continue;
            if (names[c] == "VirtualRoot") {
                bool found_child_link = false;
                for (std::size_t vc : children[c]) {
                    if (types[vc] == "Joint3D") {
                        for (std::size_t jc : children[vc]) {
                            if (types[jc] == "Link3D") {
                                physical_root_links.push_back(names[jc]);
                                found_child_link = true;
                            }
                        }
                    } else if (types[vc] == "Link3D") {
                        physical_root_links.push_back(names[vc]);
                        found_child_link = true;
                    }
                }
                if (!found_child_link) {
                    physical_root_links.push_back(names[c]);
                }
            } else {
                physical_root_links.push_back(names[c]);
            }
        }
        entry.root_physical_link_count = static_cast<std::uint32_t>(physical_root_links.size());
        if (physical_root_links.size() == 1u) {
            entry.is_mountable_tool_candidate = true;
            entry.single_root_link_name = physical_root_links[0];
        }

        // Open terminal Joint3D mount sockets: a Joint3D under the root Robot3D with no direct
        // child Link3D, no direct child Joint3D, and no already-mounted Robot3D/instance child.
        for (std::size_t i = 1; i < n_nodes; ++i) {
            if (types[i] != "Joint3D") continue;
            // Ensure this joint belongs directly to the root Robot3D (not inside a nested Robot3D).
            bool inside_nested_robot = false;
            int p = parents[i];
            while (p > 0) {
                if (types[static_cast<std::size_t>(p)] == "Robot3D") {
                    inside_nested_robot = true;
                    break;
                }
                p = parents[static_cast<std::size_t>(p)];
            }
            if (inside_nested_robot) continue;

            bool has_blocking_child = false;
            for (std::size_t jc : children[i]) {
                if (types[jc] == "Link3D" || types[jc] == "Joint3D" ||
                    types[jc] == "Robot3D" || is_instance[jc]) {
                    has_blocking_child = true;
                    break;
                }
            }
            if (!has_blocking_child) {
                entry.open_mount_socket_names.push_back(names[i]);
            }
        }
    }

    // Tool mechanism flags
    if (has_vacuum_pad) entry.tool_mechanism_flags |= ToolMechanism_Vacuum;
    if (has_magnetic_pad) entry.tool_mechanism_flags |= ToolMechanism_Magnetic;
    const bool has_pad = has_vacuum_pad || has_magnetic_pad;
    const bool looks_like_jaw =
            (entry.root_type == "Robot3D" && entry.open_mount_socket_names.empty() &&
             entry.actuated_dof_count > 0 && entry.actuated_dof_count <= 4 &&
             (has_mimic_joint || entry.is_mountable_tool_candidate));
    if (looks_like_jaw) {
        entry.tool_mechanism_flags |= ToolMechanism_JawGripper;
    }
    if (has_pad && looks_like_jaw) {
        entry.tool_mechanism_flags |= ToolMechanism_Hybrid;
    }

    // Determine robotics category: explicit generic group override first, then structural heuristics.
    if (const auto explicit_cat = TryCategoryFromExplicitGroups(entry.groups); explicit_cat.has_value()) {
        entry.category = *explicit_cat;
    } else if (entry.root_type == "Camera3D" || EndsWithAscii(entry.root_type, "Sensor3D")) {
        entry.category = RoboticsAssetCategory::SensorAssembly;
    } else if (entry.root_type == "Robot3D") {
        if (has_pad && entry.open_mount_socket_names.empty() && entry.actuated_dof_count <= 4) {
            entry.category = RoboticsAssetCategory::EndEffectorTool;
        } else if (!entry.open_mount_socket_names.empty() || entry.actuated_dof_count >= 3) {
            entry.category = RoboticsAssetCategory::Robot;
        } else if (entry.is_mountable_tool_candidate &&
                   (entry.actuated_dof_count > 0 || entry.link_count >= 2 || entry.joint_count > 0)) {
            entry.category = RoboticsAssetCategory::EndEffectorTool;
        } else if (entry.is_mountable_tool_candidate &&
                   (entry.camera_count + entry.sensor_count > 0) && entry.link_count == 1) {
            entry.category = RoboticsAssetCategory::SensorAssembly;
        } else if (entry.is_mountable_tool_candidate) {
            // Single-link mountable Robot3D without open sockets (e.g. passive end-effector / suction palm)
            entry.category = RoboticsAssetCategory::EndEffectorTool;
        } else {
            entry.category = RoboticsAssetCategory::Robot;
        }
    } else {
        if (entry.sub_scene_instance_count > 0 || entry.robot_count > 0) {
            entry.category = RoboticsAssetCategory::WorkstationScene;
        } else if (entry.attachment_pad_count > 0) {
            entry.category = RoboticsAssetCategory::EndEffectorTool;
        } else if ((entry.camera_count + entry.sensor_count > 0) &&
                   entry.rigid_body_count == 0 && entry.collision_shape_count == 0) {
            entry.category = RoboticsAssetCategory::SensorAssembly;
        } else {
            entry.category = RoboticsAssetCategory::WorkpieceOrProp;
        }
    }

    if (entry.category == RoboticsAssetCategory::EndEffectorTool &&
        entry.tool_mechanism_flags == ToolMechanism_None) {
        entry.tool_mechanism_flags = ToolMechanism_Custom;
    }

    if (entry.is_mountable_tool_candidate &&
        (entry.category == RoboticsAssetCategory::EndEffectorTool ||
         entry.category == RoboticsAssetCategory::SensorAssembly)) {
        entry.default_drop_behavior = AssetDropBehavior::MountOrReplaceTool;
    } else {
        entry.default_drop_behavior = AssetDropBehavior::InstantiateSceneReference;
    }
}

void ParseJresMetadata(const std::filesystem::path& abs_path, AssetMetadataEntry& entry) {
    entry.file_kind = AssetFileKind::ResourceJres;
    entry.category = RoboticsAssetCategory::Other;
    entry.default_drop_behavior = AssetDropBehavior::None;

    std::string raw_text;
    std::string io_err;
    if (!ReadTextFileLimited(abs_path, 0, &raw_text, &io_err)) {
        entry.parse_ok = false;
        entry.parse_error = io_err;
        return;
    }
    Json doc;
    try {
        doc = Json::parse(raw_text);
    } catch (const std::exception& e) {
        entry.parse_ok = false;
        entry.parse_error = std::string("Invalid JSON: ") + e.what();
        return;
    }

    SceneDocumentKind kind = SceneDocumentKind::Resource;
    int version = 0;
    std::string header_err;
    if (!ValidateSceneDocumentHeader(
                doc, entry.res_path, kSceneDocumentMinSupportedVersion,
                kSceneDocumentCurrentVersion, &kind, &version, &header_err)) {
        entry.parse_ok = false;
        entry.parse_error = header_err;
        entry.category = RoboticsAssetCategory::Other;
        entry.default_drop_behavior = AssetDropBehavior::None;
        return;
    }
    if (kind != SceneDocumentKind::Resource) {
        entry.parse_ok = false;
        entry.parse_error = "Expected RESOURCE document in .jres file.";
        entry.category = RoboticsAssetCategory::Other;
        entry.default_drop_behavior = AssetDropBehavior::None;
        return;
    }
    if (doc.contains("__NODES__")) {
        entry.parse_ok = false;
        entry.parse_error = "__NODES__ requires __META_TYPE__: SCENE.";
        entry.category = RoboticsAssetCategory::Other;
        entry.default_drop_behavior = AssetDropBehavior::None;
        return;
    }
    const auto type_it = doc.find("__TYPE__");
    if (type_it == doc.end() || !type_it->is_string() || type_it->get<std::string>().empty()) {
        entry.parse_ok = false;
        entry.parse_error = "Resource document must contain non-empty string __TYPE__.";
        entry.category = RoboticsAssetCategory::Other;
        entry.default_drop_behavior = AssetDropBehavior::None;
        return;
    }
    const auto res_it = doc.find("__RESOURCE__");
    if (res_it == doc.end() || !res_it->is_object()) {
        entry.parse_ok = false;
        entry.parse_error = "Resource document must contain object __RESOURCE__.";
        entry.category = RoboticsAssetCategory::Other;
        entry.default_drop_behavior = AssetDropBehavior::None;
        return;
    }

    entry.root_type = type_it->get<std::string>();
    if (res_it->contains("resource_name") && (*res_it)["resource_name"].is_string()) {
        entry.root_name = (*res_it)["resource_name"].get<std::string>();
    }
    std::vector<SceneDocumentExternalResourceEntry> ext_resources;
    std::string ext_err;
    if (ParseSceneDocumentExternalResources(doc, entry.res_path, &ext_resources, &ext_err)) {
        std::set<std::string> scene_refs;
        std::set<std::string> res_refs;
        for (const auto& ext : ext_resources) {
            const std::string resolved = ext.resolved_path.empty()
                                                 ? ProjectAssetIndex::NormalizeResPath(ext.raw_path)
                                                 : ProjectAssetIndex::NormalizeResPath(ext.resolved_path);
            if (resolved.empty()) continue;
            const std::string ext_lower = ToLowerAscii(std::filesystem::path(resolved).extension().string());
            if (ext.type == "PackedScene" || ext_lower == ".jscn") {
                scene_refs.insert(resolved);
            } else {
                res_refs.insert(resolved);
            }
        }
        entry.referenced_scene_paths.assign(scene_refs.begin(), scene_refs.end());
        entry.referenced_resource_paths.assign(res_refs.begin(), res_refs.end());
    }
    const std::string lower_type = ToLowerAscii(entry.root_type);
    if (ProjectAssetIndex::IsMaterialResourceType(entry.root_type)) {
        entry.category = RoboticsAssetCategory::Material;
        entry.default_drop_behavior = AssetDropBehavior::ApplyMaterialResource;
    } else if (lower_type.find("mesh") != std::string::npos) {
        entry.category = RoboticsAssetCategory::Mesh;
        entry.default_drop_behavior = AssetDropBehavior::CreateMeshNode;
    } else if (lower_type.find("texture") != std::string::npos ||
               lower_type.find("shader") != std::string::npos) {
        entry.category = RoboticsAssetCategory::Material;
    }
}

std::string TryResolveLocalResPath(const std::filesystem::path& candidate_path,
                                   const std::filesystem::path& project_root) {
    if (candidate_path.empty() || project_root.empty()) {
        return {};
    }
    const std::filesystem::path normalized = candidate_path.lexically_normal();
    const std::filesystem::path rel = normalized.lexically_relative(project_root);
    if (rel.empty()) {
        return {};
    }
    const std::string rel_posix = rel.generic_string();
    if (rel_posix.empty() || rel_posix == "." || StartsWithAscii(rel_posix, "..")) {
        return {};
    }
    return ProjectAssetIndex::NormalizeResPath("res://" + rel_posix);
}

void ExtractXmlResourceDependencies(const std::string& text,
                                    const std::filesystem::path& xml_abs_path,
                                    const std::filesystem::path& project_root,
                                    bool is_mjcf,
                                    AssetMetadataEntry& entry) {
    if (project_root.empty()) {
        return;
    }
    std::filesystem::path mesh_base_dir = xml_abs_path.parent_path();
    if (is_mjcf) {
        const std::string meshdir = ExtractXmlAttributeValue(text, "<compiler", "meshdir");
        if (!meshdir.empty()) {
            mesh_base_dir = (xml_abs_path.parent_path() / meshdir).lexically_normal();
        }
    }

    std::set<std::string> refs(entry.referenced_resource_paths.begin(),
                               entry.referenced_resource_paths.end());
    for (const std::string_view attr : {std::string_view("filename=\""), std::string_view("file=\"")}) {
        std::size_t pos = 0;
        while ((pos = text.find(attr, pos)) != std::string::npos) {
            pos += attr.size();
            const std::size_t close = text.find('"', pos);
            if (close == std::string::npos) break;
            std::string ref = TrimAscii(text.substr(pos, close - pos));
            pos = close + 1;
            if (ref.empty() || StartsWithAscii(ref, "package://")) continue;
            if (StartsWithAscii(ref, "res://")) {
                const std::string norm = ProjectAssetIndex::NormalizeResPath(ref);
                if (!norm.empty()) refs.insert(norm);
                continue;
            }
            if (StartsWithAscii(ref, "file://")) {
                ref = ref.substr(7);
            }
            const std::filesystem::path raw_p(ref);
            const std::filesystem::path direct_candidate =
                    raw_p.is_absolute() ? raw_p : (xml_abs_path.parent_path() / raw_p);
            std::filesystem::path chosen = direct_candidate;
            if (is_mjcf && !raw_p.is_absolute() && mesh_base_dir != xml_abs_path.parent_path()) {
                std::error_code ec;
                const std::filesystem::path meshdir_candidate = mesh_base_dir / raw_p;
                if (std::filesystem::is_regular_file(meshdir_candidate, ec) ||
                    !std::filesystem::is_regular_file(direct_candidate, ec)) {
                    chosen = meshdir_candidate;
                }
            }
            const std::string localized = TryResolveLocalResPath(chosen, project_root);
            if (!localized.empty() && localized != entry.res_path) {
                refs.insert(localized);
            }
        }
    }
    entry.referenced_resource_paths.assign(refs.begin(), refs.end());
}

void ExtractCompanionMeshResourceDependencies(const std::filesystem::path& abs_path,
                                              std::string_view ext_lower,
                                              const std::filesystem::path& project_root,
                                              AssetMetadataEntry& entry) {
    if (project_root.empty()) {
        return;
    }
    std::set<std::string> refs(entry.referenced_resource_paths.begin(),
                               entry.referenced_resource_paths.end());
    if (ext_lower == ".obj") {
        std::string head;
        if (!ReadTextFileLimited(abs_path, 65536u, &head, nullptr)) return;
        std::istringstream iss(head);
        std::string line;
        while (std::getline(iss, line)) {
            const std::string trimmed = TrimAscii(line);
            if (trimmed.size() > 7u &&
                (StartsWithAscii(ToLowerAscii(trimmed), "mtllib ") ||
                 StartsWithAscii(ToLowerAscii(trimmed), "mtllib\t"))) {
                const std::string rest = TrimAscii(trimmed.substr(7u));
                if (rest.empty()) continue;
                const std::filesystem::path single = abs_path.parent_path() / rest;
                std::error_code ec;
                if (std::filesystem::is_regular_file(single, ec)) {
                    const std::string loc = TryResolveLocalResPath(single, project_root);
                    if (!loc.empty() && loc != entry.res_path) refs.insert(loc);
                } else {
                    std::istringstream tok_ss(rest);
                    std::string tok;
                    while (tok_ss >> tok) {
                        const std::string loc = TryResolveLocalResPath(abs_path.parent_path() / tok, project_root);
                        if (!loc.empty() && loc != entry.res_path) refs.insert(loc);
                    }
                }
            }
        }
    } else if (ext_lower == ".mtl") {
        std::string text;
        if (!ReadTextFileLimited(abs_path, 262144u, &text, nullptr)) return;
        std::istringstream iss(text);
        std::string line;
        while (std::getline(iss, line)) {
            const std::string trimmed = TrimAscii(line);
            if (trimmed.empty() || trimmed[0] == '#') continue;
            const std::string lower = ToLowerAscii(trimmed);
            if (StartsWithAscii(lower, "map_") || StartsWithAscii(lower, "bump ") ||
                StartsWithAscii(lower, "bump\t") || StartsWithAscii(lower, "norm ") ||
                StartsWithAscii(lower, "norm\t") || StartsWithAscii(lower, "disp ") ||
                StartsWithAscii(lower, "decal ") || StartsWithAscii(lower, "refl ")) {
                const std::size_t ws = trimmed.find_last_of(" \t");
                if (ws != std::string::npos && ws + 1u < trimmed.size()) {
                    const std::string rel = trimmed.substr(ws + 1u);
                    const std::string loc = TryResolveLocalResPath(abs_path.parent_path() / rel, project_root);
                    if (!loc.empty() && loc != entry.res_path) refs.insert(loc);
                }
            }
        }
    } else if (ext_lower == ".gltf") {
        std::string text;
        if (!ReadTextFileLimited(abs_path, 4u * 1024u * 1024u, &text, nullptr)) return;
        Json doc;
        try {
            doc = Json::parse(text);
        } catch (...) {
            return;
        }
        if (!doc.is_object()) return;
        auto scan_uri_array = [&](const char* key) {
            if (!doc.contains(key) || !doc[key].is_array()) return;
            for (const auto& item : doc[key]) {
                if (!item.is_object() || !item.contains("uri") || !item["uri"].is_string()) continue;
                const std::string uri = TrimAscii(item["uri"].get<std::string>());
                if (uri.empty() || StartsWithAscii(ToLowerAscii(uri), "data:")) continue;
                const std::string loc = TryResolveLocalResPath(abs_path.parent_path() / uri, project_root);
                if (!loc.empty() && loc != entry.res_path) refs.insert(loc);
            }
        };
        scan_uri_array("buffers");
        scan_uri_array("images");
    }
    entry.referenced_resource_paths.assign(refs.begin(), refs.end());
}

void ParseRobotXmlMetadata(const std::filesystem::path& abs_path,
                           std::string_view ext_lower,
                           const std::filesystem::path& project_root,
                           AssetMetadataEntry& entry) {
    // Cap lightweight XML sniff at 4 MiB to stay fast on huge generated files while still scanning cleanly.
    std::string text;
    std::string io_err;
    if (!ReadTextFileLimited(abs_path, 4u * 1024u * 1024u, &text, &io_err)) {
        entry.parse_ok = false;
        entry.parse_error = io_err;
        entry.file_kind = AssetFileKind::Other;
        entry.category = RoboticsAssetCategory::Other;
        return;
    }

    const bool has_mujoco = (text.find("<mujoco") != std::string::npos);
    const bool has_urdf = (text.find("<robot") != std::string::npos);

    if (ext_lower == ".mjcf" || (ext_lower == ".xml" && has_mujoco)) {
        entry.file_kind = AssetFileKind::MjcfModel;
        entry.category = RoboticsAssetCategory::RobotModelSource;
        entry.default_drop_behavior = AssetDropBehavior::ImportInMemory;
        entry.root_type = "MJCF";
        entry.root_name = ExtractXmlAttributeValue(text, "<mujoco", "model");
        entry.link_count = CountXmlTagOccurrences(text, "body");
        entry.joint_count = CountXmlTagOccurrences(text, "joint");
        entry.camera_count = CountXmlTagOccurrences(text, "camera");
        if (entry.camera_count > 0) entry.sensor_flags |= SensorCapability_MonoCamera;
        if (entry.camera_count >= 2) entry.sensor_flags |= SensorCapability_StereoCamera;
        ExtractXmlResourceDependencies(text, abs_path, project_root, /*is_mjcf=*/true, entry);
        return;
    }

    if (ext_lower == ".urdf" || (ext_lower == ".xml" && has_urdf)) {
        entry.file_kind = AssetFileKind::UrdfModel;
        entry.category = RoboticsAssetCategory::RobotModelSource;
        entry.default_drop_behavior = AssetDropBehavior::ImportInMemory;
        entry.root_type = "URDF";
        entry.root_name = ExtractXmlAttributeValue(text, "<robot", "name");
        entry.link_count = CountXmlTagOccurrences(text, "link");
        entry.joint_count = CountXmlTagOccurrences(text, "joint");
        ExtractXmlResourceDependencies(text, abs_path, project_root, /*is_mjcf=*/false, entry);
        return;
    }

    entry.file_kind = AssetFileKind::Other;
    entry.category = RoboticsAssetCategory::Other;
}

AssetMetadataEntry IndexSingleFile(const std::filesystem::path& abs_path,
                                   const std::filesystem::path& project_root,
                                   const std::string& relative_posix,
                                   bool is_hidden,
                                   bool is_internal_sidecar,
                                   std::uint64_t file_size,
                                   std::int64_t mtime_ns) {
    AssetMetadataEntry entry;
    entry.relative_path = relative_posix;
    entry.res_path = "res://" + relative_posix;
    entry.directory_path = NormalizeDirectoryResPath(relative_posix);
    entry.file_name = abs_path.filename().string();
    entry.stem = abs_path.stem().string();
    entry.extension_lower = ToLowerAscii(abs_path.extension().string());
    entry.file_size_bytes = file_size;
    entry.mtime_ns = mtime_ns;
    entry.is_hidden = is_hidden;
    entry.is_internal_sidecar = is_internal_sidecar;

    const std::string& ext = entry.extension_lower;
    if (ext == ".jscn") {
        ParseJscnMetadata(abs_path, entry);
    } else if (ext == ".jres" || ext == ".res") {
        ParseJresMetadata(abs_path, entry);
    } else if (ext == ".urdf" || ext == ".mjcf" || ext == ".xml") {
        ParseRobotXmlMetadata(abs_path, ext, project_root, entry);
    } else if (IsMeshExtension(ext)) {
        entry.file_kind = AssetFileKind::Mesh;
        entry.category = RoboticsAssetCategory::Mesh;
        entry.default_drop_behavior = AssetDropBehavior::CreateMeshNode;
        entry.root_type = "Mesh";
        if (ext == ".obj" || ext == ".gltf") {
            ExtractCompanionMeshResourceDependencies(abs_path, ext, project_root, entry);
        }
    } else if (ext == ".mtl") {
        entry.file_kind = AssetFileKind::Other;
        entry.category = RoboticsAssetCategory::Material;
        entry.root_type = "MaterialLibrary";
        ExtractCompanionMeshResourceDependencies(abs_path, ext, project_root, entry);
    } else if (IsImageExtension(ext)) {
        entry.file_kind = AssetFileKind::ImageTexture;
        entry.category = RoboticsAssetCategory::Material;
        entry.root_type = "Image";
    } else if (ext == ".py") {
        entry.file_kind = AssetFileKind::PythonScript;
        entry.category = RoboticsAssetCategory::Script;
        entry.root_type = "PythonScript";
    } else if (IsShaderExtension(ext)) {
        entry.file_kind = AssetFileKind::Shader;
        entry.category = RoboticsAssetCategory::Material;
        entry.root_type = "Shader";
    } else {
        entry.file_kind = AssetFileKind::Other;
        entry.category = RoboticsAssetCategory::Other;
    }

    FinalizeSearchHaystack(entry);
    return entry;
}

bool AssetEntryMetadataChanged(const AssetMetadataEntry& prev, const AssetMetadataEntry& cur) {
    return prev.file_size_bytes != cur.file_size_bytes ||
           prev.mtime_ns != cur.mtime_ns ||
           prev.file_kind != cur.file_kind ||
           prev.category != cur.category ||
           prev.parse_ok != cur.parse_ok ||
           prev.parse_error != cur.parse_error ||
           prev.is_hidden != cur.is_hidden ||
           prev.is_internal_sidecar != cur.is_internal_sidecar ||
           prev.root_type != cur.root_type ||
           prev.root_name != cur.root_name ||
           prev.semantic_label != cur.semantic_label ||
           prev.stable_id != cur.stable_id ||
           prev.node_count != cur.node_count ||
           prev.mesh_instance_count != cur.mesh_instance_count ||
           prev.sub_scene_instance_count != cur.sub_scene_instance_count ||
           prev.referenced_scene_paths != cur.referenced_scene_paths ||
           prev.referenced_resource_paths != cur.referenced_resource_paths;
}

bool ContainsAllTokens(std::string_view haystack_lower,
                       const std::vector<std::string>& tokens_lower) {
    for (const std::string& tok : tokens_lower) {
        if (haystack_lower.find(tok) == std::string_view::npos) {
            return false;
        }
    }
    return true;
}

std::vector<std::string> SplitLowerSearchTokens(std::string_view search_text) {
    std::vector<std::string> tokens;
    std::size_t i = 0;
    while (i < search_text.size()) {
        while (i < search_text.size() && std::isspace(static_cast<unsigned char>(search_text[i]))) {
            ++i;
        }
        const std::size_t start = i;
        while (i < search_text.size() && !std::isspace(static_cast<unsigned char>(search_text[i]))) {
            ++i;
        }
        if (i > start) {
            tokens.push_back(ToLowerAscii(search_text.substr(start, i - start)));
        }
    }
    return tokens;
}

} // namespace

const char* ToString(AssetFileKind kind) noexcept {
    switch (kind) {
        case AssetFileKind::Unknown: return "unknown";
        case AssetFileKind::SceneJscn: return "scene_jscn";
        case AssetFileKind::ResourceJres: return "resource_jres";
        case AssetFileKind::UrdfModel: return "urdf";
        case AssetFileKind::MjcfModel: return "mjcf";
        case AssetFileKind::Mesh: return "mesh";
        case AssetFileKind::ImageTexture: return "image";
        case AssetFileKind::PythonScript: return "python_script";
        case AssetFileKind::Shader: return "shader";
        case AssetFileKind::Other: return "other";
    }
    return "unknown";
}

const char* ToString(RoboticsAssetCategory category) noexcept {
    switch (category) {
        case RoboticsAssetCategory::All: return "all";
        case RoboticsAssetCategory::WorkstationScene: return "workstation_scene";
        case RoboticsAssetCategory::Robot: return "robot";
        case RoboticsAssetCategory::EndEffectorTool: return "end_effector_tool";
        case RoboticsAssetCategory::SensorAssembly: return "sensor_assembly";
        case RoboticsAssetCategory::WorkpieceOrProp: return "workpiece_or_prop";
        case RoboticsAssetCategory::RobotModelSource: return "robot_model_source";
        case RoboticsAssetCategory::Mesh: return "mesh";
        case RoboticsAssetCategory::Material: return "material";
        case RoboticsAssetCategory::Script: return "script";
        case RoboticsAssetCategory::Other: return "other";
    }
    return "other";
}

const char* ToString(AssetDropBehavior behavior) noexcept {
    switch (behavior) {
        case AssetDropBehavior::None: return "none";
        case AssetDropBehavior::InstantiateSceneReference: return "instantiate_scene_reference";
        case AssetDropBehavior::MountOrReplaceTool: return "mount_or_replace_tool";
        case AssetDropBehavior::ImportInMemory: return "import_in_memory";
        case AssetDropBehavior::CreateMeshNode: return "create_mesh_node";
        case AssetDropBehavior::ApplyMaterialResource: return "apply_material_resource";
    }
    return "none";
}

const char* ToString(AssetMountCompatibilityKind kind) noexcept {
    switch (kind) {
        case AssetMountCompatibilityKind::NotApplicable: return "not_applicable";
        case AssetMountCompatibilityKind::MountableOnJoint: return "mountable_on_joint";
        case AssetMountCompatibilityKind::ReplaceExistingInstance: return "replace_existing_instance";
        case AssetMountCompatibilityKind::Incompatible: return "incompatible";
    }
    return "not_applicable";
}

std::string ProjectAssetIndex::NormalizeResPath(std::string_view path) {
    std::string s = TrimAscii(path);
    std::replace(s.begin(), s.end(), '\\', '/');
    if (s.empty()) {
        return {};
    }
    if (StartsWithAscii(s, "res://")) {
        std::string rest = s.substr(6);
        while (!rest.empty() && rest.front() == '/') rest.erase(rest.begin());
        while (rest.size() > 1 && rest.back() == '/') rest.pop_back();
        return rest.empty() ? "res://" : ("res://" + rest);
    }
    return s;
}

bool ProjectAssetIndex::IsMaterialResourceType(std::string_view type_name) {
    if (type_name.empty()) {
        return false;
    }
    return IsSceneDocumentResourceTypeCompatible(std::string(type_name), "Material");
}

AssetCompatibilityResult ProjectAssetIndex::EvaluateCompatibility(
        const AssetMetadataEntry& entry,
        const AssetSelectionContext& selection) {
    AssetCompatibilityResult res;
    if (!selection.has_selection) {
        res.kind = AssetMountCompatibilityKind::NotApplicable;
        res.compatible = true;
        res.reason = "No active scene selection filter.";
        return res;
    }

    const bool expects_tool_mount =
            selection.selected_is_mount_joint || selection.selected_is_mounted_tool_instance;

    if (expects_tool_mount) {
        if (entry.file_kind != AssetFileKind::SceneJscn) {
            res.kind = AssetMountCompatibilityKind::Incompatible;
            res.compatible = false;
            res.reason = "Only modular .jscn scenes can be mounted onto a Robot3D Joint3D.";
            return res;
        }
        if (!entry.parse_ok) {
            res.kind = AssetMountCompatibilityKind::Incompatible;
            res.compatible = false;
            res.reason = "Scene document failed to parse: " + entry.parse_error;
            return res;
        }
        if (!selection.owner_scene_path.empty() &&
            NormalizeResPath(selection.owner_scene_path) == entry.res_path) {
            res.kind = AssetMountCompatibilityKind::Incompatible;
            res.compatible = false;
            res.reason = "Self-reference would create a scene dependency cycle.";
            return res;
        }
        for (const std::string& enc : selection.enclosing_scene_paths) {
            if (!enc.empty() && NormalizeResPath(enc) == entry.res_path) {
                res.kind = AssetMountCompatibilityKind::Incompatible;
                res.compatible = false;
                res.reason = "Cannot reference enclosing ancestor scene inside itself.";
                return res;
            }
        }
        if (entry.root_type != "Robot3D") {
            res.kind = AssetMountCompatibilityKind::Incompatible;
            res.compatible = false;
            res.reason = "Root node is '" + entry.root_type + "' (expected Robot3D for Joint3D mounting).";
            return res;
        }
        if (!entry.is_mountable_tool_candidate) {
            res.kind = AssetMountCompatibilityKind::Incompatible;
            res.compatible = false;
            res.reason = "Robot3D has " + std::to_string(entry.root_physical_link_count) +
                         " top-level physical links (expected exactly 1 for Joint3D mounting).";
            return res;
        }
        if (!selection.required_mount_interface_tags.empty()) {
            bool tag_match = false;
            for (const std::string& req : selection.required_mount_interface_tags) {
                const std::string req_lower = ToLowerAscii(TrimAscii(req));
                for (const std::string& offered : entry.mount_interface_tags) {
                    if (offered == req_lower) {
                        tag_match = true;
                        break;
                    }
                }
                if (tag_match) break;
            }
            if (!tag_match) {
                res.kind = AssetMountCompatibilityKind::Incompatible;
                res.compatible = false;
                res.reason = "Mount interface tag mismatch (requires '" +
                             selection.required_mount_interface_tags.front() + "').";
                return res;
            }
        }
        if (selection.selected_is_mounted_tool_instance || selection.selected_joint_has_mounted_robot) {
            res.kind = AssetMountCompatibilityKind::ReplaceExistingInstance;
            res.compatible = true;
            res.reason = "Compatible replacement tool (root link '" + entry.single_root_link_name + "').";
            return res;
        }
        res.kind = AssetMountCompatibilityKind::MountableOnJoint;
        res.compatible = true;
        res.reason = "Mountable on selected Joint3D (root link '" + entry.single_root_link_name + "').";
        return res;
    }

    if (selection.selected_is_scene_instance) {
        if (entry.file_kind != AssetFileKind::SceneJscn) {
            res.kind = AssetMountCompatibilityKind::Incompatible;
            res.compatible = false;
            res.reason = "Only .jscn scenes can replace an existing scene instance.";
            return res;
        }
        if (!entry.parse_ok) {
            res.kind = AssetMountCompatibilityKind::Incompatible;
            res.compatible = false;
            res.reason = "Scene document failed to parse: " + entry.parse_error;
            return res;
        }
        if (!selection.owner_scene_path.empty() &&
            NormalizeResPath(selection.owner_scene_path) == entry.res_path) {
            res.kind = AssetMountCompatibilityKind::Incompatible;
            res.compatible = false;
            res.reason = "Self-reference would create a scene dependency cycle.";
            return res;
        }
        for (const std::string& enc : selection.enclosing_scene_paths) {
            if (!enc.empty() && NormalizeResPath(enc) == entry.res_path) {
                res.kind = AssetMountCompatibilityKind::Incompatible;
                res.compatible = false;
                res.reason = "Cannot reference enclosing ancestor scene inside itself.";
                return res;
            }
        }
        res.kind = AssetMountCompatibilityKind::ReplaceExistingInstance;
        res.compatible = true;
        res.reason = "Can replace selected scene instance via RequestReplaceSceneInstance.";
        return res;
    }

    res.kind = AssetMountCompatibilityKind::NotApplicable;
    res.compatible = true;
    res.reason = "Can be added to the active scene.";
    return res;
}

AssetMetadataEntry ProjectAssetIndex::BuildSyntheticEntryForTesting(AssetMetadataEntry entry) {
    entry.res_path = NormalizeResPath(entry.res_path);
    if (entry.relative_path.empty() && StartsWithAscii(entry.res_path, "res://")) {
        entry.relative_path = entry.res_path.substr(6);
    }
    if (entry.directory_path.empty()) {
        entry.directory_path = NormalizeDirectoryResPath(entry.relative_path);
    }
    if (entry.file_name.empty()) {
        entry.file_name = std::filesystem::path(entry.relative_path).filename().string();
    }
    if (entry.stem.empty()) {
        entry.stem = std::filesystem::path(entry.relative_path).stem().string();
    }
    if (entry.extension_lower.empty()) {
        entry.extension_lower = ToLowerAscii(std::filesystem::path(entry.relative_path).extension().string());
    }
    ExtractMountInterfaceTags(entry.groups, &entry.mount_interface_tags);
    FinalizeSearchHaystack(entry);
    return entry;
}

const AssetMetadataEntry* AssetIndexSnapshot::FindByResPath(std::string_view res_path) const {
    const std::string normalized = ProjectAssetIndex::NormalizeResPath(res_path);
    const auto it = index_by_res_path.find(normalized);
    if (it == index_by_res_path.end() || it->second >= entries.size()) {
        return nullptr;
    }
    return &entries[it->second];
}

std::vector<std::string> AssetIndexSnapshot::GetReverseReferences(std::string_view scene_res_path) const {
    const std::string normalized = ProjectAssetIndex::NormalizeResPath(scene_res_path);
    const auto it = reverse_scene_references.find(normalized);
    if (it == reverse_scene_references.end()) {
        return {};
    }
    return it->second;
}

std::vector<std::string> AssetIndexSnapshot::GetReverseAssetReferences(std::string_view asset_res_path) const {
    const std::string normalized = ProjectAssetIndex::NormalizeResPath(asset_res_path);
    const auto it = reverse_asset_references.find(normalized);
    if (it == reverse_asset_references.end()) {
        return {};
    }
    return it->second;
}

std::vector<std::string> AssetIndexSnapshot::GetTransitiveReverseAssetReferences(
        std::string_view asset_res_path) const {
    const std::string root = ProjectAssetIndex::NormalizeResPath(asset_res_path);
    if (root.empty()) {
        return {};
    }
    std::set<std::string> visited;
    visited.insert(root);
    std::deque<std::string> queue;
    queue.push_back(root);
    std::set<std::string> dependents;

    while (!queue.empty()) {
        const std::string cur = std::move(queue.front());
        queue.pop_front();
        const auto it = reverse_asset_references.find(cur);
        if (it == reverse_asset_references.end()) {
            continue;
        }
        for (const std::string& parent : it->second) {
            if (visited.insert(parent).second) {
                dependents.insert(parent);
                queue.push_back(parent);
            }
        }
    }
    return std::vector<std::string>(dependents.begin(), dependents.end());
}

AssetIndexDiff ProjectAssetIndex::DiffSnapshots(
        const AssetIndexSnapshot* previous_snapshot,
        const AssetIndexSnapshot* current_snapshot) {
    AssetIndexDiff diff;
    if (previous_snapshot == nullptr && current_snapshot == nullptr) {
        return diff;
    }

    std::set<std::string> direct_seeds;
    if (previous_snapshot == nullptr) {
        diff.added_paths.reserve(current_snapshot->entries.size());
        for (const auto& cur : current_snapshot->entries) {
            diff.added_paths.push_back(cur.res_path);
            direct_seeds.insert(cur.res_path);
        }
    } else if (current_snapshot == nullptr) {
        diff.removed_paths.reserve(previous_snapshot->entries.size());
        for (const auto& prev : previous_snapshot->entries) {
            diff.removed_paths.push_back(prev.res_path);
            direct_seeds.insert(prev.res_path);
        }
    } else {
        for (const auto& cur : current_snapshot->entries) {
            const AssetMetadataEntry* prev = previous_snapshot->FindByResPath(cur.res_path);
            if (prev == nullptr) {
                diff.added_paths.push_back(cur.res_path);
                direct_seeds.insert(cur.res_path);
            } else if (AssetEntryMetadataChanged(*prev, cur)) {
                diff.modified_paths.push_back(cur.res_path);
                direct_seeds.insert(cur.res_path);
            }
        }
        for (const auto& prev : previous_snapshot->entries) {
            if (current_snapshot->FindByResPath(prev.res_path) == nullptr) {
                diff.removed_paths.push_back(prev.res_path);
                direct_seeds.insert(prev.res_path);
            }
        }
    }

    std::sort(diff.added_paths.begin(), diff.added_paths.end());
    std::sort(diff.removed_paths.begin(), diff.removed_paths.end());
    std::sort(diff.modified_paths.begin(), diff.modified_paths.end());

    // Propagate invalidation recursively across BOTH previous and current reverse-dependency graphs
    // so multi-hop chains (Mesh -> Tool -> Robot -> Workstation), deletions, recreations, and
    // rewired dependencies all invalidate reliably while remaining cycle-safe.
    std::set<std::string> affected(direct_seeds.begin(), direct_seeds.end());
    std::deque<std::string> bfs(direct_seeds.begin(), direct_seeds.end());
    while (!bfs.empty()) {
        const std::string cur = std::move(bfs.front());
        bfs.pop_front();
        auto enqueue_from = [&](const AssetIndexSnapshot* snap) {
            if (snap == nullptr) return;
            const auto it = snap->reverse_asset_references.find(cur);
            if (it == snap->reverse_asset_references.end()) return;
            for (const std::string& parent : it->second) {
                if (affected.insert(parent).second) {
                    bfs.push_back(parent);
                }
            }
        };
        enqueue_from(previous_snapshot);
        enqueue_from(current_snapshot);
    }
    diff.affected_paths.assign(affected.begin(), affected.end());
    return diff;
}

void AssetIndexSnapshot::RebuildDerivedTables() {
    std::sort(entries.begin(), entries.end(), [](const AssetMetadataEntry& a, const AssetMetadataEntry& b) {
        return a.res_path < b.res_path;
    });

    index_by_res_path.clear();
    index_by_res_path.reserve(entries.size());
    reverse_scene_references.clear();
    reverse_asset_references.clear();

    std::unordered_map<std::string, std::size_t> dir_index_by_path;
    directories.clear();
    {
        AssetDirectoryNode root;
        root.res_path = "res://";
        root.name = "res://";
        root.parent_index = -1;
        dir_index_by_path.emplace(root.res_path, 0u);
        directories.push_back(std::move(root));
    }

    auto ensure_dir = [&](const std::string& dir_res_path, bool is_hidden, bool is_sidecar) -> std::size_t {
        if (dir_res_path.empty() || dir_res_path == "res://") {
            return 0u;
        }
        const auto existing = dir_index_by_path.find(dir_res_path);
        if (existing != dir_index_by_path.end()) {
            if (is_sidecar) directories[existing->second].is_internal_sidecar_dir = true;
            return existing->second;
        }

        // Build ancestor chain top-down.
        std::string rel = StartsWithAscii(dir_res_path, "res://") ? dir_res_path.substr(6) : dir_res_path;
        std::size_t cur_parent = 0u;
        std::string accum = "res://";
        std::size_t pos = 0;
        while (pos < rel.size()) {
            const std::size_t slash = rel.find('/', pos);
            const std::string segment =
                    (slash == std::string::npos) ? rel.substr(pos) : rel.substr(pos, slash - pos);
            if (!segment.empty()) {
                accum = (accum == "res://") ? ("res://" + segment) : (accum + "/" + segment);
                auto it = dir_index_by_path.find(accum);
                if (it == dir_index_by_path.end()) {
                    const std::size_t idx = directories.size();
                    AssetDirectoryNode node;
                    node.res_path = accum;
                    node.name = segment;
                    node.parent_index = static_cast<int>(cur_parent);
                    node.is_hidden = (!segment.empty() && segment[0] == '.') || is_hidden;
                    node.is_internal_sidecar_dir = EndsWithAscii(ToLowerAscii(segment), ".meshes");
                    directories[cur_parent].child_dir_indices.push_back(static_cast<int>(idx));
                    dir_index_by_path.emplace(accum, idx);
                    directories.push_back(std::move(node));
                    cur_parent = idx;
                } else {
                    cur_parent = it->second;
                }
            }
            if (slash == std::string::npos) break;
            pos = slash + 1;
        }
        if (is_sidecar) directories[cur_parent].is_internal_sidecar_dir = true;
        return cur_parent;
    };

    for (std::size_t i = 0; i < entries.size(); ++i) {
        AssetMetadataEntry& e = entries[i];
        if (e.search_haystack_lower.empty()) {
            FinalizeSearchHaystack(e);
        }
        index_by_res_path[e.res_path] = i;

        for (const std::string& target : e.referenced_scene_paths) {
            const std::string norm_target = ProjectAssetIndex::NormalizeResPath(target);
            if (norm_target.empty()) continue;
            reverse_scene_references[norm_target].push_back(e.res_path);
            reverse_asset_references[norm_target].push_back(e.res_path);
        }
        for (const std::string& target : e.referenced_resource_paths) {
            const std::string norm_target = ProjectAssetIndex::NormalizeResPath(target);
            if (norm_target.empty()) continue;
            reverse_asset_references[norm_target].push_back(e.res_path);
        }

        const std::size_t dir_idx = ensure_dir(e.directory_path, e.is_hidden, e.is_internal_sidecar);
        ++directories[dir_idx].direct_asset_count;
        const bool visible_default = !e.is_hidden && !e.is_internal_sidecar;
        int walk = static_cast<int>(dir_idx);
        while (walk >= 0) {
            ++directories[static_cast<std::size_t>(walk)].recursive_asset_count;
            if (visible_default) {
                ++directories[static_cast<std::size_t>(walk)].recursive_visible_asset_count;
            }
            walk = directories[static_cast<std::size_t>(walk)].parent_index;
        }
    }

    for (auto& [target, refs] : reverse_scene_references) {
        std::sort(refs.begin(), refs.end());
        refs.erase(std::unique(refs.begin(), refs.end()), refs.end());
    }
    for (auto& [target, refs] : reverse_asset_references) {
        std::sort(refs.begin(), refs.end());
        refs.erase(std::unique(refs.begin(), refs.end()), refs.end());
    }
    for (auto& dir : directories) {
        std::sort(dir.child_dir_indices.begin(), dir.child_dir_indices.end(), [&](int a, int b) {
            return ToLowerAscii(directories[static_cast<std::size_t>(a)].name) <
                   ToLowerAscii(directories[static_cast<std::size_t>(b)].name);
        });
    }
}

std::vector<std::size_t> AssetIndexSnapshot::Query(const AssetIndexQuery& query) const {
    const std::vector<std::string> tokens = SplitLowerSearchTokens(query.search_text);
    const std::string dir_prefix = ProjectAssetIndex::NormalizeResPath(query.directory_prefix);
    const bool filter_dir = !dir_prefix.empty() && dir_prefix != "res://";
    const std::string dir_prefix_slash = filter_dir ? (dir_prefix + "/") : std::string{};
    const std::string req_iface_lower = ToLowerAscii(TrimAscii(query.required_mount_interface_tag));

    std::vector<std::size_t> matches;
    matches.reserve(std::min<std::size_t>(entries.size(), 512u));

    for (std::size_t i = 0; i < entries.size(); ++i) {
        const AssetMetadataEntry& e = entries[i];

        if (!query.include_hidden && e.is_hidden) continue;
        if (!query.include_internal_sidecars && e.is_internal_sidecar) continue;

        if (filter_dir) {
            if (query.include_subdirectories) {
                if (e.directory_path != dir_prefix && !StartsWithAscii(e.directory_path, dir_prefix_slash)) {
                    continue;
                }
            } else if (e.directory_path != dir_prefix) {
                continue;
            }
        } else if (!query.include_subdirectories && dir_prefix == "res://") {
            if (e.directory_path != "res://") continue;
        }

        if (query.category != RoboticsAssetCategory::All && e.category != query.category) {
            continue;
        }
        if (query.file_kind.has_value() && e.file_kind != *query.file_kind) {
            continue;
        }
        if (query.required_tool_mechanism_mask != ToolMechanism_None &&
            (e.tool_mechanism_flags & query.required_tool_mechanism_mask) != query.required_tool_mechanism_mask) {
            continue;
        }
        if (query.required_sensor_mask != SensorCapability_None &&
            (e.sensor_flags & query.required_sensor_mask) != query.required_sensor_mask) {
            continue;
        }
        if (query.only_mountable_tools && !e.is_mountable_tool_candidate) {
            continue;
        }
        if (query.only_with_open_mount_sockets && e.open_mount_socket_names.empty()) {
            continue;
        }
        if (!req_iface_lower.empty()) {
            bool found = false;
            for (const std::string& tag : e.mount_interface_tags) {
                if (tag == req_iface_lower) {
                    found = true;
                    break;
                }
            }
            if (!found) continue;
        }
        if (query.only_compatible_with_selection && query.selection_context.has_selection) {
            if (!ProjectAssetIndex::EvaluateCompatibility(e, query.selection_context).compatible) {
                continue;
            }
        }
        if (!tokens.empty() && !ContainsAllTokens(e.search_haystack_lower, tokens)) {
            continue;
        }

        matches.push_back(i);
    }

    switch (query.sort_field) {
        case AssetSortField::NameAsc:
            std::sort(matches.begin(), matches.end(), [&](std::size_t a, std::size_t b) {
                const auto& ea = entries[a];
                const auto& eb = entries[b];
                const std::string la = ToLowerAscii(ea.file_name);
                const std::string lb = ToLowerAscii(eb.file_name);
                if (la != lb) return la < lb;
                return ea.res_path < eb.res_path;
            });
            break;
        case AssetSortField::NameDesc:
            std::sort(matches.begin(), matches.end(), [&](std::size_t a, std::size_t b) {
                const auto& ea = entries[a];
                const auto& eb = entries[b];
                const std::string la = ToLowerAscii(ea.file_name);
                const std::string lb = ToLowerAscii(eb.file_name);
                if (la != lb) return la > lb;
                return ea.res_path > eb.res_path;
            });
            break;
        case AssetSortField::CategoryAsc:
            std::sort(matches.begin(), matches.end(), [&](std::size_t a, std::size_t b) {
                const auto& ea = entries[a];
                const auto& eb = entries[b];
                if (ea.category != eb.category) {
                    return static_cast<std::uint8_t>(ea.category) < static_cast<std::uint8_t>(eb.category);
                }
                return ea.res_path < eb.res_path;
            });
            break;
        case AssetSortField::SizeDesc:
            std::sort(matches.begin(), matches.end(), [&](std::size_t a, std::size_t b) {
                const auto& ea = entries[a];
                const auto& eb = entries[b];
                if (ea.file_size_bytes != eb.file_size_bytes) return ea.file_size_bytes > eb.file_size_bytes;
                return ea.res_path < eb.res_path;
            });
            break;
        case AssetSortField::ModifiedDesc:
            std::sort(matches.begin(), matches.end(), [&](std::size_t a, std::size_t b) {
                const auto& ea = entries[a];
                const auto& eb = entries[b];
                if (ea.mtime_ns != eb.mtime_ns) return ea.mtime_ns > eb.mtime_ns;
                return ea.res_path < eb.res_path;
            });
            break;
        case AssetSortField::VisualFirst: {
            auto visual_rank = [](RoboticsAssetCategory cat) noexcept -> int {
                switch (cat) {
                    case RoboticsAssetCategory::Robot: return 0;
                    case RoboticsAssetCategory::EndEffectorTool: return 1;
                    case RoboticsAssetCategory::SensorAssembly: return 2;
                    case RoboticsAssetCategory::WorkstationScene: return 3;
                    case RoboticsAssetCategory::WorkpieceOrProp: return 4;
                    case RoboticsAssetCategory::RobotModelSource: return 5;
                    case RoboticsAssetCategory::Mesh: return 6;
                    case RoboticsAssetCategory::Material: return 7;
                    case RoboticsAssetCategory::Script: return 8;
                    case RoboticsAssetCategory::Other:
                    case RoboticsAssetCategory::All:
                    default: return 9;
                }
            };
            std::sort(matches.begin(), matches.end(), [&](std::size_t a, std::size_t b) {
                const auto& ea = entries[a];
                const auto& eb = entries[b];
                const int ra = visual_rank(ea.category);
                const int rb = visual_rank(eb.category);
                if (ra != rb) return ra < rb;
                const std::string la = ToLowerAscii(ea.file_name);
                const std::string lb = ToLowerAscii(eb.file_name);
                if (la != lb) return la < lb;
                return ea.res_path < eb.res_path;
            });
            break;
        }
    }

    return matches;
}

AssetIndexSnapshot ProjectAssetIndex::ScanProjectSync(
        const std::string& project_root,
        const AssetIndexScanOptions& options,
        const AssetIndexSnapshot* previous_snapshot) {
    AssetIndexSnapshot snapshot;
    snapshot.project_root = project_root;
    snapshot.generation = (previous_snapshot != nullptr) ? (previous_snapshot->generation + 1u) : 1u;
    snapshot.forced_reparse = options.force_reparse;

    if (project_root.empty()) {
        snapshot.ok = false;
        snapshot.error = "Project root path must not be empty.";
        return snapshot;
    }

    std::error_code ec;
    const std::filesystem::path root_path = std::filesystem::weakly_canonical(project_root, ec);
    if (ec || !std::filesystem::is_directory(root_path, ec)) {
        snapshot.ok = false;
        snapshot.error = "Project root directory does not exist: " + project_root;
        return snapshot;
    }
    snapshot.project_root = root_path.string();

    // Thread-local ProjectSettings scope keeps res:// resolution isolated from main-thread switches.
    ProjectSettings local_settings(/*register_singleton=*/false);
    local_settings.SetProjectPath(snapshot.project_root);
    ProjectSettings::Scope settings_scope(&local_settings);

    struct DiscoveredFile {
        std::filesystem::path abs_path;
        std::string relative_posix;
        bool is_hidden{false};
        bool is_internal_sidecar{false};
        std::uint64_t file_size{0};
        std::int64_t mtime_ns{0};
    };

    std::vector<DiscoveredFile> discovered;
    std::function<void(const std::filesystem::path&, bool, bool)> walk_dir;
    walk_dir = [&](const std::filesystem::path& dir_path, bool parent_hidden, bool parent_sidecar) {
        if (options.is_cancelled && options.is_cancelled()) {
            snapshot.cancelled = true;
            return;
        }
        std::error_code iter_ec;
        std::vector<std::filesystem::directory_entry> dir_entries;
        for (const auto& entry : std::filesystem::directory_iterator(dir_path, iter_ec)) {
            dir_entries.push_back(entry);
        }
        if (iter_ec) {
            return;
        }

        // Detect sibling "<stem>.jscn" files so "<stem>.meshes/" directories are flagged as internal sidecars.
        std::unordered_set<std::string> sibling_scene_stems_lower;
        for (const auto& de : dir_entries) {
            std::error_code st_ec;
            const auto st = de.symlink_status(st_ec);
            if (st_ec || st.type() != std::filesystem::file_type::regular) continue;
            if (ToLowerAscii(de.path().extension().string()) == ".jscn") {
                sibling_scene_stems_lower.insert(ToLowerAscii(de.path().stem().string()));
            }
        }

        for (const auto& de : dir_entries) {
            if (options.is_cancelled && options.is_cancelled()) {
                snapshot.cancelled = true;
                return;
            }
            const std::string name = de.path().filename().string();
            const bool entry_hidden = parent_hidden || (!name.empty() && name[0] == '.');
            if (name == ".git" || name == "__pycache__") {
                continue;
            }
            if (entry_hidden && !options.include_hidden_files) {
                continue;
            }

            std::error_code st_ec;
            const auto st = de.symlink_status(st_ec);
            if (st_ec || st.type() == std::filesystem::file_type::symlink) {
                continue;
            }
            if (st.type() == std::filesystem::file_type::directory) {
                bool is_sidecar_dir = parent_sidecar;
                const std::string name_lower = ToLowerAscii(name);
                if (!is_sidecar_dir && EndsWithAscii(name_lower, ".meshes")) {
                    const std::string stem_lower =
                            name_lower.substr(0, name_lower.size() - std::string_view(".meshes").size());
                    if (sibling_scene_stems_lower.count(stem_lower) > 0u) {
                        is_sidecar_dir = true;
                    }
                }
                walk_dir(de.path(), entry_hidden, is_sidecar_dir);
            } else if (st.type() == std::filesystem::file_type::regular) {
                std::error_code meta_ec;
                const std::uint64_t size = de.file_size(meta_ec);
                if (meta_ec) continue;
                const auto ftime = de.last_write_time(meta_ec);
                if (meta_ec) continue;
                const std::string rel = de.path().lexically_relative(root_path).generic_string();
                if (rel.empty() || StartsWithAscii(rel, "..")) continue;
                discovered.push_back(DiscoveredFile{
                        de.path(), rel, entry_hidden, parent_sidecar, size, FileTimeToUnixNs(ftime)});
            }
        }
    };

    walk_dir(root_path, false, false);
    if (snapshot.cancelled) {
        snapshot.ok = false;
        snapshot.error = "Asset index scan cancelled.";
        return snapshot;
    }

    const bool can_reuse_prev =
            (previous_snapshot != nullptr && previous_snapshot->ok && !options.force_reparse &&
             previous_snapshot->project_root == snapshot.project_root);

    snapshot.entries.reserve(discovered.size());
    const std::size_t total = discovered.size();
    for (std::size_t i = 0; i < total; ++i) {
        if (options.is_cancelled && options.is_cancelled()) {
            snapshot.cancelled = true;
            snapshot.ok = false;
            snapshot.error = "Asset index scan cancelled.";
            return snapshot;
        }
        const DiscoveredFile& df = discovered[i];
        const std::string res_path = "res://" + df.relative_posix;

        const AssetMetadataEntry* cached =
                can_reuse_prev ? previous_snapshot->FindByResPath(res_path) : nullptr;
        if (cached != nullptr &&
            cached->file_size_bytes == df.file_size &&
            cached->mtime_ns == df.mtime_ns &&
            cached->is_hidden == df.is_hidden &&
            cached->is_internal_sidecar == df.is_internal_sidecar) {
            snapshot.entries.push_back(*cached);
            ++snapshot.reused_from_cache_count;
        } else {
            snapshot.entries.push_back(IndexSingleFile(
                    df.abs_path, root_path, df.relative_posix, df.is_hidden, df.is_internal_sidecar,
                    df.file_size, df.mtime_ns));
            ++snapshot.reparsed_count;
        }

        if (options.progress_callback && ((i + 1u) == total || ((i + 1u) % 32u == 0u))) {
            options.progress_callback(i + 1u, total);
        }
    }

    snapshot.RebuildDerivedTables();
    snapshot.ok = true;
    return snapshot;
}

ProjectAssetIndexWorker::ProjectAssetIndexWorker() {
    worker_ = std::thread(&ProjectAssetIndexWorker::WorkerLoop, this);
}

ProjectAssetIndexWorker::~ProjectAssetIndexWorker() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
        pending_job_.reset();
        if (active_cancel_flag_) {
            active_cancel_flag_->store(true, std::memory_order_relaxed);
        }
    }
    cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

std::uint64_t ProjectAssetIndexWorker::RequestScan(
        std::string project_root,
        AssetIndexScanOptions options,
        std::shared_ptr<const AssetIndexSnapshot> previous_snapshot) {
    std::uint64_t id = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        id = next_job_id_++;
        if (active_cancel_flag_) {
            active_cancel_flag_->store(true, std::memory_order_relaxed);
        }
        PendingScanJob job;
        job.job_id = id;
        job.project_root = std::move(project_root);
        job.options = std::move(options);
        job.previous_snapshot = std::move(previous_snapshot);
        job.cancel_flag = std::make_shared<std::atomic<bool>>(false);
        pending_job_ = std::move(job);
    }
    cv_.notify_one();
    return id;
}

void ProjectAssetIndexWorker::CancelActiveScan() {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_job_.reset();
    if (active_cancel_flag_) {
        active_cancel_flag_->store(true, std::memory_order_relaxed);
    }
}

void ProjectAssetIndexWorker::InvalidatePendingResults() {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_job_.reset();
    completed_snapshot_.reset();
    min_accepted_job_id_ = next_job_id_;
    if (active_cancel_flag_) {
        active_cancel_flag_->store(true, std::memory_order_relaxed);
    }
}

AssetIndexWorkerStatus ProjectAssetIndexWorker::GetStatus() const {
    std::lock_guard<std::mutex> lock(mutex_);
    AssetIndexWorkerStatus st;
    st.running = worker_busy_ || pending_job_.has_value();
    st.active_job_id = active_job_id_;
    st.scanned_count = active_scanned_;
    st.total_count = active_total_;
    return st;
}

std::optional<std::shared_ptr<AssetIndexSnapshot>> ProjectAssetIndexWorker::PollCompletedSnapshot() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!completed_snapshot_.has_value()) {
        return std::nullopt;
    }
    auto out = std::move(*completed_snapshot_);
    completed_snapshot_.reset();
    return out;
}

bool ProjectAssetIndexWorker::WaitForIdleForTesting(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    return idle_cv_.wait_for(lock, timeout, [this]() {
        return !worker_busy_ && !pending_job_.has_value();
    });
}

void ProjectAssetIndexWorker::WorkerLoop() {
    for (;;) {
        PendingScanJob job;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this]() { return stop_ || pending_job_.has_value(); });
            if (stop_) {
                return;
            }
            job = std::move(*pending_job_);
            pending_job_.reset();
            worker_busy_ = true;
            active_job_id_ = job.job_id;
            active_scanned_ = 0;
            active_total_ = 0;
            active_cancel_flag_ = job.cancel_flag;
        }

        const auto cancel_flag = job.cancel_flag;
        const auto user_cancel = job.options.is_cancelled;
        const auto user_progress = job.options.progress_callback;

        AssetIndexScanOptions run_opts = job.options;
        run_opts.is_cancelled = [cancel_flag, user_cancel]() -> bool {
            return cancel_flag->load(std::memory_order_relaxed) || (user_cancel && user_cancel());
        };
        run_opts.progress_callback = [this, job_id = job.job_id, user_progress](
                                             std::size_t scanned, std::size_t total) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (active_job_id_ == job_id) {
                    active_scanned_ = scanned;
                    active_total_ = total;
                }
            }
            if (user_progress) {
                user_progress(scanned, total);
            }
        };

        auto snap = std::make_shared<AssetIndexSnapshot>(
                ProjectAssetIndex::ScanProjectSync(job.project_root, run_opts, job.previous_snapshot.get()));

        {
            std::lock_guard<std::mutex> lock(mutex_);
            worker_busy_ = false;
            active_job_id_ = 0;
            active_scanned_ = 0;
            active_total_ = 0;
            active_cancel_flag_.reset();
            if (!snap->cancelled && job.job_id >= min_accepted_job_id_) {
                completed_snapshot_ = std::move(snap);
            }
        }
        idle_cv_.notify_all();
    }
}

} // namespace gobot
