/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/core/io/resource_format_urdf.hpp"

#include <filesystem>
#include <fstream>
#include <functional>
#include <regex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/color.hpp"
#include "robot_import_meshes.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/core/string_utils.hpp"
#include "gobot/log.hpp"
#include "gobot/scene/collision_shape_3d.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/mesh_instance_3d.hpp"
#include "gobot/scene/resources/box_shape_3d.hpp"
#include "gobot/scene/resources/convex_mesh_shape_3d.hpp"
#include "gobot/scene/resources/cylinder_shape_3d.hpp"
#include "gobot/scene/resources/mesh.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/resources/sphere_shape_3d.hpp"
#include "gobot/scene/robot_3d.hpp"

namespace gobot {
namespace {

struct VisualImportData {
    Vector3 origin_xyz{Vector3::Zero()};
    Vector3 origin_rpy{Vector3::Zero()};
    Vector3 mesh_scale{Vector3::Ones()};
    std::string mesh_path;
};

enum class CollisionGeometryType {
    None,
    Mesh,
    Box,
    Sphere,
    Cylinder,
};

struct CollisionImportData {
    Vector3 origin_xyz{Vector3::Zero()};
    Vector3 origin_rpy{Vector3::Zero()};
    CollisionGeometryType geometry_type{CollisionGeometryType::None};
    std::string mesh_path;
    Vector3 mesh_scale{Vector3::Ones()};
    Vector3 box_size{Vector3::Ones()};
    RealType radius{0.5};
    RealType height{1.0};
};

struct LinkImportData {
    std::string name;
    LinkRole role{LinkRole::Physical};
    bool has_inertial{false};
    RealType mass{0.0};
    Vector3 center_of_mass{Vector3::Zero()};
    Vector3 inertia_diagonal{Vector3::Zero()};
    Vector3 inertia_off_diagonal{Vector3::Zero()};
    std::vector<VisualImportData> visuals;
    std::vector<CollisionImportData> collisions;
};

struct JointImportData {
    std::string name;
    JointType type{JointType::Fixed};
    std::string parent_link;
    std::string child_link;
    Vector3 origin_xyz{Vector3::Zero()};
    Vector3 origin_rpy{Vector3::Zero()};
    Vector3 axis{Vector3::UnitX()};
    RealType lower_limit{0.0};
    RealType upper_limit{0.0};
    RealType effort_limit{0.0};
    RealType velocity_limit{0.0};
    std::string mimic_joint;
    RealType mimic_multiplier{1.0};
    RealType mimic_offset{0.0};
};

std::string ResolveInputPath(const std::string& path) {
    if (path.starts_with("res://")) {
        ProjectSettings* settings = ProjectSettings::HasInstance() ? ProjectSettings::GetInstance() : nullptr;
        return settings != nullptr ? settings->GlobalizePath(path) : path.substr(6);
    }
    return path;
}

std::string ReadTextFile(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        LOG_ERROR("Cannot open URDF file: {}.", path);
        return {};
    }

    std::ostringstream contents;
    contents << file.rdbuf();
    return contents.str();
}

std::string StripXmlComments(const std::string& xml) {
    std::string stripped;
    stripped.reserve(xml.size());
    std::size_t pos = 0;
    while (pos < xml.size()) {
        const std::size_t comment_start = xml.find("<!--", pos);
        if (comment_start == std::string::npos) {
            stripped.append(xml, pos, xml.size() - pos);
            break;
        }
        stripped.append(xml, pos, comment_start - pos);
        const std::size_t comment_end = xml.find("-->", comment_start + 4);
        if (comment_end == std::string::npos) {
            break;
        }
        pos = comment_end + 3;
    }
    return stripped;
}

std::string GetAttribute(const std::string& attributes, const std::string& name) {
    const std::regex attr_regex(
            R"regex((?:^|[\s]))regex" + name + R"regex(\s*=\s*(?:"([^"]*)"|'([^']*)'))regex",
            std::regex::icase);
    std::smatch match;
    if (!std::regex_search(attributes, match, attr_regex)) {
        return {};
    }
    return match[1].matched ? match[1].str() : match[2].str();
}

RealType ParseReal(const std::string& value, RealType fallback = 0.0) {
    if (value.empty()) {
        return fallback;
    }

    try {
        return static_cast<RealType>(std::stod(value));
    } catch (const std::exception&) {
        return fallback;
    }
}

Vector3 ParseVector3(const std::string& value, const Vector3& fallback = Vector3::Zero()) {
    if (value.empty()) {
        return fallback;
    }

    std::istringstream stream(value);
    RealType x{};
    RealType y{};
    RealType z{};
    if (!(stream >> x >> y >> z)) {
        return fallback;
    }
    return {x, y, z};
}

Color StableVisualColor(const std::string& key) {
    static const Color kPalette[] = {
            Color{0.84f, 0.42f, 0.34f, 1.0f},
            Color{0.40f, 0.70f, 0.92f, 1.0f},
            Color{0.50f, 0.78f, 0.46f, 1.0f},
            Color{0.92f, 0.72f, 0.36f, 1.0f},
            Color{0.70f, 0.55f, 0.86f, 1.0f},
            Color{0.42f, 0.78f, 0.74f, 1.0f},
            Color{0.86f, 0.52f, 0.72f, 1.0f},
            Color{0.78f, 0.78f, 0.48f, 1.0f},
    };

    return kPalette[std::hash<std::string>{}(key) % (sizeof(kPalette) / sizeof(kPalette[0]))];
}

std::string FindTagAttributes(const std::string& body, const std::string& tag_name) {
    const std::regex tag_regex("<\\s*" + tag_name + R"(\b([^>]*)>)", std::regex::icase);
    std::smatch match;
    if (!std::regex_search(body, match, tag_regex)) {
        return {};
    }
    return match[1].str();
}

bool HasTag(const std::string& body, const std::string& tag_name) {
    const std::regex tag_regex("<\\s*" + tag_name + R"(\b)", std::regex::icase);
    return std::regex_search(body, tag_regex);
}

bool LooksLikeURDF(const std::string& xml) {
    const std::string stripped = StripXmlComments(xml);
    return std::regex_search(stripped, std::regex(R"(<\s*robot\b)", std::regex::icase));
}

std::string FindTagBody(const std::string& body, const std::string& tag_name) {
    const std::regex tag_regex("<\\s*" + tag_name + R"(\b[^>]*>([\s\S]*?)<\s*/\s*)" + tag_name + R"(\s*>)",
                               std::regex::icase);
    std::smatch match;
    if (!std::regex_search(body, match, tag_regex)) {
        return {};
    }
    return match[1].str();
}

std::vector<std::string> FindTagBodies(const std::string& body, const std::string& tag_name) {
    std::vector<std::string> bodies;
    const std::regex tag_regex("<\\s*" + tag_name + R"(\b[^>]*>([\s\S]*?)<\s*/\s*)" + tag_name + R"(\s*>)",
                               std::regex::icase);

    for (auto iter = std::sregex_iterator(body.begin(), body.end(), tag_regex);
         iter != std::sregex_iterator();
         ++iter) {
        bodies.push_back((*iter)[1].str());
    }

    return bodies;
}

std::string ReadPackageName(const std::filesystem::path& package_xml_path) {
    const std::string package_xml = StripXmlComments(ReadTextFile(package_xml_path.string()));
    std::smatch match;
    if (!std::regex_search(package_xml, match, std::regex(R"(<\s*name\s*>\s*([^<]+?)\s*<\s*/\s*name\s*>)",
                                                          std::regex::icase))) {
        return {};
    }
    return match[1].str();
}

std::filesystem::path FindPackageRoot(const std::filesystem::path& source_file_path,
                                      const std::string& package_name) {
    std::filesystem::path current = source_file_path.parent_path();
    while (!current.empty() && current != current.root_path()) {
        const std::filesystem::path package_xml = current / "package.xml";
        if (std::filesystem::exists(package_xml)) {
            if (ReadPackageName(package_xml) == package_name) {
                return current;
            }
        } else if (current.filename() == package_name) {
            // Some redistributable robot asset bundles preserve ROS package://
            // URIs without shipping package.xml. The matching directory name is
            // still an unambiguous, local package boundary.
            return current;
        }
        current = current.parent_path();
    }

    return {};
}

std::string SanitizeResourcePathPart(std::string value) {
    for (char& c : value) {
        const bool valid = std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.';
        if (!valid) {
            c = '_';
        }
    }
    return value.empty() ? "asset" : value;
}

bool IsInsideProject(const std::filesystem::path& path, const ProjectSettings& settings) {
    const std::string project_path = settings.GetProjectPath();
    if (project_path.empty()) {
        return false;
    }

    const std::string localized_path = settings.LocalizePath(path.lexically_normal().string());
    return localized_path.starts_with("res://");
}

std::string ImportAssetIntoProject(const std::filesystem::path& asset_path,
                                   const std::filesystem::path& source_root,
                                   const std::string& namespace_hint, ResourceImportFiles* files) {
    const std::filesystem::path normalized_asset_path = asset_path.lexically_normal();
    ProjectSettings* settings = ProjectSettings::HasInstance() ? ProjectSettings::GetInstance() : nullptr;
    if (settings == nullptr || settings->GetProjectPath().empty()) {
        return normalized_asset_path.string();
    }

    if (IsInsideProject(normalized_asset_path, *settings)) {
        return settings->LocalizePath(normalized_asset_path.string());
    }

    if (!files) {
        return normalized_asset_path.string();
    }

    if (!std::filesystem::exists(normalized_asset_path)) {
        LOG_ERROR("URDF referenced asset does not exist: {}.", normalized_asset_path.string());
        return normalized_asset_path.string();
    }

    std::filesystem::path relative_asset_path;
    const std::filesystem::path normalized_source_root = source_root.lexically_normal();
    std::error_code relative_error;
    if (!normalized_source_root.empty() && std::filesystem::exists(normalized_source_root)) {
        relative_asset_path = std::filesystem::relative(normalized_asset_path, normalized_source_root, relative_error);
    }

    if (relative_error || relative_asset_path.empty() || relative_asset_path.native().starts_with("..")) {
        relative_asset_path = normalized_asset_path.filename();
    }

    const std::string namespace_name = SanitizeResourcePathPart(namespace_hint);
    const std::filesystem::path project_asset_path =
            std::filesystem::path(settings->GetProjectPath()) / "assets" / namespace_name / relative_asset_path;

    const std::string localized_path = settings->LocalizePath(project_asset_path.string());
    files->Add(localized_path, normalized_asset_path, project_asset_path);
    return localized_path;
}

std::string ResolvePackageUri(const std::string& filename, const std::string& source_file_path, ResourceImportFiles* files) {
    constexpr std::string_view prefix = "package://";
    if (!filename.starts_with(prefix)) {
        return {};
    }

    const std::string package_relative = filename.substr(prefix.size());
    const std::size_t slash = package_relative.find('/');
    if (slash == std::string::npos || slash == 0 || slash + 1 >= package_relative.size()) {
        return filename;
    }

    const std::string package_name = package_relative.substr(0, slash);
    const std::filesystem::path relative_asset_path =
            std::filesystem::path(package_relative.substr(slash + 1)).lexically_normal();
    const auto first_component = relative_asset_path.begin();
    if (relative_asset_path.is_absolute() || relative_asset_path.empty() ||
        (first_component != relative_asset_path.end() && *first_component == "..")) {
        LOG_ERROR("URDF package URI escapes its package root: '{}'.", filename);
        return filename;
    }
    const std::filesystem::path package_root = FindPackageRoot(source_file_path, package_name);
    if (package_root.empty()) {
        return filename;
    }

    return ImportAssetIntoProject(package_root / relative_asset_path, package_root, package_name, files);
}

std::string NormalizeImportedAssetPath(const std::string& filename, const std::string& source_file_path, ResourceImportFiles* files) {
    if (filename.empty() || filename.starts_with("model://") || filename.starts_with("res://")) {
        return filename;
    }

    if (filename.starts_with("package://")) {
        return ResolvePackageUri(filename, source_file_path, files);
    }

    std::filesystem::path mesh_path(filename);
    if (mesh_path.is_relative()) {
        mesh_path = std::filesystem::path(source_file_path).parent_path() / mesh_path;
    }

    return ImportAssetIntoProject(mesh_path,
                                  std::filesystem::path(source_file_path).parent_path(),
                                  std::filesystem::path(source_file_path).stem().string(), files);
}

JointType ParseJointType(const std::string& value) {
    if (value == "revolute") {
        return JointType::Revolute;
    }
    if (value == "continuous") {
        return JointType::Continuous;
    }
    if (value == "prismatic") {
        return JointType::Prismatic;
    }
    if (value == "floating") {
        return JointType::Floating;
    }
    if (value == "planar") {
        return JointType::Planar;
    }
    return JointType::Fixed;
}

void ParseOrigin(const std::string& body, Vector3& origin_xyz, Vector3& origin_rpy) {
    const std::string origin_attrs = FindTagAttributes(body, "origin");
    origin_xyz = ParseVector3(GetAttribute(origin_attrs, "xyz"));
    origin_rpy = ParseVector3(GetAttribute(origin_attrs, "rpy"));
}

std::vector<VisualImportData> ParseVisuals(const std::string& link_body, const std::string& source_file_path, ResourceImportFiles* files) {
    std::vector<VisualImportData> visuals;
    for (const std::string& visual_body : FindTagBodies(link_body, "visual")) {
        VisualImportData visual;
        ParseOrigin(visual_body, visual.origin_xyz, visual.origin_rpy);

        const std::string mesh_attrs = FindTagAttributes(visual_body, "mesh");
        visual.mesh_path = NormalizeImportedAssetPath(GetAttribute(mesh_attrs, "filename"), source_file_path, files);
        visual.mesh_scale = ParseVector3(GetAttribute(mesh_attrs, "scale"), Vector3::Ones());
        if (!visual.mesh_path.empty()) {
            visuals.push_back(std::move(visual));
        }
    }

    return visuals;
}

std::vector<CollisionImportData> ParseCollisions(const std::string& link_body, const std::string& source_file_path, ResourceImportFiles* files) {
    std::vector<CollisionImportData> collisions;
    for (const std::string& collision_body : FindTagBodies(link_body, "collision")) {
        CollisionImportData collision;
        ParseOrigin(collision_body, collision.origin_xyz, collision.origin_rpy);

        const std::string mesh_attrs = FindTagAttributes(collision_body, "mesh");
        const std::string box_attrs = FindTagAttributes(collision_body, "box");
        const std::string sphere_attrs = FindTagAttributes(collision_body, "sphere");
        const std::string cylinder_attrs = FindTagAttributes(collision_body, "cylinder");

        if (!mesh_attrs.empty()) {
            collision.geometry_type = CollisionGeometryType::Mesh;
            collision.mesh_path = NormalizeImportedAssetPath(GetAttribute(mesh_attrs, "filename"), source_file_path, files);
            collision.mesh_scale = ParseVector3(GetAttribute(mesh_attrs, "scale"), Vector3::Ones());
        } else if (!box_attrs.empty()) {
            collision.geometry_type = CollisionGeometryType::Box;
            collision.box_size = ParseVector3(GetAttribute(box_attrs, "size"), Vector3::Ones());
        } else if (!sphere_attrs.empty()) {
            collision.geometry_type = CollisionGeometryType::Sphere;
            collision.radius = ParseReal(GetAttribute(sphere_attrs, "radius"), 0.5);
        } else if (!cylinder_attrs.empty()) {
            collision.geometry_type = CollisionGeometryType::Cylinder;
            collision.radius = ParseReal(GetAttribute(cylinder_attrs, "radius"), 0.5);
            collision.height = ParseReal(GetAttribute(cylinder_attrs, "length"), 1.0);
        }

        if (collision.geometry_type != CollisionGeometryType::None) {
            collisions.push_back(std::move(collision));
        }
    }

    return collisions;
}

std::vector<LinkImportData> ParseLinks(const std::string& xml, const std::string& source_file_path, ResourceImportFiles* files) {
    std::vector<LinkImportData> links;
    const std::regex link_regex(R"(<\s*link\b([^>]*)/\s*>|<\s*link\b([^>]*)>([\s\S]*?)<\s*/\s*link\s*>)",
                                std::regex::icase);

    for (auto iter = std::sregex_iterator(xml.begin(), xml.end(), link_regex);
         iter != std::sregex_iterator();
         ++iter) {
        const std::smatch& match = *iter;
        const std::string attributes = match[1].matched ? match[1].str() : match[2].str();
        const std::string body = match[3].matched ? match[3].str() : std::string();

        LinkImportData link;
        link.name = GetAttribute(attributes, "name");
        if (link.name.empty()) {
            continue;
        }

        if (HasTag(body, "inertial")) {
            const std::string inertial_body = FindTagBody(body, "inertial");
            link.has_inertial = true;
            link.center_of_mass = ParseVector3(GetAttribute(FindTagAttributes(inertial_body, "origin"), "xyz"));
            link.mass = ParseReal(GetAttribute(FindTagAttributes(inertial_body, "mass"), "value"));

            const std::string inertia_attrs = FindTagAttributes(inertial_body, "inertia");
            link.inertia_diagonal = {
                    ParseReal(GetAttribute(inertia_attrs, "ixx")),
                    ParseReal(GetAttribute(inertia_attrs, "iyy")),
                    ParseReal(GetAttribute(inertia_attrs, "izz"))};
            link.inertia_off_diagonal = {
                    ParseReal(GetAttribute(inertia_attrs, "ixy")),
                    ParseReal(GetAttribute(inertia_attrs, "ixz")),
                    ParseReal(GetAttribute(inertia_attrs, "iyz"))};
        }

        link.visuals = ParseVisuals(body, source_file_path, files);
        link.collisions = ParseCollisions(body, source_file_path, files);

        links.push_back(link);
    }

    return links;
}

std::vector<JointImportData> ParseJoints(const std::string& xml) {
    std::vector<JointImportData> joints;
    const std::regex joint_regex(R"(<\s*joint\b([^>]*)>([\s\S]*?)<\s*/\s*joint\s*>)",
                                 std::regex::icase);

    for (auto iter = std::sregex_iterator(xml.begin(), xml.end(), joint_regex);
         iter != std::sregex_iterator();
         ++iter) {
        const std::smatch& match = *iter;
        const std::string attributes = match[1].str();
        const std::string body = match[2].str();

        JointImportData joint;
        joint.name = GetAttribute(attributes, "name");
        joint.type = ParseJointType(GetAttribute(attributes, "type"));
        joint.parent_link = GetAttribute(FindTagAttributes(body, "parent"), "link");
        joint.child_link = GetAttribute(FindTagAttributes(body, "child"), "link");
        joint.axis = ParseVector3(GetAttribute(FindTagAttributes(body, "axis"), "xyz"), Vector3::UnitX());
        if (joint.axis.squaredNorm() <= CMP_EPSILON2) {
            joint.axis = Vector3::UnitX();
        }

        const std::string origin_attrs = FindTagAttributes(body, "origin");
        joint.origin_xyz = ParseVector3(GetAttribute(origin_attrs, "xyz"));
        joint.origin_rpy = ParseVector3(GetAttribute(origin_attrs, "rpy"));

        const std::string limit_attrs = FindTagAttributes(body, "limit");
        joint.lower_limit = ParseReal(GetAttribute(limit_attrs, "lower"));
        joint.upper_limit = ParseReal(GetAttribute(limit_attrs, "upper"));
        joint.effort_limit = ParseReal(GetAttribute(limit_attrs, "effort"));
        joint.velocity_limit = ParseReal(GetAttribute(limit_attrs, "velocity"));

        const std::string mimic_attrs = FindTagAttributes(body, "mimic");
        if (!mimic_attrs.empty()) {
            joint.mimic_joint = GetAttribute(mimic_attrs, "joint");
            const std::string mult_str = GetAttribute(mimic_attrs, "multiplier");
            const std::string off_str = GetAttribute(mimic_attrs, "offset");
            joint.mimic_multiplier = mult_str.empty() ? static_cast<RealType>(1.0) : ParseReal(mult_str);
            joint.mimic_offset = off_str.empty() ? static_cast<RealType>(0.0) : ParseReal(off_str);
        }

        if (!joint.name.empty() && !joint.parent_link.empty() && !joint.child_link.empty()) {
            joints.push_back(joint);
        }
    }

    return joints;
}

template <typename T>
void AddProperty(SceneState::NodeData& node_data, std::string name, T value) {
    node_data.properties.push_back({std::move(name), Variant(std::move(value))});
}

void AddTransformProperties(SceneState::NodeData& node_data, const Vector3& origin_xyz, const Vector3& origin_rpy) {
    AddProperty(node_data, "position", origin_xyz);
    AddProperty(node_data, "rotation_degrees", Vector3{
            RAD_TO_DEG(origin_rpy.x()),
            RAD_TO_DEG(origin_rpy.y()),
            RAD_TO_DEG(origin_rpy.z())});
}

void AddTransformProperties(SceneState::NodeData& node_data,
                            const Vector3& origin_xyz,
                            const Vector3& origin_rpy,
                            const Vector3& scale) {
    AddTransformProperties(node_data, origin_xyz, origin_rpy);
    AddProperty(node_data, "scale", scale);
}

SceneState::NodeData MakeRobotNode(const std::string& name, const std::string& source_path) {
    SceneState::NodeData node_data;
    node_data.type = "Robot3D";
    node_data.name = name.empty() ? "Robot" : name;
    AddProperty(node_data, "source_path", source_path);
    return node_data;
}

SceneState::NodeData MakeLinkNode(const LinkImportData& link, int parent) {
    SceneState::NodeData node_data;
    node_data.type = "Link3D";
    node_data.name = link.name;
    node_data.parent = parent;
    AddProperty(node_data, "has_inertial", link.has_inertial);
    AddProperty(node_data, "mass", link.mass);
    AddProperty(node_data, "center_of_mass", link.center_of_mass);
    AddProperty(node_data, "inertia_diagonal", link.inertia_diagonal);
    AddProperty(node_data, "inertia_off_diagonal", link.inertia_off_diagonal);
    AddProperty(node_data, "role", link.role);
    return node_data;
}

SceneState::NodeData MakeVisualNode(const LinkImportData& link,
                                    const VisualImportData& visual,
                                    int visual_index,
                                    int parent,
                                    RobotImportMeshes& meshes) {
    SceneState::NodeData node_data;
    node_data.type = "MeshInstance3D";
    node_data.name = visual_index == 0
                     ? link.name + "_visual"
                     : link.name + "_visual_" + std::to_string(visual_index + 1);
    node_data.parent = parent;
    AddTransformProperties(node_data, visual.origin_xyz, visual.origin_rpy, visual.mesh_scale);
    AddProperty(node_data, "mesh", meshes.Get(visual.mesh_path));
    AddProperty(node_data, "surface_color", StableVisualColor(link.name + ":" + std::to_string(visual_index)));
    return node_data;
}

SceneState::NodeData MakeCollisionNode(const LinkImportData& link,
                                       const CollisionImportData& collision,
                                       int collision_index,
                                       int parent,
                                       RobotImportMeshes& meshes) {
    SceneState::NodeData node_data;
    node_data.type = "CollisionShape3D";
    node_data.name = collision_index == 0
                     ? link.name + "_collision"
                     : link.name + "_collision_" + std::to_string(collision_index + 1);
    node_data.parent = parent;
    if (collision.geometry_type == CollisionGeometryType::Mesh) {
        AddTransformProperties(
                node_data, collision.origin_xyz, collision.origin_rpy, collision.mesh_scale);
    } else {
        AddTransformProperties(node_data, collision.origin_xyz, collision.origin_rpy);
    }

    if (collision.geometry_type == CollisionGeometryType::Mesh) {
        Ref<ConvexMeshShape3D> shape = MakeRef<ConvexMeshShape3D>();
        shape->SetMesh(meshes.Get(collision.mesh_path));
        AddProperty(node_data, "shape", dynamic_pointer_cast<Shape3D>(shape));
    } else if (collision.geometry_type == CollisionGeometryType::Box) {
        Ref<BoxShape3D> shape = MakeRef<BoxShape3D>();
        shape->SetSize(collision.box_size);
        AddProperty(node_data, "shape", dynamic_pointer_cast<Shape3D>(shape));
    } else if (collision.geometry_type == CollisionGeometryType::Sphere) {
        Ref<SphereShape3D> shape = MakeRef<SphereShape3D>();
        shape->SetRadius(static_cast<RealType>(collision.radius));
        AddProperty(node_data, "shape", dynamic_pointer_cast<Shape3D>(shape));
    } else if (collision.geometry_type == CollisionGeometryType::Cylinder) {
        Ref<CylinderShape3D> shape = MakeRef<CylinderShape3D>();
        shape->SetRadius(static_cast<RealType>(collision.radius));
        shape->SetHeight(static_cast<RealType>(collision.height));
        AddProperty(node_data, "shape", dynamic_pointer_cast<Shape3D>(shape));
    }

    return node_data;
}

SceneState::NodeData MakeJointNode(const JointImportData& joint, int parent) {
    SceneState::NodeData node_data;
    node_data.type = "Joint3D";
    node_data.name = joint.name;
    node_data.parent = parent;
    AddTransformProperties(node_data, joint.origin_xyz, joint.origin_rpy);
    AddProperty(node_data, "joint_type", joint.type);
    AddProperty(node_data, "parent_link", joint.parent_link);
    AddProperty(node_data, "child_link", joint.child_link);
    AddProperty(node_data, "axis", joint.axis);
    AddProperty(node_data, "lower_limit", joint.lower_limit);
    AddProperty(node_data, "upper_limit", joint.upper_limit);
    AddProperty(node_data, "effort_limit", joint.effort_limit);
    AddProperty(node_data, "velocity_limit", joint.velocity_limit);
    if (!joint.mimic_joint.empty()) {
        AddProperty(node_data, "mimic_joint", joint.mimic_joint);
        AddProperty(node_data, "mimic_multiplier", joint.mimic_multiplier);
        AddProperty(node_data, "mimic_offset", joint.mimic_offset);
    }
    if ((joint.type == JointType::Revolute || joint.type == JointType::Prismatic) &&
        joint.lower_limit < joint.upper_limit) {
        AddProperty(node_data, "joint_position", static_cast<RealType>((joint.lower_limit + joint.upper_limit) * 0.5));
    } else {
        AddProperty(node_data, "joint_position", static_cast<RealType>(0.0));
    }
    return node_data;
}

Ref<Resource> ReadRobot(const std::string& path, const std::string& original_path,
                        RobotImportMeshes& meshes, ResourceImportFiles* files) {

    const std::string input_path = ResolveInputPath(path);
    const std::string xml = StripXmlComments(ReadTextFile(input_path));
    if (xml.empty()) {
        return {};
    }

    std::smatch robot_match;
    std::string robot_name = "Robot";
    if (std::regex_search(xml, robot_match, std::regex(R"(<\s*robot\b([^>]*)>)", std::regex::icase))) {
        const std::string parsed_name = GetAttribute(robot_match[1].str(), "name");
        if (!parsed_name.empty()) {
            robot_name = parsed_name;
        }
    }

    std::vector<LinkImportData> links = ParseLinks(xml, input_path, files);
    const std::vector<JointImportData> joints = ParseJoints(xml);
    if (links.empty()) {
        LOG_ERROR("URDF file {} contains no links.", path);
        return {};
    }
    LOG_INFO("Importing URDF '{}': robot='{}', links={}, joints={}.",
             path, robot_name, links.size(), joints.size());

    Ref<PackedScene> packed_scene = MakeRef<PackedScene>();
    Ref<SceneState> state = packed_scene->GetState();
    const int robot_index = state->AddNode(MakeRobotNode(robot_name, original_path.empty() ? path : original_path));

    std::unordered_multimap<std::string, JointImportData> joints_by_parent;
    std::unordered_set<std::string> child_links;
    for (const JointImportData& joint : joints) {
        joints_by_parent.emplace(joint.parent_link, joint);
        child_links.insert(joint.child_link);
    }

    for (LinkImportData& link : links) {
        const bool is_root_link = !child_links.contains(link.name);
        const bool has_visual = !link.visuals.empty();
        const bool has_collision = !link.collisions.empty();
        if (is_root_link && !has_visual && !has_collision && !link.has_inertial) {
            link.role = LinkRole::VirtualRoot;
        }
    }

    std::unordered_map<std::string, LinkImportData> link_by_name;
    for (const LinkImportData& link : links) {
        link_by_name.emplace(link.name, link);
    }

    std::unordered_map<std::string, int> emitted_links;
    auto emit_link = [&](const std::string& link_name, int parent, auto&& emit_link_ref) -> int {
        auto emitted = emitted_links.find(link_name);
        if (emitted != emitted_links.end()) {
            return emitted->second;
        }

        auto link_iter = link_by_name.find(link_name);
        if (link_iter == link_by_name.end()) {
            LOG_ERROR("URDF import skipped missing child link '{}' under parent node index {}.",
                      link_name, parent);
            return -1;
        }

        const LinkImportData& link = link_iter->second;
        const int link_index = state->AddNode(MakeLinkNode(link, parent));
        emitted_links[link_name] = link_index;

        for (std::size_t i = 0; i < link.visuals.size(); ++i) {
            state->AddNode(MakeVisualNode(link, link.visuals[i], static_cast<int>(i), link_index, meshes));
        }
        for (std::size_t i = 0; i < link.collisions.size(); ++i) {
            state->AddNode(MakeCollisionNode(link, link.collisions[i], static_cast<int>(i), link_index, meshes));
        }

        auto range = joints_by_parent.equal_range(link_name);
        for (auto joint_iter = range.first; joint_iter != range.second; ++joint_iter) {
            const JointImportData& joint = joint_iter->second;
            const int joint_index = state->AddNode(MakeJointNode(joint, link_index));
            if (emit_link_ref(joint.child_link, joint_index, emit_link_ref) == -1) {
                LOG_ERROR("URDF import failed to attach child link '{}' for joint '{}'.",
                          joint.child_link, joint.name);
            }
        }

        return link_index;
    };

    for (const LinkImportData& link : links) {
        if (!child_links.contains(link.name)) {
            emit_link(link.name, robot_index, emit_link);
        }
    }

    for (const LinkImportData& link : links) {
        emit_link(link.name, robot_index, emit_link);
    }

    LOG_INFO("URDF '{}' generated PackedScene with {} nodes.",
             path, state->GetNodeCount());

    return packed_scene;
}

} // namespace

Ref<Resource> ResourceFormatLoaderURDF::Load(const std::string& path,
                                            const std::string& original_path,
                                            CacheMode cache_mode) {
    ResourceImportFiles files;
    auto* pending = cache_mode == CacheMode::Ignore ? nullptr : &files;
    RobotImportMeshes meshes(cache_mode, pending);
    auto resource = ReadRobot(path, original_path, meshes, pending);
    if (!resource.IsValid() || !files.Commit()) {
        return {};
    }
    meshes.Publish();
    return resource;
}

Ref<Resource> ResourceFormatLoaderURDF::LoadForImport(const std::string& path, ResourceImportFiles& files) {
    RobotImportMeshes meshes(CacheMode::Ignore, &files);
    return ReadRobot(path, path, meshes, &files);
}

void ResourceFormatLoaderURDF::GetRecognizedExtensionsForType(const std::string& type,
                                                              std::vector<std::string>* extensions) const {
    if (type.empty() || HandlesType(type)) {
        GetRecognizedExtensions(extensions);
    }
}

bool ResourceFormatLoaderURDF::RecognizePath(const std::string& path, const std::string& type_hint) const {
    if (!type_hint.empty() && type_hint != "PackedScene") {
        return false;
    }

    const std::string normalized_path = ToLower(path);
    if (normalized_path.ends_with(".urdf")) {
        return true;
    }
    if (!normalized_path.ends_with(".xml")) {
        return false;
    }

    return LooksLikeURDF(ReadTextFile(ResolveInputPath(path)));
}

void ResourceFormatLoaderURDF::GetRecognizedExtensions(std::vector<std::string>* extensions) const {
    extensions->push_back("urdf");
    extensions->push_back("xml");
}

bool ResourceFormatLoaderURDF::HandlesType(const std::string& type) const {
    return type.empty() || type == "PackedScene";
}

} // namespace gobot

GOBOT_REGISTRATION {

    Class_<ResourceFormatLoaderURDF>("ResourceFormatLoaderURDF")
            .constructor()(CtorAsRawPtr);

};
