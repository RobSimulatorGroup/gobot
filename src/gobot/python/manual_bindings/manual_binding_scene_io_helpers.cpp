#include "manual_bindings_internal.hpp"
#include "gobot/core/io/resource_format_mjcf.hpp"
#include "gobot/core/io/resource_import_files.hpp"
#include "gobot/scene/physics_settings.hpp"
#include "gobot/scene/resources/array_mesh.hpp"
#include "gobot/scene/resources/convex_mesh_shape_3d.hpp"
#include "gobot/scene/resources/triangle_mesh_shape_3d.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace gobot::python {

namespace {

constexpr std::size_t kArrayMeshExternalizationThreshold = 1024U * 1024U;

std::size_t EstimateArrayMeshBytes(const Ref<ArrayMesh>& mesh) {
    std::size_t bytes = 0;
    for (const MeshSurfaceData& surface : mesh->GetSurfaces()) {
        bytes += surface.vertices.size() * 3U * sizeof(float);
        bytes += surface.indices.size() * sizeof(std::uint32_t);
        bytes += surface.normals.size() * 3U * sizeof(float);
        bytes += surface.tangents.size() * 4U * sizeof(float);
        bytes += surface.uv0.size() * 2U * sizeof(float);
        bytes += surface.colors.size() * 4U * sizeof(std::uint8_t);
    }
    return bytes;
}

bool CanExternalizeAsPLY(const MeshSurfaceData& surface) {
    const std::size_t vertex_count = surface.vertices.size();
    const auto attribute_is_complete = [vertex_count](std::size_t count) {
        return count == 0 || count == vertex_count;
    };
    return vertex_count > 0 &&
           vertex_count <= std::numeric_limits<std::uint32_t>::max() &&
           !surface.indices.empty() && surface.indices.size() % 3 == 0 &&
           surface.indices.size() / 3 <= std::numeric_limits<std::uint32_t>::max() &&
           std::ranges::all_of(surface.indices,
                               [vertex_count](std::uint32_t index) {
                                   return index < vertex_count;
                               }) &&
           attribute_is_complete(surface.normals.size()) &&
           attribute_is_complete(surface.uv0.size()) &&
           attribute_is_complete(surface.colors.size()) &&
           surface.tangents.empty() && !surface.material.IsValid();
}

std::vector<Ref<ArrayMesh>> CollectBuiltInArrayMeshes(Node* root) {
    std::vector<Ref<ArrayMesh>> meshes;
    std::unordered_set<ArrayMesh*> seen;
    std::vector<Node*> stack{root};
    while (!stack.empty()) {
        Node* node = stack.back();
        stack.pop_back();
        for (std::size_t child_index = node->GetChildCount(); child_index > 0; --child_index) {
            stack.push_back(node->GetChild(static_cast<int>(child_index - 1)));
        }

        Ref<Mesh> mesh;
        if (auto* mesh_instance = Object::PointerCastTo<MeshInstance3D>(node)) {
            mesh = mesh_instance->GetMesh();
        } else if (auto* collision = Object::PointerCastTo<CollisionShape3D>(node)) {
            const Ref<ConvexMeshShape3D> shape =
                    dynamic_pointer_cast<ConvexMeshShape3D>(collision->GetShape());
            if (shape.IsValid()) {
                mesh = shape->GetMesh();
            } else if (const auto triangle = dynamic_pointer_cast<TriangleMeshShape3D>(collision->GetShape()); triangle.IsValid()) {
                mesh = triangle->GetMesh();
            }
        }

        const Ref<ArrayMesh> array_mesh = dynamic_pointer_cast<ArrayMesh>(mesh);
        if (!array_mesh.IsValid() || !array_mesh->IsBuiltIn()) {
            continue;
        }
        const MeshSurfaceList surfaces = array_mesh->GetSurfaces();
        if (surfaces.size() != 1 || !CanExternalizeAsPLY(surfaces.front()) ||
            !seen.emplace(array_mesh.Get()).second) {
            continue;
        }
        meshes.push_back(array_mesh);
    }
    return meshes;
}

class ScopedExternalMeshPaths {
public:
    ~ScopedExternalMeshPaths() {
        for (auto& entry : paths_) {
            if (entry.was_cached) {
                entry.mesh->SetPath(entry.original_path);
            } else {
                entry.mesh->SetPathWithoutCache(entry.original_path);
            }
        }
    }

    void Add(const Ref<ArrayMesh>& mesh, std::string original_path) {
        const bool was_cached = !original_path.empty() &&
                                ResourceCache::GetRef(original_path).Get() == mesh.Get();
        paths_.push_back({mesh, std::move(original_path), was_cached});
    }

private:
    struct Entry {
        Ref<ArrayMesh> mesh;
        std::string original_path;
        bool was_cached{false};
    };
    std::vector<Entry> paths_;
};

bool ExternalizeLargeSceneMeshes(Node* root,
                                 const std::string& global_scene_path,
                                 ScopedExternalMeshPaths* scoped_paths) {
#ifndef GOBOT_HAS_ASSIMP
    // PLY loading currently uses Assimp. Keep meshes embedded when this build
    // cannot reload the sidecars it would otherwise create.
    GOB_UNUSED(root);
    GOB_UNUSED(global_scene_path);
    GOB_UNUSED(scoped_paths);
    return true;
#else
    const std::vector<Ref<ArrayMesh>> meshes = CollectBuiltInArrayMeshes(root);
    const std::size_t total_bytes = std::accumulate(
            meshes.begin(), meshes.end(), std::size_t{0},
            [](std::size_t total, const Ref<ArrayMesh>& mesh) {
                return total + EstimateArrayMeshBytes(mesh);
            });
    if (total_bytes < kArrayMeshExternalizationThreshold) {
        return true;
    }

    std::filesystem::path mesh_directory(global_scene_path);
    mesh_directory.replace_extension();
    mesh_directory += ".meshes";
    for (std::size_t mesh_index = 0; mesh_index < meshes.size(); ++mesh_index) {
        std::ostringstream filename;
        filename << "mesh_" << std::setw(4) << std::setfill('0') << mesh_index << ".ply";
        const std::filesystem::path mesh_path = mesh_directory / filename.str();
        if (!ResourceSaver::Save(meshes[mesh_index], mesh_path.string())) {
            LOG_ERROR("Failed to externalize scene mesh '{}' while saving '{}'.",
                      mesh_path.string(), global_scene_path);
            return false;
        }
        scoped_paths->Add(meshes[mesh_index], meshes[mesh_index]->GetPath());
        meshes[mesh_index]->SetPathWithoutCache(
                ProjectSettings::GetInstance()->LocalizePath(mesh_path.string()));
    }
    return true;
#endif
}

} // namespace

Robot3D* CreateTestRobotScene() {
    auto* robot = Object::New<Robot3D>();
    robot->SetName("robot");

    auto* base_link = Object::New<Link3D>();
    base_link->SetName("base");
    base_link->SetPosition({0.0, 0.0, 1.0});
    base_link->SetHasInertial(true);
    base_link->SetMass(1.0);

    auto* collision_shape = Object::New<CollisionShape3D>();
    collision_shape->SetName("base_collision");
    auto box = MakeRef<BoxShape3D>();
    box->SetSize({0.5, 0.5, 0.5});
    collision_shape->SetShape(box);
    base_link->AddChild(collision_shape);

    auto* joint = Object::New<Joint3D>();
    joint->SetName("joint");
    joint->SetJointType(JointType::Revolute);
    joint->SetParentLink("base");
    joint->SetChildLink("tip");
    joint->SetLowerLimit(-1.0);
    joint->SetUpperLimit(1.0);

    auto* tip_link = Object::New<Link3D>();
    tip_link->SetName("tip");

    robot->AddChild(base_link);
    robot->AddChild(joint);
    joint->AddChild(tip_link);
    return robot;
}

CollisionShape3D* CreateBoxCollision(const std::string& name,
                                      const Vector3& size,
                                      const Vector3& position) {
    auto* collision_shape = Object::New<CollisionShape3D>();
    collision_shape->SetName(name);
    collision_shape->SetPosition(position);
    auto box = MakeRef<BoxShape3D>();
    box->SetSize(size);
    collision_shape->SetShape(box);
    return collision_shape;
}

MeshInstance3D* CreateBoxVisual(const std::string& name,
                                const Vector3& size,
                                const Vector3& position) {
    auto* mesh_instance = Object::New<MeshInstance3D>();
    mesh_instance->SetName(name);
    mesh_instance->SetPosition(position);
    auto box = MakeRef<BoxMesh>();
    box->SetSize(size);
    mesh_instance->SetMesh(box);
    return mesh_instance;
}

CollisionShape3D* CreateCylinderCollision(const std::string& name,
                                           RealType radius,
                                           RealType height,
                                           const Vector3& position) {
    auto* collision_shape = Object::New<CollisionShape3D>();
    collision_shape->SetName(name);
    collision_shape->SetPosition(position);
    auto cylinder = MakeRef<CylinderShape3D>();
    cylinder->SetRadius(radius);
    cylinder->SetHeight(height);
    collision_shape->SetShape(cylinder);
    return collision_shape;
}

MeshInstance3D* CreateCylinderVisual(const std::string& name,
                                     RealType radius,
                                     RealType height,
                                     const Vector3& position,
                                     bool z_up) {
    auto* mesh_instance = Object::New<MeshInstance3D>();
    mesh_instance->SetName(name);
    mesh_instance->SetPosition(position);
    if (z_up) {
        mesh_instance->SetEulerDegree(Vector3{static_cast<RealType>(90.0), 0.0, 0.0});
    }
    auto cylinder = MakeRef<CylinderMesh>();
    cylinder->SetRadius(radius);
    cylinder->SetHeight(height);
    mesh_instance->SetMesh(cylinder);
    return mesh_instance;
}

CollisionShape3D* CreateSphereCollision(const std::string& name,
                                         RealType radius,
                                         const Vector3& position) {
    auto* collision_shape = Object::New<CollisionShape3D>();
    collision_shape->SetName(name);
    collision_shape->SetPosition(position);
    auto sphere = MakeRef<SphereShape3D>();
    sphere->SetRadius(radius);
    collision_shape->SetShape(sphere);
    return collision_shape;
}

MeshInstance3D* CreateSphereVisual(const std::string& name,
                                   RealType radius,
                                   const Vector3& position) {
    auto* mesh_instance = Object::New<MeshInstance3D>();
    mesh_instance->SetName(name);
    mesh_instance->SetPosition(position);
    auto sphere = MakeRef<SphereMesh>();
    sphere->SetRadius(radius);
    mesh_instance->SetMesh(sphere);
    return mesh_instance;
}

CollisionShape3D* CreatePlaneCollision(const std::string& name,
                                        const Vector3& position) {
    auto* collision_shape = Object::New<CollisionShape3D>();
    collision_shape->SetName(name);
    collision_shape->SetPosition(position);
    auto plane = MakeRef<PlaneShape3D>();
    collision_shape->SetShape(plane);
    return collision_shape;
}

MeshInstance3D* CreatePlaneVisual(const std::string& name,
                                  const Vector2& size,
                                  const Vector3& position) {
    auto* mesh_instance = Object::New<MeshInstance3D>();
    mesh_instance->SetName(name);
    mesh_instance->SetPosition(position);
    auto plane = MakeRef<PlaneMesh>();
    plane->SetSize(size);
    mesh_instance->SetMesh(plane);
    return mesh_instance;
}

Node* LoadSceneRoot(const std::string& scene_path) {
    ProjectSettings::Scope project_scope(GetActiveAppContext().GetProjectSettings());
    Ref<Resource> resource =
            ResourceLoader::Load(scene_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore);
    Ref<PackedScene> packed_scene = dynamic_pointer_cast<PackedScene>(resource);
    if (!packed_scene.IsValid()) {
        throw std::runtime_error("failed to load PackedScene from '" + scene_path + "'");
    }

    Node* scene_root = packed_scene->Instantiate();
    if (scene_root == nullptr) {
        throw std::runtime_error("failed to instantiate PackedScene from '" + scene_path + "'");
    }

    return scene_root;
}

bool SaveSceneRoot(Node* root, const std::string& path, bool flatten, std::string* out_error) {
    if (out_error != nullptr) {
        out_error->clear();
    }
    EngineContext* context = FindAppContextForSceneRoot(root);
    ProjectSettings::Scope project_scope((context == nullptr ? GetActiveAppContext() : *context).GetProjectSettings());
    if (root == nullptr) {
        throw std::invalid_argument("cannot save a null Gobot scene root");
    }
    const std::string global_path = ProjectSettings::GetInstance()->GlobalizePath(path);
    if (flatten) {
        // Non-destructive flattened snapshot export: delegate to the shared Scene-layer service
        // and skip ExternalizeLargeSceneMeshes so live built-in meshes never get path/revision
        // mutations or unexpected sidecars.
        FlattenedExportReport report;
        if (!PackedScene::ExportFlattenedSnapshot(root, global_path, &report)) {
            if (out_error != nullptr) {
                *out_error = std::move(report.error);
            }
            return false;
        }
        return true;
    }

    ScopedExternalMeshPaths scoped_mesh_paths;
    if (!ExternalizeLargeSceneMeshes(root, global_path, &scoped_mesh_paths)) {
        return false;
    }

    Ref<PackedScene> packed_scene = MakeRef<PackedScene>();
    if (!packed_scene->Pack(root)) {
        return false;
    }
    USING_ENUM_BITWISE_OPERATORS;
    return ResourceSaver::Save(packed_scene,
                               global_path,
                               ResourceSaverFlags::ReplaceSubResourcePaths |
                                       ResourceSaverFlags::ChangePath);
}

std::string LocalizeResourcePath(const std::string& path) {
    ProjectSettings::Scope project_scope(GetActiveAppContext().GetProjectSettings());
    return ProjectSettings::GetInstance()->LocalizePath(path);
}

std::string GlobalizeResourcePath(const std::string& path) {
    ProjectSettings::Scope project_scope(GetActiveAppContext().GetProjectSettings());
    return ProjectSettings::GetInstance()->GlobalizePath(LocalizeResourcePath(path));
}

std::string ResourcePathStem(const std::string& path) {
    return std::filesystem::path(GlobalizeResourcePath(path)).stem().string();
}

std::optional<std::string> ReadFirstMJCFIncludeFile(const std::string& xml_path) {
    std::ifstream input(GlobalizeResourcePath(xml_path));
    if (!input.is_open()) {
        return std::nullopt;
    }

    const std::string xml((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    static const std::regex include_regex(R"gobot(<\s*include\b([^>]*)>)gobot", std::regex::icase);
    static const std::regex file_regex(R"gobot(file\s*=\s*["']([^"']+)["'])gobot", std::regex::icase);

    std::smatch include_match;
    if (!std::regex_search(xml, include_match, include_regex)) {
        return std::nullopt;
    }

    std::smatch file_match;
    const std::string attributes = include_match.size() > 1 ? include_match[1].str() : std::string();
    if (!std::regex_search(attributes, file_match, file_regex) || file_match.size() < 2) {
        return std::nullopt;
    }

    return file_match[1].str();
}

std::string GetXmlAttribute(const std::string& attributes, const std::string& name) {
    const std::regex attr_regex("(^|[[:space:]])" + name + R"(\s*=\s*["']([^"']*)["'])", std::regex::icase);
    std::smatch match;
    if (!std::regex_search(attributes, match, attr_regex) || match.size() < 3) {
        return {};
    }
    return match[2].str();
}

std::vector<RealType> ParseRealList(const std::string& text) {
    std::vector<RealType> values;
    std::istringstream input(text);
    RealType value{};
    while (input >> value) {
        values.push_back(value);
    }
    return values;
}

Color ParseColorOrDefault(const std::string& text, const Color& fallback) {
    const std::vector<RealType> values = ParseRealList(text);
    if (values.size() < 3) {
        return fallback;
    }
    return Color(static_cast<float>(values[0]),
                 static_cast<float>(values[1]),
                 static_cast<float>(values[2]),
                 values.size() >= 4 ? static_cast<float>(values[3]) : 1.0f);
}

std::vector<std::pair<std::string, std::string>> ReadMJCFPlaneGeoms(const std::string& xml_path) {
    std::ifstream input(GlobalizeResourcePath(xml_path));
    if (!input.is_open()) {
        return {};
    }

    const std::string xml((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    static const std::regex geom_regex(R"gobot(<\s*geom\b([^>]*)>)gobot", std::regex::icase);

    std::vector<std::pair<std::string, std::string>> plane_geoms;
    auto begin = std::sregex_iterator(xml.begin(), xml.end(), geom_regex);
    auto end = std::sregex_iterator();
    for (auto iter = begin; iter != end; ++iter) {
        const std::string attributes = iter->size() > 1 ? (*iter)[1].str() : std::string();
        if (ToLower(GetXmlAttribute(attributes, "type")) != "plane") {
            continue;
        }

        std::string name = GetXmlAttribute(attributes, "name");
        if (name.empty()) {
            name = "ground";
        }
        plane_geoms.emplace_back(std::move(name), attributes);
    }
    return plane_geoms;
}

std::optional<std::string> ResolveFirstMJCFIncludeResourcePath(const std::string& xml_path) {
    std::optional<std::string> include_file = ReadFirstMJCFIncludeFile(xml_path);
    if (!include_file.has_value() || include_file->empty()) {
        return std::nullopt;
    }

    if (include_file->find("://") != std::string::npos || IsAbsolutePath(*include_file)) {
        return LocalizeResourcePath(*include_file);
    }

    const std::string local_xml_path = LocalizeResourcePath(xml_path);
    return SimplifyPath(PathJoin(GetBaseDir(local_xml_path), *include_file));
}

std::string MakeIncludedScenePath(const std::string& scene_path, const std::string& included_xml_path) {
    const std::string local_scene_path = LocalizeResourcePath(scene_path);
    return SimplifyPath(PathJoin(GetBaseDir(local_scene_path), ResourcePathStem(included_xml_path) + ".jscn"));
}

void AddMJCFScenePlaneGeoms(Node3D* scene_root, const std::string& xml_path) {
    if (scene_root == nullptr) {
        return;
    }

    for (const auto& [name, attributes] : ReadMJCFPlaneGeoms(xml_path)) {
        const std::vector<RealType> size_values = ParseRealList(GetXmlAttribute(attributes, "size"));
        const RealType size_x = size_values.size() >= 1 ? size_values[0] : 50.0;
        const RealType size_y = size_values.size() >= 2 ? size_values[1] : size_x;
        constexpr RealType kGroundThickness = 0.02;
        const Vector3 ground_size{
                std::max<RealType>(size_x * 2.0, 0.01),
                std::max<RealType>(size_y * 2.0, 0.01),
                kGroundThickness};
        const std::vector<RealType> pos_values = ParseRealList(GetXmlAttribute(attributes, "pos"));
        Vector3 position{0.0, 0.0, -kGroundThickness * 0.5};
        if (pos_values.size() >= 3) {
            position = Vector3{pos_values[0],
                               pos_values[1],
                               static_cast<RealType>(pos_values[2] - kGroundThickness * 0.5)};
        }

        const Color color = ParseColorOrDefault(GetXmlAttribute(attributes, "rgba"), Color(0.45f, 0.45f, 0.45f, 1.0f));

        auto* ground = Object::New<Node3D>();
        ground->SetName(name);
        ground->SetPosition(position);

        auto* visual = Object::New<MeshInstance3D>();
        visual->SetName(name + "_visual");
        visual->SetPosition(Vector3{0.0, 0.0, kGroundThickness * 0.5});
        auto mesh = MakeRef<PlaneMesh>();
        mesh->SetSize(Vector2{ground_size.x(), ground_size.y()});
        auto material = MakeRef<PBRMaterial3D>();
        material->SetAlbedo(color);
        mesh->SetMaterial(dynamic_pointer_cast<Material>(material));
        visual->SetMesh(mesh);
        visual->SetSurfaceColor(color);
        ground->AddChild(visual);

        auto* collision = Object::New<CollisionShape3D>();
        collision->SetName(name + "_collision");
        auto shape = MakeRef<BoxShape3D>();
        shape->SetSize(ground_size);
        collision->SetShape(shape);
        ground->AddChild(collision);

        scene_root->AddChild(ground);
    }
}

Ref<PythonScript> LoadPythonScriptResource(const std::string& script_path) {
    ProjectSettings::Scope project_scope(GetActiveAppContext().GetProjectSettings());
    Ref<PythonScript> script = dynamic_pointer_cast<PythonScript>(
            ResourceLoader::Load(script_path, "PythonScript", ResourceFormatLoader::CacheMode::Reuse));
    if (!script.IsValid()) {
        throw std::runtime_error("failed to load Python script '" + script_path + "'");
    }
    return script;
}

void SetOptionalNodeScript(Node* root, const std::optional<std::string>& script_path) {
    if (script_path.has_value() && !script_path->empty()) {
        root->SetScript(LoadPythonScriptResource(*script_path));
    }
}

void CopyMJCFDynamicProperties(Node* target, const Node* source) {
    if (target == nullptr || source == nullptr) {
        return;
    }

    if (auto* target_link = Object::PointerCastTo<Link3D>(target)) {
        const auto* source_link = Object::PointerCastTo<Link3D>(source);
        if (source_link != nullptr) {
            target_link->SetGravityCompensation(source_link->GetGravityCompensation());
            target_link->SetInitialLinearVelocity(source_link->GetInitialLinearVelocity());
            target_link->SetInitialAngularVelocity(source_link->GetInitialAngularVelocity());
        }
    }

    if (auto* target_joint = Object::PointerCastTo<Joint3D>(target)) {
        const auto* source_joint = Object::PointerCastTo<Joint3D>(source);
        if (source_joint != nullptr) {
            target_joint->SetJointPosition(source_joint->GetJointPosition());
            target_joint->SetInitialPosition(source_joint->GetInitialPosition());
            target_joint->SetInitialVelocity(source_joint->GetInitialVelocity());
            target_joint->SetJointReferencePosition(source_joint->GetJointReferencePosition());
            target_joint->SetDamping(source_joint->GetDamping());
            target_joint->SetArmature(source_joint->GetArmature());
            target_joint->SetFrictionLoss(source_joint->GetFrictionLoss());
            target_joint->SetLimitStiffness(source_joint->GetLimitStiffness());
            target_joint->SetLimitDamping(source_joint->GetLimitDamping());
            target_joint->SetLimitCompliance(source_joint->GetLimitCompliance());
            target_joint->SetLimitDampingRatio(source_joint->GetLimitDampingRatio());
            target_joint->SetLimitImpedance(source_joint->GetLimitImpedance());
            target_joint->SetMimicJoint(source_joint->GetMimicJoint());
            target_joint->SetMimicMultiplier(source_joint->GetMimicMultiplier());
            target_joint->SetMimicOffset(source_joint->GetMimicOffset());
            target_joint->SetMimicStiffness(source_joint->GetMimicStiffness());
            target_joint->SetMimicDamping(source_joint->GetMimicDamping());
            target_joint->SetMimicCompliance(source_joint->GetMimicCompliance());
            target_joint->SetMimicDampingRatio(source_joint->GetMimicDampingRatio());
            target_joint->SetMimicImpedance(source_joint->GetMimicImpedance());
            target_joint->SetDriveMode(source_joint->GetDriveMode());
            target_joint->SetDriveStiffness(source_joint->GetDriveStiffness());
            target_joint->SetDriveDamping(source_joint->GetDriveDamping());
            target_joint->SetControlLowerLimit(source_joint->GetControlLowerLimit());
            target_joint->SetControlUpperLimit(source_joint->GetControlUpperLimit());
            target_joint->SetForceLowerLimit(source_joint->GetForceLowerLimit());
            target_joint->SetForceUpperLimit(source_joint->GetForceUpperLimit());
            target_joint->SetGear(source_joint->GetGear());
        }
    }

    if (auto* target_collision = Object::PointerCastTo<CollisionShape3D>(target)) {
        const auto* source_collision = Object::PointerCastTo<CollisionShape3D>(source);
        if (source_collision != nullptr) {
            target_collision->SetPhysicsMaterial(source_collision->GetPhysicsMaterial());
            target_collision->SetCollisionLayer(source_collision->GetCollisionLayer());
            target_collision->SetCollisionMask(source_collision->GetCollisionMask());
            target_collision->SetContactOffset(source_collision->GetContactOffset());
            target_collision->SetRestOffset(source_collision->GetRestOffset());
        }
    }

    std::unordered_map<std::string, const Node*> source_children_by_name;
    for (std::size_t i = 0; i < source->GetChildCount(); ++i) {
        const Node* source_child = source->GetChild(static_cast<int>(i));
        source_children_by_name[source_child->GetName()] = source_child;
    }

    for (std::size_t i = 0; i < target->GetChildCount(); ++i) {
        Node* target_child = target->GetChild(static_cast<int>(i));
        auto source_iter = source_children_by_name.find(target_child->GetName());
        if (source_iter != source_children_by_name.end()) {
            CopyMJCFDynamicProperties(target_child, source_iter->second);
        }
    }
}

Node* InstantiateMJCFRoot(const std::string& xml_path, bool import_physics_settings = false) {
    ProjectSettings::Scope project_scope(GetActiveAppContext().GetProjectSettings());
    ResourceImportFiles import_files;
    Ref<Resource> resource;
    if (import_physics_settings) {
        Ref<ResourceFormatLoaderMJCF> loader = MakeRef<ResourceFormatLoaderMJCF>();
        loader->SetImportPhysicsSettings(true);
        resource = loader->LoadForImport(xml_path, import_files);
    } else {
        resource = ResourceLoader::LoadForImport(xml_path, "PackedScene", import_files);
    }
    Ref<PackedScene> packed_scene = dynamic_pointer_cast<PackedScene>(resource);
    if (!packed_scene.IsValid()) {
        throw std::runtime_error("failed to import MJCF scene from '" + xml_path + "'");
    }
    if (!import_files.Commit()) {
        throw std::runtime_error("failed to commit staged MJCF assets imported from '" + xml_path + "'");
    }

    Node* root = packed_scene->Instantiate();
    if (root == nullptr) {
        throw std::runtime_error("failed to instantiate MJCF scene from '" + xml_path + "'");
    }

    if (auto* robot = Object::PointerCastTo<Robot3D>(root)) {
        const std::string localized = LocalizeResourcePath(xml_path);
        // Only retain source_path when the source lives inside the project; external MJCF imports
        // produce standalone project scenes with no dependency on the external XML path.
        robot->SetSourcePath(localized.starts_with("res://") ? localized : "");
    }

    return root;
}

void SaveSingleMJCFScene(const std::string& xml_path,
                         const std::string& scene_path,
                         const std::optional<std::string>& name,
                         const std::optional<std::string>& script_path,
                         bool import_physics_settings) {
    Node* root = InstantiateMJCFRoot(xml_path, import_physics_settings);

    try {
        if (name.has_value() && !name->empty()) {
            root->SetName(*name);
        }

        SetOptionalNodeScript(root, script_path);

        if (!SaveSceneRoot(root, scene_path)) {
            throw std::runtime_error("failed to save Gobot scene to '" + scene_path + "'");
        }
    } catch (...) {
        Object::Delete(root);
        throw;
    }

    Object::Delete(root);
}

bool TrySaveSplitMJCFScene(const std::string& xml_path,
                           const std::string& scene_path,
                           const std::optional<std::string>& name,
                           const std::optional<std::string>& script_path,
                           bool import_physics_settings) {
    ProjectSettings::Scope project_scope(GetActiveAppContext().GetProjectSettings());
    std::optional<std::string> included_xml_path = ResolveFirstMJCFIncludeResourcePath(xml_path);
    if (!included_xml_path.has_value()) {
        return false;
    }

    const std::string robot_scene_path = MakeIncludedScenePath(scene_path, *included_xml_path);
    if (LocalizeResourcePath(robot_scene_path) == LocalizeResourcePath(scene_path)) {
        return false;
    }

    // Reusable included robot asset stays pure (never embeds world PhysicsSettings).
    Node* robot_root = InstantiateMJCFRoot(*included_xml_path, false);
    Node* compiled_scene_root = InstantiateMJCFRoot(xml_path, import_physics_settings);
    Node* imported_physics_settings = nullptr;
    std::string robot_name = robot_root->GetName().empty() ? ResourcePathStem(*included_xml_path) : robot_root->GetName();

    try {
        if (import_physics_settings) {
            for (std::size_t i = 0; i < compiled_scene_root->GetChildCount(); ++i) {
                Node* child = compiled_scene_root->GetChild(static_cast<int>(i));
                if (Object::PointerCastTo<PhysicsSettings>(child) != nullptr) {
                    compiled_scene_root->RemoveChild(child);
                    imported_physics_settings = child;
                    break;
                }
            }
        }
        CopyMJCFDynamicProperties(robot_root, compiled_scene_root);
        if (robot_root->GetName().empty()) {
            robot_root->SetName(robot_name);
        }
        if (!SaveSceneRoot(robot_root, robot_scene_path)) {
            throw std::runtime_error("failed to save Gobot robot asset to '" + robot_scene_path + "'");
        }
    } catch (...) {
        Object::Delete(imported_physics_settings);
        Object::Delete(robot_root);
        Object::Delete(compiled_scene_root);
        throw;
    }
    Object::Delete(robot_root);
    Object::Delete(compiled_scene_root);

    Ref<PackedScene> robot_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(robot_scene_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    if (!robot_scene.IsValid()) {
        Object::Delete(imported_physics_settings);
        throw std::runtime_error("failed to load generated Gobot robot asset '" + robot_scene_path + "'");
    }
    if (robot_scene->GetPath().empty()) {
        Object::Delete(imported_physics_settings);
        throw std::runtime_error("generated Gobot robot asset has no resource path '" + robot_scene_path + "'");
    }

    auto* scene_root = Object::New<Node3D>();
    try {
        scene_root->SetName(name.has_value() && !name->empty() ? *name : ResourcePathStem(scene_path));
        SetOptionalNodeScript(scene_root, script_path);
        if (imported_physics_settings != nullptr) {
            scene_root->AddChild(imported_physics_settings);
            imported_physics_settings = nullptr;
        }
        AddMJCFScenePlaneGeoms(scene_root, xml_path);

        Node* robot_instance = robot_scene->Instantiate();
        if (robot_instance == nullptr) {
            throw std::runtime_error("failed to instantiate generated Gobot robot asset '" + robot_scene_path + "'");
        }
        robot_instance->SetName(robot_name);
        robot_instance->SetSceneInstance(robot_scene);
        scene_root->AddChild(robot_instance);

        if (!SaveSceneRoot(scene_root, scene_path)) {
            throw std::runtime_error("failed to save Gobot scene to '" + scene_path + "'");
        }
    } catch (...) {
        Object::Delete(imported_physics_settings);
        Object::Delete(scene_root);
        throw;
    }

    Object::Delete(scene_root);
    return true;
}

void ImportMJCFScene(const std::string& xml_path,
                     const std::string& scene_path,
                     const std::optional<std::string>& name,
                     const std::optional<std::string>& script_path,
                     bool import_physics_settings) {
    if (TrySaveSplitMJCFScene(xml_path, scene_path, name, script_path, import_physics_settings)) {
        return;
    }

    SaveSingleMJCFScene(xml_path, scene_path, name, script_path, import_physics_settings);
}

PhysicsBackendType ParseBackend(const std::string& backend) {
    if (backend == "null") {
        return PhysicsBackendType::Null;
    }
    if (backend == "mujoco" || backend == "mujoco_cpu") {
        return PhysicsBackendType::MuJoCoCpu;
    }
    throw std::invalid_argument("unknown Gobot physics backend '" + backend + "'");
}

} // namespace gobot::python
