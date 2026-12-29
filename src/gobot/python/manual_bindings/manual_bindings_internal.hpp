#pragma once

#include "gobot/python/python_binding_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <pybind11/eval.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "gobot/core/config/engine.hpp"
#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/python_script.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/io/resource_saver.hpp"
#include "gobot/core/os/input.hpp"
#include "gobot/core/string_utils.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/physics/physics_types.hpp"
#include "gobot/physics/physics_server.hpp"
#include "gobot/physics/physics_world.hpp"
#include "gobot/python/python_app_context.hpp"
#include "gobot/python/python_script_runner.hpp"
#include "gobot/rendering/headless_render_context.hpp"
#include "gobot/rendering/render_product.hpp"
#include "gobot/rendering/render_server.hpp"
#include "gobot/scene/attachment_pad_3d.hpp"
#include "gobot/scene/camera_3d.hpp"
#include "gobot/scene/collision_shape_3d.hpp"
#include "gobot/scene/deformable_attachment_3d.hpp"
#include "gobot/scene/deformable_body_3d.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/mesh_instance_3d.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/node_creation_registry.hpp"
#include "gobot/scene/physics_coupling.hpp"
#include "gobot/scene/physics_settings.hpp"
#include "gobot/scene/resources/box_shape_3d.hpp"
#include "gobot/scene/resources/cylinder_shape_3d.hpp"
#include "gobot/scene/resources/plane_shape_3d.hpp"
#include "gobot/scene/resources/sphere_shape_3d.hpp"
#include "gobot/scene/resources/joint_actuator_config.hpp"
#include "gobot/scene/resources/material.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/resources/physics_material_3d.hpp"
#include "gobot/scene/resources/primitive_mesh.hpp"
#include "gobot/scene/resources/sensor_noise_model.hpp"
#include "gobot/scene/resources/surface_mesh.hpp"
#include "gobot/scene/resources/tetrahedral_mesh.hpp"
#include "gobot/scene/rigid_body_3d.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/scene/scene_command.hpp"
#include "gobot/scene/scene_initializer.hpp"
#include "gobot/scene/scene_override_repair.hpp"
#include "gobot/scene/scene_tree.hpp"
#include "gobot/scene/sensor_3d.hpp"
#include "gobot/scene/tactile_sensor_3d.hpp"
#include "gobot/scene/terrain_3d.hpp"
#include "gobot/scene/velocity_command_debug_3d.hpp"
#include "gobot/simulation/simulation_contacts.hpp"
#include "gobot/simulation/simulation_scene.hpp"
#include "gobot/simulation/simulation_server.hpp"

namespace gobot::python {

enum class PyNodeOwnership {
    Borrowed,
    DetachedOwned,
    TreeOwned
};

struct PyNodeHandleState {
    ObjectID id;
    EngineContext* context{nullptr};
    std::uint64_t scene_epoch{0};
    std::string name_snapshot;
    PyNodeOwnership ownership{PyNodeOwnership::Borrowed};
    std::shared_ptr<DetachedNodeOwner> detached_owner;
};

struct PyNodeHandle {
    std::shared_ptr<PyNodeHandleState> state;
    std::string expected_type;

    static std::shared_ptr<PyNodeHandleState> MakeState(Node* node,
                                                        EngineContext* context,
                                                        std::uint64_t epoch,
                                                        PyNodeOwnership node_ownership) {
        auto state = std::make_shared<PyNodeHandleState>();
        state->id = node != nullptr ? node->GetInstanceId() : ObjectID();
        state->context = context;
        state->scene_epoch = epoch;
        state->name_snapshot = node != nullptr ? node->GetName() : std::string();
        state->ownership = node_ownership;
        if (node && node_ownership == PyNodeOwnership::DetachedOwned) {
            state->detached_owner = node->RetainWhileDetached();
        }
        return state;
    }

    PyNodeHandle() = default;

    PyNodeHandle(Node* node,
                 std::string expected_type_name,
                 EngineContext* context,
                 std::uint64_t epoch,
                 PyNodeOwnership node_ownership)
        : state(MakeState(node, context, epoch, node_ownership)),
          expected_type(std::move(expected_type_name)) {
    }

    PyNodeHandle(std::shared_ptr<PyNodeHandleState> handle_state,
                 std::string expected_type_name)
        : state(std::move(handle_state)),
          expected_type(std::move(expected_type_name)) {
    }

    Node* TryResolve() const {
        if (!state) {
            return nullptr;
        }
        auto* object = ObjectDB::GetInstance(state->id);
        auto* node = Object::PointerCastTo<Node>(object);
        if (node == nullptr || node->IsDeletedInUndo()) {
            return nullptr;
        }
        if (!expected_type.empty()) {
            const Type type = Type::get_by_name(expected_type);
            if (type.is_valid() && node->GetType() != type && !node->GetType().is_derived_from(type)) {
                return nullptr;
            }
        }
        return node;
    }

    Node* Resolve() const;

    template <typename T>
    T* ResolveAs() const {
        Node* node = Resolve();
        auto* typed = Object::PointerCastTo<T>(node);
        if (typed == nullptr) {
            throw py::type_error("Gobot node handle expected type '" + std::string(Type::get<T>().get_name().data()) +
                                 "' but resolved '" + std::string(node->GetClassStringName()) + "'");
        }
        return typed;
    }

    void RefreshSnapshot(Node* node) {
        if (state && node != nullptr) {
            state->name_snapshot = node->GetName();
        }
    }

    void TransferToTree(EngineContext* target_context = nullptr, std::uint64_t target_epoch = 0) {
        if (state) {
            state->ownership = PyNodeOwnership::TreeOwned;
            state->detached_owner.reset();
            if (target_context != nullptr) {
                state->context = target_context;
                state->scene_epoch = target_epoch;
            }
        }
    }

    void TransferToDetachedOwned(Node* node);

    void Invalidate() {
        if (state) {
            state->ownership = PyNodeOwnership::Borrowed;
            state->id = ObjectID();
            state->detached_owner.reset();
        }
    }
};

struct PyNode3DHandle : public PyNodeHandle {
    using PyNodeHandle::PyNodeHandle;
};

struct PyPhysicsCouplingHandle : public PyNodeHandle {
    using PyNodeHandle::PyNodeHandle;
};

struct PyPhysicsSettingsHandle : public PyNodeHandle {
    using PyNodeHandle::PyNodeHandle;
};

struct PyDeformableAttachment3DHandle : public PyNodeHandle {
    using PyNodeHandle::PyNodeHandle;
};

struct PyAttachmentPad3DHandle : public PyNode3DHandle {
    using PyNode3DHandle::PyNode3DHandle;
};

struct PyRobot3DHandle : public PyNode3DHandle {
    using PyNode3DHandle::PyNode3DHandle;
};

struct PyLink3DHandle : public PyNode3DHandle {
    using PyNode3DHandle::PyNode3DHandle;
};

struct PyRigidBody3DHandle : public PyLink3DHandle {
    using PyLink3DHandle::PyLink3DHandle;
};

struct PyJoint3DHandle : public PyNode3DHandle {
    using PyNode3DHandle::PyNode3DHandle;
};

struct PyCollisionShape3DHandle : public PyNode3DHandle {
    using PyNode3DHandle::PyNode3DHandle;
};

struct PyMeshInstance3DHandle : public PyNode3DHandle {
    using PyNode3DHandle::PyNode3DHandle;
};

struct PyCamera3DHandle : public PyNode3DHandle {
    using PyNode3DHandle::PyNode3DHandle;
};

struct PyTerrain3DHandle : public PyNode3DHandle {
    using PyNode3DHandle::PyNode3DHandle;
};

struct PySensor3DHandle : public PyNode3DHandle {
    using PyNode3DHandle::PyNode3DHandle;
};

struct PyIMUSensor3DHandle : public PySensor3DHandle {
    using PySensor3DHandle::PySensor3DHandle;
};

struct PyAngularMomentumSensor3DHandle : public PySensor3DHandle {
    using PySensor3DHandle::PySensor3DHandle;
};

struct PyContactSensor3DHandle : public PySensor3DHandle {
    using PySensor3DHandle::PySensor3DHandle;
};

struct PyRayCastSensor3DHandle : public PySensor3DHandle {
    using PySensor3DHandle::PySensor3DHandle;
};

struct PyTerrainHeightSensor3DHandle : public PyRayCastSensor3DHandle {
    using PyRayCastSensor3DHandle::PyRayCastSensor3DHandle;
};

struct PyHeightScanner3DHandle : public PyTerrainHeightSensor3DHandle {
    using PyTerrainHeightSensor3DHandle::PyTerrainHeightSensor3DHandle;
};

struct PyVelocityCommandDebug3DHandle : public PyNode3DHandle {
    using PyNode3DHandle::PyNode3DHandle;
};

struct PyDeformableBody3DHandle : public PyNode3DHandle {
    using PyNode3DHandle::PyNode3DHandle;
};

struct PyTactileSensor3DHandle : public PySensor3DHandle {
    using PySensor3DHandle::PySensor3DHandle;
};

struct PyTetrahedralMesh {
    Ref<TetrahedralMesh> resource{MakeRef<TetrahedralMesh>()};

    PyTetrahedralMesh() = default;
    explicit PyTetrahedralMesh(Ref<TetrahedralMesh> value)
        : resource(std::move(value)) {
    }
};

struct PySurfaceMesh {
    Ref<SurfaceMesh> resource{MakeRef<SurfaceMesh>()};

    PySurfaceMesh() = default;
    explicit PySurfaceMesh(Ref<SurfaceMesh> value)
        : resource(std::move(value)) {
    }
};

struct PyTactileSensorConfig {
    Ref<TactileSensorConfig> resource{MakeRef<TactileSensorConfig>()};

    PyTactileSensorConfig() = default;
    explicit PyTactileSensorConfig(Ref<TactileSensorConfig> value)
        : resource(std::move(value)) {
    }
};

std::uint64_t ActiveSceneEpoch();
void RegisterIndependentScenePath(ObjectID root_id, std::string scene_path);
void UnregisterIndependentScenePath(ObjectID root_id);
std::string FindScenePathForNode(const Node* node, const EngineContext* preferred_context = nullptr);

struct PyScene {
    Node* root{nullptr};
    ObjectID root_id{};
    std::uint64_t scene_epoch{0};
    std::string source_path;

    explicit PyScene(Node* root_node, std::string scene_source_path = {})
        : root(root_node),
          root_id(root_node != nullptr ? root_node->GetInstanceId() : ObjectID()),
          scene_epoch(ActiveSceneEpoch()),
          source_path(std::move(scene_source_path)) {
        if (root_id.IsValid() && !source_path.empty()) {
            RegisterIndependentScenePath(root_id, source_path);
        }
    }

    ~PyScene() {
        if (root_id.IsValid()) {
            UnregisterIndependentScenePath(root_id);
        }
        if (root != nullptr) {
            Object::Delete(root);
            root = nullptr;
        }
    }

    PyScene(const PyScene&) = delete;
    PyScene& operator=(const PyScene&) = delete;
};

bool IsSceneScriptRuntimeMutation();

struct PySceneTransaction {
    std::string name;
    EngineContext* context{nullptr};
    bool active{false};

    explicit PySceneTransaction(std::string transaction_name, EngineContext* target_context = nullptr)
        : name(std::move(transaction_name)),
          context(target_context) {
    }

    EngineContext& ResolveContext() const {
        if (context != nullptr) {
            if (!IsAppContextLive(context)) {
                throw std::runtime_error("Gobot app context for transaction '" + name +
                                         "' is no longer alive");
            }
            return *context;
        }
        return GetActiveAppContext();
    }

    PySceneTransaction& Enter() {
        if (IsSceneScriptRuntimeMutation() || !ResolveContext().BeginSceneTransaction(name)) {
            throw std::runtime_error("failed to begin Gobot scene transaction '" + name + "'");
        }
        active = true;
        return *this;
    }

    bool Exit(const py::object& exc_type, const py::object&, const py::object&) {
        if (!active) {
            return false;
        }

        active = false;
        if (context != nullptr && !IsAppContextLive(context)) {
            return false;
        }
        EngineContext& target = context != nullptr ? *context : GetActiveAppContext();
        if (exc_type.is_none()) {
            if (!target.CommitSceneTransaction()) {
                throw std::runtime_error("failed to commit Gobot scene transaction '" + name + "'");
            }
        } else {
            if (!target.CancelSceneTransaction()) {
                target.AbortSceneTransaction();
                throw std::runtime_error(
                        "failed to cancel Gobot scene transaction '" + name + "'; transaction aborted");
            }
        }
        return false;
    }
};

using PyAppContextClass = py::class_<EngineContext, std::shared_ptr<EngineContext>>;
using PyNodeClass = py::class_<PyNodeHandle>;
using PyNode3DClass = py::class_<PyNode3DHandle, PyNodeHandle>;
using PyPhysicsCouplingClass = py::class_<PyPhysicsCouplingHandle, PyNodeHandle>;
using PyPhysicsSettingsClass = py::class_<PyPhysicsSettingsHandle, PyNodeHandle>;
using PyDeformableAttachment3DClass =
        py::class_<PyDeformableAttachment3DHandle, PyNodeHandle>;
using PyAttachmentPad3DClass = py::class_<PyAttachmentPad3DHandle, PyNode3DHandle>;
using PyRobot3DClass = py::class_<PyRobot3DHandle, PyNode3DHandle>;
using PyLink3DClass = py::class_<PyLink3DHandle, PyNode3DHandle>;
using PyRigidBody3DClass = py::class_<PyRigidBody3DHandle, PyLink3DHandle>;
using PyJoint3DClass = py::class_<PyJoint3DHandle, PyNode3DHandle>;
using PyCollisionShape3DClass = py::class_<PyCollisionShape3DHandle, PyNode3DHandle>;
using PyMeshInstance3DClass = py::class_<PyMeshInstance3DHandle, PyNode3DHandle>;
using PyCamera3DClass = py::class_<PyCamera3DHandle, PyNode3DHandle>;
using PyTerrain3DClass = py::class_<PyTerrain3DHandle, PyNode3DHandle>;
using PySensor3DClass = py::class_<PySensor3DHandle, PyNode3DHandle>;
using PyIMUSensor3DClass = py::class_<PyIMUSensor3DHandle, PySensor3DHandle>;
using PyAngularMomentumSensor3DClass = py::class_<PyAngularMomentumSensor3DHandle, PySensor3DHandle>;
using PyContactSensor3DClass = py::class_<PyContactSensor3DHandle, PySensor3DHandle>;
using PyRayCastSensor3DClass = py::class_<PyRayCastSensor3DHandle, PySensor3DHandle>;
using PyTerrainHeightSensor3DClass = py::class_<PyTerrainHeightSensor3DHandle, PyRayCastSensor3DHandle>;
using PyHeightScanner3DClass = py::class_<PyHeightScanner3DHandle, PyTerrainHeightSensor3DHandle>;
using PyVelocityCommandDebug3DClass = py::class_<PyVelocityCommandDebug3DHandle, PyNode3DHandle>;
using PyDeformableBody3DClass = py::class_<PyDeformableBody3DHandle, PyNode3DHandle>;
using PyTactileSensor3DClass = py::class_<PyTactileSensor3DHandle, PySensor3DHandle>;
using PyTetrahedralMeshClass = py::class_<PyTetrahedralMesh>;
using PySurfaceMeshClass = py::class_<PySurfaceMesh>;
using PyTactileSensorConfigClass = py::class_<PyTactileSensorConfig>;

EngineContext& EnsureRuntimeContext();
EngineContext* ActiveSceneContext();
Node* ActiveSceneRoot();
std::uint64_t SceneEpochForContext(EngineContext* context);
Node* SceneRootForContext(EngineContext& context);
bool IsSceneScriptRuntimeMutation();
bool IsNodeInSubtree(const Node* root, const Node* node);
bool IsNodeAccessibleInActivePlayScript(const Node* node);
EngineContext* ResolveHandleContext(EngineContext* context);
EngineContext* ContextForNode(const Node* node);
void ExecuteSetNodeProperty(Node* node, const std::string& property_name, Variant value);
void ExecuteSetNode3DTransform(Node3D* node,
                               Affine3 transform,
                               bool global,
                               EngineContext* preferred_context = nullptr);

std::string ExpectedTypeForNode(Node* node);
PyNodeHandle MakeTypedNodeHandle(Node* node,
                                 PyNodeOwnership ownership = PyNodeOwnership::Borrowed,
                                 EngineContext* context = nullptr,
                                 std::uint64_t epoch = 0);
py::object MakeTypedNodeObject(Node* node,
                               PyNodeOwnership ownership = PyNodeOwnership::Borrowed,
                               EngineContext* context = nullptr,
                               std::uint64_t epoch = 0);
PyCollisionShape3DHandle MakeCollisionShape3DHandle(CollisionShape3D* node,
                                                    PyNodeOwnership ownership = PyNodeOwnership::Borrowed,
                                                    EngineContext* context = nullptr,
                                                    std::uint64_t epoch = 0);
PyRigidBody3DHandle MakeRigidBody3DHandle(
        RigidBody3D* node,
        PyNodeOwnership ownership = PyNodeOwnership::Borrowed,
        EngineContext* context = nullptr,
        std::uint64_t epoch = 0);
PyMeshInstance3DHandle MakeMeshInstance3DHandle(MeshInstance3D* node,
                                                PyNodeOwnership ownership = PyNodeOwnership::Borrowed,
                                                EngineContext* context = nullptr,
                                                std::uint64_t epoch = 0);
PyCamera3DHandle MakeCamera3DHandle(Camera3D* node,
                                    PyNodeOwnership ownership = PyNodeOwnership::Borrowed,
                                    EngineContext* context = nullptr,
                                    std::uint64_t epoch = 0);

template <typename Func>
void ExecuteSceneMutation(const std::string&, Func&& func) {
    std::unique_ptr<SceneCommand> command = std::forward<Func>(func)();
    if (!GetActiveAppContext().ExecuteSceneCommand(std::move(command))) {
        throw std::runtime_error("failed to execute Gobot scene command");
    }
}

Robot3D* CreateTestRobotScene();
Node* CreateNode(const std::string& type_name, const std::string& name);
CollisionShape3D* CreateBoxCollision(const std::string& name,
                                      const Vector3& size,
                                      const Vector3& position = Vector3::Zero());
MeshInstance3D* CreateBoxVisual(const std::string& name,
                                const Vector3& size,
                                const Vector3& position = Vector3::Zero());
CollisionShape3D* CreateCylinderCollision(const std::string& name,
                                           RealType radius,
                                           RealType height,
                                           const Vector3& position = Vector3::Zero());
MeshInstance3D* CreateCylinderVisual(const std::string& name,
                                     RealType radius,
                                     RealType height,
                                     const Vector3& position = Vector3::Zero(),
                                     bool z_up = true);
CollisionShape3D* CreateSphereCollision(const std::string& name,
                                         RealType radius,
                                         const Vector3& position = Vector3::Zero());
MeshInstance3D* CreateSphereVisual(const std::string& name,
                                   RealType radius,
                                   const Vector3& position = Vector3::Zero());
CollisionShape3D* CreatePlaneCollision(const std::string& name,
                                        const Vector3& position = Vector3::Zero());
MeshInstance3D* CreatePlaneVisual(const std::string& name,
                                  const Vector2& size,
                                  const Vector3& position = Vector3::Zero());
Node* LoadSceneRoot(const std::string& scene_path);
bool SaveSceneRoot(Node* root,
                   const std::string& path,
                   bool flatten = false,
                   std::string* out_error = nullptr);
Ref<PythonScript> LoadPythonScriptResource(const std::string& script_path);
void ImportMJCFScene(const std::string& xml_path,
                     const std::string& scene_path,
                     const std::optional<std::string>& name,
                     const std::optional<std::string>& script_path,
                     bool import_physics_settings = false);
PhysicsBackendType ParseBackend(const std::string& backend);
std::vector<double> PythonToFixedDoubleArray(const py::handle& object,
                                             py::ssize_t expected_size,
                                             const std::string& description);

std::string NodeTypeName(const PyNodeHandle& handle);
py::list GetNodeChildren(PyNodeHandle& handle);
py::object GetNodeChild(PyNodeHandle& handle, int index);
py::object FindNode(PyNodeHandle& handle, const std::string& path);
py::object NodeGetProperty(const PyNodeHandle& handle, const std::string& name);
void NodeSetProperty(PyNodeHandle& handle, const std::string& name, const py::handle& value);
py::object NodeAddChild(PyNodeHandle& handle, PyNodeHandle& child_handle, bool force_readable_name);
py::object NodeAddSceneInstance(PyNodeHandle& handle,
                                const std::string& scene_path,
                                bool force_readable_name);
py::object NodeRemoveChild(PyNodeHandle& handle, PyNodeHandle& child_handle, bool delete_child);
void NodeReparent(PyNodeHandle& handle, PyNodeHandle& parent_handle);
bool NodeIsSceneInstance(const PyNodeHandle& handle);
std::string NodeGetSceneInstancePath(const PyNodeHandle& handle);
bool NodeIsInherited(const PyNodeHandle& handle);
bool NodeIsLocalChild(const PyNodeHandle& handle);
py::list NodeGetUnresolvedAttachments(const PyNodeHandle& handle);
void NodeDeleteUnresolvedAttachment(PyNodeHandle& handle, std::uint64_t attachment_id);
void NodeFlattenSceneInstance(PyNodeHandle& handle);
py::dict NodeInspectOverrideRepair(const PyNodeHandle& handle);
py::dict NodeApplySafeOverrideRepairs(PyNodeHandle& handle);
void NodeRebindPropertyOverride(PyNodeHandle& handle,
                                const std::string& old_target,
                                const std::string& old_property,
                                const std::string& new_target,
                                const std::string& new_property);
void NodeDeletePropertyOverride(PyNodeHandle& handle,
                                const std::string& target,
                                const std::string& property);
py::object NodeReattachUnresolvedAttachment(PyNodeHandle& handle,
                                            std::uint64_t attachment_id,
                                            const std::string& parent_subpath,
                                            const std::string& name);
py::object NodeGetParent(PyNodeHandle& handle);
py::list NodeGetPropertyNames(const PyNodeHandle& handle);
void NodeAddToGroup(PyNodeHandle& handle, const py::str& group, bool persistent);
bool NodeRemoveFromGroup(PyNodeHandle& handle, const py::str& group);
bool NodeIsInGroup(const PyNodeHandle& handle, const py::str& group);
std::vector<std::string> NodeGetGroups(const PyNodeHandle& handle);
std::vector<std::string> NodeGetPersistentGroups(const PyNodeHandle& handle);
py::list NodeFindNodesInGroup(const PyNodeHandle& handle, const py::str& group);
py::list NodeFindNodesByType(const PyNodeHandle& handle, const py::str& type_name, bool include_derived);
std::string NodeGetName(const PyNodeHandle& handle);
void NodeSetName(PyNodeHandle& handle, const std::string& name);
std::string NodeGetPath(const PyNodeHandle& handle);
std::uint64_t NodeGetId(const PyNodeHandle& handle);
bool NodeIsValid(const PyNodeHandle& handle);
py::dict NodeToDict(const PyNodeHandle& handle);
py::dict ResourceToPythonDict(const Ref<Resource>& resource);
Ref<PhysicsMaterial3D> PhysicsMaterialFromPython(const py::handle& value);
Ref<JointActuatorConfig> JointActuatorConfigFromPython(const py::handle& value);
Ref<SensorNoiseModel> SensorNoiseModelFromPython(const py::handle& value);
JointControllerGains JointControllerGainsFromPython(const py::handle& value);
JointControllerCommand JointControllerCommandFromPython(const py::handle& value);
py::dict TransformToPythonDict(const Affine3& transform);

Quaternion PythonToQuaternionWxyz(const py::handle& object);
Vector2 PythonToVector2(const py::handle& object);
Color PythonToColor4(const py::handle& object);
py::tuple ColorToPython(const Color& color);
std::vector<Vector3> PythonToVector3List(const py::handle& object);
py::list Vector3ListToPython(const std::vector<Vector3>& values);
std::vector<DebugArrow> PythonToDebugArrows(const py::handle& object);
Affine3 PythonToTransformWxyz(const py::handle& position, const py::handle& orientation);
py::array_t<std::uint8_t> CaptureRgb(const py::handle& root_handle,
                                     int width,
                                     int height,
                                     const py::handle& eye,
                                     const py::handle& target,
                                     const py::handle& up,
                                     RealType fov_y,
                                     RealType z_near,
                                     RealType z_far,
                                     const py::handle& debug_arrows);

py::dict RuntimeStateToPythonDict(
        const PhysicsSceneState& state,
        const PhysicsSceneSnapshot* snapshot = nullptr,
        const py::object& array_owner = py::none());
const PhysicsLinkState* FindLinkState(const PhysicsRobotState& robot, const std::string& link_name);
const PhysicsJointState* FindJointState(const PhysicsRobotState& robot, const std::string& joint_name);
const PhysicsSensorState* FindSensorState(const PhysicsRobotState& robot, const std::string& sensor_name);
SimulationScene* RuntimeSceneForRobotHandle(const PyRobot3DHandle& handle);
SimulationScene* RuntimeSceneForNodeHandle(const PyNodeHandle& handle);
Ref<PhysicsWorld> RuntimeWorldForNodeHandle(const PyNodeHandle& handle);
Node* RuntimeRigidSystemForNodeHandle(const PyNodeHandle& handle);
const PhysicsRobotState& RequiredRobotStateForNodeHandle(const PyNodeHandle& handle);
const PhysicsRobotSnapshot& RequiredRobotSnapshotForHandle(const PyRobot3DHandle& handle);
const PhysicsRobotState& RequiredRobotStateForHandle(const PyRobot3DHandle& handle);
const PhysicsSceneState& RequiredSceneStateForHandle(const PyRobot3DHandle& handle);
py::dict RobotSnapshotToPythonDict(const PhysicsRobotSnapshot& robot);
py::dict RobotStateToPythonDict(const PhysicsRobotState& robot, const PhysicsSceneState* scene_state = nullptr);
py::dict JointStateToPythonDict(const PhysicsJointState& joint);
py::dict LinkStateToPythonDict(const PhysicsLinkState& link);
py::dict SensorStateToPythonDict(const PhysicsSensorState& sensor);
py::dict DynamicAttachmentStateToPythonDict(const DynamicAttachmentState& attachment);
py::dict DynamicAttachmentHandleToPythonDict(DynamicAttachmentHandle handle);
DynamicAttachmentHandle DynamicAttachmentHandleFromPython(const py::handle& value);
DynamicAttachmentCompliance DynamicAttachmentComplianceFromPython(const py::handle& value);
DynamicAttachmentSpec DynamicAttachmentSpecFromPython(const py::handle& value);
AttachmentPadContactOptions AttachmentPadContactOptionsFromPython(const py::handle& value);
py::dict AttachmentPadEngagementResultToPythonDict(const AttachmentPadEngagementResult& result);
py::dict AttachmentPadWrenchToPythonDict(const AttachmentPadWrench& wrench);
py::dict AttachmentPadOverloadStateToPythonDict(const AttachmentPadOverloadState& overload);
py::dict AttachmentPadStateToPythonDict(const AttachmentPadState& state);
py::dict BatchRobotStateToPythonDict(SimulationServer& simulation,
                                     const std::string& robot_name,
                                     const std::string& base_link,
                                     const std::vector<std::string>& joint_names,
                                     const std::vector<std::string>& link_names,
                                     const std::vector<std::string>& sensor_names);
py::dict RobotBatchStepResultToPythonDict(PhysicsRobotBatchStepResult result);

void RegisterManualCommonBindings(py::module_& module);
void RegisterManualAppContextBindings(py::module_& module);
void RegisterManualAppContextBatchBindings(PyAppContextClass& app_context_class);
void RegisterManualExternalSimulationBindings(PyAppContextClass& app_context_class);
std::optional<std::vector<SimulationContact>> DecodePythonContactSnapshot(
        const py::object& value,
        const std::vector<std::size_t>& environments);
void RegisterManualLocomotionBatchBindings(py::module_& module, PyAppContextClass& app_context_class);
void RegisterManualNodeBindings(PyNodeClass& node_class, PyNode3DClass& node3d_class);
void RegisterManualRobotBindings(PyRobot3DClass& robot3d_class,
                                 PyLink3DClass& link3d_class,
                                 PyJoint3DClass& joint3d_class,
                                 PyCollisionShape3DClass& collision_shape_class);
void RegisterManualTerrainSensorBindings(PyTerrain3DClass& terrain3d_class,
                                         PySensor3DClass& sensor3d_class,
                                         PyIMUSensor3DClass& imu_sensor3d_class,
                                         PyAngularMomentumSensor3DClass& angular_momentum_sensor3d_class,
                                         PyContactSensor3DClass& contact_sensor3d_class,
                                         PyRayCastSensor3DClass& raycast_sensor3d_class,
                                         PyTerrainHeightSensor3DClass& terrain_height_sensor3d_class,
                                         PyHeightScanner3DClass& height_scanner3d_class,
                                         PyMeshInstance3DClass& mesh_instance_class);
void RegisterManualAttachmentPadBindings(PyAttachmentPad3DClass& attachment_pad3d_class);
void RegisterManualIpcSceneBindings(
        PyTetrahedralMeshClass& tetrahedral_mesh_class,
        PySurfaceMeshClass& surface_mesh_class,
        PyTactileSensorConfigClass& tactile_config_class,
        PyPhysicsCouplingClass& physics_coupling_class,
        PyPhysicsSettingsClass& physics_settings_class,
        PyDeformableAttachment3DClass& deformable_attachment_class,
        PyDeformableBody3DClass& deformable_body_class,
        PyTactileSensor3DClass& tactile_sensor_class);
void RegisterManualIpcSolverBindings(py::module_& module);
void RegisterManualTactileBindings(py::module_& module);
void RegisterManualModuleFunctions(py::module_& module);
void RegisterManualCameraBindings(PyCamera3DClass& camera3d_class);
py::dict CameraIntrinsicsToPythonDict(const CameraIntrinsics& intrinsics);
py::dict CameraExtrinsicsToPythonDict(const CameraExtrinsics& extrinsics);
py::dict CapturedCameraPoseToPythonDict(const CapturedCameraPose& pose);

} // namespace gobot::python
