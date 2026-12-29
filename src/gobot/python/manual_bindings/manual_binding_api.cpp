#include "manual_bindings_internal.hpp"

namespace gobot::python {

void RegisterSimulationSessionBindings(py::module_& module);
void RegisterSimulationWorkerBindings(py::module_& module);
void RegisterSceneBundleRuntimeBindings(py::module_& module);

void RegisterManualApis(py::module_& module) {
    RegisterManualCommonBindings(module);
    RegisterSimulationSessionBindings(module);
    RegisterSimulationWorkerBindings(module);
    RegisterSceneBundleRuntimeBindings(module);

    auto node_class = py::class_<PyNodeHandle>(module, "Node");
    auto node3d_class = py::class_<PyNode3DHandle, PyNodeHandle>(module, "Node3D");
    auto physics_coupling_class =
            py::class_<PyPhysicsCouplingHandle, PyNodeHandle>(module, "PhysicsCoupling");
    auto physics_settings_class =
            py::class_<PyPhysicsSettingsHandle, PyNodeHandle>(module, "PhysicsSettings");
    auto deformable_attachment_class =
            py::class_<PyDeformableAttachment3DHandle, PyNodeHandle>(
                    module, "DeformableAttachment3D");
    auto attachment_pad3d_class =
            py::class_<PyAttachmentPad3DHandle, PyNode3DHandle>(module, "AttachmentPad3D");
    auto robot3d_class = py::class_<PyRobot3DHandle, PyNode3DHandle>(module, "Robot3D");
    auto link3d_class = py::class_<PyLink3DHandle, PyNode3DHandle>(module, "Link3D");
    auto rigid_body3d_class =
            py::class_<PyRigidBody3DHandle, PyLink3DHandle>(module, "RigidBody3D");
    auto joint3d_class = py::class_<PyJoint3DHandle, PyNode3DHandle>(module, "Joint3D");
    auto collision_shape_class =
            py::class_<PyCollisionShape3DHandle, PyNode3DHandle>(module, "CollisionShape3D");
    auto mesh_instance_class =
            py::class_<PyMeshInstance3DHandle, PyNode3DHandle>(module, "MeshInstance3D");
    auto camera3d_class =
            py::class_<PyCamera3DHandle, PyNode3DHandle>(module, "Camera3D");
    auto terrain3d_class = py::class_<PyTerrain3DHandle, PyNode3DHandle>(module, "Terrain3D");
    auto sensor3d_class = py::class_<PySensor3DHandle, PyNode3DHandle>(module, "Sensor3D");
    auto imu_sensor3d_class = py::class_<PyIMUSensor3DHandle, PySensor3DHandle>(module, "IMUSensor3D");
    auto angular_momentum_sensor3d_class =
            py::class_<PyAngularMomentumSensor3DHandle, PySensor3DHandle>(module, "AngularMomentumSensor3D");
    auto contact_sensor3d_class =
            py::class_<PyContactSensor3DHandle, PySensor3DHandle>(module, "ContactSensor3D");
    auto raycast_sensor3d_class =
            py::class_<PyRayCastSensor3DHandle, PySensor3DHandle>(module, "RayCastSensor3D");
    auto terrain_height_sensor3d_class =
            py::class_<PyTerrainHeightSensor3DHandle, PyRayCastSensor3DHandle>(module, "TerrainHeightSensor3D");
    auto height_scanner3d_class =
            py::class_<PyHeightScanner3DHandle, PyTerrainHeightSensor3DHandle>(module, "HeightScanner3D");
    auto velocity_command_debug3d_class =
            py::class_<PyVelocityCommandDebug3DHandle, PyNode3DHandle>(module, "VelocityCommandDebug3D");
    auto deformable_body3d_class =
            py::class_<PyDeformableBody3DHandle, PyNode3DHandle>(module, "DeformableBody3D");
    auto tactile_sensor3d_class =
            py::class_<PyTactileSensor3DHandle, PySensor3DHandle>(module, "TactileSensor3D");
    auto tetrahedral_mesh_class = py::class_<PyTetrahedralMesh>(module, "TetrahedralMesh");
    auto surface_mesh_class = py::class_<PySurfaceMesh>(module, "SurfaceMesh");
    auto tactile_sensor_config_class =
            py::class_<PyTactileSensorConfig>(module, "TactileSensorConfig");

    py::implicitly_convertible<PyRobot3DHandle, PyNodeHandle>();
    py::implicitly_convertible<PyPhysicsCouplingHandle, PyNodeHandle>();
    py::implicitly_convertible<PyPhysicsSettingsHandle, PyNodeHandle>();
    py::implicitly_convertible<PyDeformableAttachment3DHandle, PyNodeHandle>();
    py::implicitly_convertible<PyAttachmentPad3DHandle, PyNodeHandle>();
    py::implicitly_convertible<PyLink3DHandle, PyNodeHandle>();
    py::implicitly_convertible<PyRigidBody3DHandle, PyNodeHandle>();
    py::implicitly_convertible<PyJoint3DHandle, PyNodeHandle>();
    py::implicitly_convertible<PyCollisionShape3DHandle, PyNodeHandle>();
    py::implicitly_convertible<PyMeshInstance3DHandle, PyNodeHandle>();
    py::implicitly_convertible<PyCamera3DHandle, PyNodeHandle>();
    py::implicitly_convertible<PySensor3DHandle, PyNodeHandle>();
    py::implicitly_convertible<PyIMUSensor3DHandle, PyNodeHandle>();
    py::implicitly_convertible<PyAngularMomentumSensor3DHandle, PyNodeHandle>();
    py::implicitly_convertible<PyContactSensor3DHandle, PyNodeHandle>();
    py::implicitly_convertible<PyRayCastSensor3DHandle, PyNodeHandle>();
    py::implicitly_convertible<PyTerrainHeightSensor3DHandle, PyNodeHandle>();
    py::implicitly_convertible<PyHeightScanner3DHandle, PyNodeHandle>();
    py::implicitly_convertible<PyVelocityCommandDebug3DHandle, PyNodeHandle>();
    py::implicitly_convertible<PyDeformableBody3DHandle, PyNodeHandle>();
    py::implicitly_convertible<PyTactileSensor3DHandle, PyNodeHandle>();

    GOB_UNUSED(velocity_command_debug3d_class);
    GOB_UNUSED(rigid_body3d_class);

    RegisterManualAppContextBindings(module);
    RegisterManualNodeBindings(node_class, node3d_class);
    RegisterManualRobotBindings(robot3d_class, link3d_class, joint3d_class, collision_shape_class);
    RegisterManualTerrainSensorBindings(terrain3d_class,
                                        sensor3d_class,
                                        imu_sensor3d_class,
                                        angular_momentum_sensor3d_class,
                                        contact_sensor3d_class,
                                        raycast_sensor3d_class,
                                        terrain_height_sensor3d_class,
                                        height_scanner3d_class,
                                        mesh_instance_class);
    RegisterManualAttachmentPadBindings(attachment_pad3d_class);
    RegisterManualIpcSceneBindings(tetrahedral_mesh_class,
                                   surface_mesh_class,
                                   tactile_sensor_config_class,
                                   physics_coupling_class,
                                   physics_settings_class,
                                   deformable_attachment_class,
                                   deformable_body3d_class,
                                   tactile_sensor3d_class);
    RegisterManualIpcSolverBindings(module);
    RegisterManualTactileBindings(module);
    RegisterManualCameraBindings(camera3d_class);
    RegisterManualModuleFunctions(module);
}

} // namespace gobot::python
