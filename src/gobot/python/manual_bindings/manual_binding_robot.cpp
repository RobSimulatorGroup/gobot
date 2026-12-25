#include "manual_bindings_internal.hpp"

namespace gobot::python {
namespace {

const std::string& RuntimeRobotNameForHandle(const PyNodeHandle& handle) {
    return RuntimeRigidSystemForNodeHandle(handle)->GetName();
}

const PhysicsLinkState& RequiredLinkStateForHandle(const PyLink3DHandle& handle) {
    const Link3D* link = handle.ResolveAs<Link3D>();
    const PhysicsRobotState& robot = RequiredRobotStateForNodeHandle(handle);
    const PhysicsLinkState* link_state = FindLinkState(robot, link->GetName());
    if (link_state == nullptr) {
        throw std::runtime_error("Gobot runtime state robot '" + robot.name +
                                 "' has no link '" + link->GetName() + "'");
    }
    return *link_state;
}

const PhysicsJointState& RequiredJointStateForHandle(const PyJoint3DHandle& handle) {
    const Joint3D* joint = handle.ResolveAs<Joint3D>();
    const PhysicsRobotState& robot = RequiredRobotStateForNodeHandle(handle);
    const PhysicsJointState* joint_state = FindJointState(robot, joint->GetName());
    if (joint_state == nullptr) {
        throw std::runtime_error("Gobot runtime state robot '" + robot.name +
                                 "' has no joint '" + joint->GetName() + "'");
    }
    return *joint_state;
}

Variant MakeRealVectorPropertyVariant(const Joint3D* joint,
                                      const std::string& property_name,
                                      const std::vector<RealType>& values) {
    // Obtain the reflected std::vector<RealType> Variant from libgobot.so so its RTTR
    // type identity and policy stay in libgobot's visibility domain across _core.so.
    Variant container = joint->Get(property_name);
    if (container.is_valid() && container.get_type().is_sequential_container()) {
        container.get_value<std::vector<RealType>>() = values;
        return container;
    }
    return Variant(values);
}

} // namespace

void RegisterManualRobotBindings(PyRobot3DClass& robot3d_class,
                                 PyLink3DClass& link3d_class,
                                 PyJoint3DClass& joint3d_class,
                                 PyCollisionShape3DClass& collision_shape_class) {
    robot3d_class
            .def_property("collision_exclusions",
                          [](const PyRobot3DHandle& handle) {
                              return handle.ResolveAs<Robot3D>()->GetCollisionExclusions();
                          },
                          [](PyRobot3DHandle& handle, const std::vector<std::array<std::string, 2>>& pairs) {
                              ExecuteSetNodeProperty(handle.ResolveAs<Robot3D>(), "collision_exclusions", Variant(pairs));
                          })
            .def_property("source_path",
                          [](const PyRobot3DHandle& handle) {
                              return handle.ResolveAs<Robot3D>()->GetSourcePath();
                          },
                          [](PyRobot3DHandle& handle, const std::string& source_path) {
                              Robot3D* robot = handle.ResolveAs<Robot3D>();
                              ExecuteSetNodeProperty(robot, "source_path", Variant(source_path));
                          })
            .def_property("mode",
                          [](const PyRobot3DHandle& handle) {
                              return handle.ResolveAs<Robot3D>()->GetMode();
                          },
                          [](PyRobot3DHandle& handle, RobotMode mode) {
                              Robot3D* robot = handle.ResolveAs<Robot3D>();
                              ExecuteSetNodeProperty(robot, "mode", Variant(mode));
                          });

    link3d_class
            .def_property("has_inertial",
                          [](const PyLink3DHandle& handle) {
                              return handle.ResolveAs<Link3D>()->HasInertial();
                          },
                          [](PyLink3DHandle& handle, bool has_inertial) {
                              Link3D* link = handle.ResolveAs<Link3D>();
                              ExecuteSetNodeProperty(link, "has_inertial", Variant(has_inertial));
                          })
            .def_property("mass",
                          [](const PyLink3DHandle& handle) {
                              return handle.ResolveAs<Link3D>()->GetMass();
                          },
                          [](PyLink3DHandle& handle, RealType mass) {
                              Link3D* link = handle.ResolveAs<Link3D>();
                              ExecuteSetNodeProperty(link, "mass", Variant(mass));
                          })
            .def_property("center_of_mass",
                          [](const PyLink3DHandle& handle) {
                              return Vector3ToPython(handle.ResolveAs<Link3D>()->GetCenterOfMass());
                          },
                          [](PyLink3DHandle& handle, const py::handle& value) {
                              Link3D* link = handle.ResolveAs<Link3D>();
                              ExecuteSetNodeProperty(link, "center_of_mass", Variant(PythonToVector3(value)));
                          })
            .def_property("inertia_orientation",
                          [](const PyLink3DHandle& handle) {
                              return QuaternionWxyzToPython(handle.ResolveAs<Link3D>()->GetInertiaOrientation());
                          },
                          [](PyLink3DHandle& handle, const py::handle& value) {
                              Link3D* link = handle.ResolveAs<Link3D>();
                              ExecuteSetNodeProperty(link, "inertia_orientation", Variant(PythonToQuaternionWxyz(value)));
                          })
            .def_property("inertia_diagonal",
                          [](const PyLink3DHandle& handle) {
                              return Vector3ToPython(handle.ResolveAs<Link3D>()->GetInertiaDiagonal());
                          },
                          [](PyLink3DHandle& handle, const py::handle& value) {
                              Link3D* link = handle.ResolveAs<Link3D>();
                              ExecuteSetNodeProperty(link, "inertia_diagonal", Variant(PythonToVector3(value)));
                          })
            .def_property("inertia_off_diagonal",
                          [](const PyLink3DHandle& handle) {
                              return Vector3ToPython(handle.ResolveAs<Link3D>()->GetInertiaOffDiagonal());
                          },
                          [](PyLink3DHandle& handle, const py::handle& value) {
                              Link3D* link = handle.ResolveAs<Link3D>();
                              ExecuteSetNodeProperty(link, "inertia_off_diagonal", Variant(PythonToVector3(value)));
                          })
            .def_property("gravity_compensation",
                          [](const PyLink3DHandle& handle) {
                              return handle.ResolveAs<Link3D>()->GetGravityCompensation();
                          },
                          [](PyLink3DHandle& handle, RealType gravity_compensation) {
                              Link3D* link = handle.ResolveAs<Link3D>();
                              ExecuteSetNodeProperty(link, "gravity_compensation", Variant(gravity_compensation));
                          })
            .def_property("initial_linear_velocity",
                          [](const PyLink3DHandle& handle) {
                              return Vector3ToPython(handle.ResolveAs<Link3D>()->GetInitialLinearVelocity());
                          },
                          [](PyLink3DHandle& handle, const py::handle& value) {
                              Link3D* link = handle.ResolveAs<Link3D>();
                              ExecuteSetNodeProperty(link, "initial_linear_velocity", Variant(PythonToVector3(value)));
                          })
            .def_property("initial_angular_velocity",
                          [](const PyLink3DHandle& handle) {
                              return Vector3ToPython(handle.ResolveAs<Link3D>()->GetInitialAngularVelocity());
                          },
                          [](PyLink3DHandle& handle, const py::handle& value) {
                              Link3D* link = handle.ResolveAs<Link3D>();
                              ExecuteSetNodeProperty(link, "initial_angular_velocity", Variant(PythonToVector3(value)));
                          })
            .def_property("role",
                          [](const PyLink3DHandle& handle) {
                              return handle.ResolveAs<Link3D>()->GetRole();
                          },
                          [](PyLink3DHandle& handle, LinkRole role) {
                              Link3D* link = handle.ResolveAs<Link3D>();
                              ExecuteSetNodeProperty(link, "role", Variant(role));
                          })
            .def("reset_runtime_state",
                 [](PyLink3DHandle& handle,
                    const py::object& position,
                    const py::object& orientation,
                    const py::object& linear_velocity,
                    const py::object& angular_velocity) {
                     Link3D* link = handle.ResolveAs<Link3D>();
                     SimulationScene* runtime_scene = RuntimeSceneForNodeHandle(handle);
                     if (!runtime_scene->ResetLinkState(RuntimeRobotNameForHandle(handle),
                                                        link->GetName(),
                                                        PythonToVector3(position),
                                                        PythonToQuaternionWxyz(orientation),
                                                        PythonToVector3(linear_velocity),
                                                        PythonToVector3(angular_velocity))) {
                         throw std::runtime_error(runtime_scene->GetLastError());
                     }
                 },
                 py::arg("position"),
                 py::arg("orientation") = py::make_tuple(1.0, 0.0, 0.0, 0.0),
                 py::arg("linear_velocity") = py::make_tuple(0.0, 0.0, 0.0),
                 py::arg("angular_velocity") = py::make_tuple(0.0, 0.0, 0.0))
            .def("get_runtime_state",
                 [](const PyLink3DHandle& handle) {
                     RuntimeSceneForNodeHandle(handle);
                     return LinkStateToPythonDict(RequiredLinkStateForHandle(handle));
                 })
            .def("set_external_force",
                 [](PyLink3DHandle& handle,
                    const py::handle& point,
                    const py::handle& force) {
                     Link3D* link = handle.ResolveAs<Link3D>();
                     SimulationScene* runtime_scene = RuntimeSceneForNodeHandle(handle);
                     if (!runtime_scene->SetLinkExternalForce(
                                 RuntimeRobotNameForHandle(handle),
                                 link->GetName(),
                                 PythonToVector3(point),
                                 PythonToVector3(force))) {
                         throw std::runtime_error(runtime_scene->GetLastError());
                     }
                 },
                 py::arg("point"),
                 py::arg("force"))
            .def("clear_external_force",
                 [](PyLink3DHandle& handle) {
                     Link3D* link = handle.ResolveAs<Link3D>();
                     SimulationScene* runtime_scene = RuntimeSceneForNodeHandle(handle);
                     const Vector3 point =
                             RequiredLinkStateForHandle(handle).global_transform.translation();
                     if (!runtime_scene->SetLinkExternalForce(
                                 RuntimeRobotNameForHandle(handle),
                                 link->GetName(),
                                 point,
                                 Vector3::Zero())) {
                         throw std::runtime_error(runtime_scene->GetLastError());
                     }
                 });

    joint3d_class
            .def_property("joint_type",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetJointType();
                          },
                          [](PyJoint3DHandle& handle, JointType joint_type) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "joint_type", Variant(joint_type));
                          })
            .def_property("parent_link",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetParentLink();
                          },
                          [](PyJoint3DHandle& handle, const std::string& parent_link) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "parent_link", Variant(parent_link));
                          })
            .def_property("child_link",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetChildLink();
                          },
                          [](PyJoint3DHandle& handle, const std::string& child_link) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "child_link", Variant(child_link));
                          })
            .def_property("axis",
                          [](const PyJoint3DHandle& handle) {
                              return Vector3ToPython(handle.ResolveAs<Joint3D>()->GetAxis());
                          },
                          [](PyJoint3DHandle& handle, const py::handle& value) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "axis", Variant(PythonToVector3(value)));
                          })
            .def_property("lower_limit",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetLowerLimit();
                          },
                          [](PyJoint3DHandle& handle, RealType lower_limit) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "lower_limit", Variant(lower_limit));
                          })
            .def_property("upper_limit",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetUpperLimit();
                          },
                          [](PyJoint3DHandle& handle, RealType upper_limit) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "upper_limit", Variant(upper_limit));
                          })
            .def_property("effort_limit",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetEffortLimit();
                          },
                          [](PyJoint3DHandle& handle, RealType effort_limit) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "effort_limit", Variant(effort_limit));
                          })
            .def_property("velocity_limit",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetVelocityLimit();
                          },
                          [](PyJoint3DHandle& handle, RealType velocity_limit) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "velocity_limit", Variant(velocity_limit));
                          })
            .def_property("damping",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetDamping();
                          },
                          [](PyJoint3DHandle& handle, RealType damping) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "damping", Variant(damping));
                          })
            .def_property("armature",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetArmature();
                          },
                          [](PyJoint3DHandle& handle, RealType armature) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "armature", Variant(armature));
                          })
            .def_property("friction_loss",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetFrictionLoss();
                          },
                          [](PyJoint3DHandle& handle, RealType friction_loss) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "friction_loss", Variant(friction_loss));
                          })
            .def_property("actuator_config",
                          [](const PyJoint3DHandle& handle) -> py::object {
                              const Ref<JointActuatorConfig>& config =
                                      handle.ResolveAs<Joint3D>()->GetActuatorConfig();
                              if (!config.IsValid()) {
                                  return py::none();
                              }
                              return ResourceToPythonDict(config);
                          },
                          [](PyJoint3DHandle& handle, const py::handle& value) {
                              ExecuteSetNodeProperty(
                                      handle.ResolveAs<Joint3D>(),
                                      "actuator_config",
                                      Variant(JointActuatorConfigFromPython(value)));
                          })
            .def_property("affine_actuator_enabled",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->IsAffineActuatorEnabled();
                          },
                          [](PyJoint3DHandle& handle, bool enabled) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "affine_actuator_enabled", Variant(enabled));
                          })
            .def_property("affine_actuator_control_gain",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetAffineActuatorControlGain();
                          },
                          [](PyJoint3DHandle& handle, RealType gain) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "affine_actuator_control_gain", Variant(gain));
                          })
            .def_property("affine_actuator_force_offset",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetAffineActuatorForceOffset();
                          },
                          [](PyJoint3DHandle& handle, RealType offset) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "affine_actuator_force_offset", Variant(offset));
                          })
            .def_property("affine_actuator_position_gain",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetAffineActuatorPositionGain();
                          },
                          [](PyJoint3DHandle& handle, RealType gain) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "affine_actuator_position_gain", Variant(gain));
                          })
            .def_property("affine_actuator_velocity_gain",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetAffineActuatorVelocityGain();
                          },
                          [](PyJoint3DHandle& handle, RealType gain) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "affine_actuator_velocity_gain", Variant(gain));
                          })
            .def_property("affine_actuator_inherit_range",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetAffineActuatorInheritRange();
                          },
                          [](PyJoint3DHandle& handle, RealType inherit_range) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "affine_actuator_inherit_range", Variant(inherit_range));
                          })
            .def_property("joint_position",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetJointPosition();
                          },
                          [](PyJoint3DHandle& handle, RealType joint_position) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "joint_position", Variant(joint_position));
                          })
            .def_property("initial_position",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetInitialPosition();
                          },
                          [](PyJoint3DHandle& handle, RealType initial_position) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "initial_position", Variant(initial_position));
                          })
            .def_property("initial_velocity",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetInitialVelocity();
                          },
                          [](PyJoint3DHandle& handle, RealType initial_velocity) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "initial_velocity", Variant(initial_velocity));
                          })
            .def_property("joint_reference_position",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetJointReferencePosition();
                          },
                          [](PyJoint3DHandle& handle, RealType joint_reference_position) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(
                                      joint, "joint_reference_position", Variant(joint_reference_position));
                          })
            .def_property("mimic_joint",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetMimicJoint();
                          },
                          [](PyJoint3DHandle& handle, const std::string& mimic_joint) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "mimic_joint", Variant(mimic_joint));
                          })
            .def_property("mimic_multiplier",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetMimicMultiplier();
                          },
                          [](PyJoint3DHandle& handle, RealType mimic_multiplier) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "mimic_multiplier", Variant(mimic_multiplier));
                          })
            .def_property("mimic_offset",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetMimicOffset();
                          },
                          [](PyJoint3DHandle& handle, RealType mimic_offset) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "mimic_offset", Variant(mimic_offset));
                          })
            .def_property("mimic_stiffness",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetMimicStiffness();
                          },
                          [](PyJoint3DHandle& handle, RealType mimic_stiffness) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "mimic_stiffness", Variant(mimic_stiffness));
                          })
            .def_property("mimic_damping",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetMimicDamping();
                          },
                          [](PyJoint3DHandle& handle, RealType mimic_damping) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "mimic_damping", Variant(mimic_damping));
                          })
            .def_property("mimic_compliance",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetMimicCompliance();
                          },
                          [](PyJoint3DHandle& handle, RealType mimic_compliance) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "mimic_compliance", Variant(mimic_compliance));
                          })
            .def_property("mimic_damping_ratio",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetMimicDampingRatio();
                          },
                          [](PyJoint3DHandle& handle, RealType mimic_damping_ratio) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "mimic_damping_ratio", Variant(mimic_damping_ratio));
                          })
            .def_property("mimic_impedance",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetMimicImpedance();
                          },
                          [](PyJoint3DHandle& handle, const std::vector<RealType>& mimic_impedance) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(
                                      joint,
                                      "mimic_impedance",
                                      MakeRealVectorPropertyVariant(joint, "mimic_impedance", mimic_impedance));
                          })
            .def_property("drive_mode",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetDriveMode();
                          },
                          [](PyJoint3DHandle& handle, JointDriveMode drive_mode) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "drive_mode", Variant(drive_mode));
                          })
            .def_property("drive_stiffness",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetDriveStiffness();
                          },
                          [](PyJoint3DHandle& handle, RealType stiffness) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "drive_stiffness", Variant(stiffness));
                          })
            .def_property("drive_damping",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetDriveDamping();
                          },
                          [](PyJoint3DHandle& handle, RealType damping) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "drive_damping", Variant(damping));
                          })
            .def_property("control_lower_limit",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetControlLowerLimit();
                          },
                          [](PyJoint3DHandle& handle, RealType lower_limit) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "control_lower_limit", Variant(lower_limit));
                          })
            .def_property("control_upper_limit",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetControlUpperLimit();
                          },
                          [](PyJoint3DHandle& handle, RealType upper_limit) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "control_upper_limit", Variant(upper_limit));
                          })
            .def_property("force_lower_limit",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetForceLowerLimit();
                          },
                          [](PyJoint3DHandle& handle, RealType lower_limit) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "force_lower_limit", Variant(lower_limit));
                          })
            .def_property("force_upper_limit",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetForceUpperLimit();
                          },
                          [](PyJoint3DHandle& handle, RealType upper_limit) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(joint, "force_upper_limit", Variant(upper_limit));
                          })
            .def_property("gear",
                          [](const PyJoint3DHandle& handle) {
                              return handle.ResolveAs<Joint3D>()->GetGear();
                          },
                          [](PyJoint3DHandle& handle, const std::vector<RealType>& gear) {
                              Joint3D* joint = handle.ResolveAs<Joint3D>();
                              ExecuteSetNodeProperty(
                                      joint, "gear", MakeRealVectorPropertyVariant(joint, "gear", gear));
                          })
            .def("set_position_target",
                 [](PyJoint3DHandle& handle, RealType target_position) {
                     Joint3D* joint = handle.ResolveAs<Joint3D>();
                     SimulationScene* runtime_scene = RuntimeSceneForNodeHandle(handle);
                     if (!runtime_scene->SetJointPositionTarget(RuntimeRobotNameForHandle(handle),
                                                                joint->GetName(),
                                                                target_position)) {
                         throw std::runtime_error(runtime_scene->GetLastError());
                     }
                 },
                 py::arg("target"))
            .def("set_velocity_target",
                 [](PyJoint3DHandle& handle, RealType target_velocity) {
                     Joint3D* joint = handle.ResolveAs<Joint3D>();
                     SimulationScene* runtime_scene = RuntimeSceneForNodeHandle(handle);
                     if (!runtime_scene->SetJointVelocityTarget(RuntimeRobotNameForHandle(handle),
                                                                joint->GetName(),
                                                                target_velocity)) {
                         throw std::runtime_error(runtime_scene->GetLastError());
                     }
                 },
                 py::arg("target"))
            .def("set_effort_target",
                 [](PyJoint3DHandle& handle, RealType target_effort) {
                     Joint3D* joint = handle.ResolveAs<Joint3D>();
                     SimulationScene* runtime_scene = RuntimeSceneForNodeHandle(handle);
                     if (!runtime_scene->SetJointEffortTarget(RuntimeRobotNameForHandle(handle),
                                                              joint->GetName(),
                                                              target_effort)) {
                         throw std::runtime_error(runtime_scene->GetLastError());
                     }
                 },
                 py::arg("target"))
            .def("set_passive",
                 [](PyJoint3DHandle& handle) {
                     Joint3D* joint = handle.ResolveAs<Joint3D>();
                     SimulationScene* runtime_scene = RuntimeSceneForNodeHandle(handle);
                     if (!runtime_scene->SetJointPassive(RuntimeRobotNameForHandle(handle), joint->GetName())) {
                         throw std::runtime_error(runtime_scene->GetLastError());
                     }
                 })
            .def("set_command",
                 [](PyJoint3DHandle& handle, const py::handle& command) {
                     Joint3D* joint = handle.ResolveAs<Joint3D>();
                     SimulationScene* runtime_scene = RuntimeSceneForNodeHandle(handle);
                     if (!runtime_scene->SetJointCommand(RuntimeRobotNameForHandle(handle),
                                                         joint->GetName(),
                                                         JointControllerCommandFromPython(command))) {
                         throw std::runtime_error(runtime_scene->GetLastError());
                     }
                 },
                 py::arg("command"))
            .def("set_gains",
                 [](PyJoint3DHandle& handle, const py::handle& gains) {
                     Joint3D* joint = handle.ResolveAs<Joint3D>();
                     SimulationScene* runtime_scene = RuntimeSceneForNodeHandle(handle);
                     if (!runtime_scene->SetJointGains(RuntimeRobotNameForHandle(handle),
                                                       joint->GetName(),
                                                       JointControllerGainsFromPython(gains))) {
                         throw std::runtime_error(runtime_scene->GetLastError());
                     }
                 },
                 py::arg("gains"))
            .def("clear_gains",
                 [](PyJoint3DHandle& handle) {
                     Joint3D* joint = handle.ResolveAs<Joint3D>();
                     SimulationScene* runtime_scene = RuntimeSceneForNodeHandle(handle);
                     if (!runtime_scene->ClearJointGains(RuntimeRobotNameForHandle(handle), joint->GetName())) {
                         throw std::runtime_error(runtime_scene->GetLastError());
                     }
                 })
            .def("reset_runtime_state",
                 [](PyJoint3DHandle& handle, RealType position, RealType velocity) {
                     Joint3D* joint = handle.ResolveAs<Joint3D>();
                     SimulationScene* runtime_scene = RuntimeSceneForNodeHandle(handle);
                     if (!runtime_scene->ResetJointState(RuntimeRobotNameForHandle(handle),
                                                         joint->GetName(),
                                                         position,
                                                         velocity)) {
                         throw std::runtime_error(runtime_scene->GetLastError());
                     }
                 },
                 py::arg("position"),
                 py::arg("velocity") = 0.0)
            .def("get_runtime_state",
                 [](const PyJoint3DHandle& handle) {
                     RuntimeSceneForNodeHandle(handle);
                     return JointStateToPythonDict(RequiredJointStateForHandle(handle));
                 });

    collision_shape_class
            .def_property("disabled",
                          [](const PyCollisionShape3DHandle& handle) {
                              return handle.ResolveAs<CollisionShape3D>()->IsDisabled();
                          },
                          [](PyCollisionShape3DHandle& handle, bool disabled) {
                              CollisionShape3D* collision_shape = handle.ResolveAs<CollisionShape3D>();
                              ExecuteSetNodeProperty(collision_shape, "disabled", Variant(disabled));
                          })
            .def_property("physics_material",
                          [](const PyCollisionShape3DHandle& handle) {
                              return ResourceToPythonDict(
                                      handle.ResolveAs<CollisionShape3D>()->GetPhysicsMaterial());
                          },
                          [](PyCollisionShape3DHandle& handle, const py::handle& value) {
                              CollisionShape3D* collision_shape =
                                      handle.ResolveAs<CollisionShape3D>();
                              ExecuteSetNodeProperty(
                                      collision_shape,
                                      "physics_material",
                                      Variant(PhysicsMaterialFromPython(value)));
                          })
            .def_property("collision_layer",
                          [](const PyCollisionShape3DHandle& handle) {
                              return handle.ResolveAs<CollisionShape3D>()->GetCollisionLayer();
                          },
                          [](PyCollisionShape3DHandle& handle, std::uint32_t value) {
                              ExecuteSetNodeProperty(handle.ResolveAs<CollisionShape3D>(),
                                                     "collision_layer",
                                                     Variant(value));
                          })
            .def_property("collision_mask",
                          [](const PyCollisionShape3DHandle& handle) {
                              return handle.ResolveAs<CollisionShape3D>()->GetCollisionMask();
                          },
                          [](PyCollisionShape3DHandle& handle, std::uint32_t value) {
                              ExecuteSetNodeProperty(handle.ResolveAs<CollisionShape3D>(),
                                                     "collision_mask",
                                                     Variant(value));
                          })
            .def_property("contact_offset",
                          [](const PyCollisionShape3DHandle& handle) {
                              return handle.ResolveAs<CollisionShape3D>()->GetContactOffset();
                          },
                          [](PyCollisionShape3DHandle& handle, RealType value) {
                              ExecuteSetNodeProperty(handle.ResolveAs<CollisionShape3D>(),
                                                     "contact_offset",
                                                     Variant(value));
                          })
            .def_property("rest_offset",
                          [](const PyCollisionShape3DHandle& handle) {
                              return handle.ResolveAs<CollisionShape3D>()->GetRestOffset();
                          },
                          [](PyCollisionShape3DHandle& handle, RealType value) {
                              ExecuteSetNodeProperty(handle.ResolveAs<CollisionShape3D>(),
                                                     "rest_offset",
                                                     Variant(value));
                          });
}

} // namespace gobot::python
