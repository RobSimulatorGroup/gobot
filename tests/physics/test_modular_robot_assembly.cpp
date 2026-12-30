/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <regex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/resource_format_scene.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/io/resource_saver.hpp"
#include "gobot/core/object.hpp"
#include "gobot/editor/motion_planning_session.hpp"
#include "gobot/editor/planning_scene_bridge.hpp"
#include "gobot/physics/physics_scene_compiler.hpp"
#include "gobot/physics/physics_server.hpp"
#include "gobot/scene/collision_shape_3d.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/physics_coupling.hpp"
#include "gobot/scene/resources/box_shape_3d.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/scene/scene_command.hpp"
#include "gobot/scene/scene_override_repair.hpp"
#include "gobot/scene/sensor_3d.hpp"
#include "gobot/scene/terrain_3d.hpp"
#include "gobot/simulation/simulation_server.hpp"

#if defined(GOBOT_HAS_MUJOCO)
#include <mujoco/mujoco.h>
#endif

namespace gobot {
namespace {

struct NodeDeleter {
    void operator()(Node* node) const {
        if (node != nullptr) {
            Object::Delete(node);
        }
    }
};

using ScopedNode = std::unique_ptr<Node, NodeDeleter>;

struct ScopedTempSceneProject {
    std::filesystem::path dir;
    ProjectSettings settings;
    ResourceSaver saver;
    ResourceLoader loader;
    Ref<ResourceFormatSaverScene> scene_saver;
    Ref<ResourceFormatLoaderScene> scene_loader;

    explicit ScopedTempSceneProject(const std::string& suffix) {
        static std::atomic<int> s_counter{0};
        const int id = s_counter.fetch_add(1);
        dir = std::filesystem::temp_directory_path() /
              ("gobot_s23_modular_" + suffix + "_" + std::to_string(id));
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir / "tools");
        std::filesystem::create_directories(dir / "robots");
        EXPECT_TRUE(settings.SetProjectPath(dir.string()));
        scene_saver = MakeRef<ResourceFormatSaverScene>();
        scene_loader = MakeRef<ResourceFormatLoaderScene>();
        ResourceSaver::AddResourceFormatSaver(scene_saver);
        ResourceLoader::AddResourceFormatLoader(scene_loader);
    }

    ~ScopedTempSceneProject() {
        ResourceSaver::RemoveResourceFormatSaver(scene_saver);
        ResourceLoader::RemoveResourceFormatLoader(scene_loader);
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

    std::string ReadTextFile(const std::string& rel_path) const {
        std::ifstream in(dir / rel_path, std::ios::binary);
        std::ostringstream ss;
        ss << in.rdbuf();
        return ss.str();
    }
};

struct GripperParams {
    RealType palm_mass{0.45};
    Vector3 palm_com{0.008, -0.004, -0.015};
    Vector3 palm_inertia_diag{0.0022, 0.0028, 0.0017};
    Quaternion palm_inertia_quat{
            Eigen::AngleAxis<RealType>(RealType(0.25), Vector3::UnitZ()) *
            Eigen::AngleAxis<RealType>(RealType(-0.15), Vector3::UnitX())};
    RealType palm_gravcomp{1.0};
    Vector3 palm_box_size{0.06, 0.08, 0.04};
    RealType jaw_stiffness{900.0};
    RealType jaw_damping{45.0};
    RealType mimic_multiplier{-1.5};
    RealType mimic_offset{0.02};
    RealType mimic_compliance{RealType(0.005 * 0.005)};
    RealType mimic_damping_ratio{0.95};
    std::vector<RealType> mimic_impedance{0.95, 0.99, 0.001, 0.5, 2.0};
    RealType imu_period{0.004};
};

CollisionShape3D* MakeBoxCollision(const std::string& name,
                                   const Vector3& size,
                                   const Vector3& pos) {
    auto* col = Object::New<CollisionShape3D>();
    col->SetName(name);
    col->SetPosition(pos);
    auto box = MakeRef<BoxShape3D>();
    box->SetSize(size);
    col->SetShape(box);
    return col;
}

Quaternion MakeNonAxisAlignedQuat(RealType yaw, RealType pitch, RealType roll) {
    Quaternion q(Eigen::AngleAxis<RealType>(yaw, Vector3::UnitZ()) *
                 Eigen::AngleAxis<RealType>(pitch, Vector3::UnitY()) *
                 Eigen::AngleAxis<RealType>(roll, Vector3::UnitX()));
    q.normalize();
    return q;
}

// Builds a reusable articulated parallel-jaw gripper subtree. When `attach_parent_link` is null,
// nodes are authored directly under `container` (standalone tool Robot3D); otherwise they are
// welded onto `attach_parent_link` inside a monolithic robot using `pfx` to guarantee physical
// identity with a Joint3D-mounted modular assembly.
void BuildArticulatedGripperSubtree(Robot3D* container,
                                    const std::string& pfx,
                                    Link3D* attach_parent_link,
                                    const GripperParams& params = {}) {
    const auto scoped = [&](const std::string& n) { return pfx.empty() ? n : (pfx + n); };

    auto* palm = Object::New<Link3D>();
    palm->SetName(scoped("palm"));
    palm->SetPosition({0.0, 0.0, -0.05});
    palm->SetQuaternion(MakeNonAxisAlignedQuat(RealType(0.18), RealType(-0.07), RealType(0.11)));
    palm->SetHasInertial(true);
    palm->SetMass(params.palm_mass);
    palm->SetCenterOfMass(params.palm_com);
    palm->SetInertiaOrientation(params.palm_inertia_quat.normalized());
    palm->SetInertiaDiagonal(params.palm_inertia_diag);
    palm->SetGravityCompensation(params.palm_gravcomp);
    palm->AddChild(MakeBoxCollision(scoped("palm_col"), params.palm_box_size, {0.0, 0.0, 0.0}));

    auto* imu = Object::New<IMUSensor3D>();
    imu->SetName(scoped("palm_imu"));
    imu->SetPosition({0.0, 0.0, -0.02});
    imu->SetSensorPeriod(params.imu_period);
    palm->AddChild(imu);

    auto* contact = Object::New<ContactSensor3D>();
    contact->SetName(scoped("palm_contact"));
    contact->SetPosition({0.0, 0.0, -0.03});
    contact->SetRadius(RealType(0.025));
    contact->SetMinThreshold(RealType(0.1));
    palm->AddChild(contact);

    auto* ray = Object::New<RayCastSensor3D>();
    ray->SetName(scoped("palm_rangefinder"));
    ray->SetPosition({0.0, 0.0, -0.035});
    ray->SetRayDirection({0.0, 0.0, -1.0});
    ray->SetRayDirectionWorldSpace(true);
    ray->SetMaxDistance(RealType(2.0));
    palm->AddChild(ray);

    auto* master = Object::New<Joint3D>();
    master->SetName(scoped("moving_jaw_joint"));
    master->SetPosition({-0.06, 0.0, -0.03});
    master->SetJointType(JointType::Prismatic);
    master->SetParentLink(scoped("palm"));
    master->SetChildLink(scoped("moving_jaw"));
    master->SetAxis({1.0, 0.0, 0.0});
    master->SetLowerLimit(RealType(-0.08));
    master->SetUpperLimit(RealType(0.08));
    master->SetDamping(RealType(1.5));
    master->SetArmature(RealType(0.02));
    master->SetDriveMode(JointDriveMode::Position);
    master->SetDriveStiffness(params.jaw_stiffness);
    master->SetDriveDamping(params.jaw_damping);
    master->SetControlLowerLimit(RealType(-0.08));
    master->SetControlUpperLimit(RealType(0.08));
    master->SetForceLowerLimit(RealType(-150.0));
    master->SetForceUpperLimit(RealType(150.0));
    palm->AddChild(master);

    auto* jaw1 = Object::New<Link3D>();
    jaw1->SetName(scoped("moving_jaw"));
    jaw1->SetHasInertial(true);
    jaw1->SetMass(RealType(0.16));
    jaw1->SetCenterOfMass({0.003, 0.0, -0.02});
    jaw1->SetInertiaDiagonal({0.0005, 0.0006, 0.0004});
    jaw1->SetGravityCompensation(RealType(1.0));
    jaw1->AddChild(MakeBoxCollision(scoped("moving_jaw_col"), {0.015, 0.04, 0.05}, {0.0, 0.0, -0.025}));
    master->AddChild(jaw1);

    auto* follower = Object::New<Joint3D>();
    follower->SetName(scoped("counter_jaw_joint"));
    follower->SetPosition({0.06, 0.0, -0.03});
    follower->SetJointType(JointType::Prismatic);
    follower->SetParentLink(scoped("palm"));
    follower->SetChildLink(scoped("counter_jaw"));
    follower->SetAxis({1.0, 0.0, 0.0});
    follower->SetLowerLimit(RealType(-0.15));
    follower->SetUpperLimit(RealType(0.15));
    follower->SetDamping(RealType(1.0));
    follower->SetArmature(RealType(0.015));
    follower->SetMimicJoint(scoped("moving_jaw_joint"));
    follower->SetMimicMultiplier(params.mimic_multiplier);
    follower->SetMimicOffset(params.mimic_offset);
    follower->SetMimicCompliance(params.mimic_compliance);
    follower->SetMimicDampingRatio(params.mimic_damping_ratio);
    follower->SetMimicImpedance(params.mimic_impedance);
    palm->AddChild(follower);

    auto* jaw2 = Object::New<Link3D>();
    jaw2->SetName(scoped("counter_jaw"));
    jaw2->SetHasInertial(true);
    jaw2->SetMass(RealType(0.14));
    jaw2->SetCenterOfMass({-0.002, 0.0, -0.02});
    jaw2->SetInertiaDiagonal({0.00045, 0.00055, 0.00038});
    jaw2->SetGravityCompensation(RealType(1.0));
    jaw2->AddChild(MakeBoxCollision(scoped("counter_jaw_col"), {0.015, 0.04, 0.05}, {0.0, 0.0, -0.025}));
    follower->AddChild(jaw2);

    if (attach_parent_link != nullptr) {
        auto* weld = Object::New<Joint3D>();
        weld->SetName(scoped("mount"));
        weld->SetJointType(JointType::Fixed);
        weld->SetParentLink(attach_parent_link->GetName());
        weld->SetChildLink(palm->GetName());
        attach_parent_link->AddChild(weld);
        weld->AddChild(palm);
    } else {
        container->AddChild(palm);
    }

    auto excl = container->GetCollisionExclusions();
    excl.push_back({scoped("palm"), scoped("moving_jaw")});
    excl.push_back({scoped("palm"), scoped("counter_jaw")});
    container->SetCollisionExclusions(std::move(excl));
}

Ref<PackedScene> PackGripperAsset(const GripperParams& params = {}) {
    ScopedNode tool_root(Object::New<Robot3D>());
    auto* tool_robot = Object::PointerCastTo<Robot3D>(tool_root.get());
    tool_robot->SetName("gripper_tool");
    BuildArticulatedGripperSubtree(tool_robot, "", nullptr, params);
    Ref<PackedScene> packed = MakeRef<PackedScene>();
    EXPECT_TRUE(packed->Pack(tool_robot));
    return packed;
}

// Alternate 1-DoF rotary clamp tool with distinct links, joint, sensor, inertia, and exclusions.
Ref<PackedScene> PackRotaryClampAsset() {
    ScopedNode tool_root(Object::New<Robot3D>());
    auto* tool = Object::PointerCastTo<Robot3D>(tool_root.get());
    tool->SetName("rotary_clamp");

    auto* hub = Object::New<Link3D>();
    hub->SetName("base_hub");
    hub->SetPosition({0.0, 0.0, -0.04});
    hub->SetHasInertial(true);
    hub->SetMass(RealType(0.32));
    hub->SetCenterOfMass({0.0, 0.0, -0.01});
    hub->SetInertiaDiagonal({0.0014, 0.0014, 0.0012});
    hub->SetGravityCompensation(RealType(1.0));
    hub->AddChild(MakeBoxCollision("hub_col", {0.05, 0.05, 0.04}, {0.0, 0.0, 0.0}));

    auto* hub_imu = Object::New<IMUSensor3D>();
    hub_imu->SetName("hub_imu");
    hub_imu->SetPosition({0.0, 0.0, -0.01});
    hub->AddChild(hub_imu);

    auto* hinge = Object::New<Joint3D>();
    hinge->SetName("clamp_hinge");
    hinge->SetPosition({0.025, 0.0, -0.02});
    hinge->SetJointType(JointType::Revolute);
    hinge->SetParentLink("base_hub");
    hinge->SetChildLink("clamp_finger");
    hinge->SetAxis({0.0, 1.0, 0.0});
    hinge->SetLowerLimit(RealType(-1.2));
    hinge->SetUpperLimit(RealType(1.2));
    hinge->SetDamping(RealType(0.8));
    hinge->SetArmature(RealType(0.05));
    hinge->SetDriveMode(JointDriveMode::Position);
    hinge->SetDriveStiffness(RealType(60.0));
    hinge->SetDriveDamping(RealType(4.0));
    hinge->SetControlLowerLimit(RealType(-1.2));
    hinge->SetControlUpperLimit(RealType(1.2));
    hinge->SetForceLowerLimit(RealType(-80.0));
    hinge->SetForceUpperLimit(RealType(80.0));
    hub->AddChild(hinge);

    auto* finger = Object::New<Link3D>();
    finger->SetName("clamp_finger");
    finger->SetPosition({0.0, 0.0, -0.04});
    finger->SetHasInertial(true);
    finger->SetMass(RealType(0.11));
    finger->SetInertiaDiagonal({0.0003, 0.0003, 0.0002});
    finger->SetGravityCompensation(RealType(1.0));
    finger->AddChild(MakeBoxCollision("finger_col", {0.012, 0.02, 0.06}, {0.0, 0.0, -0.03}));
    hinge->AddChild(finger);

    tool->AddChild(hub);
    tool->SetCollisionExclusions({{"base_hub", "clamp_finger"}});

    Ref<PackedScene> packed = MakeRef<PackedScene>();
    EXPECT_TRUE(packed->Pack(tool));
    return packed;
}

// Alternate 0-DoF rigid probe tool.
Ref<PackedScene> PackRigidProbeAsset() {
    ScopedNode tool_root(Object::New<Robot3D>());
    auto* tool = Object::PointerCastTo<Robot3D>(tool_root.get());
    tool->SetName("rigid_probe");

    auto* tip = Object::New<Link3D>();
    tip->SetName("probe_tip");
    tip->SetPosition({0.0, 0.0, -0.07});
    tip->SetHasInertial(true);
    tip->SetMass(RealType(0.22));
    tip->SetInertiaDiagonal({0.0008, 0.0008, 0.0004});
    tip->SetGravityCompensation(RealType(1.0));
    tip->AddChild(MakeBoxCollision("probe_col", {0.02, 0.02, 0.08}, {0.0, 0.0, -0.04}));
    tool->AddChild(tip);

    Ref<PackedScene> packed = MakeRef<PackedScene>();
    EXPECT_TRUE(packed->Pack(tool));
    return packed;
}

struct DualArmBaseHandles {
    ScopedNode root;
    Robot3D* bot{nullptr};
    Link3D* torso{nullptr};
    Link3D* left_flange{nullptr};
    Link3D* right_flange{nullptr};
};

DualArmBaseHandles BuildDualArmCarrier(const std::string& scene_name,
                                       bool with_obstacle = true) {
    DualArmBaseHandles h;
    h.root.reset(Object::New<Node3D>());
    h.root->SetName(scene_name);

    auto* bot = Object::New<Robot3D>();
    bot->SetName("dual_arm_bot");
    h.root->AddChild(bot);

    auto* torso = Object::New<Link3D>();
    torso->SetName("torso");
    torso->SetPosition({0.0, 0.0, 0.9});
    torso->SetHasInertial(true);
    torso->SetMass(RealType(6.0));
    torso->SetInertiaDiagonal({0.12, 0.14, 0.10});
    torso->AddChild(MakeBoxCollision("torso_col", {0.20, 0.30, 0.40}, {0.0, 0.0, 0.0}));
    bot->AddChild(torso);

    const auto add_arm = [&](const std::string& side, RealType y_offset) -> Link3D* {
        auto* shoulder = Object::New<Joint3D>();
        shoulder->SetName(side + "_shoulder");
        shoulder->SetPosition({0.0, y_offset, 0.10});
        shoulder->SetJointType(JointType::Revolute);
        shoulder->SetParentLink("torso");
        shoulder->SetChildLink(side + "_upper_arm");
        shoulder->SetAxis({0.0, 1.0, 0.0});
        shoulder->SetLowerLimit(RealType(-1.5));
        shoulder->SetUpperLimit(RealType(1.5));
        shoulder->SetDamping(RealType(2.0));
        shoulder->SetArmature(RealType(0.05));
        shoulder->SetDriveMode(JointDriveMode::Position);
        shoulder->SetDriveStiffness(RealType(600.0));
        shoulder->SetDriveDamping(RealType(40.0));
        shoulder->SetControlLowerLimit(RealType(-1.5));
        shoulder->SetControlUpperLimit(RealType(1.5));
        shoulder->SetForceLowerLimit(RealType(-200.0));
        shoulder->SetForceUpperLimit(RealType(200.0));
        torso->AddChild(shoulder);

        auto* upper = Object::New<Link3D>();
        upper->SetName(side + "_upper_arm");
        upper->SetPosition({0.22, 0.0, 0.0});
        upper->SetHasInertial(true);
        upper->SetMass(RealType(1.3));
        upper->SetInertiaDiagonal({0.012, 0.022, 0.020});
        upper->SetGravityCompensation(RealType(1.0));
        upper->AddChild(MakeBoxCollision(side + "_upper_col", {0.18, 0.06, 0.06}, {-0.09, 0.0, 0.0}));
        shoulder->AddChild(upper);

        auto* elbow = Object::New<Joint3D>();
        elbow->SetName(side + "_elbow");
        elbow->SetPosition({0.06, 0.0, 0.0});
        elbow->SetJointType(JointType::Revolute);
        elbow->SetParentLink(side + "_upper_arm");
        elbow->SetChildLink(side + "_forearm");
        elbow->SetAxis({0.0, 0.0, 1.0});
        elbow->SetLowerLimit(RealType(-1.4));
        elbow->SetUpperLimit(RealType(1.4));
        elbow->SetDamping(RealType(1.5));
        elbow->SetArmature(RealType(0.03));
        elbow->SetDriveMode(JointDriveMode::Position);
        elbow->SetDriveStiffness(RealType(500.0));
        elbow->SetDriveDamping(RealType(35.0));
        elbow->SetControlLowerLimit(RealType(-1.4));
        elbow->SetControlUpperLimit(RealType(1.4));
        elbow->SetForceLowerLimit(RealType(-150.0));
        elbow->SetForceUpperLimit(RealType(150.0));
        upper->AddChild(elbow);

        auto* forearm = Object::New<Link3D>();
        forearm->SetName(side + "_forearm");
        forearm->SetPosition({0.18, 0.0, 0.0});
        forearm->SetHasInertial(true);
        forearm->SetMass(RealType(0.9));
        forearm->SetInertiaDiagonal({0.008, 0.014, 0.014});
        forearm->SetGravityCompensation(RealType(1.0));
        forearm->AddChild(MakeBoxCollision(side + "_forearm_col", {0.14, 0.05, 0.05}, {-0.07, 0.0, 0.0}));
        elbow->AddChild(forearm);

        auto* flange_joint = Object::New<Joint3D>();
        flange_joint->SetName(side + "_flange_joint");
        flange_joint->SetPosition({0.08, 0.0, 0.0});
        flange_joint->SetJointType(JointType::Fixed);
        flange_joint->SetParentLink(side + "_forearm");
        flange_joint->SetChildLink(side + "_flange");
        forearm->AddChild(flange_joint);

        auto* flange = Object::New<Link3D>();
        flange->SetName(side + "_flange");
        flange->SetHasInertial(true);
        flange->SetMass(RealType(0.0));
        flange->SetInertiaDiagonal({0.0, 0.0, 0.0});
        flange_joint->AddChild(flange);
        return flange;
    };

    h.bot = bot;
    h.torso = torso;
    h.left_flange = add_arm("left", RealType(0.24));
    h.right_flange = add_arm("right", RealType(-0.24));

    if (with_obstacle) {
        auto* obs = MakeBoxCollision("work_obstacle", {0.14, 0.14, 0.14}, {0.58, 0.24, 0.72});
        h.root->AddChild(obs);
    }

    return h;
}

Robot3D* MountToolOnFlange(Link3D* flange,
                           const std::string& mount_joint_name,
                           const Ref<PackedScene>& tool_scene,
                           Joint3D** out_mount = nullptr) {
    auto* mount = Object::New<Joint3D>();
    mount->SetName(mount_joint_name);
    mount->SetJointType(JointType::Fixed);
    flange->AddChild(mount);

    auto* inst = Object::PointerCastTo<Robot3D>(tool_scene->Instantiate());
    EXPECT_NE(inst, nullptr);
    if (inst != nullptr) {
        inst->SetSceneInstance(tool_scene);
        mount->AddChild(inst);
    }
    if (out_mount != nullptr) {
        *out_mount = mount;
    }
    return inst;
}

const PhysicsLinkSnapshot* FindLink(const PhysicsRobotSnapshot& robot, const std::string& name) {
    for (const auto& l : robot.links) {
        if (l.name == name) return &l;
    }
    return nullptr;
}

const PhysicsJointSnapshot* FindJoint(const PhysicsRobotSnapshot& robot, const std::string& name) {
    for (const auto& j : robot.joints) {
        if (j.name == name) return &j;
    }
    return nullptr;
}

const PhysicsSensorSnapshot* FindSensor(const PhysicsRobotSnapshot& robot, const std::string& name) {
    for (const auto& s : robot.sensors) {
        if (s.name == name) return &s;
    }
    return nullptr;
}

double GetJointStatePos(const PhysicsRobotState& st, const std::string& name) {
    for (const auto& j : st.joints) {
        if (j.joint_name == name) return static_cast<double>(j.position);
    }
    return std::numeric_limits<double>::quiet_NaN();
}

Vector3 GetLinkStatePos(const PhysicsRobotState& st, const std::string& name) {
    for (const auto& l : st.links) {
        if (l.link_name == name) return Vector3(l.global_transform.translation());
    }
    return Vector3(std::numeric_limits<RealType>::quiet_NaN(), 0.0, 0.0);
}

const PhysicsSensorState* FindSensorState(const PhysicsRobotState& st, const std::string& name) {
    for (const auto& s : st.sensors) {
        if (s.sensor_name == name) return &s;
    }
    return nullptr;
}

double QuatAngularErrorRad(const Quaternion& a, const Quaternion& b) {
    const double dot = std::clamp(std::abs(static_cast<double>(a.normalized().dot(b.normalized()))), 0.0, 1.0);
    return 2.0 * std::acos(dot);
}

#if defined(GOBOT_HAS_MUJOCO)
struct MjModelDeleter {
    void operator()(mjModel* m) const { mj_deleteModel(m); }
};
struct MjDataDeleter {
    void operator()(mjData* d) const { mj_deleteData(d); }
};
struct MjSpecDeleter {
    void operator()(mjSpec* s) const { mj_deleteSpec(s); }
};

using UniqueMjModel = std::unique_ptr<mjModel, MjModelDeleter>;
using UniqueMjData = std::unique_ptr<mjData, MjDataDeleter>;

UniqueMjModel LoadMuJoCoModelFromXml(const std::string& xml, std::string* out_error = nullptr) {
    char err_buf[1024] = {0};
    std::unique_ptr<mjSpec, MjSpecDeleter> spec(
            mj_parseXMLString(xml.c_str(), nullptr, err_buf, sizeof(err_buf)));
    if (!spec) {
        if (out_error != nullptr) *out_error = err_buf;
        return nullptr;
    }
    UniqueMjModel model(mj_compile(spec.get(), nullptr));
    if (!model && out_error != nullptr) {
        *out_error = mjs_getError(spec.get());
    }
    return model;
}

double MjQuatAngularErrorRad(const mjtNum* qa, const mjtNum* qb) {
    const double dot = std::clamp(
            std::abs(qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3]), 0.0, 1.0);
    return 2.0 * std::acos(dot);
}
#endif

} // namespace

// ============================================================================
// Pillar 1: Physics Parity (mass, CoM, inertia, DOFs, actuators, mimic solref/solimp,
//           multi-pose FK, MuJoCo & Coal collision distances, dynamic simulation).
// ============================================================================
TEST(ModularRobotAssemblyRegression, Pillar1_PhysicsParity_MassInertiaDofsActuatorsFkAndCollisionDistance) {
    const Ref<PackedScene> gripper_scene = PackGripperAsset();

    DualArmBaseHandles mod = BuildDualArmCarrier("ModularWorkstation", true);
    MountToolOnFlange(mod.left_flange, "left_tool", gripper_scene);
    MountToolOnFlange(mod.right_flange, "right_tool", gripper_scene);

    DualArmBaseHandles mono = BuildDualArmCarrier("MonolithicWorkstation", true);
    BuildArticulatedGripperSubtree(mono.bot, "left_mono_", mono.left_flange);
    BuildArticulatedGripperSubtree(mono.bot, "right_mono_", mono.right_flange);

    CompiledPhysicsScene mod_compiled;
    CompiledPhysicsScene mono_compiled;
    std::string err;
    ASSERT_TRUE(PhysicsSceneCompiler::Compile(mod.root.get(), &mod_compiled, &err)) << err;
    ASSERT_TRUE(PhysicsSceneCompiler::Compile(mono.root.get(), &mono_compiled, &err)) << err;

    ASSERT_EQ(mod_compiled.snapshot.robots.size(), 1u);
    ASSERT_EQ(mono_compiled.snapshot.robots.size(), 1u);
    const PhysicsRobotSnapshot& mod_r = mod_compiled.snapshot.robots.front();
    const PhysicsRobotSnapshot& mono_r = mono_compiled.snapshot.robots.front();

    EXPECT_EQ(mod_r.links.size(), mono_r.links.size());
    EXPECT_EQ(mod_r.joints.size(), mono_r.joints.size());
    EXPECT_EQ(mod_r.sensors.size(), mono_r.sensors.size());
    EXPECT_EQ(mod_r.collision_exclusions.size(), mono_r.collision_exclusions.size());

    // Exact per-link mass, CoM, inertia diagonal/orientation, and world aggregate CoM parity.
    const std::vector<std::pair<std::string, std::string>> link_pairs = {
            {"torso", "torso"},
            {"left_upper_arm", "left_upper_arm"},
            {"left_forearm", "left_forearm"},
            {"right_upper_arm", "right_upper_arm"},
            {"right_forearm", "right_forearm"},
            {"left_tool/palm", "left_mono_palm"},
            {"left_tool/moving_jaw", "left_mono_moving_jaw"},
            {"left_tool/counter_jaw", "left_mono_counter_jaw"},
            {"right_tool/palm", "right_mono_palm"},
            {"right_tool/moving_jaw", "right_mono_moving_jaw"},
            {"right_tool/counter_jaw", "right_mono_counter_jaw"},
    };
    double mod_mass_sum = 0.0;
    double mono_mass_sum = 0.0;
    Vector3 mod_weighted_com = Vector3::Zero();
    Vector3 mono_weighted_com = Vector3::Zero();
    for (const auto& [m_name, b_name] : link_pairs) {
        const auto* ml = FindLink(mod_r, m_name);
        const auto* bl = FindLink(mono_r, b_name);
        ASSERT_NE(ml, nullptr) << m_name;
        ASSERT_NE(bl, nullptr) << b_name;
        EXPECT_NEAR(ml->mass, bl->mass, 1e-6) << m_name;
        EXPECT_NEAR((ml->center_of_mass - bl->center_of_mass).norm(), 0.0, 1e-6) << m_name;
        EXPECT_NEAR((ml->inertia_diagonal - bl->inertia_diagonal).norm(), 0.0, 1e-6) << m_name;
        EXPECT_NEAR((ml->inertia_off_diagonal - bl->inertia_off_diagonal).norm(), 0.0, 1e-6) << m_name;
        EXPECT_NEAR(QuatAngularErrorRad(ml->inertia_orientation, bl->inertia_orientation), 0.0, 1e-5) << m_name;
        EXPECT_NEAR(ml->gravity_compensation, bl->gravity_compensation, 1e-6) << m_name;
        mod_mass_sum += static_cast<double>(ml->mass);
        mono_mass_sum += static_cast<double>(bl->mass);
        mod_weighted_com += ml->mass * (ml->global_transform * ml->center_of_mass);
        mono_weighted_com += bl->mass * (bl->global_transform * bl->center_of_mass);
    }
    EXPECT_NEAR(mod_mass_sum, mono_mass_sum, 1e-6);
    EXPECT_NEAR(((mod_weighted_com / static_cast<RealType>(mod_mass_sum)) -
                 (mono_weighted_com / static_cast<RealType>(mono_mass_sum))).norm(),
                0.0,
                1e-5);

    // Exact joint DOF, limits, actuator, and mimic solref/solimp snapshot parity.
    const std::vector<std::pair<std::string, std::string>> joint_pairs = {
            {"left_shoulder", "left_shoulder"},
            {"left_elbow", "left_elbow"},
            {"right_shoulder", "right_shoulder"},
            {"right_elbow", "right_elbow"},
            {"left_tool/moving_jaw_joint", "left_mono_moving_jaw_joint"},
            {"left_tool/counter_jaw_joint", "left_mono_counter_jaw_joint"},
            {"right_tool/moving_jaw_joint", "right_mono_moving_jaw_joint"},
            {"right_tool/counter_jaw_joint", "right_mono_counter_jaw_joint"},
    };
    for (const auto& [m_name, b_name] : joint_pairs) {
        const auto* mj = FindJoint(mod_r, m_name);
        const auto* bj = FindJoint(mono_r, b_name);
        ASSERT_NE(mj, nullptr) << m_name;
        ASSERT_NE(bj, nullptr) << b_name;
        EXPECT_EQ(mj->joint_type, bj->joint_type) << m_name;
        EXPECT_NEAR((mj->axis - bj->axis).norm(), 0.0, 1e-6) << m_name;
        EXPECT_NEAR(mj->lower_limit, bj->lower_limit, 1e-6) << m_name;
        EXPECT_NEAR(mj->upper_limit, bj->upper_limit, 1e-6) << m_name;
        EXPECT_NEAR(mj->damping, bj->damping, 1e-6) << m_name;
        EXPECT_NEAR(mj->armature, bj->armature, 1e-6) << m_name;
        EXPECT_EQ(mj->drive_mode, bj->drive_mode) << m_name;
        EXPECT_NEAR(mj->drive_stiffness, bj->drive_stiffness, 1e-5) << m_name;
        EXPECT_NEAR(mj->drive_damping, bj->drive_damping, 1e-5) << m_name;
        EXPECT_NEAR(mj->mimic_multiplier, bj->mimic_multiplier, 1e-6) << m_name;
        EXPECT_NEAR(mj->mimic_offset, bj->mimic_offset, 1e-6) << m_name;
        EXPECT_NEAR(mj->mimic_compliance, bj->mimic_compliance, 1e-7) << m_name;
        EXPECT_NEAR(mj->mimic_damping_ratio, bj->mimic_damping_ratio, 1e-6) << m_name;
        ASSERT_EQ(mj->mimic_impedance.size(), bj->mimic_impedance.size()) << m_name;
        for (std::size_t k = 0; k < mj->mimic_impedance.size(); ++k) {
            EXPECT_NEAR(mj->mimic_impedance[k], bj->mimic_impedance[k], 1e-6);
        }
    }

#if defined(GOBOT_HAS_MUJOCO)
    PhysicsWorldSettings settings;
    settings.gravity = {0.0, 0.0, -9.81};
    settings.fixed_time_step = RealType(0.002);

    PhysicsSceneArtifact mod_art;
    PhysicsSceneArtifact mono_art;
    ASSERT_TRUE(PhysicsServer::CompileSceneArtifact(
            PhysicsBackendType::MuJoCoCpu, mod_compiled.snapshot, settings, &mod_art, &err)) << err;
    ASSERT_TRUE(PhysicsServer::CompileSceneArtifact(
            PhysicsBackendType::MuJoCoCpu, mono_compiled.snapshot, settings, &mono_art, &err)) << err;

    EXPECT_EQ(mod_art.nq, mono_art.nq);
    EXPECT_EQ(mod_art.nv, mono_art.nv);
    EXPECT_EQ(mod_art.nu, mono_art.nu);
    EXPECT_EQ(mod_art.nbody, mono_art.nbody);
    EXPECT_EQ(mod_art.njoint, mono_art.njoint);
    EXPECT_EQ(mod_art.ngeom, mono_art.ngeom);
    EXPECT_EQ(mod_art.nsensor, mono_art.nsensor);

    // Load both compiled MuJoCo models directly to verify exact mjModel mass, inertia,
    // actuators, mimic solref/solimp, multi-pose FK, and pairwise mj_geomDistance!
    UniqueMjModel m_mod = LoadMuJoCoModelFromXml(mod_art.content, &err);
    ASSERT_NE(m_mod, nullptr) << err;
    UniqueMjModel m_mono = LoadMuJoCoModelFromXml(mono_art.content, &err);
    ASSERT_NE(m_mono, nullptr) << err;

    EXPECT_EQ(m_mod->nq, m_mono->nq);
    EXPECT_EQ(m_mod->nv, m_mono->nv);
    EXPECT_EQ(m_mod->nu, m_mono->nu);
    EXPECT_EQ(m_mod->neq, m_mono->neq);
    EXPECT_EQ(m_mod->nexclude, m_mono->nexclude);

    const std::string pfx = "dual_arm_bot_";
    for (const auto& [m_name, b_name] : link_pairs) {
        const int id_m = mj_name2id(m_mod.get(), mjOBJ_BODY, (pfx + m_name).c_str());
        const int id_b = mj_name2id(m_mono.get(), mjOBJ_BODY, (pfx + b_name).c_str());
        ASSERT_GE(id_m, 0) << m_name;
        ASSERT_GE(id_b, 0) << b_name;
        EXPECT_NEAR(m_mod->body_mass[id_m], m_mono->body_mass[id_b], 1e-6) << m_name;
        for (int k = 0; k < 3; ++k) {
            EXPECT_NEAR(m_mod->body_ipos[3 * id_m + k], m_mono->body_ipos[3 * id_b + k], 1e-6);
            EXPECT_NEAR(m_mod->body_inertia[3 * id_m + k], m_mono->body_inertia[3 * id_b + k], 1e-6);
        }
        EXPECT_NEAR(MjQuatAngularErrorRad(
                            m_mod->body_iquat + 4 * id_m, m_mono->body_iquat + 4 * id_b),
                    0.0,
                    1e-5) << m_name;
    }

    // Verify compiled mimic equality solref/solimp/polycoef in mjModel.
    for (const auto& [m_eq, b_eq] : std::vector<std::pair<std::string, std::string>>{
                 {"left_tool/counter_jaw_joint_mimic", "left_mono_counter_jaw_joint_mimic"},
                 {"right_tool/counter_jaw_joint_mimic", "right_mono_counter_jaw_joint_mimic"}}) {
        const int eq_m = mj_name2id(m_mod.get(), mjOBJ_EQUALITY, (pfx + m_eq).c_str());
        const int eq_b = mj_name2id(m_mono.get(), mjOBJ_EQUALITY, (pfx + b_eq).c_str());
        ASSERT_GE(eq_m, 0) << m_eq;
        ASSERT_GE(eq_b, 0) << b_eq;
        EXPECT_NEAR(m_mod->eq_solref[2 * eq_m + 0], 0.005, 1e-6);
        EXPECT_NEAR(m_mod->eq_solref[2 * eq_m + 1], 0.95, 1e-6);
        EXPECT_NEAR(m_mod->eq_solref[2 * eq_m + 0], m_mono->eq_solref[2 * eq_b + 0], 1e-6);
        EXPECT_NEAR(m_mod->eq_solref[2 * eq_m + 1], m_mono->eq_solref[2 * eq_b + 1], 1e-6);
        for (int k = 0; k < mjNIMP; ++k) {
            EXPECT_NEAR(m_mod->eq_solimp[mjNIMP * eq_m + k],
                        m_mono->eq_solimp[mjNIMP * eq_b + k],
                        1e-6);
        }
        EXPECT_NEAR(m_mod->eq_data[mjNEQDATA * eq_m + 0], m_mono->eq_data[mjNEQDATA * eq_b + 0], 1e-6);
        EXPECT_NEAR(m_mod->eq_data[mjNEQDATA * eq_m + 1], m_mono->eq_data[mjNEQDATA * eq_b + 1], 1e-6);
    }

    // Multi-pose FK & MuJoCo mj_geomDistance parity across 4 distinct configurations.
    UniqueMjData d_mod(mj_makeData(m_mod.get()));
    UniqueMjData d_mono(mj_makeData(m_mono.get()));
    const std::vector<std::array<double, 8>> poses = {
            {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
            {0.35, -0.45, -0.25, 0.30, 0.04, -0.04, -0.03, 0.065},
            {0.60, -0.80, 0.55, 0.85, 0.02, -0.01, 0.02, -0.01},
            {-0.30, 0.40, 0.45, -0.50, -0.05, 0.095, 0.05, -0.055},
    };
    const std::vector<std::pair<std::string, std::string>> geom_pairs = {
            {"left_tool/palm_col", "left_mono_palm_col"},
            {"left_tool/moving_jaw_col", "left_mono_moving_jaw_col"},
            {"left_tool/counter_jaw_col", "left_mono_counter_jaw_col"},
            {"right_tool/palm_col", "right_mono_palm_col"},
            {"right_tool/moving_jaw_col", "right_mono_moving_jaw_col"},
            {"right_tool/counter_jaw_col", "right_mono_counter_jaw_col"},
    };
    const int obs_mod = mj_name2id(m_mod.get(), mjOBJ_GEOM, "work_obstacle");
    const int obs_mono = mj_name2id(m_mono.get(), mjOBJ_GEOM, "work_obstacle");
    ASSERT_GE(obs_mod, 0);
    ASSERT_GE(obs_mono, 0);

    for (std::size_t pi = 0; pi < poses.size(); ++pi) {
        mj_resetData(m_mod.get(), d_mod.get());
        mj_resetData(m_mono.get(), d_mono.get());
        for (std::size_t j = 0; j < joint_pairs.size(); ++j) {
            const int jm = mj_name2id(m_mod.get(), mjOBJ_JOINT, (pfx + joint_pairs[j].first).c_str());
            const int jb = mj_name2id(m_mono.get(), mjOBJ_JOINT, (pfx + joint_pairs[j].second).c_str());
            ASSERT_GE(jm, 0);
            ASSERT_GE(jb, 0);
            d_mod->qpos[m_mod->jnt_qposadr[jm]] = poses[pi][j];
            d_mono->qpos[m_mono->jnt_qposadr[jb]] = poses[pi][j];
        }
        mj_kinematics(m_mod.get(), d_mod.get());
        mj_kinematics(m_mono.get(), d_mono.get());

        // Link FK pose parity.
        for (const auto& [m_name, b_name] : link_pairs) {
            const int id_m = mj_name2id(m_mod.get(), mjOBJ_BODY, (pfx + m_name).c_str());
            const int id_b = mj_name2id(m_mono.get(), mjOBJ_BODY, (pfx + b_name).c_str());
            for (int k = 0; k < 3; ++k) {
                EXPECT_NEAR(d_mod->xpos[3 * id_m + k], d_mono->xpos[3 * id_b + k], 1e-5)
                        << "pose=" << pi << " link=" << m_name;
            }
            EXPECT_NEAR(MjQuatAngularErrorRad(
                                d_mod->xquat + 4 * id_m, d_mono->xquat + 4 * id_b),
                        0.0,
                        1e-5)
                    << "pose=" << pi << " link=" << m_name;
        }

        // Tool-to-obstacle and left-to-right tool MuJoCo collision distance parity.
        for (const auto& [gm_name, gb_name] : geom_pairs) {
            const int gm = mj_name2id(m_mod.get(), mjOBJ_GEOM, (pfx + gm_name).c_str());
            const int gb = mj_name2id(m_mono.get(), mjOBJ_GEOM, (pfx + gb_name).c_str());
            ASSERT_GE(gm, 0) << gm_name;
            ASSERT_GE(gb, 0) << gb_name;
            const double dist_m = mj_geomDistance(m_mod.get(), d_mod.get(), gm, obs_mod, 10.0, nullptr);
            const double dist_b = mj_geomDistance(m_mono.get(), d_mono.get(), gb, obs_mono, 10.0, nullptr);
            EXPECT_NEAR(dist_m, dist_b, 1e-5) << "pose=" << pi << " geom=" << gm_name;
        }
        const int lp_m = mj_name2id(m_mod.get(), mjOBJ_GEOM, (pfx + "left_tool/palm_col").c_str());
        const int rp_m = mj_name2id(m_mod.get(), mjOBJ_GEOM, (pfx + "right_tool/palm_col").c_str());
        const int lp_b = mj_name2id(m_mono.get(), mjOBJ_GEOM, (pfx + "left_mono_palm_col").c_str());
        const int rp_b = mj_name2id(m_mono.get(), mjOBJ_GEOM, (pfx + "right_mono_palm_col").c_str());
        EXPECT_NEAR(mj_geomDistance(m_mod.get(), d_mod.get(), lp_m, rp_m, 10.0, nullptr),
                    mj_geomDistance(m_mono.get(), d_mono.get(), lp_b, rp_b, 10.0, nullptr),
                    1e-5)
                << "pose=" << pi;
    }

    // Dynamic MuJoCo simulation parity.
    PhysicsServer server;
    Ref<PhysicsWorld> w_mod = server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
    Ref<PhysicsWorld> w_mono = server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
    ASSERT_TRUE(w_mod->Build(mod_compiled.snapshot)) << w_mod->GetLastError();
    ASSERT_TRUE(w_mono->Build(mono_compiled.snapshot)) << w_mono->GetLastError();

    ASSERT_TRUE(w_mod->SetJointControl("dual_arm_bot", "left_shoulder", PhysicsJointControlMode::Position, RealType(0.30)));
    ASSERT_TRUE(w_mod->SetJointControl("dual_arm_bot", "left_elbow", PhysicsJointControlMode::Position, RealType(-0.25)));
    ASSERT_TRUE(w_mod->SetJointControl("dual_arm_bot", "left_tool/moving_jaw_joint", PhysicsJointControlMode::Position, RealType(0.04)));
    ASSERT_TRUE(w_mod->SetJointControl("dual_arm_bot", "right_shoulder", PhysicsJointControlMode::Position, RealType(-0.15)));
    ASSERT_TRUE(w_mod->SetJointControl("dual_arm_bot", "right_tool/moving_jaw_joint", PhysicsJointControlMode::Position, RealType(-0.02)));

    ASSERT_TRUE(w_mono->SetJointControl("dual_arm_bot", "left_shoulder", PhysicsJointControlMode::Position, RealType(0.30)));
    ASSERT_TRUE(w_mono->SetJointControl("dual_arm_bot", "left_elbow", PhysicsJointControlMode::Position, RealType(-0.25)));
    ASSERT_TRUE(w_mono->SetJointControl("dual_arm_bot", "left_mono_moving_jaw_joint", PhysicsJointControlMode::Position, RealType(0.04)));
    ASSERT_TRUE(w_mono->SetJointControl("dual_arm_bot", "right_shoulder", PhysicsJointControlMode::Position, RealType(-0.15)));
    ASSERT_TRUE(w_mono->SetJointControl("dual_arm_bot", "right_mono_moving_jaw_joint", PhysicsJointControlMode::Position, RealType(-0.02)));

    for (int step = 0; step < 200; ++step) {
        ASSERT_TRUE(w_mod->Step(settings.fixed_time_step).completed);
        ASSERT_TRUE(w_mono->Step(settings.fixed_time_step).completed);
    }

    const PhysicsRobotState& st_mod = w_mod->GetSceneState().robots.front();
    const PhysicsRobotState& st_mono = w_mono->GetSceneState().robots.front();
    for (const auto& [m_name, b_name] : joint_pairs) {
        EXPECT_NEAR(GetJointStatePos(st_mod, m_name), GetJointStatePos(st_mono, b_name), 1e-5) << m_name;
    }
    for (const auto& [m_name, b_name] : link_pairs) {
        EXPECT_NEAR((GetLinkStatePos(st_mod, m_name) - GetLinkStatePos(st_mono, b_name)).norm(), 0.0, 1e-5) << m_name;
    }
#endif

#if defined(GOBOT_HAS_PLANNING)
    // Coal / PlanningSceneBridge FK & exact collision clearance parity across the same 4 poses!
    PlanningSceneBridge bridge_mod;
    PlanningSceneBridge bridge_mono;
    ASSERT_TRUE(bridge_mod.SyncFromScene(mod.root.get(), mod.bot, "", {}, &err)) << err;
    ASSERT_TRUE(bridge_mono.SyncFromScene(mono.root.get(), mono.bot, "", {}, &err)) << err;
    ASSERT_EQ(bridge_mod.GetJointNames().size(), bridge_mono.GetJointNames().size());

    const auto snap_mod = bridge_mod.CaptureSnapshot();
    const auto snap_mono = bridge_mono.CaptureSnapshot();
    ASSERT_NE(snap_mod, nullptr);
    ASSERT_NE(snap_mono, nullptr);

    auto build_q = [](const PlanningSceneBridge& bridge,
                      const std::unordered_map<std::string, double>& values) {
        Eigen::VectorXd q = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(bridge.GetJointNames().size()));
        const auto& jnames = bridge.GetJointNames();
        for (std::size_t i = 0; i < jnames.size(); ++i) {
            if (auto it = values.find(jnames[i]); it != values.end()) {
                q(static_cast<Eigen::Index>(i)) = it->second;
            }
        }
        return q;
    };

    const std::vector<std::array<double, 8>> planning_poses = {
            {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
            {0.35, -0.45, -0.25, 0.30, 0.04, -0.04, -0.03, 0.065},
            {0.60, -0.80, 0.55, 0.85, 0.02, -0.01, 0.02, -0.01},
            {-0.30, 0.40, 0.45, -0.50, -0.05, 0.095, 0.05, -0.055},
    };
    for (std::size_t pi = 0; pi < planning_poses.size(); ++pi) {
        std::unordered_map<std::string, double> map_mod;
        std::unordered_map<std::string, double> map_mono;
        for (std::size_t j = 0; j < joint_pairs.size(); ++j) {
            map_mod[joint_pairs[j].first] = planning_poses[pi][j];
            map_mono[joint_pairs[j].second] = planning_poses[pi][j];
        }
        const Eigen::VectorXd q_mod = build_q(bridge_mod, map_mod);
        const Eigen::VectorXd q_mono = build_q(bridge_mono, map_mono);

        const auto clr_mod = planning::evaluate_configuration_clearance(*snap_mod, q_mod, 0.002, 0.002, true);
        const auto clr_mono = planning::evaluate_configuration_clearance(*snap_mono, q_mono, 0.002, 0.002, true);
        ASSERT_TRUE(clr_mod.valid) << "pose=" << pi;
        ASSERT_TRUE(clr_mono.valid) << "pose=" << pi;
        EXPECT_NEAR(clr_mod.min_distance, clr_mono.min_distance, 1e-5) << "pose=" << pi;
        EXPECT_EQ(clr_mod.is_self, clr_mono.is_self) << "pose=" << pi;
        EXPECT_EQ(clr_mod.mesh_intersection, clr_mono.mesh_intersection) << "pose=" << pi;

        Affine3 tf_mod = Affine3::Identity();
        Affine3 tf_mono = Affine3::Identity();
        ASSERT_TRUE(bridge_mod.ComputeLinkWorldTransform(
                q_mod, bridge_mod.FindLinkId("left_tool/moving_jaw"), &tf_mod));
        ASSERT_TRUE(bridge_mono.ComputeLinkWorldTransform(
                q_mono, bridge_mono.FindLinkId("left_mono_moving_jaw"), &tf_mono));
        EXPECT_NEAR((tf_mod.translation() - tf_mono.translation()).norm(), 0.0, 1e-5) << "pose=" << pi;
    }
#endif
}

// ============================================================================
// Pillar 2: Instance Independence (dual mounted instances of the SAME tool asset:
//           independent actuators, mimic constraints, IMU/Contact/RayCast sensors,
//           batch stepping, and per-instance property overrides with zero cross-talk).
// ============================================================================
TEST(ModularRobotAssemblyRegression, Pillar2_InstanceIndependence_ActuatorsSensorsAndMimicIsolation) {
    const Ref<PackedScene> gripper_scene = PackGripperAsset();
    DualArmBaseHandles h = BuildDualArmCarrier("IndependenceScene", false);

    Robot3D* left_inst = MountToolOnFlange(h.left_flange, "left_tool", gripper_scene);
    Robot3D* right_inst = MountToolOnFlange(h.right_flange, "right_tool", gripper_scene);
    ASSERT_NE(left_inst, nullptr);
    ASSERT_NE(right_inst, nullptr);

    // Override ONLY left_tool's moving jaw stiffness; right_tool must retain 900.0.
    ASSERT_TRUE(left_inst->SetPropertyOverride(
            NodePath("palm/moving_jaw_joint"), "drive_stiffness", Variant(RealType(1280.0))));

    // Place a static Terrain3D box directly below ONLY the left palm so left/right rangefinders differ.
    auto* left_terrain = Object::New<Terrain3D>();
    left_terrain->SetName("left_under_terrain");
    left_terrain->AddBox(Vector3{0.54, 0.24, 0.60}, Vector3{0.30, 0.20, 0.10});
    h.root->AddChild(left_terrain);

    CompiledPhysicsScene compiled;
    std::string err;
    ASSERT_TRUE(PhysicsSceneCompiler::Compile(h.root.get(), &compiled, &err)) << err;
    ASSERT_EQ(compiled.snapshot.robots.size(), 1u);
    const PhysicsRobotSnapshot& r = compiled.snapshot.robots.front();

    // Unique names, paths, stable IDs, and independent override values.
    const auto* lj = FindJoint(r, "left_tool/moving_jaw_joint");
    const auto* rj = FindJoint(r, "right_tool/moving_jaw_joint");
    const auto* lf = FindJoint(r, "left_tool/counter_jaw_joint");
    const auto* rf = FindJoint(r, "right_tool/counter_jaw_joint");
    ASSERT_NE(lj, nullptr);
    ASSERT_NE(rj, nullptr);
    ASSERT_NE(lf, nullptr);
    ASSERT_NE(rf, nullptr);
    EXPECT_NE(lj->stable_id, rj->stable_id);
    EXPECT_NE(lj->scene_path, rj->scene_path);
    EXPECT_NEAR(lj->drive_stiffness, 1280.0, 1e-4);
    EXPECT_NEAR(rj->drive_stiffness, 900.0, 1e-4);
    EXPECT_EQ(lf->mimic_joint, "left_tool/moving_jaw_joint");
    EXPECT_EQ(rf->mimic_joint, "right_tool/moving_jaw_joint");

    for (const char* sfx : {"palm_imu", "palm_contact", "palm_rangefinder"}) {
        const auto* ls = FindSensor(r, std::string("left_tool/") + sfx);
        const auto* rs = FindSensor(r, std::string("right_tool/") + sfx);
        ASSERT_NE(ls, nullptr) << sfx;
        ASSERT_NE(rs, nullptr) << sfx;
        EXPECT_EQ(ls->link_name, "left_tool/palm");
        EXPECT_EQ(rs->link_name, "right_tool/palm");
        EXPECT_NE(ls->stable_id, rs->stable_id);
    }

#if defined(GOBOT_HAS_MUJOCO)
    PhysicsServer server;
    PhysicsWorldSettings settings;
    settings.gravity = {0.0, 0.0, -9.81};
    settings.fixed_time_step = RealType(0.002);
    Ref<PhysicsWorld> world = server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
    ASSERT_TRUE(world->Build(compiled.snapshot)) << world->GetLastError();

    // Phase A: Command ONLY left arm & left jaw; hold right side at 0.
    ASSERT_TRUE(world->SetJointControl("dual_arm_bot", "left_shoulder", PhysicsJointControlMode::Position, RealType(0.25)));
    ASSERT_TRUE(world->SetJointControl("dual_arm_bot", "right_shoulder", PhysicsJointControlMode::Position, RealType(0.0)));
    ASSERT_TRUE(world->SetJointControl("dual_arm_bot", "left_tool/moving_jaw_joint", PhysicsJointControlMode::Position, RealType(0.045)));
    ASSERT_TRUE(world->SetJointControl("dual_arm_bot", "right_tool/moving_jaw_joint", PhysicsJointControlMode::Position, RealType(0.0)));
    for (int step = 0; step < 300; ++step) {
        ASSERT_TRUE(world->Step(settings.fixed_time_step).completed);
    }

    {
        const PhysicsRobotState& st = world->GetSceneState().robots.front();
        const double ql_m = GetJointStatePos(st, "left_tool/moving_jaw_joint");
        const double ql_f = GetJointStatePos(st, "left_tool/counter_jaw_joint");
        const double qr_m = GetJointStatePos(st, "right_tool/moving_jaw_joint");
        const double qr_f = GetJointStatePos(st, "right_tool/counter_jaw_joint");
        EXPECT_NEAR(ql_m, 0.045, 2e-3);
        EXPECT_NEAR(ql_f, 0.02 - 1.5 * ql_m, 2e-3);
        EXPECT_NEAR(qr_m, 0.0, 2e-3);
        EXPECT_NEAR(qr_f, 0.02, 2e-3);

        // Both IMUs exist, are finite, and report distinct orientations because only left arm pitched.
        const auto* l_imu = FindSensorState(st, "left_tool/palm_imu");
        const auto* r_imu = FindSensorState(st, "right_tool/palm_imu");
        ASSERT_NE(l_imu, nullptr);
        ASSERT_NE(r_imu, nullptr);
        ASSERT_GE(l_imu->values.size(), 4u);
        ASSERT_GE(r_imu->values.size(), 4u);
        const Quaternion ql_imu(l_imu->values[0], l_imu->values[1], l_imu->values[2], l_imu->values[3]);
        const Quaternion qr_imu(r_imu->values[0], r_imu->values[1], r_imu->values[2], r_imu->values[3]);
        EXPECT_GT(QuatAngularErrorRad(ql_imu, qr_imu), 0.15);

        // Rangefinders must be isolated: left hits `left_under_target`, right misses (no box under right).
        const auto* l_ray = FindSensorState(st, "left_tool/palm_rangefinder");
        const auto* r_ray = FindSensorState(st, "right_tool/palm_rangefinder");
        ASSERT_NE(l_ray, nullptr);
        ASSERT_NE(r_ray, nullptr);
        ASSERT_FALSE(l_ray->hits.empty());
        ASSERT_FALSE(r_ray->hits.empty());
        EXPECT_TRUE(l_ray->hits.front().hit);
        EXPECT_FALSE(r_ray->hits.front().hit);
    }

    // Phase B: Flip commands — drive ONLY right jaw, return left jaw to 0!
    ASSERT_TRUE(world->SetJointControl("dual_arm_bot", "left_tool/moving_jaw_joint", PhysicsJointControlMode::Position, RealType(0.0)));
    ASSERT_TRUE(world->SetJointControl("dual_arm_bot", "right_tool/moving_jaw_joint", PhysicsJointControlMode::Position, RealType(-0.035)));
    for (int step = 0; step < 300; ++step) {
        ASSERT_TRUE(world->Step(settings.fixed_time_step).completed);
    }
    {
        const PhysicsRobotState& st = world->GetSceneState().robots.front();
        const double ql_m = GetJointStatePos(st, "left_tool/moving_jaw_joint");
        const double ql_f = GetJointStatePos(st, "left_tool/counter_jaw_joint");
        const double qr_m = GetJointStatePos(st, "right_tool/moving_jaw_joint");
        const double qr_f = GetJointStatePos(st, "right_tool/counter_jaw_joint");
        EXPECT_NEAR(ql_m, 0.0, 2e-3);
        EXPECT_NEAR(ql_f, 0.02, 2e-3);
        EXPECT_NEAR(qr_m, -0.035, 2e-3);
        EXPECT_NEAR(qr_f, 0.02 - 1.5 * qr_m, 2e-3);
    }

    // Phase C: Batch API scoped isolation across left & right tools simultaneously.
    Ref<PhysicsWorld> batch_world = server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
    ASSERT_TRUE(batch_world->Build(compiled.snapshot)) << batch_world->GetLastError();
    ASSERT_TRUE(batch_world->ConfigureEnvironmentBatch(1));
    PhysicsRobotBatchStepRequest req;
    req.robot_name = "dual_arm_bot";
    req.base_link = "torso";
    req.joint_names = {"left_tool/moving_jaw_joint", "right_tool/moving_jaw_joint"};
    req.link_names = {"left_tool/palm", "right_tool/palm"};
    req.sensor_names = {"left_tool/palm_imu", "right_tool/palm_imu"};
    req.target_positions = {RealType(0.03), RealType(-0.025)};
    req.ticks = 200;
    PhysicsRobotBatchStepResult res;
    ASSERT_TRUE(batch_world->StepRobotBatch(req, res)) << batch_world->GetLastError();
    ASSERT_EQ(res.joint_position.size(), 2u);
    EXPECT_NEAR(res.joint_position[0], 0.03, 3e-3);
    EXPECT_NEAR(res.joint_position[1], -0.025, 3e-3);
#endif
}

// ============================================================================
// Pillar 3: Asset Inheritance (editing source tool .jscn on disk updates all
//           un-overridden properties on both mounted instances while preserving
//           independent per-instance local overrides; covers both direct and
//           nested-instance mounting).
// ============================================================================
TEST(ModularRobotAssemblyRegression, Pillar3_AssetInheritance_SourceUpdatePropagatesWhilePreservingLocalOverrides) {
    ScopedTempSceneProject project("inheritance");

    // 1. Save v1 of reusable gripper asset to disk.
    const GripperParams v1_params{};
    {
        Ref<PackedScene> tool_v1 = PackGripperAsset(v1_params);
        ASSERT_TRUE(ResourceSaver::Save(tool_v1, "res://tools/gripper.jscn"));
    }

    // Helper verifying both direct and nested mounting inheritance.
    const auto run_inheritance_scenario = [&](bool nested_under_carrier_instance) {
        const std::string ws_path = nested_under_carrier_instance
                                            ? "res://workstation_nested.jscn"
                                            : "res://workstation_direct.jscn";

        // Reload v1 tool from disk so its resource path is `res://tools/gripper.jscn`.
        Ref<PackedScene> tool_v1_disk = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://tools/gripper.jscn", "", ResourceFormatLoader::CacheMode::Replace));
        ASSERT_TRUE(tool_v1_disk.IsValid());

        if (nested_under_carrier_instance) {
            // Save base carrier robot (with mount Joint3Ds already present) as its own `.jscn`.
            DualArmBaseHandles carrier = BuildDualArmCarrier("CarrierScene", false);
            auto* l_mount = Object::New<Joint3D>();
            l_mount->SetName("left_tool");
            l_mount->SetJointType(JointType::Fixed);
            carrier.left_flange->AddChild(l_mount);
            auto* r_mount = Object::New<Joint3D>();
            r_mount->SetName("right_tool");
            r_mount->SetJointType(JointType::Fixed);
            carrier.right_flange->AddChild(r_mount);

            Ref<PackedScene> carrier_packed = MakeRef<PackedScene>();
            ASSERT_TRUE(carrier_packed->Pack(carrier.bot));
            ASSERT_TRUE(ResourceSaver::Save(carrier_packed, "res://robots/carrier.jscn"));

            Ref<PackedScene> carrier_disk = dynamic_pointer_cast<PackedScene>(
                    ResourceLoader::Load("res://robots/carrier.jscn", "", ResourceFormatLoader::CacheMode::Replace));
            ASSERT_TRUE(carrier_disk.IsValid());

            ScopedNode ws_root(Object::New<Node3D>());
            ws_root->SetName("WorkstationNested");
            auto* bot_inst = Object::PointerCastTo<Robot3D>(carrier_disk->Instantiate());
            ASSERT_NE(bot_inst, nullptr);
            bot_inst->SetSceneInstance(carrier_disk);
            ws_root->AddChild(bot_inst);

            auto* l_mount_node = Object::PointerCastTo<Joint3D>(
                    bot_inst->GetNodeOrNull(NodePath("torso/left_shoulder/left_upper_arm/left_elbow/left_forearm/left_flange_joint/left_flange/left_tool")));
            auto* r_mount_node = Object::PointerCastTo<Joint3D>(
                    bot_inst->GetNodeOrNull(NodePath("torso/right_shoulder/right_upper_arm/right_elbow/right_forearm/right_flange_joint/right_flange/right_tool")));
            ASSERT_NE(l_mount_node, nullptr);
            ASSERT_NE(r_mount_node, nullptr);

            auto* left_tool = Object::PointerCastTo<Robot3D>(tool_v1_disk->Instantiate());
            ASSERT_NE(left_tool, nullptr);
            left_tool->SetSceneInstance(tool_v1_disk);
            l_mount_node->AddChild(left_tool);

            auto* right_tool = Object::PointerCastTo<Robot3D>(tool_v1_disk->Instantiate());
            ASSERT_NE(right_tool, nullptr);
            right_tool->SetSceneInstance(tool_v1_disk);
            r_mount_node->AddChild(right_tool);

            ASSERT_TRUE(left_tool->SetPropertyOverride(
                    NodePath("palm/moving_jaw_joint"), "drive_stiffness", Variant(RealType(1350.0))));
            ASSERT_TRUE(left_tool->SetPropertyOverride(
                    NodePath("palm"), "gravity_compensation", Variant(RealType(0.5))));
            ASSERT_TRUE(right_tool->SetPropertyOverride(
                    NodePath("palm/moving_jaw_joint"), "drive_damping", Variant(RealType(77.0))));

            Ref<PackedScene> ws_packed = MakeRef<PackedScene>();
            ASSERT_TRUE(ws_packed->Pack(ws_root.get(), PackedScene::PackMode::Authoring));
            ASSERT_TRUE(ResourceSaver::Save(ws_packed, ws_path));
        } else {
            DualArmBaseHandles ws = BuildDualArmCarrier("WorkstationDirect", false);
            Robot3D* left_tool = MountToolOnFlange(ws.left_flange, "left_tool", tool_v1_disk);
            Robot3D* right_tool = MountToolOnFlange(ws.right_flange, "right_tool", tool_v1_disk);
            ASSERT_NE(left_tool, nullptr);
            ASSERT_NE(right_tool, nullptr);

            ASSERT_TRUE(left_tool->SetPropertyOverride(
                    NodePath("palm/moving_jaw_joint"), "drive_stiffness", Variant(RealType(1350.0))));
            ASSERT_TRUE(left_tool->SetPropertyOverride(
                    NodePath("palm"), "gravity_compensation", Variant(RealType(0.5))));
            ASSERT_TRUE(right_tool->SetPropertyOverride(
                    NodePath("palm/moving_jaw_joint"), "drive_damping", Variant(RealType(77.0))));

            Ref<PackedScene> ws_packed = MakeRef<PackedScene>();
            ASSERT_TRUE(ws_packed->Pack(ws.root.get(), PackedScene::PackMode::Authoring));
            ASSERT_TRUE(ResourceSaver::Save(ws_packed, ws_path));
        }

        // 2. Edit source `res://tools/gripper.jscn` on disk to v2!
        GripperParams v2_params = v1_params;
        v2_params.palm_mass = RealType(0.62);
        v2_params.palm_inertia_diag = {RealType(0.0031), RealType(0.0039), RealType(0.0024)};
        v2_params.palm_gravcomp = RealType(0.8);
        v2_params.jaw_stiffness = RealType(1150.0);
        v2_params.jaw_damping = RealType(64.0);
        v2_params.mimic_compliance = RealType(0.004 * 0.004);
        v2_params.imu_period = RealType(0.008);
        {
            Ref<PackedScene> tool_v2 = PackGripperAsset(v2_params);
            ASSERT_TRUE(ResourceSaver::Save(tool_v2, "res://tools/gripper.jscn"));
        }

        // 3. Cold-load workstation from disk (CacheMode::Ignore reads updated res://tools/gripper.jscn).
        Ref<PackedScene> ws_reloaded_scene = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(ws_path, "", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(ws_reloaded_scene.IsValid());
        ScopedNode ws_reloaded(ws_reloaded_scene->Instantiate());
        ASSERT_NE(ws_reloaded, nullptr);

        CompiledPhysicsScene compiled;
        std::string err;
        ASSERT_TRUE(PhysicsSceneCompiler::Compile(ws_reloaded.get(), &compiled, &err)) << err;
        ASSERT_EQ(compiled.snapshot.robots.size(), 1u);
        const PhysicsRobotSnapshot& r = compiled.snapshot.robots.front();

        const auto* l_palm = FindLink(r, "left_tool/palm");
        const auto* r_palm = FindLink(r, "right_tool/palm");
        const auto* l_jaw = FindJoint(r, "left_tool/moving_jaw_joint");
        const auto* r_jaw = FindJoint(r, "right_tool/moving_jaw_joint");
        const auto* l_mimic = FindJoint(r, "left_tool/counter_jaw_joint");
        const auto* r_mimic = FindJoint(r, "right_tool/counter_jaw_joint");
        const auto* l_imu = FindSensor(r, "left_tool/palm_imu");
        const auto* r_imu = FindSensor(r, "right_tool/palm_imu");
        ASSERT_NE(l_palm, nullptr);
        ASSERT_NE(r_palm, nullptr);
        ASSERT_NE(l_jaw, nullptr);
        ASSERT_NE(r_jaw, nullptr);
        ASSERT_NE(l_mimic, nullptr);
        ASSERT_NE(r_mimic, nullptr);
        ASSERT_NE(l_imu, nullptr);
        ASSERT_NE(r_imu, nullptr);

        // Un-overridden properties updated from source v2 on BOTH instances!
        EXPECT_NEAR(l_palm->mass, 0.62, 1e-5);
        EXPECT_NEAR(r_palm->mass, 0.62, 1e-5);
        EXPECT_NEAR((l_palm->inertia_diagonal - v2_params.palm_inertia_diag).norm(), 0.0, 1e-6);
        EXPECT_NEAR((r_palm->inertia_diagonal - v2_params.palm_inertia_diag).norm(), 0.0, 1e-6);
        EXPECT_NEAR(l_mimic->mimic_compliance, 0.004 * 0.004, 1e-7);
        EXPECT_NEAR(r_mimic->mimic_compliance, 0.004 * 0.004, 1e-7);
        EXPECT_NEAR(l_imu->sensor_period, 0.008, 1e-6);
        EXPECT_NEAR(r_imu->sensor_period, 0.008, 1e-6);

        // Per-instance local overrides preserved independently while opposite instance inherits v2!
        EXPECT_NEAR(l_jaw->drive_stiffness, 1350.0, 1e-4); // left override preserved
        EXPECT_NEAR(r_jaw->drive_stiffness, 1150.0, 1e-4); // right inherited v2
        EXPECT_NEAR(l_jaw->drive_damping, 64.0, 1e-4);     // left inherited v2
        EXPECT_NEAR(r_jaw->drive_damping, 77.0, 1e-4);     // right override preserved
        EXPECT_NEAR(l_palm->gravity_compensation, 0.5, 1e-5);  // left override preserved
        EXPECT_NEAR(r_palm->gravity_compensation, 0.8, 1e-5);  // right inherited v2

#if defined(GOBOT_HAS_MUJOCO)
        PhysicsSceneArtifact art;
        ASSERT_TRUE(PhysicsServer::CompileSceneArtifact(
                PhysicsBackendType::MuJoCoCpu, compiled.snapshot, {}, &art, &err)) << err;
        UniqueMjModel mj = LoadMuJoCoModelFromXml(art.content, &err);
        ASSERT_NE(mj, nullptr) << err;
        const int lp_id = mj_name2id(mj.get(), mjOBJ_BODY, "dual_arm_bot_left_tool/palm");
        const int rp_id = mj_name2id(mj.get(), mjOBJ_BODY, "dual_arm_bot_right_tool/palm");
        ASSERT_GE(lp_id, 0);
        ASSERT_GE(rp_id, 0);
        EXPECT_NEAR(mj->body_mass[lp_id], 0.62, 1e-5);
        EXPECT_NEAR(mj->body_mass[rp_id], 0.62, 1e-5);
        EXPECT_NEAR(mj->body_gravcomp[lp_id], 0.5, 1e-5);
        EXPECT_NEAR(mj->body_gravcomp[rp_id], 0.8, 1e-5);
        const int leq_id = mj_name2id(mj.get(), mjOBJ_EQUALITY, "dual_arm_bot_left_tool/counter_jaw_joint_mimic");
        ASSERT_GE(leq_id, 0);
        EXPECT_NEAR(mj->eq_solref[2 * leq_id + 0], 0.004, 1e-6);
#endif

        // Restore v1 on disk before the nested pass starts.
        Ref<PackedScene> tool_v1_reset = PackGripperAsset(v1_params);
        ASSERT_TRUE(ResourceSaver::Save(tool_v1_reset, "res://tools/gripper.jscn"));
    };

    run_inheritance_scenario(/*nested_under_carrier_instance=*/false);
    run_inheritance_scenario(/*nested_under_carrier_instance=*/true);
}

// ============================================================================
// Pillar 4: Reference Integrity (renaming a mount Joint3D auto-updates all
//           scoped internal references and explicitly rejects or warns on every
//           stale external reference in compiler, MuJoCo, runtime control,
//           planning, and SceneOverrideRepair — zero silent fallback).
// ============================================================================
TEST(ModularRobotAssemblyRegression, Pillar4_ReferenceIntegrity_MountJointRenameUpdatesOrExplicitlyErrors) {
    const Ref<PackedScene> gripper_scene = PackGripperAsset();
    DualArmBaseHandles h = BuildDualArmCarrier("RenameIntegrityScene", true);

    Joint3D* left_mount = nullptr;
    Joint3D* right_mount = nullptr;
    Robot3D* left_inst = MountToolOnFlange(h.left_flange, "left_tool", gripper_scene, &left_mount);
    Robot3D* right_inst = MountToolOnFlange(h.right_flange, "right_tool", gripper_scene, &right_mount);
    ASSERT_NE(left_mount, nullptr);
    ASSERT_NE(right_mount, nullptr);
    ASSERT_NE(left_inst, nullptr);
    ASSERT_NE(right_inst, nullptr);

    // Unscoped local child_link ("palm") must auto-resolve across mount rename.
    left_mount->SetChildLink("palm");
    ASSERT_TRUE(left_inst->SetPropertyOverride(
            NodePath("palm/moving_jaw_joint"), "drive_stiffness", Variant(RealType(1350.0))));

#if defined(GOBOT_HAS_PLANNING)
    // Plan a valid trajectory BEFORE renaming so we verify automatic Stale transition after rename.
    PlanningSceneBridge bridge;
    MotionPlanningSession planner(&bridge);
    planner.Update(h.root.get(), h.bot, /*scene_epoch=*/1, /*scene_change_version=*/1, false);
    ASSERT_TRUE(bridge.IsReady()) << bridge.GetLastSyncError();
    EXPECT_GE(bridge.FindLinkId("left_tool/palm"), 0);
    {
        Eigen::VectorXd start_q = bridge.GetCurrentJointPositions();
        Eigen::VectorXd goal_q = start_q;
        goal_q(0) -= 0.25;
        planner.SetStartJointPositions(start_q);
        planner.SetGoalJointPositions(goal_q);
        MotionPlanningConfig cfg = planner.GetConfig();
        cfg.end_effector_link = "left_tool/palm";
        cfg.use_all_joints = false;
        cfg.selected_joint_names = {"left_shoulder", "left_tool/moving_jaw_joint"};
        cfg.timeout_s = 5.0;
        planner.SetConfig(cfg);
        ASSERT_TRUE(planner.StartPlan()) << planner.GetDiagnostics().status_message;
        ASSERT_TRUE(planner.WaitForIdle(std::chrono::seconds(10)));
        planner.Update(h.root.get(), h.bot, 1, 1, false);
        ASSERT_EQ(planner.GetStatus(), MotionPlanningStatus::Ready)
                << planner.GetDiagnostics().status_message;
        EXPECT_TRUE(planner.IsTrajectoryExecutable());
    }
#endif

    // Part A: Rename mount Joint3D via RenameNodeCommand (Do -> verify -> Undo -> verify -> Redo).
    RenameNodeCommand rename_cmd(left_mount->GetInstanceId(), "left_gripper_mount");
    ASSERT_TRUE(rename_cmd.Do());
    EXPECT_EQ(left_mount->GetName(), "left_gripper_mount");

    CompiledPhysicsScene renamed_compiled;
    std::string err;
    ASSERT_TRUE(PhysicsSceneCompiler::Compile(h.root.get(), &renamed_compiled, &err)) << err;
    const PhysicsRobotSnapshot& rr = renamed_compiled.snapshot.robots.front();

    // Every internal scoped entity updated cleanly; zero stale `left_tool/` names remain.
    EXPECT_NE(FindLink(rr, "left_gripper_mount/palm"), nullptr);
    EXPECT_EQ(FindLink(rr, "left_tool/palm"), nullptr);
    const auto* renamed_mount_snap = FindJoint(rr, "left_gripper_mount");
    ASSERT_NE(renamed_mount_snap, nullptr);
    EXPECT_EQ(renamed_mount_snap->child_link, "left_gripper_mount/palm");

    const auto* renamed_jaw = FindJoint(rr, "left_gripper_mount/moving_jaw_joint");
    const auto* renamed_mimic = FindJoint(rr, "left_gripper_mount/counter_jaw_joint");
    const auto* renamed_imu = FindSensor(rr, "left_gripper_mount/palm_imu");
    ASSERT_NE(renamed_jaw, nullptr);
    ASSERT_NE(renamed_mimic, nullptr);
    ASSERT_NE(renamed_imu, nullptr);
    EXPECT_NEAR(renamed_jaw->drive_stiffness, 1350.0, 1e-4); // override preserved across rename
    EXPECT_EQ(renamed_mimic->mimic_joint, "left_gripper_mount/moving_jaw_joint");
    EXPECT_EQ(renamed_imu->link_name, "left_gripper_mount/palm");
    EXPECT_NE(FindJoint(rr, "right_tool/moving_jaw_joint"), nullptr);

    const bool has_updated_sub_excl = std::any_of(
            rr.collision_exclusions.begin(), rr.collision_exclusions.end(),
            [](const auto& p) {
                return p[0] == "left_gripper_mount/palm" && p[1] == "left_gripper_mount/moving_jaw";
            });
    EXPECT_TRUE(has_updated_sub_excl);
    for (const auto& l : rr.links) {
        EXPECT_EQ(l.name.rfind("left_tool/", 0), std::string::npos) << l.name;
    }
    for (const auto& j : rr.joints) {
        EXPECT_EQ(j.name.rfind("left_tool/", 0), std::string::npos) << j.name;
    }
    for (const auto& s : rr.sensors) {
        EXPECT_EQ(s.name.rfind("left_tool/", 0), std::string::npos) << s.name;
    }

    // Undo restores `left_tool/...`, Redo restores `left_gripper_mount/...`.
    ASSERT_TRUE(rename_cmd.Undo());
    EXPECT_EQ(left_mount->GetName(), "left_tool");
    {
        CompiledPhysicsScene undone;
        ASSERT_TRUE(PhysicsSceneCompiler::Compile(h.root.get(), &undone, &err)) << err;
        EXPECT_NE(FindJoint(undone.snapshot.robots.front(), "left_tool/moving_jaw_joint"), nullptr);
    }
    ASSERT_TRUE(rename_cmd.Do());
    EXPECT_EQ(left_mount->GetName(), "left_gripper_mount");

    // Part B-1: Runtime actuator control & batch step reject stale names explicitly.
#if defined(GOBOT_HAS_MUJOCO)
    {
        PhysicsServer server;
        Ref<PhysicsWorld> world = server.CreateWorld(PhysicsBackendType::MuJoCoCpu, {});
        ASSERT_TRUE(world->Build(renamed_compiled.snapshot)) << world->GetLastError();

        EXPECT_FALSE(world->SetJointControl(
                "dual_arm_bot", "left_tool/moving_jaw_joint", PhysicsJointControlMode::Position, RealType(0.02)));
        EXPECT_FALSE(world->GetLastError().empty());
        EXPECT_TRUE(world->SetJointControl(
                "dual_arm_bot", "left_gripper_mount/moving_jaw_joint", PhysicsJointControlMode::Position, RealType(0.02)));

        ASSERT_TRUE(world->ConfigureEnvironmentBatch(1));
        PhysicsRobotBatchStepResult res;

        PhysicsRobotBatchStepRequest stale_joint_req;
        stale_joint_req.robot_name = "dual_arm_bot";
        stale_joint_req.base_link = "torso";
        stale_joint_req.joint_names = {"left_tool/moving_jaw_joint"};
        stale_joint_req.target_positions = {RealType(0.0)};
        EXPECT_FALSE(world->StepRobotBatch(stale_joint_req, res));
        EXPECT_NE(world->GetLastError().find("left_tool/moving_jaw_joint"), std::string::npos)
                << world->GetLastError();

        PhysicsRobotBatchStepRequest stale_link_req;
        stale_link_req.robot_name = "dual_arm_bot";
        stale_link_req.base_link = "torso";
        stale_link_req.joint_names = {"left_gripper_mount/moving_jaw_joint"};
        stale_link_req.link_names = {"left_tool/palm"};
        stale_link_req.target_positions = {RealType(0.0)};
        EXPECT_FALSE(world->StepRobotBatch(stale_link_req, res));
        EXPECT_NE(world->GetLastError().find("left_tool/palm"), std::string::npos)
                << world->GetLastError();

        PhysicsRobotBatchStepRequest stale_sensor_req;
        stale_sensor_req.robot_name = "dual_arm_bot";
        stale_sensor_req.base_link = "torso";
        stale_sensor_req.joint_names = {"left_gripper_mount/moving_jaw_joint"};
        stale_sensor_req.sensor_names = {"left_tool/palm_imu"};
        stale_sensor_req.target_positions = {RealType(0.0)};
        EXPECT_FALSE(world->StepRobotBatch(stale_sensor_req, res));
        EXPECT_NE(world->GetLastError().find("left_tool/palm_imu"), std::string::npos)
                << world->GetLastError();

        PhysicsRobotBatchStepRequest updated_req;
        updated_req.robot_name = "dual_arm_bot";
        updated_req.base_link = "torso";
        updated_req.joint_names = {"left_gripper_mount/moving_jaw_joint"};
        updated_req.link_names = {"left_gripper_mount/palm"};
        updated_req.sensor_names = {"left_gripper_mount/palm_imu"};
        updated_req.target_positions = {RealType(0.01)};
        EXPECT_TRUE(world->StepRobotBatch(updated_req, res)) << world->GetLastError();
    }
#endif

    // Part B-2: Planning bridge & MotionPlanningSession reject stale EE/joint names & stale plan.
#if defined(GOBOT_HAS_PLANNING)
    {
        planner.Update(h.root.get(), h.bot, /*scene_epoch=*/1, /*scene_change_version=*/2, false);
        ASSERT_TRUE(bridge.IsReady()) << bridge.GetLastSyncError();
        EXPECT_EQ(bridge.FindLinkId("left_tool/palm"), -1);
        EXPECT_GE(bridge.FindLinkId("left_gripper_mount/palm"), 0);

        // Previously planned trajectory must be invalidated and cleared on topology rename!
        EXPECT_FALSE(planner.HasTrajectory());
        EXPECT_FALSE(planner.IsTrajectoryExecutable());
        EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Idle);

        // Set fresh start/goal on the renamed robot to exercise explicit stale-config rejection.
        Eigen::VectorXd start_q2 = bridge.GetCurrentJointPositions();
        Eigen::VectorXd goal_q2 = start_q2;
        goal_q2(0) -= 0.25;
        planner.SetStartJointPositions(start_q2);
        planner.SetGoalJointPositions(goal_q2);

        // Stale configured end_effector_link must fail explicitly (NO silent fallback to default EE)
        // for both StartPlan() and PushGoalToIKGhost() / CaptureGoalFromIKGhost().
        InteractiveIKGhostSession ghost(&bridge);
        std::string ghost_reason;
        EXPECT_FALSE(planner.PushGoalToIKGhost(&ghost, &ghost_reason));
        EXPECT_NE(ghost_reason.find("left_tool/palm"), std::string::npos) << ghost_reason;
        EXPECT_FALSE(ghost.IsEnabled());
        ghost_reason.clear();
        EXPECT_FALSE(planner.CaptureGoalFromIKGhost(ghost, &ghost_reason));
        EXPECT_NE(ghost_reason.find("left_tool/palm"), std::string::npos) << ghost_reason;

        EXPECT_FALSE(planner.StartPlan());
        EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Failed);
        EXPECT_NE(planner.GetDiagnostics().status_message.find("left_tool/palm"), std::string::npos)
                << planner.GetDiagnostics().status_message;

        // Fixing EE while leaving a partially stale selected_joint_names list must STILL fail explicitly
        // across StartPlan(), PushGoalToIKGhost(), and CaptureGoalFromIKGhost().
        MotionPlanningConfig partial_stale_cfg = planner.GetConfig();
        partial_stale_cfg.end_effector_link = "left_gripper_mount/palm";
        partial_stale_cfg.selected_joint_names = {"left_shoulder", "left_tool/moving_jaw_joint"};
        planner.SetConfig(partial_stale_cfg);
        ghost_reason.clear();
        EXPECT_FALSE(planner.PushGoalToIKGhost(&ghost, &ghost_reason));
        EXPECT_NE(ghost_reason.find("left_tool/moving_jaw_joint"), std::string::npos) << ghost_reason;
        EXPECT_FALSE(ghost.IsEnabled());
        ghost_reason.clear();
        EXPECT_FALSE(planner.CaptureGoalFromIKGhost(ghost, &ghost_reason));
        EXPECT_NE(ghost_reason.find("left_tool/moving_jaw_joint"), std::string::npos) << ghost_reason;

        EXPECT_FALSE(planner.StartPlan());
        EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Failed);
        EXPECT_NE(planner.GetDiagnostics().status_message.find("left_tool/moving_jaw_joint"), std::string::npos)
                << planner.GetDiagnostics().status_message;

        // Updating both EE and selected joints succeeds cleanly for both IK Ghost push and planning.
        MotionPlanningConfig updated_cfg = partial_stale_cfg;
        updated_cfg.selected_joint_names = {"left_shoulder", "left_gripper_mount/moving_jaw_joint"};
        planner.SetConfig(updated_cfg);
        ghost_reason.clear();
        EXPECT_TRUE(planner.PushGoalToIKGhost(&ghost, &ghost_reason)) << ghost_reason;
        EXPECT_TRUE(ghost.IsEnabled());
        ASSERT_TRUE(planner.StartPlan()) << planner.GetDiagnostics().status_message;
        ASSERT_TRUE(planner.WaitForIdle(std::chrono::seconds(10)));
        planner.Update(h.root.get(), h.bot, 1, 2, false);
        EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Ready)
                << planner.GetDiagnostics().status_message;
    }
#endif

    // Part B-3: Outer Robot3D collision_exclusions containing stale `left_tool/palm`.
    {
        h.bot->SetCollisionExclusions({{"left_forearm", "left_tool/palm"}});
        CompiledPhysicsScene stale_excl_compiled;
        ASSERT_TRUE(PhysicsSceneCompiler::Compile(h.root.get(), &stale_excl_compiled, &err)) << err;
        const bool has_excl_warn = std::any_of(
                stale_excl_compiled.diagnostics.begin(),
                stale_excl_compiled.diagnostics.end(),
                [](const PhysicsSceneCompileDiagnostic& d) {
                    return d.severity == PhysicsSceneCompileSeverity::Warning &&
                           d.message.find("left_tool/palm") != std::string::npos;
                });
        EXPECT_TRUE(has_excl_warn);
#if defined(GOBOT_HAS_MUJOCO)
        PhysicsSceneArtifact art;
        EXPECT_FALSE(PhysicsServer::CompileSceneArtifact(
                PhysicsBackendType::MuJoCoCpu, stale_excl_compiled.snapshot, {}, &art, &err));
        EXPECT_NE(err.find("Invalid collision exclusion"), std::string::npos) << err;
#endif
#if defined(GOBOT_HAS_PLANNING)
        PlanningSceneBridge check_bridge;
        std::string sync_err;
        EXPECT_FALSE(check_bridge.SyncFromScene(h.root.get(), h.bot, "", {}, &sync_err));
        EXPECT_NE(sync_err.find("Invalid collision exclusion"), std::string::npos) << sync_err;
#endif
        h.bot->SetCollisionExclusions({});
    }

    // Part B-4: External Joint3D.mimic_joint referencing stale `left_tool/moving_jaw_joint`.
    {
        auto* left_elbow = Object::PointerCastTo<Joint3D>(
                h.bot->GetNodeOrNull(NodePath("torso/left_shoulder/left_upper_arm/left_elbow")));
        ASSERT_NE(left_elbow, nullptr);
        left_elbow->SetMimicJoint("left_tool/moving_jaw_joint");
        CompiledPhysicsScene bad_mimic;
        EXPECT_FALSE(PhysicsSceneCompiler::Compile(h.root.get(), &bad_mimic, &err));
        EXPECT_NE(err.find("left_tool/moving_jaw_joint"), std::string::npos) << err;
        left_elbow->SetMimicJoint("");
    }

    // Part B-5: Hardcoded stale scoped child_link on mount Joint3D.
    {
        left_mount->SetChildLink("left_tool/palm");
        CompiledPhysicsScene bad_child_link;
        EXPECT_FALSE(PhysicsSceneCompiler::Compile(h.root.get(), &bad_child_link, &err));
        EXPECT_NE(err.find("left_tool/palm"), std::string::npos) << err;
        left_mount->SetChildLink("palm");
    }

    // Part B-6: PhysicsCoupling NodePath broken by mount Joint3D rename.
    {
        auto* coupling = Object::New<PhysicsCoupling>();
        coupling->SetName("tool_coupling");
        coupling->SetEnabled(true);
        coupling->SetTargetBodyPath(NodePath(
                "../dual_arm_bot/torso/left_shoulder/left_upper_arm/left_elbow/left_forearm/"
                "left_flange_joint/left_flange/left_tool/gripper_tool/palm"));
        h.root->AddChild(coupling);
        CompiledPhysicsScene bad_coupling;
        EXPECT_FALSE(PhysicsSceneCompiler::Compile(h.root.get(), &bad_coupling, &err));
        EXPECT_NE(err.find("PhysicsCoupling"), std::string::npos) << err;
        h.root->RemoveChild(coupling);
        Object::Delete(coupling);
    }

    // Part B-7: SceneOverrideRepair detects unresolved local tool attachment when base
    //           carrier.jscn renames its internal mount Joint3D (`left_tool` -> `left_gripper_mount`).
    {
        ScopedTempSceneProject repair_proj("rename_repair");
        ASSERT_TRUE(ResourceSaver::Save(gripper_scene, "res://tools/gripper.jscn"));
        Ref<PackedScene> tool_disk = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://tools/gripper.jscn", "", ResourceFormatLoader::CacheMode::Replace));
        ASSERT_TRUE(tool_disk.IsValid());

        auto save_carrier = [&](const std::string& left_mount_name) {
            DualArmBaseHandles c = BuildDualArmCarrier("Carrier", false);
            auto* lm = Object::New<Joint3D>();
            lm->SetName(left_mount_name);
            lm->SetJointType(JointType::Fixed);
            c.left_flange->AddChild(lm);
            Ref<PackedScene> cp = MakeRef<PackedScene>();
            EXPECT_TRUE(cp->Pack(c.bot));
            EXPECT_TRUE(ResourceSaver::Save(cp, "res://robots/carrier.jscn"));
        };
        save_carrier("left_tool");

        Ref<PackedScene> carrier_v1 = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://robots/carrier.jscn", "", ResourceFormatLoader::CacheMode::Replace));
        ASSERT_TRUE(carrier_v1.IsValid());

        ScopedNode host_root(Object::New<Node3D>());
        host_root->SetName("HostWorld");
        auto* carrier_inst = Object::PointerCastTo<Robot3D>(carrier_v1->Instantiate());
        ASSERT_NE(carrier_inst, nullptr);
        carrier_inst->SetSceneInstance(carrier_v1);
        host_root->AddChild(carrier_inst);

        auto* mount_node = Object::PointerCastTo<Joint3D>(carrier_inst->GetNodeOrNull(
                NodePath("torso/left_shoulder/left_upper_arm/left_elbow/left_forearm/left_flange_joint/left_flange/left_tool")));
        ASSERT_NE(mount_node, nullptr);
        auto* mounted_tool = Object::PointerCastTo<Robot3D>(tool_disk->Instantiate());
        ASSERT_NE(mounted_tool, nullptr);
        mounted_tool->SetSceneInstance(tool_disk);
        mount_node->AddChild(mounted_tool);

        Ref<PackedScene> host_packed = MakeRef<PackedScene>();
        ASSERT_TRUE(host_packed->Pack(host_root.get(), PackedScene::PackMode::Authoring));
        ASSERT_TRUE(ResourceSaver::Save(host_packed, "res://host_world.jscn"));

        // Now rename `left_tool` -> `left_gripper_mount` in source `carrier.jscn`.
        save_carrier("left_gripper_mount");

        Ref<PackedScene> host_reloaded_scene = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://host_world.jscn", "", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(host_reloaded_scene.IsValid());
        ScopedNode host_reloaded(host_reloaded_scene->Instantiate());
        ASSERT_NE(host_reloaded, nullptr);
        Node* reloaded_carrier = host_reloaded->GetNodeOrNull(NodePath("dual_arm_bot"));
        ASSERT_NE(reloaded_carrier, nullptr);

        const OverrideRepairPlan plan = BuildOverrideRepairPlan(reloaded_carrier);
        ASSERT_TRUE(plan.valid);
        const std::size_t total_attachment_repairs =
                plan.safe_attachments.size() + plan.manual_attachments.size();
        EXPECT_GE(total_attachment_repairs, 1u);
    }
}

// ============================================================================
// Pillar 5: Serialization Stability (multi-round disk save -> reload ->
//           instantiate -> compile produces zero JSON/property/artifact drift
//           in both Authoring and ExpandInstances pack modes).
// ============================================================================
TEST(ModularRobotAssemblyRegression, Pillar5_SerializationStability_MultiRoundSaveReloadRecompileZeroDrift) {
    ScopedTempSceneProject project("stability");

    {
        Ref<PackedScene> tool_packed = PackGripperAsset();
        ASSERT_TRUE(ResourceSaver::Save(tool_packed, "res://tools/gripper.jscn"));
    }
    Ref<PackedScene> tool_disk = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load("res://tools/gripper.jscn", "", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(tool_disk.IsValid());

    DualArmBaseHandles initial = BuildDualArmCarrier("StableWorkstation", true);
    Joint3D* l_mount = nullptr;
    Joint3D* r_mount = nullptr;
    Robot3D* l_tool = MountToolOnFlange(initial.left_flange, "left_tool", tool_disk, &l_mount);
    Robot3D* r_tool = MountToolOnFlange(initial.right_flange, "right_tool", tool_disk, &r_mount);
    ASSERT_NE(l_mount, nullptr);
    ASSERT_NE(r_mount, nullptr);
    ASSERT_NE(l_tool, nullptr);
    ASSERT_NE(r_tool, nullptr);

    // Non-axis-aligned mount rotations + distinct local overrides to stress quaternion & override round-trip.
    l_mount->SetQuaternion(MakeNonAxisAlignedQuat(RealType(0.31), RealType(-0.19), RealType(0.27)));
    r_mount->SetQuaternion(MakeNonAxisAlignedQuat(RealType(-0.23), RealType(0.14), RealType(-0.37)));
    ASSERT_TRUE(l_tool->SetPropertyOverride(
            NodePath("palm/moving_jaw_joint"), "drive_stiffness", Variant(RealType(1234.5))));
    ASSERT_TRUE(r_tool->SetPropertyOverride(
            NodePath("palm/moving_jaw_joint"), "drive_damping", Variant(RealType(58.25))));

    // Normalize random 5-char .jscn resource ID suffixes in encounter order while
    // preserving exact declaration-to-reference identity, key order, and numeric precision.
    const auto normalize_jscn_resource_ids = [](const std::string& raw_json) {
        std::unordered_map<std::string, std::string> id_map;
        const auto canonical_token = [&](const std::string& raw_id) {
            auto [it, inserted] = id_map.emplace(raw_id, "");
            if (inserted) {
                it->second = "RES_" + std::to_string(id_map.size() - 1);
            }
            return it->second;
        };
        std::string out = raw_json;
        const std::regex id_decl_re(R"re("__ID__": "([^"]+)")re");
        for (std::sregex_iterator it(raw_json.begin(), raw_json.end(), id_decl_re), end; it != end; ++it) {
            (void)canonical_token((*it)[1].str());
        }
        const std::regex ref_re(R"re((ExtResource|SubResource)\(([^)]+)\))re");
        for (std::sregex_iterator it(raw_json.begin(), raw_json.end(), ref_re), end; it != end; ++it) {
            (void)canonical_token((*it)[2].str());
        }
        // Replace longest raw IDs first to avoid partial substring collisions.
        std::vector<std::pair<std::string, std::string>> replacements(id_map.begin(), id_map.end());
        std::sort(replacements.begin(), replacements.end(), [](const auto& a, const auto& b) {
            return a.first.size() > b.first.size();
        });
        for (const auto& [raw_id, canon] : replacements) {
            std::size_t pos = 0;
            while ((pos = out.find(raw_id, pos)) != std::string::npos) {
                out.replace(pos, raw_id.size(), canon);
                pos += canon.size();
            }
        }
        return out;
    };

    auto verify_rounds = [&](PackedScene::PackMode mode, const std::string& file_name, int rounds) {
        const std::string res_path = "res://" + file_name;
        {
            Ref<PackedScene> first_pack = MakeRef<PackedScene>();
            ASSERT_TRUE(first_pack->Pack(initial.root.get(), mode));
            ASSERT_TRUE(ResourceSaver::Save(first_pack, res_path));
        }

        std::string canonical_json;
        CompiledPhysicsScene baseline_compiled;
        std::string baseline_digest;

        for (int round = 1; round <= rounds; ++round) {
            const std::string disk_json = normalize_jscn_resource_ids(project.ReadTextFile(file_name));
            ASSERT_FALSE(disk_json.empty()) << "round=" << round;
            if (round == 1) {
                canonical_json = disk_json;
            } else {
                EXPECT_EQ(disk_json, canonical_json)
                        << "Serialized .jscn drifted on round " << round;
            }

            Ref<PackedScene> loaded = dynamic_pointer_cast<PackedScene>(
                    ResourceLoader::Load(res_path, "", ResourceFormatLoader::CacheMode::Ignore));
            ASSERT_TRUE(loaded.IsValid()) << "round=" << round;
            ScopedNode inst(loaded->Instantiate());
            ASSERT_NE(inst, nullptr) << "round=" << round;

            CompiledPhysicsScene compiled;
            std::string err;
            ASSERT_TRUE(PhysicsSceneCompiler::Compile(inst.get(), &compiled, &err))
                    << "round=" << round << " err=" << err;

#if defined(GOBOT_HAS_MUJOCO)
            PhysicsSceneArtifact art;
            ASSERT_TRUE(PhysicsServer::CompileSceneArtifact(
                    PhysicsBackendType::MuJoCoCpu, compiled.snapshot, {}, &art, &err))
                    << "round=" << round << " err=" << err;
            if (round == 1) {
                baseline_digest = art.content_digest;
            } else {
                EXPECT_EQ(art.content_digest, baseline_digest)
                        << "MuJoCo artifact digest drifted on round " << round;
            }
#endif

            if (round == 1) {
                baseline_compiled = std::move(compiled);
            } else {
                const auto& r0 = baseline_compiled.snapshot.robots.front();
                const auto& rn = compiled.snapshot.robots.front();
                ASSERT_EQ(rn.links.size(), r0.links.size());
                ASSERT_EQ(rn.joints.size(), r0.joints.size());
                ASSERT_EQ(rn.sensors.size(), r0.sensors.size());
                EXPECT_EQ(rn.collision_exclusions, r0.collision_exclusions);
                for (std::size_t i = 0; i < r0.links.size(); ++i) {
                    EXPECT_EQ(rn.links[i].name, r0.links[i].name);
                    EXPECT_NEAR(rn.links[i].mass, r0.links[i].mass, 1e-6);
                    EXPECT_NEAR((rn.links[i].center_of_mass - r0.links[i].center_of_mass).norm(), 0.0, 1e-6);
                    EXPECT_NEAR((rn.links[i].inertia_diagonal - r0.links[i].inertia_diagonal).norm(), 0.0, 1e-6);
                    EXPECT_NEAR(QuatAngularErrorRad(
                                        rn.links[i].inertia_orientation, r0.links[i].inertia_orientation),
                                0.0,
                                1e-6);
                    EXPECT_NEAR((rn.links[i].global_transform.translation() -
                                 r0.links[i].global_transform.translation()).norm(),
                                0.0,
                                1e-5);
                    EXPECT_NEAR(QuatAngularErrorRad(
                                        Quaternion(rn.links[i].global_transform.linear()),
                                        Quaternion(r0.links[i].global_transform.linear())),
                                0.0,
                                1e-5);
                }
                for (std::size_t i = 0; i < r0.joints.size(); ++i) {
                    EXPECT_EQ(rn.joints[i].name, r0.joints[i].name);
                    EXPECT_NEAR(rn.joints[i].drive_stiffness, r0.joints[i].drive_stiffness, 1e-5);
                    EXPECT_NEAR(rn.joints[i].drive_damping, r0.joints[i].drive_damping, 1e-5);
                    EXPECT_EQ(rn.joints[i].mimic_joint, r0.joints[i].mimic_joint);
                    EXPECT_NEAR(rn.joints[i].mimic_compliance, r0.joints[i].mimic_compliance, 1e-7);
                    EXPECT_NEAR(rn.joints[i].mimic_damping_ratio, r0.joints[i].mimic_damping_ratio, 1e-6);
                    EXPECT_EQ(rn.joints[i].mimic_impedance.size(), r0.joints[i].mimic_impedance.size());
                }
            }

            // Re-pack and re-save for the next round!
            if (round < rounds) {
                Ref<PackedScene> repacked = MakeRef<PackedScene>();
                ASSERT_TRUE(repacked->Pack(inst.get(), mode)) << "round=" << round;
                ASSERT_TRUE(ResourceSaver::Save(repacked, res_path)) << "round=" << round;
            }
        }
    };

    verify_rounds(PackedScene::PackMode::Authoring, "stable_authoring.jscn", 4);
    verify_rounds(PackedScene::PackMode::ExpandInstances, "stable_expanded.jscn", 3);
}

TEST(ModularRobotAssemblyRegression, Pillar5b_ExactAuthoredEulerDegreesAndNegativeScale_ZeroDriftFromRound1) {
    ScopedTempSceneProject project("stability_exact_euler");

    {
        Ref<PackedScene> tool_packed = PackGripperAsset();
        ASSERT_TRUE(ResourceSaver::Save(tool_packed, "res://tools/gripper.jscn"));
    }
    Ref<PackedScene> tool_disk = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load("res://tools/gripper.jscn", "", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(tool_disk.IsValid());

    DualArmBaseHandles initial = BuildDualArmCarrier("ExactEulerWorkstation", true);
    Joint3D* l_mount = nullptr;
    Joint3D* r_mount = nullptr;
    Robot3D* l_tool = MountToolOnFlange(initial.left_flange, "left_tool", tool_disk, &l_mount);
    Robot3D* r_tool = MountToolOnFlange(initial.right_flange, "right_tool", tool_disk, &r_mount);
    ASSERT_NE(l_mount, nullptr);
    ASSERT_NE(r_mount, nullptr);
    ASSERT_NE(l_tool, nullptr);
    ASSERT_NE(r_tool, nullptr);

    // Combine both the f32 (-127.99079895019531) and f64 (-10.886198107485644) round-trip
    // drift counterexamples on live physics mounts and a mirrored non-physics marker node.
    const EulerAngle left_deg{
            static_cast<RealType>(-127.99079895019531),
            static_cast<RealType>(-10.886198107485644),
            static_cast<RealType>(15.458927154541016)};
    const EulerAngle right_deg{
            static_cast<RealType>(-10.886198107485644),
            static_cast<RealType>(-127.99079895019531),
            static_cast<RealType>(-21.1994384765625)};
    const Vector3 mirrored_scale{
            static_cast<RealType>(1.0),
            static_cast<RealType>(2.0),
            static_cast<RealType>(-3.0)};

    ASSERT_TRUE(
            (RAD_TO_DEG(DEG_TO_RAD(left_deg[0])) != left_deg[0]) ||
            (RAD_TO_DEG(DEG_TO_RAD(left_deg[1])) != left_deg[1]));

    l_mount->SetEulerDegree(left_deg);
    r_mount->SetEulerDegree(right_deg);

    auto* marker = Object::New<Node3D>();
    marker->SetName("mirrored_marker");
    marker->SetPosition({static_cast<RealType>(0.25), static_cast<RealType>(-0.5), static_cast<RealType>(0.75)});
    marker->SetEulerDegree(left_deg);
    marker->SetScale(mirrored_scale);
    initial.root->AddChild(marker);

    const NodePath l_mount_path(
            "dual_arm_bot/torso/left_shoulder/left_upper_arm/left_elbow/left_forearm/left_flange_joint/left_flange/left_tool");
    const NodePath r_mount_path(
            "dual_arm_bot/torso/right_shoulder/right_upper_arm/right_elbow/right_forearm/right_flange_joint/right_flange/right_tool");
    const NodePath marker_path("mirrored_marker");
    ASSERT_EQ(initial.root->GetNode(l_mount_path), l_mount);
    ASSERT_EQ(initial.root->GetNode(r_mount_path), r_mount);
    ASSERT_EQ(initial.root->GetNode(marker_path), marker);

    const auto normalize_jscn_resource_ids = [](const std::string& raw_json) {
        std::unordered_map<std::string, std::string> id_map;
        const auto canonical_token = [&](const std::string& raw_id) {
            auto [it, inserted] = id_map.emplace(raw_id, "");
            if (inserted) {
                it->second = "RES_" + std::to_string(id_map.size() - 1);
            }
            return it->second;
        };
        std::string out = raw_json;
        const std::regex id_decl_re(R"re("__ID__": "([^"]+)")re");
        for (std::sregex_iterator it(raw_json.begin(), raw_json.end(), id_decl_re), end; it != end; ++it) {
            (void)canonical_token((*it)[1].str());
        }
        const std::regex ref_re(R"re((ExtResource|SubResource)\(([^)]+)\))re");
        for (std::sregex_iterator it(raw_json.begin(), raw_json.end(), ref_re), end; it != end; ++it) {
            (void)canonical_token((*it)[2].str());
        }
        std::vector<std::pair<std::string, std::string>> replacements(id_map.begin(), id_map.end());
        std::sort(replacements.begin(), replacements.end(), [](const auto& a, const auto& b) {
            return a.first.size() > b.first.size();
        });
        for (const auto& [raw_id, canon] : replacements) {
            std::size_t pos = 0;
            while ((pos = out.find(raw_id, pos)) != std::string::npos) {
                out.replace(pos, raw_id.size(), canon);
                pos += canon.size();
            }
        }
        return out;
    };

    auto verify_rounds = [&](PackedScene::PackMode mode, const std::string& file_name, int rounds) {
        const std::string res_path = "res://" + file_name;
        {
            Ref<PackedScene> first_pack = MakeRef<PackedScene>();
            ASSERT_TRUE(first_pack->Pack(initial.root.get(), mode));
            ASSERT_TRUE(ResourceSaver::Save(first_pack, res_path));
        }

        std::string canonical_json;
#if defined(GOBOT_HAS_MUJOCO)
        std::string baseline_digest;
#endif

        for (int round = 1; round <= rounds; ++round) {
            const std::string disk_json = normalize_jscn_resource_ids(project.ReadTextFile(file_name));
            ASSERT_FALSE(disk_json.empty()) << "round=" << round;
            if (round == 1) {
                canonical_json = disk_json;
            } else {
                EXPECT_EQ(disk_json, canonical_json)
                        << "Serialized .jscn drifted on round " << round;
            }

            Ref<PackedScene> loaded = dynamic_pointer_cast<PackedScene>(
                    ResourceLoader::Load(res_path, "", ResourceFormatLoader::CacheMode::Ignore));
            ASSERT_TRUE(loaded.IsValid()) << "round=" << round;
            ScopedNode inst(loaded->Instantiate());
            ASSERT_NE(inst, nullptr) << "round=" << round;

            auto* inst_l_mount = Object::PointerCastTo<Node3D>(inst->GetNode(l_mount_path));
            auto* inst_r_mount = Object::PointerCastTo<Node3D>(inst->GetNode(r_mount_path));
            auto* inst_marker = Object::PointerCastTo<Node3D>(inst->GetNode(marker_path));
            ASSERT_NE(inst_l_mount, nullptr) << "round=" << round;
            ASSERT_NE(inst_r_mount, nullptr) << "round=" << round;
            ASSERT_NE(inst_marker, nullptr) << "round=" << round;

            EXPECT_EQ(inst_l_mount->GetEulerDegree(), left_deg) << "round=" << round;
            EXPECT_EQ(inst_r_mount->GetEulerDegree(), right_deg) << "round=" << round;
            EXPECT_EQ(inst_marker->GetEulerDegree(), left_deg) << "round=" << round;
            EXPECT_EQ(inst_marker->GetScale(), mirrored_scale) << "round=" << round;

            CompiledPhysicsScene compiled;
            std::string err;
            ASSERT_TRUE(PhysicsSceneCompiler::Compile(inst.get(), &compiled, &err))
                    << "round=" << round << " err=" << err;

#if defined(GOBOT_HAS_MUJOCO)
            PhysicsSceneArtifact art;
            ASSERT_TRUE(PhysicsServer::CompileSceneArtifact(
                    PhysicsBackendType::MuJoCoCpu, compiled.snapshot, {}, &art, &err))
                    << "round=" << round << " err=" << err;
            if (round == 1) {
                baseline_digest = art.content_digest;
            } else {
                EXPECT_EQ(art.content_digest, baseline_digest)
                        << "MuJoCo artifact digest drifted on round " << round;
            }
#endif

            if (round < rounds) {
                Ref<PackedScene> repacked = MakeRef<PackedScene>();
                ASSERT_TRUE(repacked->Pack(inst.get(), mode)) << "round=" << round;
                ASSERT_TRUE(ResourceSaver::Save(repacked, res_path)) << "round=" << round;
            }
        }
    };

    verify_rounds(PackedScene::PackMode::Authoring, "exact_euler_authoring.jscn", 4);
    verify_rounds(PackedScene::PackMode::ExpandInstances, "exact_euler_expanded.jscn", 3);
}

// ============================================================================
// Pillar 6: Tool Replacement (replacing ONLY left_tool with an alternate
//           articulated tool and then a 0-DoF rigid probe leaves right_tool's
//           overrides, physical parameters, MuJoCo dynamics, sensors, and
//           planning geometry completely unaffected, with zero ghost entities).
// ============================================================================
TEST(ModularRobotAssemblyRegression, Pillar6_ToolReplacement_SingleSideSwapPreservesOppositeArmPhysicsAndOverrides) {
    ScopedTempSceneProject project("replacement");

    {
        ASSERT_TRUE(ResourceSaver::Save(PackGripperAsset(), "res://tools/gripper.jscn"));
        ASSERT_TRUE(ResourceSaver::Save(PackRotaryClampAsset(), "res://tools/rotary_clamp.jscn"));
        ASSERT_TRUE(ResourceSaver::Save(PackRigidProbeAsset(), "res://tools/rigid_probe.jscn"));
    }
    Ref<PackedScene> gripper_disk = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load("res://tools/gripper.jscn", "", ResourceFormatLoader::CacheMode::Replace));
    Ref<PackedScene> clamp_disk = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load("res://tools/rotary_clamp.jscn", "", ResourceFormatLoader::CacheMode::Replace));
    Ref<PackedScene> probe_disk = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load("res://tools/rigid_probe.jscn", "", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(gripper_disk.IsValid());
    ASSERT_TRUE(clamp_disk.IsValid());
    ASSERT_TRUE(probe_disk.IsValid());

    DualArmBaseHandles h = BuildDualArmCarrier("ReplacementWorkstation", false);
    Joint3D* left_mount = nullptr;
    Joint3D* right_mount = nullptr;
    Robot3D* left_tool = MountToolOnFlange(h.left_flange, "left_tool", gripper_disk, &left_mount);
    Robot3D* right_tool = MountToolOnFlange(h.right_flange, "right_tool", gripper_disk, &right_mount);
    ASSERT_NE(left_mount, nullptr);
    ASSERT_NE(right_mount, nullptr);
    ASSERT_NE(left_tool, nullptr);
    ASSERT_NE(right_tool, nullptr);

    ASSERT_TRUE(left_tool->SetPropertyOverride(
            NodePath("palm/moving_jaw_joint"), "drive_stiffness", Variant(RealType(1111.0))));
    ASSERT_TRUE(right_tool->SetPropertyOverride(
            NodePath("palm/moving_jaw_joint"), "drive_stiffness", Variant(RealType(1420.0))));
    ASSERT_TRUE(right_tool->SetPropertyOverride(
            NodePath("palm/moving_jaw_joint"), "drive_damping", Variant(RealType(63.0))));

    // Capture right-arm baseline before any left-side replacement.
    CompiledPhysicsScene base_compiled;
    std::string err;
    ASSERT_TRUE(PhysicsSceneCompiler::Compile(h.root.get(), &base_compiled, &err)) << err;
    const PhysicsRobotSnapshot base_r = base_compiled.snapshot.robots.front();
    const auto base_right_palm = *FindLink(base_r, "right_tool/palm");
    const auto base_right_jaw = *FindJoint(base_r, "right_tool/moving_jaw_joint");
    const auto base_right_mimic = *FindJoint(base_r, "right_tool/counter_jaw_joint");
    const auto base_right_imu = *FindSensor(base_r, "right_tool/palm_imu");

    auto assert_right_arm_invariant = [&](const PhysicsRobotSnapshot& r) {
        const auto* rp = FindLink(r, "right_tool/palm");
        const auto* rj = FindJoint(r, "right_tool/moving_jaw_joint");
        const auto* rm = FindJoint(r, "right_tool/counter_jaw_joint");
        const auto* ri = FindSensor(r, "right_tool/palm_imu");
        ASSERT_NE(rp, nullptr);
        ASSERT_NE(rj, nullptr);
        ASSERT_NE(rm, nullptr);
        ASSERT_NE(ri, nullptr);
        EXPECT_NEAR(rp->mass, base_right_palm.mass, 1e-6);
        EXPECT_NEAR((rp->center_of_mass - base_right_palm.center_of_mass).norm(), 0.0, 1e-6);
        EXPECT_NEAR((rp->inertia_diagonal - base_right_palm.inertia_diagonal).norm(), 0.0, 1e-6);
        EXPECT_NEAR((rp->global_transform.translation() - base_right_palm.global_transform.translation()).norm(),
                    0.0,
                    1e-5);
        EXPECT_NEAR(rj->drive_stiffness, 1420.0, 1e-4);
        EXPECT_NEAR(rj->drive_damping, 63.0, 1e-4);
        EXPECT_EQ(rm->mimic_joint, "right_tool/moving_jaw_joint");
        EXPECT_NEAR(rm->mimic_compliance, base_right_mimic.mimic_compliance, 1e-7);
        EXPECT_NEAR(rm->mimic_damping_ratio, base_right_mimic.mimic_damping_ratio, 1e-6);
        EXPECT_EQ(ri->link_name, "right_tool/palm");
        EXPECT_NEAR(ri->sensor_period, base_right_imu.sensor_period, 1e-6);
    };

#if defined(GOBOT_HAS_MUJOCO)
    PhysicsServer server;
    PhysicsWorldSettings settings;
    settings.gravity = {0.0, 0.0, -9.81};
    settings.fixed_time_step = RealType(0.002);

    auto simulate_right_arm_response = [&](const PhysicsSceneSnapshot& snap) {
        Ref<PhysicsWorld> w = server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
        EXPECT_TRUE(w->Build(snap)) << w->GetLastError();
        EXPECT_TRUE(w->SetJointControl("dual_arm_bot", "right_shoulder", PhysicsJointControlMode::Position, RealType(0.20)));
        EXPECT_TRUE(w->SetJointControl("dual_arm_bot", "right_tool/moving_jaw_joint", PhysicsJointControlMode::Position, RealType(0.035)));
        for (int step = 0; step < 250; ++step) {
            EXPECT_TRUE(w->Step(settings.fixed_time_step).completed);
        }
        const PhysicsRobotState& st = w->GetSceneState().robots.front();
        return std::tuple<double, double, Vector3>{
                GetJointStatePos(st, "right_tool/moving_jaw_joint"),
                GetJointStatePos(st, "right_tool/counter_jaw_joint"),
                GetLinkStatePos(st, "right_tool/moving_jaw")};
    };

    const auto [base_rq_m, base_rq_f, base_rpos] = simulate_right_arm_response(base_compiled.snapshot);
    EXPECT_NEAR(base_rq_m, 0.035, 2e-3);
    EXPECT_NEAR(base_rq_f, 0.02 - 1.5 * base_rq_m, 2e-3);
#endif

    // Swap 1: Replace ONLY left_tool (`gripper.jscn` -> `rotary_clamp.jscn`), save & reload from disk!
    left_mount->RemoveChild(left_tool);
    Object::Delete(left_tool);
    auto* left_clamp = Object::PointerCastTo<Robot3D>(clamp_disk->Instantiate());
    ASSERT_NE(left_clamp, nullptr);
    left_clamp->SetSceneInstance(clamp_disk);
    left_mount->AddChild(left_clamp);
    left_tool = left_clamp;

    {
        Ref<PackedScene> saved = MakeRef<PackedScene>();
        ASSERT_TRUE(saved->Pack(h.root.get(), PackedScene::PackMode::Authoring));
        ASSERT_TRUE(ResourceSaver::Save(saved, "res://workstation_swap1.jscn"));
    }
    {
        Ref<PackedScene> reloaded_scene = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://workstation_swap1.jscn", "", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(reloaded_scene.IsValid());
        ScopedNode reloaded(reloaded_scene->Instantiate());
        ASSERT_NE(reloaded, nullptr);

        CompiledPhysicsScene swap1;
        ASSERT_TRUE(PhysicsSceneCompiler::Compile(reloaded.get(), &swap1, &err)) << err;
        const PhysicsRobotSnapshot& r1 = swap1.snapshot.robots.front();

        // Left side adopted rotary_clamp cleanly with zero ghost gripper_tool entities!
        EXPECT_NE(FindLink(r1, "left_tool/base_hub"), nullptr);
        EXPECT_NE(FindLink(r1, "left_tool/clamp_finger"), nullptr);
        EXPECT_NE(FindJoint(r1, "left_tool/clamp_hinge"), nullptr);
        EXPECT_NE(FindSensor(r1, "left_tool/hub_imu"), nullptr);
        EXPECT_EQ(FindLink(r1, "left_tool/palm"), nullptr);
        EXPECT_EQ(FindJoint(r1, "left_tool/moving_jaw_joint"), nullptr);
        EXPECT_EQ(FindJoint(r1, "left_tool/counter_jaw_joint"), nullptr);
        EXPECT_EQ(FindSensor(r1, "left_tool/palm_imu"), nullptr);

        assert_right_arm_invariant(r1);

#if defined(GOBOT_HAS_MUJOCO)
        const auto [rq_m, rq_f, rpos] = simulate_right_arm_response(swap1.snapshot);
        EXPECT_NEAR(rq_m, base_rq_m, 1e-4);
        EXPECT_NEAR(rq_f, base_rq_f, 1e-4);
        EXPECT_NEAR((rpos - base_rpos).norm(), 0.0, 1e-4);

        // Verify newly mounted left rotary_clamp actuates independently!
        Ref<PhysicsWorld> w1 = server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
        ASSERT_TRUE(w1->Build(swap1.snapshot)) << w1->GetLastError();
        ASSERT_TRUE(w1->SetJointControl("dual_arm_bot", "left_tool/clamp_hinge", PhysicsJointControlMode::Position, RealType(0.65)));
        ASSERT_TRUE(w1->SetJointControl("dual_arm_bot", "right_tool/moving_jaw_joint", PhysicsJointControlMode::Position, RealType(0.0)));
        for (int step = 0; step < 250; ++step) {
            ASSERT_TRUE(w1->Step(settings.fixed_time_step).completed);
        }
        const PhysicsRobotState& st1 = w1->GetSceneState().robots.front();
        EXPECT_NEAR(GetJointStatePos(st1, "left_tool/clamp_hinge"), 0.65, 5e-3);
        EXPECT_NEAR(GetJointStatePos(st1, "right_tool/moving_jaw_joint"), 0.0, 2e-3);
#endif
    }

    // Swap 2: Replace ONLY left_tool (`rotary_clamp.jscn` -> 0-DoF `rigid_probe.jscn`), save & reload!
    left_mount->RemoveChild(left_tool);
    Object::Delete(left_tool);
    auto* left_probe = Object::PointerCastTo<Robot3D>(probe_disk->Instantiate());
    ASSERT_NE(left_probe, nullptr);
    left_probe->SetSceneInstance(probe_disk);
    left_mount->AddChild(left_probe);

    {
        Ref<PackedScene> saved = MakeRef<PackedScene>();
        ASSERT_TRUE(saved->Pack(h.root.get(), PackedScene::PackMode::Authoring));
        ASSERT_TRUE(ResourceSaver::Save(saved, "res://workstation_swap2.jscn"));
    }
    {
        Ref<PackedScene> reloaded_scene = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://workstation_swap2.jscn", "", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(reloaded_scene.IsValid());
        ScopedNode reloaded(reloaded_scene->Instantiate());
        ASSERT_NE(reloaded, nullptr);

        CompiledPhysicsScene swap2;
        ASSERT_TRUE(PhysicsSceneCompiler::Compile(reloaded.get(), &swap2, &err)) << err;
        const PhysicsRobotSnapshot& r2 = swap2.snapshot.robots.front();

        EXPECT_NE(FindLink(r2, "left_tool/probe_tip"), nullptr);
        EXPECT_EQ(FindLink(r2, "left_tool/base_hub"), nullptr);
        EXPECT_EQ(FindJoint(r2, "left_tool/clamp_hinge"), nullptr);
        EXPECT_EQ(FindSensor(r2, "left_tool/hub_imu"), nullptr);

        assert_right_arm_invariant(r2);

#if defined(GOBOT_HAS_MUJOCO)
        const auto [rq_m, rq_f, rpos] = simulate_right_arm_response(swap2.snapshot);
        EXPECT_NEAR(rq_m, base_rq_m, 1e-4);
        EXPECT_NEAR(rq_f, base_rq_f, 1e-4);
        EXPECT_NEAR((rpos - base_rpos).norm(), 0.0, 1e-4);
#endif
    }
}

} // namespace gobot
