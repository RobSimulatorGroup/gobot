/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <Eigen/Geometry>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/resource_saver.hpp"
#include "gobot/core/object.hpp"
#include "gobot/physics/physics_server.hpp"
#include "gobot/scene/attachment_pad_3d.hpp"
#include "gobot/scene/collision_shape_3d.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/physics_settings.hpp"
#include "gobot/scene/resources/box_shape_3d.hpp"
#include "gobot/scene/resources/cylinder_shape_3d.hpp"
#include "gobot/scene/resources/joint_actuator_config.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/resources/sensor_noise_model.hpp"
#include "gobot/scene/rigid_body_3d.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/scene/scene_bundle_reader.hpp"
#include "gobot/scene/scene_descriptor.hpp"
#include "gobot/scene/scene_initializer.hpp"
#include "gobot/scene/sensor_3d.hpp"
#include "gobot/scene/terrain_3d.hpp"
#include "gobot/simulation/scene_bundle_runtime.hpp"
#include "gobot/simulation/simulation_server.hpp"

namespace {

using namespace gobot;

std::string UniqueTag(const std::string& base) {
#ifndef _WIN32
    return base + "_" + std::to_string(static_cast<long>(::getpid()));
#else
    return base;
#endif
}

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(const std::string& tag) {
        dir = std::filesystem::temp_directory_path() / ("gobot_s47b2_" + UniqueTag(tag));
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

struct TempProject {
    std::filesystem::path dir;
    ProjectSettings settings{false};
    explicit TempProject(const std::string& tag) {
        dir = std::filesystem::temp_directory_path() / ("gobot_s47b2_proj_" + UniqueTag(tag));
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir);
        EXPECT_TRUE(settings.SetProjectPath(dir.string()));
        SceneInitializer::Init();
    }
    ~TempProject() {
        SceneInitializer::Destroy();
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

std::string ReadWholeFile(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void WriteWholeFile(const std::filesystem::path& path, const std::string& content) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    ofs.flush();
}

Ref<BoxShape3D> MakeBox(double sx, double sy, double sz) {
    auto b = MakeRef<BoxShape3D>();
    b->SetSize(Vector3(static_cast<RealType>(sx), static_cast<RealType>(sy), static_cast<RealType>(sz)));
    return b;
}

// Re-signs scene_descriptor.v1.json, manifest.json, and manifest.sha256 for synthetic negative-control
// or MuJoCo-OFF bundle tests.
void ReSignBundleDirectory(const std::filesystem::path& bundle_dir) {
    Json manifest = Json::parse(ReadWholeFile(bundle_dir / "manifest.json"));
    std::map<std::string, std::string> sha_inventory;
    for (Json& item : manifest["files"]) {
        const std::string rel = item["relpath"].get<std::string>();
        const std::string bytes = ReadWholeFile(bundle_dir / rel);
        const std::string sha = ReadOnlySceneExtractor::ComputeSha256Hex(bytes);
        item["bytes"] = static_cast<std::uint64_t>(bytes.size());
        item["sha256"] = sha;
        sha_inventory[rel] = sha;
        if (rel == "scene_descriptor.v1.json") {
            manifest["descriptor_sha256"] = sha;
        }
        if (manifest.contains("compiled_mujoco_xml_relpath") &&
            manifest["compiled_mujoco_xml_relpath"].is_string() &&
            manifest["compiled_mujoco_xml_relpath"].get<std::string>() == rel) {
            manifest["compiled_mujoco_xml_sha256"] = sha;
        }
    }
    const std::string manifest_text = manifest.dump(2) + "\n";
    WriteWholeFile(bundle_dir / "manifest.json", manifest_text);
    sha_inventory["manifest.json"] = ReadOnlySceneExtractor::ComputeSha256Hex(manifest_text);

    std::ostringstream sha_file;
    for (const auto& [rel, sha] : sha_inventory) {
        sha_file << sha << "  " << rel << "\n";
    }
    WriteWholeFile(bundle_dir / "manifest.sha256", sha_file.str());
}

// Builds a rich headless runtime test workcell:
//   - Custom PhysicsSettings: fixed_time_step = 0.004 s (250 Hz != 200 Hz default), gravity = -9.80665
//   - Static table_top loose collision shape + floor_terrain box
//   - Articulated robot "arm_bot":
//       * VirtualRoot "mount_frame" at non-identity pose
//       * Physical "base_link" (fixed)
//       * "shoulder_joint" (Revolute, Position drive, reference_position != initial_position,
//         initial_velocity != 0, JointActuatorConfig with command_delay_steps=2,
//         command_slew_rate=3.0, command_deadband=0.002)
//       * "upper_link" -> "wrist_joint" (Revolute, Effort drive, initial_position != 0)
//       * "wrist_link" with IMU sensor and AttachmentPad3D "suction_pad" (downward normal -Z,
//         positioned 6 mm above payload_box top face so engagement succeeds immediately!)
//   - Dynamic standalone RigidBody3D "payload_box" (1.2 kg) resting on table_top under suction_pad
//   - Floating robot "free_drone" with non-identity quaternion and initial linear/angular velocities
Node3D* CreateRuntimeTestWorkcell(double fixed_dt_s = 0.004) {
    auto* root = Object::New<Node3D>();
    root->SetName("RuntimeWorkcell");
    root->SetStableId("runtime_workcell");

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetFixedTimeStep(static_cast<RealType>(fixed_dt_s));
    ps->SetGravity(Vector3(0.0, 0.0, static_cast<RealType>(-9.80665)));
    root->AddChild(ps);

    // Static support table top surface at z = 0.0
    auto* table_col = Object::New<CollisionShape3D>();
    table_col->SetName("table_top");
    table_col->SetStableId("table_top");
    table_col->SetPosition(Vector3(0.0, 0.0, static_cast<RealType>(-0.05)));
    table_col->SetShape(MakeBox(3.0, 3.0, 0.10));
    root->AddChild(table_col);

    auto* terrain = Object::New<Terrain3D>();
    terrain->SetName("floor_terrain");
    terrain->SetStableId("floor_terrain");
    TerrainBox tb;
    tb.center = Vector3(0.0, 0.0, static_cast<RealType>(-0.6));
    tb.size = Vector3(4.0, 4.0, static_cast<RealType>(0.2));
    terrain->SetBoxes({tb});
    root->AddChild(terrain);

    // Articulated arm robot
    auto* robot = Object::New<Robot3D>();
    robot->SetName("arm_bot");
    robot->SetStableId("arm_bot");
    root->AddChild(robot);

    auto* vroot = Object::New<Link3D>();
    vroot->SetName("mount_frame");
    vroot->SetStableId("mount_frame");
    vroot->SetRole(LinkRole::VirtualRoot);
    vroot->SetPosition(Vector3(static_cast<RealType>(0.1), static_cast<RealType>(-0.1), static_cast<RealType>(0.05)));
    robot->AddChild(vroot);

    auto* base = Object::New<Link3D>();
    base->SetName("base_link");
    base->SetStableId("base_link");
    base->SetPosition(Vector3(0.0, 0.0, static_cast<RealType>(0.35)));
    base->SetHasInertial(true);
    base->SetMass(static_cast<RealType>(6.0));
    base->SetInertiaDiagonal(Vector3(0.05, 0.05, 0.05));
    auto* base_col = Object::New<CollisionShape3D>();
    base_col->SetName("base_col");
    base_col->SetStableId("base_col");
    base_col->SetShape(MakeBox(0.14, 0.14, 0.14));
    base->AddChild(base_col);
    vroot->AddChild(base);

    // Upper link extending to x = 0.35, z = 0.35
    auto* upper = Object::New<Link3D>();
    upper->SetName("upper_link");
    upper->SetStableId("upper_link");
    upper->SetPosition(Vector3(static_cast<RealType>(0.35), 0.0, 0.0));
    upper->SetHasInertial(true);
    upper->SetMass(static_cast<RealType>(1.8));
    upper->SetInertiaDiagonal(Vector3(0.015, 0.015, 0.01));
    auto* upper_col = Object::New<CollisionShape3D>();
    upper_col->SetName("upper_col");
    upper_col->SetStableId("upper_col");
    upper_col->SetShape(MakeBox(0.12, 0.08, 0.08));
    upper->AddChild(upper_col);
    base->AddChild(upper);

    auto* shoulder = Object::New<Joint3D>();
    shoulder->SetName("shoulder_joint");
    shoulder->SetStableId("shoulder_joint");
    shoulder->SetParentLink("base_link");
    shoulder->SetChildLink("upper_link");
    shoulder->SetJointType(JointType::Revolute);
    shoulder->SetAxis(Vector3(0.0, 1.0, 0.0));
    shoulder->SetLowerLimit(static_cast<RealType>(-1.4));
    shoulder->SetUpperLimit(static_cast<RealType>(1.4));
    shoulder->SetControlLowerLimit(static_cast<RealType>(-1.4));
    shoulder->SetControlUpperLimit(static_cast<RealType>(1.4));
    shoulder->SetForceLowerLimit(static_cast<RealType>(-60.0));
    shoulder->SetForceUpperLimit(static_cast<RealType>(60.0));
    shoulder->SetDamping(static_cast<RealType>(0.4));
    shoulder->SetArmature(static_cast<RealType>(0.02));
    shoulder->SetDriveMode(JointDriveMode::Position);
    shoulder->SetDriveStiffness(static_cast<RealType>(140.0));
    shoulder->SetDriveDamping(static_cast<RealType>(12.0));
    shoulder->SetJointReferencePosition(static_cast<RealType>(0.05));
    shoulder->SetInitialPosition(static_cast<RealType>(0.22));
    shoulder->SetInitialVelocity(static_cast<RealType>(-0.08));
    {
        auto act_cfg = MakeRef<JointActuatorConfig>();
        act_cfg->SetCommandDelaySteps(2);
        act_cfg->SetCommandDeadband(static_cast<RealType>(0.002));
        act_cfg->SetCommandSlewRate(static_cast<RealType>(3.0));
        shoulder->SetActuatorConfig(act_cfg);
    }
    upper->AddChild(shoulder);

    // Wrist link offset at (0.0, 0.0, -0.14) from upper_link -> world (0.45, -0.1, 0.26) when q=0.
    // Separate tool robot "gantry_bot" below provides an exact vertical pad aligned over payload_box
    // so attachment pad engagement is geometrically guaranteed regardless of arm_bot initial angle.
    auto* wrist = Object::New<Link3D>();
    wrist->SetName("wrist_link");
    wrist->SetStableId("wrist_link");
    wrist->SetPosition(Vector3(0.0, 0.0, static_cast<RealType>(0.16)));
    wrist->SetHasInertial(true);
    wrist->SetMass(static_cast<RealType>(0.8));
    wrist->SetInertiaDiagonal(Vector3(0.004, 0.004, 0.003));
    auto* wrist_col = Object::New<CollisionShape3D>();
    wrist_col->SetName("wrist_cyl");
    wrist_col->SetStableId("wrist_cyl");
    auto cyl = MakeRef<CylinderShape3D>();
    cyl->SetRadius(static_cast<RealType>(0.03));
    cyl->SetHeight(static_cast<RealType>(0.05));
    wrist_col->SetShape(cyl);
    wrist->AddChild(wrist_col);

    auto* imu = Object::New<IMUSensor3D>();
    imu->SetName("wrist_imu");
    imu->SetStableId("wrist_imu");
    wrist->AddChild(imu);
    upper->AddChild(wrist);

    auto* wrist_joint = Object::New<Joint3D>();
    wrist_joint->SetName("wrist_joint");
    wrist_joint->SetStableId("wrist_joint");
    wrist_joint->SetParentLink("upper_link");
    wrist_joint->SetChildLink("wrist_link");
    wrist_joint->SetJointType(JointType::Revolute);
    wrist_joint->SetAxis(Vector3(0.0, 0.0, 1.0));
    wrist_joint->SetLowerLimit(static_cast<RealType>(-1.5));
    wrist_joint->SetUpperLimit(static_cast<RealType>(1.5));
    wrist_joint->SetEffortLimit(static_cast<RealType>(25.0));
    wrist_joint->SetDamping(static_cast<RealType>(0.2));
    wrist_joint->SetDriveMode(JointDriveMode::Motor);
    wrist_joint->SetInitialPosition(static_cast<RealType>(-0.18));
    wrist_joint->SetInitialVelocity(static_cast<RealType>(0.12));
    wrist->AddChild(wrist_joint);

    // Vertical prismatic gantry robot with downward suction pad positioned 5 mm above payload_box.
    auto* gantry = Object::New<Robot3D>();
    gantry->SetName("gantry_bot");
    gantry->SetStableId("gantry_bot");
    root->AddChild(gantry);

    auto* gantry_base = Object::New<Link3D>();
    gantry_base->SetName("gantry_base");
    gantry_base->SetStableId("gantry_base");
    gantry_base->SetPosition(Vector3(static_cast<RealType>(0.90), 0.0, static_cast<RealType>(0.65)));
    gantry_base->SetHasInertial(true);
    gantry_base->SetMass(static_cast<RealType>(5.0));
    gantry_base->SetInertiaDiagonal(Vector3(0.05, 0.05, 0.05));
    auto* gantry_base_col = Object::New<CollisionShape3D>();
    gantry_base_col->SetName("gantry_base_col");
    gantry_base_col->SetStableId("gantry_base_col");
    gantry_base_col->SetShape(MakeBox(0.10, 0.10, 0.10));
    gantry_base->AddChild(gantry_base_col);
    gantry->AddChild(gantry_base);

    // Carriage at world z = 0.245; pad bottom at local z = -0.04 => world z = 0.205
    // (5 mm above payload_box top face at z = 0.200).
    auto* carriage = Object::New<Link3D>();
    carriage->SetName("carriage_link");
    carriage->SetStableId("carriage_link");
    carriage->SetPosition(Vector3(0.0, 0.0, static_cast<RealType>(-0.405)));
    carriage->SetHasInertial(true);
    carriage->SetMass(static_cast<RealType>(1.0));
    carriage->SetInertiaDiagonal(Vector3(0.01, 0.01, 0.01));
    auto* carriage_col = Object::New<CollisionShape3D>();
    carriage_col->SetName("carriage_col");
    carriage_col->SetStableId("carriage_col");
    carriage_col->SetShape(MakeBox(0.08, 0.08, 0.06));
    carriage->AddChild(carriage_col);

    auto* pad = Object::New<AttachmentPad3D>();
    pad->SetName("suction_pad");
    pad->SetStableId("suction_pad");
    pad->SetPosition(Vector3(0.0, 0.0, static_cast<RealType>(-0.04)));
    pad->SetPadNormal(Vector3(0.0, 0.0, static_cast<RealType>(-1.0)));
    pad->SetPadRadius(static_cast<RealType>(0.025));
    pad->SetEngagementDistance(static_cast<RealType>(0.025));
    pad->SetMaxAlignmentAngleDeg(static_cast<RealType>(25.0));
    pad->SetMinEngagedPoints(1);
    pad->SetMaxNormalTensionN(static_cast<RealType>(80.0));
    pad->SetMaxTangentialShearN(static_cast<RealType>(40.0));
    pad->SetMaxTotalForceN(static_cast<RealType>(95.0));
    pad->SetMaxPeelMomentNm(static_cast<RealType>(6.0));
    pad->SetMaxTwistMomentNm(static_cast<RealType>(5.0));
    pad->SetMaxTotalTorqueNm(static_cast<RealType>(8.0));
    pad->SetOverloadBreakTimeS(static_cast<RealType>(0.03));
    carriage->AddChild(pad);
    gantry_base->AddChild(carriage);

    auto* lift_joint = Object::New<Joint3D>();
    lift_joint->SetName("lift_joint");
    lift_joint->SetStableId("lift_joint");
    lift_joint->SetParentLink("gantry_base");
    lift_joint->SetChildLink("carriage_link");
    lift_joint->SetJointType(JointType::Prismatic);
    lift_joint->SetAxis(Vector3(0.0, 0.0, 1.0));
    lift_joint->SetLowerLimit(static_cast<RealType>(-0.10));
    lift_joint->SetUpperLimit(static_cast<RealType>(0.35));
    lift_joint->SetControlLowerLimit(static_cast<RealType>(-0.10));
    lift_joint->SetControlUpperLimit(static_cast<RealType>(0.35));
    lift_joint->SetForceLowerLimit(static_cast<RealType>(-200.0));
    lift_joint->SetForceUpperLimit(static_cast<RealType>(200.0));
    lift_joint->SetDriveMode(JointDriveMode::Position);
    lift_joint->SetDriveStiffness(static_cast<RealType>(800.0));
    lift_joint->SetDriveDamping(static_cast<RealType>(45.0));
    lift_joint->SetInitialPosition(static_cast<RealType>(0.0));
    carriage->AddChild(lift_joint);

    // Dynamic payload box resting on table_top (height 0.20 => center z = 0.10, top z = 0.20)
    auto* payload = Object::New<RigidBody3D>();
    payload->SetName("payload_box");
    payload->SetStableId("payload_box");
    payload->SetPosition(Vector3(static_cast<RealType>(0.90), 0.0, static_cast<RealType>(0.10)));
    payload->SetMass(static_cast<RealType>(1.2));
    payload->SetInertiaDiagonal(Vector3(0.008, 0.008, 0.008));
    auto* payload_col = Object::New<CollisionShape3D>();
    payload_col->SetName("payload_col");
    payload_col->SetStableId("payload_col");
    payload_col->SetShape(MakeBox(0.18, 0.18, 0.20));
    payload->AddChild(payload_col);
    root->AddChild(payload);

    // Floating-base robot with tilted orientation and non-zero initial velocities
    auto* drone = Object::New<Robot3D>();
    drone->SetName("free_drone");
    drone->SetStableId("free_drone");
    root->AddChild(drone);

    auto* drone_body = Object::New<Link3D>();
    drone_body->SetName("chassis");
    drone_body->SetStableId("free_drone_chassis");
    drone_body->SetPosition(Vector3(static_cast<RealType>(-0.85), static_cast<RealType>(0.45), static_cast<RealType>(0.60)));
    Quaternion tilt(Eigen::AngleAxis<RealType>(static_cast<RealType>(0.35), Vector3(1.0, 0.0, 0.0)));
    tilt.normalize();
    drone_body->SetQuaternion(tilt);
    drone_body->SetHasInertial(true);
    drone_body->SetMass(static_cast<RealType>(0.9));
    drone_body->SetInertiaDiagonal(Vector3(0.006, 0.006, 0.006));
    drone_body->SetInitialLinearVelocity(Vector3(static_cast<RealType>(0.12), static_cast<RealType>(-0.05), static_cast<RealType>(0.02)));
    drone_body->SetInitialAngularVelocity(Vector3(static_cast<RealType>(0.2), static_cast<RealType>(-0.3), static_cast<RealType>(0.15)));
    auto* drone_col = Object::New<CollisionShape3D>();
    drone_col->SetName("drone_col");
    drone_col->SetStableId("drone_col");
    drone_col->SetShape(MakeBox(0.16, 0.16, 0.08));
    drone_body->AddChild(drone_col);
    drone->AddChild(drone_body);

    auto* drone_joint = Object::New<Joint3D>();
    drone_joint->SetName("root_free");
    drone_joint->SetStableId("free_drone_root_free");
    drone_joint->SetChildLink("chassis");
    drone_joint->SetJointType(JointType::Floating);
    drone_body->AddChild(drone_joint);

    return root;
}

bool ExportWorkcellBundle(Node3D* root,
                          const std::filesystem::path& bundle_dir,
                          bool include_mujoco_artifact,
                          std::string* out_error = nullptr) {
    ReadOnlySceneExportOptions opts;
    opts.require_double_precision = true;
    opts.include_compiled_mujoco_artifact = include_mujoco_artifact;
    opts.require_authored_stable_ids = true;
    opts.check_initial_self_contacts = false;
    ReadOnlySceneExportResult exported =
            ReadOnlySceneExtractor::Extract(root, "res://runtime_workcell.jscn", opts);
    if (!exported.ok) {
        if (out_error) *out_error = exported.error;
        return false;
    }
    ReadOnlySceneBundleWriteOptions wopts;
    wopts.overwrite_existing = true;
    return ReadOnlySceneExtractor::WriteBundle(exported, bundle_dir.string(), out_error, wopts);
}

SceneBundleRuntimeLoadOptions MakeRuntimeLoadOptions(bool start_paused = true) {
    SceneBundleRuntimeLoadOptions opts;
    opts.allow_f32_preview = false;
    opts.start_paused = start_paused;
    return opts;
}

void ExpectObservationsBitExact(const BundleRuntimeObservation& a,
                               const BundleRuntimeObservation& b,
                               bool compare_episode = true,
                               const std::string& context = {}) {
    SCOPED_TRACE(context);
    EXPECT_EQ(a.loaded, b.loaded);
    if (compare_episode) {
        EXPECT_EQ(a.episode, b.episode);
    }
    EXPECT_EQ(a.tick, b.tick);
    EXPECT_EQ(a.sim_time_s, b.sim_time_s);
    EXPECT_EQ(a.fixed_time_step_s, b.fixed_time_step_s);
    EXPECT_EQ(a.faulted, b.faulted);
    EXPECT_EQ(a.state_valid, b.state_valid);
    EXPECT_EQ(a.preview_f32, b.preview_f32);
    EXPECT_EQ(a.bundle_digest, b.bundle_digest);
    ASSERT_EQ(a.robots.size(), b.robots.size());
    for (std::size_t ri = 0; ri < a.robots.size(); ++ri) {
        const auto& ra = a.robots[ri];
        const auto& rb = b.robots[ri];
        EXPECT_EQ(ra.name, rb.name);
        EXPECT_EQ(ra.stable_id, rb.stable_id);
        ASSERT_EQ(ra.links.size(), rb.links.size());
        for (std::size_t li = 0; li < ra.links.size(); ++li) {
            EXPECT_EQ(ra.links[li].name, rb.links[li].name);
            EXPECT_EQ(ra.links[li].position_m, rb.links[li].position_m);
            EXPECT_EQ(ra.links[li].quaternion_wxyz, rb.links[li].quaternion_wxyz);
            EXPECT_EQ(ra.links[li].linear_velocity_world_mps, rb.links[li].linear_velocity_world_mps);
            EXPECT_EQ(ra.links[li].angular_velocity_world_radps, rb.links[li].angular_velocity_world_radps);
        }
        ASSERT_EQ(ra.joints.size(), rb.joints.size());
        for (std::size_t ji = 0; ji < ra.joints.size(); ++ji) {
            EXPECT_EQ(ra.joints[ji].name, rb.joints[ji].name);
            EXPECT_EQ(ra.joints[ji].position, rb.joints[ji].position);
            EXPECT_EQ(ra.joints[ji].velocity, rb.joints[ji].velocity);
            EXPECT_EQ(ra.joints[ji].effort, rb.joints[ji].effort);
            EXPECT_EQ(ra.joints[ji].applied_effort, rb.joints[ji].applied_effort);
            EXPECT_EQ(ra.joints[ji].control_mode, rb.joints[ji].control_mode);
            EXPECT_EQ(ra.joints[ji].target_position, rb.joints[ji].target_position);
            EXPECT_EQ(ra.joints[ji].target_velocity, rb.joints[ji].target_velocity);
            EXPECT_EQ(ra.joints[ji].target_effort, rb.joints[ji].target_effort);
            EXPECT_EQ(ra.joints[ji].commanded_target, rb.joints[ji].commanded_target);
            EXPECT_EQ(ra.joints[ji].applied_target, rb.joints[ji].applied_target);
            EXPECT_EQ(ra.joints[ji].tracking_error, rb.joints[ji].tracking_error);
            EXPECT_EQ(ra.joints[ji].command_delayed, rb.joints[ji].command_delayed);
            EXPECT_EQ(ra.joints[ji].command_rate_limited, rb.joints[ji].command_rate_limited);
            EXPECT_EQ(ra.joints[ji].effort_saturated, rb.joints[ji].effort_saturated);
        }
        ASSERT_EQ(ra.sensors.size(), rb.sensors.size());
        for (std::size_t si = 0; si < ra.sensors.size(); ++si) {
            EXPECT_EQ(ra.sensors[si].name, rb.sensors[si].name);
            EXPECT_EQ(ra.sensors[si].timestamp_s, rb.sensors[si].timestamp_s);
            EXPECT_EQ(ra.sensors[si].sample_count, rb.sensors[si].sample_count);
            EXPECT_EQ(ra.sensors[si].values, rb.sensors[si].values);
        }
    }
    ASSERT_EQ(a.contacts.size(), b.contacts.size());
    for (std::size_t ci = 0; ci < a.contacts.size(); ++ci) {
        EXPECT_EQ(a.contacts[ci].robot_name, b.contacts[ci].robot_name);
        EXPECT_EQ(a.contacts[ci].link_name, b.contacts[ci].link_name);
        EXPECT_EQ(a.contacts[ci].other_robot_name, b.contacts[ci].other_robot_name);
        EXPECT_EQ(a.contacts[ci].other_link_name, b.contacts[ci].other_link_name);
        EXPECT_EQ(a.contacts[ci].position_m, b.contacts[ci].position_m);
        EXPECT_EQ(a.contacts[ci].normal, b.contacts[ci].normal);
        EXPECT_EQ(a.contacts[ci].force_n, b.contacts[ci].force_n);
        EXPECT_EQ(a.contacts[ci].normal_force_n, b.contacts[ci].normal_force_n);
        EXPECT_EQ(a.contacts[ci].distance_m, b.contacts[ci].distance_m);
    }
    ASSERT_EQ(a.attachment_pads.size(), b.attachment_pads.size());
    for (std::size_t pi = 0; pi < a.attachment_pads.size(); ++pi) {
        const auto& pa = a.attachment_pads[pi];
        const auto& pb = b.attachment_pads[pi];
        EXPECT_EQ(pa.robot_name, pb.robot_name);
        EXPECT_EQ(pa.pad_name, pb.pad_name);
        EXPECT_EQ(pa.attached, pb.attached);
        EXPECT_EQ(pa.attached_body, pb.attached_body);
        EXPECT_EQ(pa.attached_at_time_s, pb.attached_at_time_s);
        EXPECT_EQ(pa.wrench.wrench_validity, pb.wrench.wrench_validity);
        EXPECT_EQ(pa.wrench.force_world, pb.wrench.force_world);
        EXPECT_EQ(pa.wrench.torque_pad, pb.wrench.torque_pad);
        EXPECT_EQ(pa.wrench.normal_tension_n, pb.wrench.normal_tension_n);
        EXPECT_EQ(pa.wrench.tangential_shear_n, pb.wrench.tangential_shear_n);
        EXPECT_EQ(pa.wrench.total_force_n, pb.wrench.total_force_n);
        EXPECT_EQ(pa.wrench.total_torque_nm, pb.wrench.total_torque_nm);
        EXPECT_EQ(pa.overload.status, pb.overload.status);
        EXPECT_EQ(pa.overload.overload_elapsed_s, pb.overload.overload_elapsed_s);
        EXPECT_EQ(pa.overload.overload_break_count, pb.overload.overload_break_count);
        EXPECT_EQ(pa.overload.observation_fault_active, pb.overload.observation_fault_active);
    }
}

void ExpectGeneralizedStatesBitExact(const PhysicsGeneralizedState& a,
                                     const PhysicsGeneralizedState& b,
                                     const std::string& context = {}) {
    SCOPED_TRACE(context);
    EXPECT_EQ(a.sim_time_s, b.sim_time_s);
    EXPECT_EQ(a.qpos0, b.qpos0);
    EXPECT_EQ(a.qpos, b.qpos);
    EXPECT_EQ(a.qvel, b.qvel);
    EXPECT_EQ(a.ctrl, b.ctrl);
    EXPECT_EQ(a.act, b.act);
    EXPECT_EQ(a.qacc, b.qacc);
    EXPECT_EQ(a.qacc_warmstart, b.qacc_warmstart);
    EXPECT_EQ(a.qfrc_applied, b.qfrc_applied);
    EXPECT_EQ(a.xfrc_applied, b.xfrc_applied);
    EXPECT_EQ(a.mocap_pos, b.mocap_pos);
    EXPECT_EQ(a.mocap_quat, b.mocap_quat);
    EXPECT_EQ(a.dynamic_eq_active, b.dynamic_eq_active);
    ASSERT_EQ(a.link_world_poses.size(), b.link_world_poses.size());
    for (std::size_t i = 0; i < a.link_world_poses.size(); ++i) {
        EXPECT_EQ(a.link_world_poses[i].robot_index, b.link_world_poses[i].robot_index);
        EXPECT_EQ(a.link_world_poses[i].link_index, b.link_world_poses[i].link_index);
        EXPECT_EQ(a.link_world_poses[i].position_m, b.link_world_poses[i].position_m);
        EXPECT_EQ(a.link_world_poses[i].quaternion_wxyz, b.link_world_poses[i].quaternion_wxyz);
    }
}

struct TickTraceEntry {
    BundleRuntimeObservation obs;
    PhysicsGeneralizedState gen;
};

// Runs a deterministic 50-tick active scenario exercising:
//   - delayed/slew-limited position commands on arm_bot::shoulder_joint
//   - active torque commands on arm_bot::wrist_joint
//   - attachment pad engagement & lift on gantry_bot::suction_pad -> payload_box
//   - external force pulse on payload_box
//   - pad release and settle
std::vector<TickTraceEntry> RunDeterministicActiveEpisode(SceneBundleRuntime& runtime,
                                                          DynamicAttachmentHandle* out_pad_handle = nullptr) {
    std::vector<TickTraceEntry> trace;
    trace.reserve(50);
    for (int tick = 0; tick < 50; ++tick) {
        if (tick == 0) {
            EXPECT_TRUE(runtime.SetJointControl("arm_bot", "shoulder_joint", PhysicsJointControlMode::Position, 0.55));
            EXPECT_TRUE(runtime.SetJointControl("arm_bot", "wrist_joint", PhysicsJointControlMode::Effort, 1.8));
        } else if (tick == 5) {
            std::string pad_err;
            AttachmentPadEngagementResult eng;
            const DynamicAttachmentHandle h = runtime.AttachAttachmentPad(
                    {"gantry_bot", "suction_pad"}, {}, &eng, &pad_err);
            EXPECT_TRUE(h.IsValid()) << "AttachAttachmentPad failed at tick 5: " << pad_err << " / " << eng.message;
            if (out_pad_handle != nullptr) {
                *out_pad_handle = h;
            }
            EXPECT_TRUE(runtime.SetJointControl("gantry_bot", "lift_joint", PhysicsJointControlMode::Position, 0.12));
        } else if (tick == 12) {
            EXPECT_TRUE(runtime.SetLinkExternalForce("payload_box", "payload_box", {0.90, 0.0, 0.14}, {2.5, -1.5, 0.0}));
            JointControllerCommand cmd;
            cmd.mode = PhysicsJointControlMode::Position;
            cmd.target_position = static_cast<RealType>(-0.25);
            cmd.target_velocity = static_cast<RealType>(0.15);
            cmd.compensate_bias = true;
            EXPECT_TRUE(runtime.SetJointCommand("arm_bot", "shoulder_joint", cmd));
        } else if (tick == 22) {
            runtime.ClearExternalForces();
            EXPECT_TRUE(runtime.SetJointControl("arm_bot", "wrist_joint", PhysicsJointControlMode::Effort, -1.2));
        } else if (tick == 35) {
            std::string rel_err;
            EXPECT_TRUE(runtime.ReleaseAttachmentPad({"gantry_bot", "suction_pad"}, &rel_err)) << rel_err;
        }

        const BundleRuntimeStepResult step = runtime.Step(1);
        EXPECT_TRUE(step.ok) << "Step failed at tick " << tick << ": " << step.error;
        EXPECT_EQ(step.ticks_executed, 1U);

        TickTraceEntry entry;
        entry.obs = runtime.GetObservation();
        EXPECT_TRUE(runtime.QueryGeneralizedState(&entry.gen));
        trace.push_back(std::move(entry));
    }
    return trace;
}

} // namespace

TEST(SceneBundleRuntimeTest, unloaded_and_fail_closed_gates) {
    SceneBundleRuntime runtime;
    EXPECT_FALSE(runtime.IsLoaded());
    EXPECT_EQ(runtime.GetBundle(), nullptr);
    EXPECT_EQ(runtime.GetDescriptor(), nullptr);
    EXPECT_FALSE(runtime.Step(1).ok);
    EXPECT_FALSE(runtime.Advance(0.01).ok);
    EXPECT_FALSE(runtime.Reset());
    EXPECT_FALSE(runtime.SetPaused(false));
    EXPECT_FALSE(runtime.SetJointControl("a", "b", PhysicsJointControlMode::Passive, 0.0));
    EXPECT_FALSE(runtime.SetLinkExternalForce("a", "b", {0, 0, 0}, {1, 0, 0}));
    BundleRuntimeCheckpoint cp;
    EXPECT_FALSE(runtime.CaptureCheckpoint(&cp));
    EXPECT_FALSE(runtime.GetObservation().loaded);
    PhysicsGeneralizedState gen;
    EXPECT_FALSE(runtime.QueryGeneralizedState(&gen));

    // Missing bundle directory -> MissingDirectoryOrFile
    TempDirGuard tmp("gates");
    {
        const auto res = runtime.Load((tmp.dir / "does_not_exist").string(), MakeRuntimeLoadOptions());
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::MissingDirectoryOrFile);
    }

    TempProject proj("gates");
    Node3D* root = CreateRuntimeTestWorkcell();

    // Missing compiled_model.xml -> MissingCompiledPhysicsArtifact
    const auto no_xml_dir = tmp.dir / "bundle_no_xml";
    std::string export_err;
    ASSERT_TRUE(ExportWorkcellBundle(root, no_xml_dir, /*include_mujoco_artifact=*/false, &export_err)) << export_err;
    {
        const auto res = runtime.Load(no_xml_dir.string(), MakeRuntimeLoadOptions());
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::MissingCompiledPhysicsArtifact);
        EXPECT_FALSE(runtime.IsLoaded());
    }

    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        // MuJoCo-OFF fail-closed BackendUnavailable test: inject a syntactically valid
        // compiled_physics_artifact + compiled_model.xml, re-sign manifest, and verify Load()
        // fails closed with BackendUnavailable instead of silently skipping or succeeding.
        const auto nomj_dir = tmp.dir / "bundle_nomj";
        std::filesystem::copy(no_xml_dir, nomj_dir, std::filesystem::copy_options::recursive);
        const std::string xml_stub = "<mujoco model=\"stub\"><worldbody/></mujoco>\n";
        WriteWholeFile(nomj_dir / "compiled_model.xml", xml_stub);
        const std::string xml_sha = ReadOnlySceneExtractor::ComputeSha256Hex(xml_stub);

        Json desc = Json::parse(ReadWholeFile(nomj_dir / "scene_descriptor.v1.json"));
        Json art_robots = Json::array();
        std::uint64_t total_bodies = 1;
        std::uint64_t total_joints = 0;
        for (const Json& r : desc["robots"]) {
            const std::string rname = r["name"].get<std::string>();
            const std::string prefix = rname + "_";
            Json body_names = Json::array();
            for (const Json& l : r["links"]) {
                if (l["role"].get<std::string>() != "virtual_root") {
                    body_names.push_back(prefix + l["name"].get<std::string>());
                    ++total_bodies;
                }
            }
            Json joint_names = Json::array();
            if (r["standalone_rigid_body"].get<bool>()) {
                joint_names.push_back(prefix + "free_joint");
                ++total_joints;
            } else {
                for (const Json& j : r["joints"]) {
                    if (j["joint_type"].get<std::string>() != "fixed") {
                        joint_names.push_back(prefix + j["name"].get<std::string>());
                        ++total_joints;
                    }
                }
            }
            art_robots.push_back({
                    {"name", rname},
                    {"runtime_prefix", prefix},
                    {"body_names", body_names},
                    {"joint_names", joint_names},
                    {"control_indices", Json::array()},
            });
        }
        for (Json& fb : desc["initial_state"]["floating_bases"]) {
            fb["runtime_joint_name"] =
                    fb["robot_name"].get<std::string>() + "_" + fb["joint_name"].get<std::string>();
        }
        for (Json& ij : desc["initial_state"]["joints"]) {
            ij["runtime_joint_name"] =
                    ij["robot_name"].get<std::string>() + "_" + ij["joint_name"].get<std::string>();
        }
        Json art_controls = Json::array();
        std::int32_t next_ctrl_idx = 0;
        for (Json& act : desc["initial_state"]["actuators"]) {
            const std::string rname = act["robot_name"].get<std::string>();
            const std::string jname = act["joint_name"].get<std::string>();
            const std::string raw_mode = act["mode"].get<std::string>();
            const std::string ctrl_mode = (raw_mode == "effort") ? "direct" : raw_mode;
            const std::string act_name = rname + "_" + jname + (ctrl_mode == "position" ? "_position" : "_motor");
            act["control_index"] = next_ctrl_idx;
            act["actuator_name"] = act_name;
            act["mode"] = ctrl_mode;
            art_controls.push_back({
                    {"index", next_ctrl_idx},
                    {"name", act_name},
                    {"robot", rname},
                    {"joint", rname + "_" + jname},
                    {"mode", ctrl_mode},
            });
            for (Json& rt : art_robots) {
                if (rt["name"].get<std::string>() == rname) {
                    rt["control_indices"].push_back(next_ctrl_idx);
                    break;
                }
            }
            ++next_ctrl_idx;
        }
        desc["compiled_physics_artifact"] = {
                {"backend", "mujoco_cpu"},
                {"schema_version", 3u},
                {"xml_relpath", "compiled_model.xml"},
                {"xml_sha256", xml_sha},
                {"content_digest", "fnv1a64:0000000000000001"},
                {"dimensions", {
                        {"nq", 17u},
                        {"nv", 15u},
                        {"nu", static_cast<std::uint64_t>(art_controls.size())},
                        {"nbody", total_bodies},
                        {"njoint", total_joints},
                        {"ngeom", 0u},
                        {"nsensor", 0u},
                        {"nhfield", 0u},
                }},
                {"dynamic_weld_slot_count", 1u},
                {"dynamic_connect_slot_count", 0u},
                {"robots", art_robots},
                {"controls", art_controls},
        };
        WriteWholeFile(nomj_dir / "scene_descriptor.v1.json", desc.dump(2) + "\n");

        Json manifest = Json::parse(ReadWholeFile(nomj_dir / "manifest.json"));
        manifest["compiled_mujoco_xml_relpath"] = "compiled_model.xml";
        manifest["compiled_mujoco_xml_sha256"] = xml_sha;
        manifest["files"].push_back({
                {"relpath", "compiled_model.xml"},
                {"bytes", static_cast<std::uint64_t>(xml_stub.size())},
                {"sha256", xml_sha},
        });
        WriteWholeFile(nomj_dir / "manifest.json", manifest.dump(2) + "\n");
        ReSignBundleDirectory(nomj_dir);

        const auto res = runtime.Load(nomj_dir.string(), MakeRuntimeLoadOptions());
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::BackendUnavailable) << res.error;
        EXPECT_FALSE(runtime.IsLoaded());
        Object::Delete(root);
        return;
    }

    const auto ok_dir = tmp.dir / "bundle_ok";
    ASSERT_TRUE(ExportWorkcellBundle(root, ok_dir, /*include_mujoco_artifact=*/true, &export_err)) << export_err;
    Object::Delete(root);

    // Synthetic historical f32 preview bundle: strict default allow_f32_preview=false must reject
    // with PrecisionMismatch, while explicit allow_f32_preview=true succeeds with preview_f32=true.
    {
        const auto f32_dir = tmp.dir / "bundle_f32_preview";
        std::filesystem::copy(ok_dir, f32_dir, std::filesystem::copy_options::recursive);
        Json desc = Json::parse(ReadWholeFile(f32_dir / "scene_descriptor.v1.json"));
        desc["provenance"]["build_real_precision"] = "f32";
        desc["provenance"]["allow_f32_preview"] = true;
        WriteWholeFile(f32_dir / "scene_descriptor.v1.json", desc.dump(2) + "\n");
        Json manifest = Json::parse(ReadWholeFile(f32_dir / "manifest.json"));
        manifest["build_real_precision"] = "f32";
        manifest["allow_f32_preview"] = true;
        WriteWholeFile(f32_dir / "manifest.json", manifest.dump(2) + "\n");
        ReSignBundleDirectory(f32_dir);

        SceneBundleRuntimeLoadOptions strict_opts;
        strict_opts.allow_f32_preview = false;
        const auto rejected = runtime.Load(f32_dir.string(), strict_opts);
        EXPECT_FALSE(rejected.ok);
        EXPECT_EQ(rejected.error_code, SceneBundleLoadErrorCode::PrecisionMismatch);

        SceneBundleRuntimeLoadOptions optin_opts;
        optin_opts.allow_f32_preview = true;
        const auto accepted = runtime.Load(f32_dir.string(), optin_opts);
        ASSERT_TRUE(accepted.ok) << accepted.error;
        EXPECT_TRUE(runtime.GetObservation().preview_f32);
        runtime.Unload();
    }

    // Tampered XML byte -> IntegrityMismatch
    const auto tampered_dir = tmp.dir / "bundle_tampered";
    std::filesystem::copy(ok_dir, tampered_dir, std::filesystem::copy_options::recursive);
    {
        std::string xml = ReadWholeFile(tampered_dir / "compiled_model.xml");
        ASSERT_FALSE(xml.empty());
        xml.push_back(' ');
        WriteWholeFile(tampered_dir / "compiled_model.xml", xml);
        const auto res = runtime.Load(tampered_dir.string(), MakeRuntimeLoadOptions());
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::IntegrityMismatch);
    }

    // P1-1 TOCTOU test: delete entire bundle directory on disk AFTER cryptographic verification
    // and BEFORE JSON parse & MuJoCo VFS load. Runtime must succeed solely from verified memory!
    const auto toctou_dir = tmp.dir / "bundle_toctou";
    std::filesystem::copy(ok_dir, toctou_dir, std::filesystem::copy_options::recursive);
    bool hook_invoked = false;
    SceneBundleReader::SetPostVerifyHookForTesting([&](const std::string& dir) {
        hook_invoked = true;
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    });
    const auto toctou_res = runtime.Load(toctou_dir.string(), MakeRuntimeLoadOptions());
    SceneBundleReader::SetPostVerifyHookForTesting({});
    EXPECT_TRUE(hook_invoked);
    EXPECT_FALSE(std::filesystem::exists(toctou_dir));
    ASSERT_TRUE(toctou_res.ok) << toctou_res.error;
    EXPECT_TRUE(runtime.IsLoaded());
    EXPECT_TRUE(runtime.Step(5).ok);
}

TEST(SceneBundleRuntimeTest, t0_authoritative_initial_state_and_qpos0_invariance) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend not compiled in.";
    }

    TempDirGuard tmp("t0_init");
    TempProject proj("t0_init");
    Node3D* root = CreateRuntimeTestWorkcell();
    const auto bundle_dir = tmp.dir / "bundle";
    std::string export_err;
    ASSERT_TRUE(ExportWorkcellBundle(root, bundle_dir, true, &export_err)) << export_err;
    Object::Delete(root);

    SceneBundleRuntime runtime;
    const auto load_res = runtime.Load(bundle_dir.string(), MakeRuntimeLoadOptions(/*start_paused=*/true));
    ASSERT_TRUE(load_res.ok) << load_res.error;
    ASSERT_TRUE(runtime.IsLoaded());
    ASSERT_NE(runtime.GetBundle(), nullptr);
    ASSERT_TRUE(runtime.GetBundle()->physics_verification.has_value());

    EXPECT_TRUE(runtime.IsPaused());
    EXPECT_FALSE(runtime.IsFaulted());
    EXPECT_TRUE(runtime.IsStateValid());
    EXPECT_EQ(runtime.GetEpisode(), 0U);
    EXPECT_EQ(runtime.GetTick(), 0U);
    EXPECT_EQ(runtime.GetSimTime(), 0.0);
    EXPECT_DOUBLE_EQ(runtime.GetFixedTimeStep(), static_cast<double>(static_cast<RealType>(0.004)));
    EXPECT_EQ(runtime.GetAccumulator(), 0.0);

    const PhysicsBundleVerificationReport& ver = *runtime.GetBundle()->physics_verification;
    PhysicsGeneralizedState gen;
    ASSERT_TRUE(runtime.QueryGeneralizedState(&gen));
    EXPECT_EQ(gen.sim_time_s, 0.0);
    EXPECT_EQ(gen.qpos0, ver.qpos0);
    EXPECT_EQ(gen.qpos, ver.initial_qpos);
    EXPECT_EQ(gen.qvel, ver.initial_qvel);
    EXPECT_EQ(gen.ctrl, ver.initial_ctrl);
    for (double v : gen.act) EXPECT_EQ(v, 0.0);
    for (double v : gen.qacc_warmstart) EXPECT_EQ(v, 0.0);
    for (double v : gen.qfrc_applied) EXPECT_EQ(v, 0.0);
    for (double v : gen.xfrc_applied) EXPECT_EQ(v, 0.0);
    for (std::uint8_t active : gen.dynamic_eq_active) EXPECT_EQ(active, 0U);

    // Verify qpos0 != initial_qpos on shoulder_joint (reference_position=0.05 vs initial_position=0.22).
    bool found_separated_qpos0 = false;
    for (std::size_t i = 0; i < gen.qpos.size(); ++i) {
        if (std::abs(gen.qpos[i] - gen.qpos0[i]) > 0.1) {
            found_separated_qpos0 = true;
            break;
        }
    }
    EXPECT_TRUE(found_separated_qpos0);

    // Verify t=0 link world poses in GetObservation match verified report bit-identically.
    const BundleRuntimeObservation obs = runtime.GetObservation();
    EXPECT_TRUE(obs.loaded);
    EXPECT_EQ(obs.episode, 0U);
    EXPECT_EQ(obs.tick, 0U);
    EXPECT_EQ(obs.sim_time_s, 0.0);
    EXPECT_DOUBLE_EQ(obs.fixed_time_step_s, static_cast<double>(static_cast<RealType>(0.004)));
    EXPECT_FALSE(obs.preview_f32);
    ASSERT_EQ(obs.attachment_pads.size(), 1U);
    EXPECT_EQ(obs.attachment_pads[0].robot_name, "gantry_bot");
    EXPECT_EQ(obs.attachment_pads[0].pad_name, "suction_pad");
    EXPECT_FALSE(obs.attachment_pads[0].attached);
    EXPECT_NE(obs.attachment_pads[0].stable_id, 0U);

    std::size_t matched_verified_links = 0;
    for (const auto& lp : ver.link_world_poses) {
        for (const auto& r : obs.robots) {
            if (r.name != lp.robot_name) continue;
            for (const auto& l : r.links) {
                if (l.name != lp.link_name) continue;
                EXPECT_EQ(l.position_m, lp.position_m);
                EXPECT_EQ(l.quaternion_wxyz, lp.quaternion_wxyz);
                ++matched_verified_links;
            }
        }
    }
    EXPECT_EQ(matched_verified_links, ver.link_world_poses.size());

    // Step forward and confirm qpos0 remains completely invariant.
    ASSERT_TRUE(runtime.Step(10).ok);
    PhysicsGeneralizedState gen_after;
    ASSERT_TRUE(runtime.QueryGeneralizedState(&gen_after));
    EXPECT_EQ(gen_after.qpos0, ver.qpos0);
}

TEST(SceneBundleRuntimeTest, pause_step_advance_and_split_run_bit_exact_determinism) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend not compiled in.";
    }

    TempDirGuard tmp("pause_step");
    TempProject proj("pause_step");
    Node3D* root = CreateRuntimeTestWorkcell();
    const auto bundle_dir = tmp.dir / "bundle";
    std::string export_err;
    ASSERT_TRUE(ExportWorkcellBundle(root, bundle_dir, true, &export_err)) << export_err;
    Object::Delete(root);

    SceneBundleRuntime rt_cont;
    SceneBundleRuntime rt_split;
    ASSERT_TRUE(rt_cont.Load(bundle_dir.string(), MakeRuntimeLoadOptions(/*start_paused=*/false)).ok);
    ASSERT_TRUE(rt_split.Load(bundle_dir.string(), MakeRuntimeLoadOptions(/*start_paused=*/true)).ok);

    // Invalid Advance arguments fail closed without mutating healthy state.
    const BundleRuntimeObservation obs_before_invalid = rt_split.GetObservation();
    EXPECT_FALSE(rt_split.Advance(-0.01).ok);
    EXPECT_FALSE(rt_split.Advance(std::numeric_limits<double>::quiet_NaN()).ok);
    EXPECT_FALSE(rt_split.Advance(std::numeric_limits<double>::infinity()).ok);
    EXPECT_FALSE(rt_split.Advance(0.01, -1).ok);
    EXPECT_FALSE(rt_split.Step(0).ok);
    EXPECT_FALSE(rt_split.IsFaulted());
    ExpectObservationsBitExact(obs_before_invalid, rt_split.GetObservation(), true, "after_invalid_args");

    // While paused, Advance executes 0 ticks and does not mutate state.
    const auto paused_adv = rt_split.Advance(0.25);
    EXPECT_TRUE(paused_adv.ok);
    EXPECT_EQ(paused_adv.ticks_executed, 0U);
    EXPECT_EQ(paused_adv.advanced_time_s, 0.0);
    EXPECT_TRUE(paused_adv.paused);
    ExpectObservationsBitExact(obs_before_invalid, rt_split.GetObservation(), true, "while_paused");

    // Apply identical active controls to both runtimes.
    ASSERT_TRUE(rt_cont.SetJointControl("arm_bot", "shoulder_joint", PhysicsJointControlMode::Position, 0.65));
    ASSERT_TRUE(rt_split.SetJointControl("arm_bot", "shoulder_joint", PhysicsJointControlMode::Position, 0.65));
    ASSERT_TRUE(rt_cont.SetJointControl("arm_bot", "wrist_joint", PhysicsJointControlMode::Effort, 1.5));
    ASSERT_TRUE(rt_split.SetJointControl("arm_bot", "wrist_joint", PhysicsJointControlMode::Effort, 1.5));

    // Continuous run: 60 ticks.
    const auto cont_res = rt_cont.Step(60);
    ASSERT_TRUE(cont_res.ok) << cont_res.error;
    EXPECT_EQ(cont_res.ticks_executed, 60U);

    // Split run: Play -> Advance(20 ticks across capped chunks + fractional accumulator cleared on Pause)
    //            -> Pause -> Advance(0.5s = 0 ticks) -> Step(15 while paused) -> Play -> Advance(25 ticks).
    ASSERT_TRUE(rt_split.Play());
    const double dt = rt_split.GetFixedTimeStep();
    // Advance 20 ticks via 4 calls of 5 ticks + verify max_sub_steps cap drops excess cleanly.
    for (int i = 0; i < 4; ++i) {
        const auto adv = rt_split.Advance(5.0 * dt, 5);
        ASSERT_TRUE(adv.ok);
        EXPECT_EQ(adv.ticks_executed, 5U);
    }
    EXPECT_EQ(rt_split.GetTick(), 20U);

    // Feed a fractional dt < fixed_dt, then Pause -> accumulator must clear to 0.0.
    const auto frac = rt_split.Advance(0.5 * dt);
    ASSERT_TRUE(frac.ok);
    EXPECT_EQ(frac.ticks_executed, 0U);
    EXPECT_GT(rt_split.GetAccumulator(), 0.0);
    ASSERT_TRUE(rt_split.Pause());
    EXPECT_EQ(rt_split.GetAccumulator(), 0.0);

    // Advance while paused -> 0 ticks.
    const auto paused_mid = rt_split.Advance(0.5);
    ASSERT_TRUE(paused_mid.ok);
    EXPECT_EQ(paused_mid.ticks_executed, 0U);
    EXPECT_EQ(rt_split.GetTick(), 20U);

    // Step(15) while paused -> advances strictly 15 ticks and keeps paused=true.
    const auto step_paused = rt_split.Step(15);
    ASSERT_TRUE(step_paused.ok);
    EXPECT_EQ(step_paused.ticks_executed, 15U);
    EXPECT_TRUE(rt_split.IsPaused());
    EXPECT_EQ(rt_split.GetTick(), 35U);

    // Resume and Advance remaining 25 ticks (using cap=5 over 5 calls; last call also tests cap truncation).
    ASSERT_TRUE(rt_split.Play());
    for (int i = 0; i < 4; ++i) {
        const auto adv = rt_split.Advance(5.0 * dt, 5);
        ASSERT_TRUE(adv.ok);
        EXPECT_EQ(adv.ticks_executed, 5U);
    }
    // Pass 10 * dt with max_sub_steps=5 -> executes exactly 5 ticks and drops remaining accumulator!
    const auto capped = rt_split.Advance(10.0 * dt, 5);
    ASSERT_TRUE(capped.ok);
    EXPECT_EQ(capped.ticks_executed, 5U);
    EXPECT_EQ(rt_split.GetAccumulator(), 0.0);
    EXPECT_EQ(rt_split.GetTick(), 60U);

    // Compare continuous vs split run: MUST be bit-exact!
    PhysicsGeneralizedState gen_cont;
    PhysicsGeneralizedState gen_split;
    ASSERT_TRUE(rt_cont.QueryGeneralizedState(&gen_cont));
    ASSERT_TRUE(rt_split.QueryGeneralizedState(&gen_split));
    ExpectGeneralizedStatesBitExact(gen_cont, gen_split, "continuous_vs_split_gen");
    ExpectObservationsBitExact(rt_cont.GetObservation(), rt_split.GetObservation(), true, "continuous_vs_split_obs");
}

TEST(SceneBundleRuntimeTest, full_reset_determinism_with_controls_gains_forces_and_pads) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend not compiled in.";
    }

    TempDirGuard tmp("full_reset");
    TempProject proj("full_reset");
    Node3D* root = CreateRuntimeTestWorkcell();
    const auto bundle_dir = tmp.dir / "bundle";
    std::string export_err;
    ASSERT_TRUE(ExportWorkcellBundle(root, bundle_dir, true, &export_err)) << export_err;
    Object::Delete(root);

    SceneBundleRuntime runtime;
    ASSERT_TRUE(runtime.Load(bundle_dir.string(), MakeRuntimeLoadOptions(/*start_paused=*/true)).ok);

    const BundleRuntimeObservation obs_t0_init = runtime.GetObservation();
    PhysicsGeneralizedState gen_t0_init;
    ASSERT_TRUE(runtime.QueryGeneralizedState(&gen_t0_init));

    // Episode 0 ("dirty episode"): mutate gains override (unified torque path), command delay queue,
    // external forces, attach pad, inject observation fault, and step.
    {
        JointControllerGains custom_gains;
        custom_gains.position_stiffness = static_cast<RealType>(220.0);
        custom_gains.velocity_damping = static_cast<RealType>(18.0);
        custom_gains.integral_gain = static_cast<RealType>(15.0);
        custom_gains.integral_limit = static_cast<RealType>(5.0);
        ASSERT_TRUE(runtime.SetJointGains("arm_bot", "shoulder_joint", custom_gains));

        JointControllerCommand cmd;
        cmd.mode = PhysicsJointControlMode::Position;
        cmd.target_position = static_cast<RealType>(0.85);
        cmd.target_velocity = static_cast<RealType>(0.2);
        cmd.target_effort = static_cast<RealType>(1.5);
        cmd.compensate_bias = true;
        ASSERT_TRUE(runtime.SetJointCommand("arm_bot", "shoulder_joint", cmd));
        ASSERT_TRUE(runtime.SetLinkExternalForce("payload_box", "payload_box", {0.90, 0.0, 0.12}, {5.0, -3.0, 2.0}));

        std::string err;
        const DynamicAttachmentHandle dirty_handle =
                runtime.AttachAttachmentPad({"gantry_bot", "suction_pad"}, {}, nullptr, &err);
        ASSERT_TRUE(dirty_handle.IsValid()) << err;
        ASSERT_TRUE(runtime.SetJointControl("gantry_bot", "lift_joint", PhysicsJointControlMode::Position, 0.18));
        ASSERT_TRUE(runtime.Step(15).ok);

        PhysicsGeneralizedState gen_dirty;
        ASSERT_TRUE(runtime.QueryGeneralizedState(&gen_dirty));
        ASSERT_EQ(gen_dirty.dynamic_eq_active.size(), 1U);
        EXPECT_EQ(gen_dirty.dynamic_eq_active[0], 1U);

        ASSERT_TRUE(runtime.SetAttachmentPadObservationFault(
                {"gantry_bot", "suction_pad"}, true, AttachmentWrenchInvalidReason::MissingEqualityRows, &err))
                << err;
        ASSERT_TRUE(runtime.Step(5).ok);
        EXPECT_TRUE(runtime.GetObservation().attachment_pads[0].overload.observation_fault_active);

        // Full Reset!
        ASSERT_TRUE(runtime.Reset());
        EXPECT_EQ(runtime.GetEpisode(), 1U);
        EXPECT_EQ(runtime.GetTick(), 0U);
        EXPECT_EQ(runtime.GetSimTime(), 0.0);
        EXPECT_EQ(runtime.GetAccumulator(), 0.0);
        EXPECT_FALSE(runtime.IsFaulted());
        EXPECT_TRUE(runtime.IsStateValid());

        // Stale episode-0 dynamic attachment handle must be rejected after Reset generation barrier.
        EXPECT_FALSE(runtime.ReleaseDynamicAttachment(dirty_handle));

        // Verify ALL internal MuJoCo buffers & authoritative t=0 state restored cleanly.
        PhysicsGeneralizedState gen_after_reset;
        ASSERT_TRUE(runtime.QueryGeneralizedState(&gen_after_reset));
        ExpectGeneralizedStatesBitExact(gen_t0_init, gen_after_reset, "t0_gen_after_dirty_reset");
        for (double v : gen_after_reset.act) EXPECT_EQ(v, 0.0);
        for (double v : gen_after_reset.qacc_warmstart) EXPECT_EQ(v, 0.0);
        for (double v : gen_after_reset.qfrc_applied) EXPECT_EQ(v, 0.0);
        for (double v : gen_after_reset.xfrc_applied) EXPECT_EQ(v, 0.0);
        for (std::uint8_t active : gen_after_reset.dynamic_eq_active) EXPECT_EQ(active, 0U);

        const BundleRuntimeObservation obs_after_reset = runtime.GetObservation();
        ExpectObservationsBitExact(obs_t0_init, obs_after_reset, /*compare_episode=*/false, "t0_obs_after_dirty_reset");
        EXPECT_FALSE(obs_after_reset.attachment_pads[0].attached);
        EXPECT_FALSE(obs_after_reset.attachment_pads[0].overload.observation_fault_active);
        EXPECT_EQ(obs_after_reset.attachment_pads[0].overload.overload_elapsed_s, 0.0);
        EXPECT_EQ(obs_after_reset.attachment_pads[0].overload.overload_break_count, 0U);

        // Verify zero carryover from dirty episode's custom gains, delayed command queue,
        // external forces, or pad state by running passive ticks vs a pristine fresh runtime.
        SceneBundleRuntime rt_pristine;
        ASSERT_TRUE(rt_pristine.Load(bundle_dir.string(), MakeRuntimeLoadOptions(/*start_paused=*/true)).ok);
        ASSERT_TRUE(runtime.Step(15).ok);
        ASSERT_TRUE(rt_pristine.Step(15).ok);
        PhysicsGeneralizedState gen_after_dirty_passive;
        PhysicsGeneralizedState gen_pristine_passive;
        ASSERT_TRUE(runtime.QueryGeneralizedState(&gen_after_dirty_passive));
        ASSERT_TRUE(rt_pristine.QueryGeneralizedState(&gen_pristine_passive));
        ExpectGeneralizedStatesBitExact(
                gen_after_dirty_passive, gen_pristine_passive, "dirty_reset_zero_carryover_gen");
        ExpectObservationsBitExact(
                runtime.GetObservation(), rt_pristine.GetObservation(), /*compare_episode=*/false,
                "dirty_reset_zero_carryover_obs");
        ASSERT_TRUE(runtime.Reset());
        EXPECT_EQ(runtime.GetEpisode(), 2U);
    }

    // Multi-round tick-by-tick repeatability: Episode 2 vs Episode 3 vs Episode 4 under identical
    // active controls, external force pulse, and attachment pad attach/lift/release.
    DynamicAttachmentHandle handle_ep1;
    const std::vector<TickTraceEntry> trace_ep1 = RunDeterministicActiveEpisode(runtime, &handle_ep1);
    ASSERT_TRUE(handle_ep1.IsValid());

    ASSERT_TRUE(runtime.Reset());
    EXPECT_EQ(runtime.GetEpisode(), 3U);
    DynamicAttachmentHandle handle_ep2;
    const std::vector<TickTraceEntry> trace_ep2 = RunDeterministicActiveEpisode(runtime, &handle_ep2);
    ASSERT_TRUE(handle_ep2.IsValid());
    EXPECT_GT(handle_ep2.generation, handle_ep1.generation);

    ASSERT_TRUE(runtime.Reset());
    EXPECT_EQ(runtime.GetEpisode(), 4U);
    DynamicAttachmentHandle handle_ep3;
    const std::vector<TickTraceEntry> trace_ep3 = RunDeterministicActiveEpisode(runtime, &handle_ep3);
    ASSERT_TRUE(handle_ep3.IsValid());
    EXPECT_GT(handle_ep3.generation, handle_ep2.generation);

    // Sanity check that the active scenario actually lifted payload_box and moved shoulder_joint.
    EXPECT_GT(trace_ep1[25].obs.robots[2].links[0].position_m[2], 0.14);
    EXPECT_GT(std::abs(trace_ep1[49].gen.qpos[0] - gen_t0_init.qpos[0]), 0.05);

    ASSERT_EQ(trace_ep1.size(), 50U);
    ASSERT_EQ(trace_ep2.size(), 50U);
    ASSERT_EQ(trace_ep3.size(), 50U);
    for (std::size_t t = 0; t < trace_ep1.size(); ++t) {
        ExpectGeneralizedStatesBitExact(
                trace_ep1[t].gen, trace_ep2[t].gen, "ep1_vs_ep2_gen_tick_" + std::to_string(t));
        ExpectObservationsBitExact(
                trace_ep1[t].obs, trace_ep2[t].obs, /*compare_episode=*/false,
                "ep1_vs_ep2_obs_tick_" + std::to_string(t));
        ExpectGeneralizedStatesBitExact(
                trace_ep1[t].gen, trace_ep3[t].gen, "ep1_vs_ep3_gen_tick_" + std::to_string(t));
        ExpectObservationsBitExact(
                trace_ep1[t].obs, trace_ep3[t].obs, /*compare_episode=*/false,
                "ep1_vs_ep3_obs_tick_" + std::to_string(t));
    }
}

TEST(SceneBundleRuntimeTest, fault_latching_and_reset_recovery) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend not compiled in.";
    }

    TempDirGuard tmp("fault_latch");
    TempProject proj("fault_latch");
    Node3D* root = CreateRuntimeTestWorkcell();
    const auto bundle_dir = tmp.dir / "bundle";
    std::string export_err;
    ASSERT_TRUE(ExportWorkcellBundle(root, bundle_dir, true, &export_err)) << export_err;
    Object::Delete(root);

    SceneBundleRuntime rt_faulted;
    SceneBundleRuntime rt_clean;
    ASSERT_TRUE(rt_faulted.Load(bundle_dir.string(), MakeRuntimeLoadOptions(/*start_paused=*/false)).ok);
    ASSERT_TRUE(rt_clean.Load(bundle_dir.string(), MakeRuntimeLoadOptions(/*start_paused=*/false)).ok);

    // Reject non-finite external forces before corrupting state.
    EXPECT_FALSE(rt_faulted.SetLinkExternalForce(
            "payload_box", "payload_box", {0.9, 0.0, 0.1},
            {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0}));
    EXPECT_FALSE(rt_faulted.IsFaulted());

    // Inject extreme finite force to trigger genuine MuJoCo divergence / BADQACC / NaN latch.
    ASSERT_TRUE(rt_faulted.SetLinkExternalForce(
            "payload_box", "payload_box", {0.9, 0.0, 0.1}, {1.0e30, 0.0, 1.0e30}));
    bool fault_triggered = false;
    for (int i = 0; i < 10; ++i) {
        const auto res = rt_faulted.Step(1);
        if (!res.ok && res.faulted) {
            fault_triggered = true;
            break;
        }
    }
    ASSERT_TRUE(fault_triggered) << "Expected extreme destabilizing force to latch simulation fault.";
    EXPECT_TRUE(rt_faulted.IsFaulted());
    EXPECT_FALSE(rt_faulted.IsStateValid());

    // All step/advance/control/checkpoint operations must fail closed while faulted.
    EXPECT_FALSE(rt_faulted.Step(1).ok);
    EXPECT_FALSE(rt_faulted.Advance(0.02).ok);
    EXPECT_FALSE(rt_faulted.SetJointControl("arm_bot", "shoulder_joint", PhysicsJointControlMode::Position, 0.1));
    EXPECT_FALSE(rt_faulted.SetLinkExternalForce("payload_box", "payload_box", {0.9, 0.0, 0.1}, {1.0, 0.0, 0.0}));
    BundleRuntimeCheckpoint cp;
    EXPECT_FALSE(rt_faulted.CaptureCheckpoint(&cp));

    // Reset must clear fault, restore pristine t=0, and produce bit-exact parity with fresh runtime.
    ASSERT_TRUE(rt_faulted.Reset());
    EXPECT_FALSE(rt_faulted.IsFaulted());
    EXPECT_TRUE(rt_faulted.IsStateValid());
    EXPECT_EQ(rt_faulted.GetEpisode(), 1U);
    EXPECT_EQ(rt_faulted.GetTick(), 0U);
    EXPECT_EQ(rt_faulted.GetSimTime(), 0.0);

    ASSERT_TRUE(rt_faulted.Step(30).ok);
    ASSERT_TRUE(rt_clean.Step(30).ok);
    PhysicsGeneralizedState gen_a;
    PhysicsGeneralizedState gen_b;
    ASSERT_TRUE(rt_faulted.QueryGeneralizedState(&gen_a));
    ASSERT_TRUE(rt_clean.QueryGeneralizedState(&gen_b));
    ExpectGeneralizedStatesBitExact(gen_a, gen_b, "fault_recovery_vs_clean_gen");
    ExpectObservationsBitExact(
            rt_faulted.GetObservation(), rt_clean.GetObservation(), /*compare_episode=*/false,
            "fault_recovery_vs_clean_obs");
}

TEST(SceneBundleRuntimeTest, checkpoint_capture_and_restore_determinism) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend not compiled in.";
    }

    TempDirGuard tmp("checkpoint");
    TempProject proj("checkpoint");
    Node3D* root = CreateRuntimeTestWorkcell();
    const auto bundle_dir = tmp.dir / "bundle";
    std::string export_err;
    ASSERT_TRUE(ExportWorkcellBundle(root, bundle_dir, true, &export_err)) << export_err;
    Object::Delete(root);

    SceneBundleRuntime runtime;
    ASSERT_TRUE(runtime.Load(bundle_dir.string(), MakeRuntimeLoadOptions(/*start_paused=*/false)).ok);

    ASSERT_TRUE(runtime.SetJointControl("arm_bot", "shoulder_joint", PhysicsJointControlMode::Position, 0.5));
    ASSERT_TRUE(runtime.AttachAttachmentPad({"gantry_bot", "suction_pad"}).IsValid());
    ASSERT_TRUE(runtime.SetJointControl("gantry_bot", "lift_joint", PhysicsJointControlMode::Position, 0.10));
    ASSERT_TRUE(runtime.Step(15).ok);

    BundleRuntimeCheckpoint cp;
    ASSERT_TRUE(runtime.CaptureCheckpoint(&cp));
    ASSERT_TRUE(cp.IsValid());

    // Branch A: step 25 ticks.
    ASSERT_TRUE(runtime.SetJointControl("arm_bot", "wrist_joint", PhysicsJointControlMode::Effort, 1.2));
    ASSERT_TRUE(runtime.Step(25).ok);
    const BundleRuntimeObservation obs_a = runtime.GetObservation();
    PhysicsGeneralizedState gen_a;
    ASSERT_TRUE(runtime.QueryGeneralizedState(&gen_a));

    // Mutate heavily, release pad, step further, then restore checkpoint.
    ASSERT_TRUE(runtime.ReleaseAttachmentPad({"gantry_bot", "suction_pad"}));
    ASSERT_TRUE(runtime.SetLinkExternalForce("payload_box", "payload_box", {0.9, 0.0, 0.1}, {10.0, 0.0, 0.0}));
    ASSERT_TRUE(runtime.Step(10).ok);

    // Reject checkpoint with mismatched bundle digest.
    BundleRuntimeCheckpoint wrong_cp = cp;
    wrong_cp.bundle_digest = "0000000000000000000000000000000000000000000000000000000000000000";
    EXPECT_FALSE(runtime.RestoreCheckpoint(wrong_cp));

    // Valid restore -> replay identical Branch B controls & ticks -> bit-exact match with Branch A.
    ASSERT_TRUE(runtime.RestoreCheckpoint(cp));
    EXPECT_EQ(runtime.GetTick(), 15U);
    ASSERT_TRUE(runtime.SetJointControl("arm_bot", "wrist_joint", PhysicsJointControlMode::Effort, 1.2));
    ASSERT_TRUE(runtime.Step(25).ok);

    const BundleRuntimeObservation obs_b = runtime.GetObservation();
    PhysicsGeneralizedState gen_b;
    ASSERT_TRUE(runtime.QueryGeneralizedState(&gen_b));
    ExpectGeneralizedStatesBitExact(gen_a, gen_b, "checkpoint_branch_a_vs_b_gen");
    ExpectObservationsBitExact(obs_a, obs_b, true, "checkpoint_branch_a_vs_b_obs");
}

TEST(SceneBundleRuntimeTest, restore_checkpoint_failure_is_atomic_and_preserves_state) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend not compiled in.";
    }

    TempDirGuard tmp("checkpoint_atomic");
    TempProject proj("checkpoint_atomic");
    Node3D* root = CreateRuntimeTestWorkcell();
    const auto bundle_dir = tmp.dir / "bundle";
    std::string export_err;
    ASSERT_TRUE(ExportWorkcellBundle(root, bundle_dir, true, &export_err)) << export_err;

    // Export a second distinct bundle (different fixed_time_step -> different artifact digest)
    // to verify foreign physics_checkpoint rejection is also atomic even if bundle_digest is forged.
    const auto other_bundle_dir = tmp.dir / "other_bundle";
    auto* other_root = CreateRuntimeTestWorkcell(/*fixed_dt_s=*/0.005);
    ASSERT_TRUE(ExportWorkcellBundle(other_root, other_bundle_dir, true, &export_err)) << export_err;
    Object::Delete(other_root);
    Object::Delete(root);

    SceneBundleRuntime rt_a;
    SceneBundleRuntime rt_twin;
    ASSERT_TRUE(rt_a.Load(bundle_dir.string(), MakeRuntimeLoadOptions(/*start_paused=*/false)).ok);
    ASSERT_TRUE(rt_twin.Load(bundle_dir.string(), MakeRuntimeLoadOptions(/*start_paused=*/false)).ok);

    // Drive both runtimes identically to tick 15 (t = 0.060 s) and capture a valid checkpoint.
    for (SceneBundleRuntime* rt : {&rt_a, &rt_twin}) {
        ASSERT_TRUE(rt->SetJointControl("arm_bot", "shoulder_joint", PhysicsJointControlMode::Position, 0.5));
        ASSERT_TRUE(rt->AttachAttachmentPad({"gantry_bot", "suction_pad"}).IsValid());
        ASSERT_TRUE(rt->SetJointControl("gantry_bot", "lift_joint", PhysicsJointControlMode::Position, 0.10));
        ASSERT_TRUE(rt->Step(15).ok);
    }

    BundleRuntimeCheckpoint valid_cp;
    ASSERT_TRUE(rt_a.CaptureCheckpoint(&valid_cp));
    ASSERT_TRUE(valid_cp.IsValid());
    ASSERT_EQ(valid_cp.clock.tick, 15U);
    ASSERT_EQ(valid_cp.clock.microstep, 15U);
    ASSERT_NEAR(valid_cp.clock.time, 0.060, 1.0e-5);

    // Capture a foreign checkpoint from the second bundle at tick 12 (t = 0.060 s).
    SceneBundleRuntime rt_other;
    ASSERT_TRUE(rt_other.Load(other_bundle_dir.string(), MakeRuntimeLoadOptions(/*start_paused=*/false)).ok);
    ASSERT_TRUE(rt_other.Step(12).ok);
    BundleRuntimeCheckpoint foreign_cp;
    ASSERT_TRUE(rt_other.CaptureCheckpoint(&foreign_cp));
    ASSERT_TRUE(foreign_cp.IsValid());

    // Advance both rt_a and rt_twin identically to tick 50 (t = 0.200 s) with active external force,
    // engaged suction pad, unpaused state, and a non-zero sub-step accumulator (0.5 * dt).
    const double half_dt = 0.5 * rt_a.GetFixedTimeStep();
    for (SceneBundleRuntime* rt : {&rt_a, &rt_twin}) {
        ASSERT_TRUE(rt->SetJointControl("arm_bot", "wrist_joint", PhysicsJointControlMode::Effort, 1.2));
        ASSERT_TRUE(rt->SetLinkExternalForce("payload_box", "payload_box", {0.90, 0.0, 0.12}, {2.0, -1.0, 0.0}));
        ASSERT_TRUE(rt->Step(35).ok);
        const auto adv_half = rt->Advance(half_dt);
        ASSERT_TRUE(adv_half.ok);
        ASSERT_EQ(adv_half.ticks_executed, 0U);
    }

    ASSERT_EQ(rt_a.GetTick(), 50U);
    ASSERT_NEAR(rt_a.GetSimTime(), 0.200, 1.0e-4);
    ASSERT_FALSE(rt_a.IsPaused());
    ASSERT_DOUBLE_EQ(rt_a.GetAccumulator(), half_dt);

    const BundleRuntimeObservation obs_before = rt_a.GetObservation();
    PhysicsGeneralizedState gen_before;
    ASSERT_TRUE(rt_a.QueryGeneralizedState(&gen_before));
    ASSERT_NEAR(gen_before.sim_time_s, 0.200, 1.0e-4);
    ASSERT_EQ(obs_before.attachment_pads.size(), 1U);
    ASSERT_TRUE(obs_before.attachment_pads[0].attached);
    const DynamicAttachmentHandle pad_handle_before = obs_before.attachment_pads[0].active_handle;
    ASSERT_TRUE(pad_handle_before.IsValid());

    auto expect_unchanged_after_failed_restore =
            [&](const std::string& case_name, const BundleRuntimeCheckpoint& bad_cp) {
                SCOPED_TRACE(case_name);
                EXPECT_FALSE(rt_a.RestoreCheckpoint(bad_cp));
                EXPECT_FALSE(rt_a.GetLastError().empty());
                EXPECT_FALSE(rt_a.IsFaulted());
                EXPECT_TRUE(rt_a.IsStateValid());
                EXPECT_FALSE(rt_a.IsPaused());
                EXPECT_EQ(rt_a.GetEpisode(), obs_before.episode);
                EXPECT_EQ(rt_a.GetTick(), 50U);
                EXPECT_DOUBLE_EQ(rt_a.GetSimTime(), obs_before.sim_time_s);
                EXPECT_DOUBLE_EQ(rt_a.GetAccumulator(), half_dt);

                PhysicsGeneralizedState gen_now;
                ASSERT_TRUE(rt_a.QueryGeneralizedState(&gen_now));
                EXPECT_DOUBLE_EQ(gen_now.sim_time_s, gen_before.sim_time_s);
                ExpectGeneralizedStatesBitExact(gen_before, gen_now, case_name + "_gen");

                const BundleRuntimeObservation obs_now = rt_a.GetObservation();
                ExpectObservationsBitExact(obs_before, obs_now, true, case_name + "_obs");
                ASSERT_EQ(obs_now.attachment_pads.size(), 1U);
                EXPECT_TRUE(obs_now.attachment_pads[0].attached);
                EXPECT_EQ(obs_now.attachment_pads[0].active_handle.slot, pad_handle_before.slot);
                EXPECT_EQ(obs_now.attachment_pads[0].active_handle.generation, pad_handle_before.generation);
                ASSERT_EQ(obs_now.dynamic_attachments.size(), obs_before.dynamic_attachments.size());
                for (std::size_t i = 0; i < obs_now.dynamic_attachments.size(); ++i) {
                    EXPECT_EQ(obs_now.dynamic_attachments[i].active, obs_before.dynamic_attachments[i].active);
                    EXPECT_EQ(obs_now.dynamic_attachments[i].handle.slot,
                              obs_before.dynamic_attachments[i].handle.slot);
                    EXPECT_EQ(obs_now.dynamic_attachments[i].handle.generation,
                              obs_before.dynamic_attachments[i].handle.generation);
                }
            };

    // 1. Negative time (e.g. clock.time = -1.0 and small negative value)
    {
        BundleRuntimeCheckpoint bad = valid_cp;
        bad.clock.time = -1.0;
        expect_unchanged_after_failed_restore("negative_time_minus_1", bad);
    }
    {
        BundleRuntimeCheckpoint bad = valid_cp;
        bad.clock.time = -1.0e-9;
        expect_unchanged_after_failed_restore("negative_time_small", bad);
    }
    // 2. Non-finite clock.time (NaN, +Inf, -Inf)
    {
        BundleRuntimeCheckpoint bad = valid_cp;
        bad.clock.time = std::numeric_limits<double>::quiet_NaN();
        expect_unchanged_after_failed_restore("nan_time", bad);
    }
    {
        BundleRuntimeCheckpoint bad = valid_cp;
        bad.clock.time = std::numeric_limits<double>::infinity();
        expect_unchanged_after_failed_restore("pos_inf_time", bad);
    }
    {
        BundleRuntimeCheckpoint bad = valid_cp;
        bad.clock.time = -std::numeric_limits<double>::infinity();
        expect_unchanged_after_failed_restore("neg_inf_time", bad);
    }
    // 3. Clock internal & physics-time inconsistencies
    {
        BundleRuntimeCheckpoint bad = valid_cp;
        bad.clock.microstep = 14U;
        expect_unchanged_after_failed_restore("microstep_mismatch", bad);
    }
    {
        BundleRuntimeCheckpoint bad = valid_cp;
        bad.clock.tick = 14U;
        bad.clock.microstep = 14U;
        expect_unchanged_after_failed_restore("tick_less_than_time", bad);
    }
    {
        BundleRuntimeCheckpoint bad = valid_cp;
        bad.clock.time = valid_cp.clock.time + 0.001;
        expect_unchanged_after_failed_restore("time_shifted_off_tick_dt", bad);
    }
    {
        BundleRuntimeCheckpoint bad = valid_cp;
        bad.clock.tick = 0U;
        bad.clock.microstep = 0U;
        expect_unchanged_after_failed_restore("zero_tick_nonzero_time", bad);
    }
    {
        BundleRuntimeCheckpoint bad = valid_cp;
        bad.clock.tick = 0U;
        bad.clock.microstep = 0U;
        bad.clock.time = 0.0;
        expect_unchanged_after_failed_restore("zero_clock_vs_nonzero_physics_time", bad);
    }
    {
        BundleRuntimeCheckpoint bad = valid_cp;
        bad.clock.tick = 50U;
        bad.clock.microstep = 50U;
        bad.clock.time = 50.0 * rt_a.GetFixedTimeStep();
        expect_unchanged_after_failed_restore("forged_consistent_clock_vs_physics_time", bad);
    }
    // 4. Faulted clock, invalid accumulator, mismatched digest, empty checkpoint
    {
        BundleRuntimeCheckpoint bad = valid_cp;
        bad.clock.faulted = true;
        expect_unchanged_after_failed_restore("faulted_clock", bad);
    }
    {
        BundleRuntimeCheckpoint bad = valid_cp;
        bad.accumulator_s = -1.0e-4;
        expect_unchanged_after_failed_restore("negative_accumulator", bad);
    }
    {
        BundleRuntimeCheckpoint bad = valid_cp;
        bad.accumulator_s = std::numeric_limits<double>::quiet_NaN();
        expect_unchanged_after_failed_restore("nan_accumulator", bad);
    }
    {
        BundleRuntimeCheckpoint bad = valid_cp;
        bad.accumulator_s = std::numeric_limits<double>::infinity();
        expect_unchanged_after_failed_restore("inf_accumulator", bad);
    }
    {
        BundleRuntimeCheckpoint bad = valid_cp;
        bad.bundle_digest = "0000000000000000000000000000000000000000000000000000000000000000";
        expect_unchanged_after_failed_restore("mismatched_bundle_digest", bad);
    }
    {
        BundleRuntimeCheckpoint bad;
        expect_unchanged_after_failed_restore("empty_invalid_checkpoint", bad);
    }
    // 5. Foreign physics_checkpoint with forged bundle_digest and forged matching clock
    {
        BundleRuntimeCheckpoint bad = valid_cp;
        bad.physics_checkpoint = foreign_cp.physics_checkpoint;
        expect_unchanged_after_failed_restore("foreign_physics_checkpoint_forged_digest", bad);
    }

    // 6. Continuing simulation after all failed restores must match the untouched twin bit-for-bit,
    //    including consuming the preserved 0.5*dt accumulator and stepping with the preserved pad!
    {
        const auto adv_a = rt_a.Advance(half_dt);
        const auto adv_twin = rt_twin.Advance(half_dt);
        ASSERT_TRUE(adv_a.ok);
        ASSERT_TRUE(adv_twin.ok);
        EXPECT_EQ(adv_a.ticks_executed, 1U);
        EXPECT_EQ(adv_twin.ticks_executed, 1U);
        EXPECT_EQ(rt_a.GetTick(), 51U);
        EXPECT_EQ(rt_twin.GetTick(), 51U);

        for (int t = 0; t < 20; ++t) {
            if (t == 5) {
                ASSERT_TRUE(rt_a.SetJointControl("arm_bot", "shoulder_joint", PhysicsJointControlMode::Position, -0.2));
                ASSERT_TRUE(rt_twin.SetJointControl("arm_bot", "shoulder_joint", PhysicsJointControlMode::Position, -0.2));
            } else if (t == 10) {
                ASSERT_TRUE(rt_a.ReleaseAttachmentPad({"gantry_bot", "suction_pad"}));
                ASSERT_TRUE(rt_twin.ReleaseAttachmentPad({"gantry_bot", "suction_pad"}));
            }
            ASSERT_TRUE(rt_a.Step(1).ok);
            ASSERT_TRUE(rt_twin.Step(1).ok);
        }

        PhysicsGeneralizedState gen_a_cont;
        PhysicsGeneralizedState gen_twin_cont;
        ASSERT_TRUE(rt_a.QueryGeneralizedState(&gen_a_cont));
        ASSERT_TRUE(rt_twin.QueryGeneralizedState(&gen_twin_cont));
        ExpectGeneralizedStatesBitExact(gen_a_cont, gen_twin_cont, "post_failed_restore_continue_gen");
        ExpectObservationsBitExact(
                rt_a.GetObservation(), rt_twin.GetObservation(), true, "post_failed_restore_continue_obs");
    }

    // 7. Verify paused=true is preserved when a failed restore passes a checkpoint with paused=false.
    {
        ASSERT_TRUE(rt_a.Pause());
        ASSERT_TRUE(rt_a.IsPaused());
        ASSERT_DOUBLE_EQ(rt_a.GetAccumulator(), 0.0);
        BundleRuntimeCheckpoint bad = valid_cp;
        bad.paused = false;
        bad.clock.time = -0.5;
        EXPECT_FALSE(rt_a.RestoreCheckpoint(bad));
        EXPECT_TRUE(rt_a.IsPaused());
        const auto adv_paused = rt_a.Advance(0.02);
        EXPECT_TRUE(adv_paused.ok);
        EXPECT_EQ(adv_paused.ticks_executed, 0U);
        EXPECT_EQ(rt_a.GetTick(), 71U);
    }

    // 8. Finally, restoring the unmodified valid checkpoint still succeeds cleanly.
    ASSERT_TRUE(rt_a.RestoreCheckpoint(valid_cp));
    EXPECT_EQ(rt_a.GetTick(), 15U);
    EXPECT_NEAR(rt_a.GetSimTime(), 0.060, 1.0e-5);
    EXPECT_FALSE(rt_a.IsPaused());
    PhysicsGeneralizedState gen_restored;
    ASSERT_TRUE(rt_a.QueryGeneralizedState(&gen_restored));
    EXPECT_NEAR(gen_restored.sim_time_s, 0.060, 1.0e-5);
    EXPECT_TRUE(rt_a.GetObservation().attachment_pads[0].attached);
}

TEST(SceneBundleRuntimeTest, long_run_checkpoint_clock_tolerance_is_bounded_by_step) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend not compiled in.";
    }

    TempDirGuard tmp("long_run_clock_tol");
    TempProject proj("long_run_clock_tol");

    // Lightweight, bounded 1-DOF damped pendulum with non-dyadic fixed_dt = 0.004 s (250 Hz)
    // so long-run 60k / 100k stepping stays fast and finite across both f64 and f32 builds.
    auto* root = Object::New<Node3D>();
    root->SetName("LongRunWorkcell");
    root->SetStableId("long_run_workcell");

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetFixedTimeStep(static_cast<RealType>(0.004));
    ps->SetGravity(Vector3(0.0, 0.0, static_cast<RealType>(-9.80665)));
    root->AddChild(ps);

    auto* robot = Object::New<Robot3D>();
    robot->SetName("pendulum_bot");
    robot->SetStableId("pendulum_bot");
    root->AddChild(robot);

    auto* base = Object::New<Link3D>();
    base->SetName("base_link");
    base->SetStableId("pendulum_base");
    base->SetPosition(Vector3(0.0, 0.0, static_cast<RealType>(1.0)));
    base->SetHasInertial(true);
    base->SetMass(static_cast<RealType>(4.0));
    base->SetInertiaDiagonal(Vector3(0.05, 0.05, 0.05));
    auto* base_col = Object::New<CollisionShape3D>();
    base_col->SetName("base_col");
    base_col->SetStableId("pendulum_base_col");
    base_col->SetShape(MakeBox(0.10, 0.10, 0.10));
    base->AddChild(base_col);
    robot->AddChild(base);

    auto* arm = Object::New<Link3D>();
    arm->SetName("arm_link");
    arm->SetStableId("pendulum_arm");
    arm->SetPosition(Vector3(0.0, 0.0, static_cast<RealType>(-0.25)));
    arm->SetHasInertial(true);
    arm->SetMass(static_cast<RealType>(1.0));
    arm->SetInertiaDiagonal(Vector3(0.015, 0.015, 0.01));
    auto* arm_col = Object::New<CollisionShape3D>();
    arm_col->SetName("arm_col");
    arm_col->SetStableId("pendulum_arm_col");
    arm_col->SetShape(MakeBox(0.06, 0.06, 0.40));
    arm->AddChild(arm_col);
    base->AddChild(arm);

    auto* hinge = Object::New<Joint3D>();
    hinge->SetName("hinge_joint");
    hinge->SetStableId("pendulum_hinge");
    hinge->SetParentLink("base_link");
    hinge->SetChildLink("arm_link");
    hinge->SetJointType(JointType::Revolute);
    hinge->SetAxis(Vector3(0.0, 1.0, 0.0));
    hinge->SetLowerLimit(static_cast<RealType>(-1.5));
    hinge->SetUpperLimit(static_cast<RealType>(1.5));
    hinge->SetControlLowerLimit(static_cast<RealType>(-1.5));
    hinge->SetControlUpperLimit(static_cast<RealType>(1.5));
    hinge->SetForceLowerLimit(static_cast<RealType>(-40.0));
    hinge->SetForceUpperLimit(static_cast<RealType>(40.0));
    hinge->SetDamping(static_cast<RealType>(0.5));
    hinge->SetArmature(static_cast<RealType>(0.01));
    hinge->SetDriveMode(JointDriveMode::Position);
    hinge->SetDriveStiffness(static_cast<RealType>(60.0));
    hinge->SetDriveDamping(static_cast<RealType>(6.0));
    hinge->SetJointReferencePosition(static_cast<RealType>(0.0));
    hinge->SetInitialPosition(static_cast<RealType>(0.35));
    arm->AddChild(hinge);

    const auto bundle_dir = tmp.dir / "bundle";
    std::string export_err;
    ASSERT_TRUE(ExportWorkcellBundle(root, bundle_dir, true, &export_err)) << export_err;
    Object::Delete(root);

    SceneBundleRuntime rt;
    ASSERT_TRUE(rt.Load(bundle_dir.string(), MakeRuntimeLoadOptions(/*start_paused=*/false)).ok);
    const double effective_dt_s =
            static_cast<double>(static_cast<RealType>(rt.GetFixedTimeStep()));

    // Step through 60,000 ticks (where uncapped 1e-5 relative tolerance reaches 0.6*dt > 0.5*dt)
    // and 100,000 ticks (where uncapped 1e-5 relative tolerance reaches 1.0*dt).
    ASSERT_TRUE(rt.Step(60000).ok);
    ASSERT_EQ(rt.GetTick(), 60000U);
    BundleRuntimeCheckpoint cp_60k;
    ASSERT_TRUE(rt.CaptureCheckpoint(&cp_60k));

    ASSERT_TRUE(rt.Step(1).ok);
    ASSERT_EQ(rt.GetTick(), 60001U);
    BundleRuntimeCheckpoint cp_60k_plus_1;
    ASSERT_TRUE(rt.CaptureCheckpoint(&cp_60k_plus_1));
    const BundleRuntimeObservation obs_60k_plus_1 = rt.GetObservation();
    PhysicsGeneralizedState gen_60k_plus_1;
    ASSERT_TRUE(rt.QueryGeneralizedState(&gen_60k_plus_1));

    ASSERT_TRUE(rt.Step(39999).ok);
    ASSERT_EQ(rt.GetTick(), 100000U);
    BundleRuntimeCheckpoint cp_100k;
    ASSERT_TRUE(rt.CaptureCheckpoint(&cp_100k));

    ASSERT_TRUE(rt.Step(1).ok);
    ASSERT_EQ(rt.GetTick(), 100001U);
    BundleRuntimeCheckpoint cp_100k_plus_1;
    ASSERT_TRUE(rt.CaptureCheckpoint(&cp_100k_plus_1));
    const BundleRuntimeObservation obs_100k_plus_1 = rt.GetObservation();
    PhysicsGeneralizedState gen_100k_plus_1;
    ASSERT_TRUE(rt.QueryGeneralizedState(&gen_100k_plus_1));

    // Advance further with a non-zero sub-step accumulator so we verify atomicity on rejection.
    ASSERT_TRUE(rt.Step(25).ok);
    const double quarter_dt_s = 0.25 * rt.GetFixedTimeStep();
    const auto adv_quarter = rt.Advance(quarter_dt_s);
    ASSERT_TRUE(adv_quarter.ok);
    ASSERT_EQ(adv_quarter.ticks_executed, 0U);
    ASSERT_EQ(rt.GetTick(), 100026U);

    const BundleRuntimeObservation obs_before = rt.GetObservation();
    PhysicsGeneralizedState gen_before;
    ASSERT_TRUE(rt.QueryGeneralizedState(&gen_before));

    auto expect_rejected_atomically =
            [&](const std::string& label, const BundleRuntimeCheckpoint& bad_cp) {
                SCOPED_TRACE(label);
                EXPECT_FALSE(rt.RestoreCheckpoint(bad_cp));
                EXPECT_FALSE(rt.GetLastError().empty());
                EXPECT_EQ(rt.GetTick(), 100026U);
                EXPECT_DOUBLE_EQ(rt.GetSimTime(), obs_before.sim_time_s);
                EXPECT_DOUBLE_EQ(rt.GetAccumulator(), quarter_dt_s);
                EXPECT_FALSE(rt.IsPaused());
                PhysicsGeneralizedState gen_now;
                ASSERT_TRUE(rt.QueryGeneralizedState(&gen_now));
                ExpectGeneralizedStatesBitExact(gen_before, gen_now, label + "_gen");
                ExpectObservationsBitExact(obs_before, rt.GetObservation(), true, label + "_obs");
            };

    struct LongRunPair {
        const char* tag;
        const BundleRuntimeCheckpoint* cp_n;
        const BundleRuntimeCheckpoint* cp_n_plus_1;
    };
    const std::array<LongRunPair, 2> pairs{{
            {"60k", &cp_60k, &cp_60k_plus_1},
            {"100k", &cp_100k, &cp_100k_plus_1},
    }};

    for (const LongRunPair& pair : pairs) {
        const std::string prefix(pair.tag);
        const BundleRuntimeCheckpoint& cp_n = *pair.cp_n;
        const BundleRuntimeCheckpoint& cp_n1 = *pair.cp_n_plus_1;

        // 1. Off-by-+1 / -1 tick with original clock.time and physics snapshot.
        {
            BundleRuntimeCheckpoint bad = cp_n;
            bad.clock.tick += 1U;
            bad.clock.microstep = bad.clock.tick;
            expect_rejected_atomically(prefix + "_off_by_plus_1_tick", bad);
        }
        {
            BundleRuntimeCheckpoint bad = cp_n;
            bad.clock.tick -= 1U;
            bad.clock.microstep = bad.clock.tick;
            expect_rejected_atomically(prefix + "_off_by_minus_1_tick", bad);
        }
        // 2. Half-step bridged +1 / -1 tick (midpoint clock.time between phys_time and expected_time).
        {
            BundleRuntimeCheckpoint bad = cp_n;
            bad.clock.tick += 1U;
            bad.clock.microstep = bad.clock.tick;
            bad.clock.time = cp_n.clock.time + 0.5 * effective_dt_s;
            expect_rejected_atomically(prefix + "_half_step_bridge_plus_1", bad);
        }
        {
            BundleRuntimeCheckpoint bad = cp_n;
            bad.clock.tick -= 1U;
            bad.clock.microstep = bad.clock.tick;
            bad.clock.time = cp_n.clock.time - 0.5 * effective_dt_s;
            expect_rejected_atomically(prefix + "_half_step_bridge_minus_1", bad);
        }
        // 3. Same-tick sub-step clock shifts (+/-0.5*dt, +0.25*dt).
        {
            BundleRuntimeCheckpoint bad = cp_n;
            bad.clock.time = cp_n.clock.time + 0.5 * effective_dt_s;
            expect_rejected_atomically(prefix + "_same_tick_plus_half_dt", bad);
        }
        {
            BundleRuntimeCheckpoint bad = cp_n;
            bad.clock.time = cp_n.clock.time - 0.5 * effective_dt_s;
            expect_rejected_atomically(prefix + "_same_tick_minus_half_dt", bad);
        }
        {
            BundleRuntimeCheckpoint bad = cp_n;
            bad.clock.time = cp_n.clock.time + 0.25 * effective_dt_s;
            expect_rejected_atomically(prefix + "_same_tick_plus_quarter_dt", bad);
        }
        // 4. Cross-tick clock/physics swap between adjacent ticks N and N+1.
        {
            BundleRuntimeCheckpoint bad = cp_n;
            bad.clock = cp_n1.clock;
            expect_rejected_atomically(prefix + "_swap_phys_n_clock_n_plus_1", bad);
        }
        {
            BundleRuntimeCheckpoint bad = cp_n1;
            bad.clock = cp_n.clock;
            expect_rejected_atomically(prefix + "_swap_phys_n_plus_1_clock_n", bad);
        }
    }

    // 5. Extreme tick counts beyond exact double integer precision or mismatched huge ticks.
    {
        BundleRuntimeCheckpoint bad = cp_60k;
        bad.clock.tick = (std::uint64_t{1} << 53) + 1U;
        bad.clock.microstep = bad.clock.tick;
        bad.clock.time = static_cast<double>(bad.clock.tick) * effective_dt_s;
        expect_rejected_atomically("tick_exceeds_exact_double_range", bad);
    }
    {
        BundleRuntimeCheckpoint bad = cp_60k;
        bad.clock.tick = 1000000000ULL;
        bad.clock.microstep = bad.clock.tick;
        bad.clock.time = static_cast<double>(bad.clock.tick) * effective_dt_s;
        expect_rejected_atomically("synthetic_1e9_clock_vs_60k_physics", bad);
    }

    // 6. Positive long-run restores at both 100,000 ticks and 60,000 ticks succeed and reproduce
    //    the next tick bit-for-bit identically.
    ASSERT_TRUE(rt.RestoreCheckpoint(cp_100k));
    EXPECT_EQ(rt.GetTick(), 100000U);
    EXPECT_DOUBLE_EQ(rt.GetSimTime(), cp_100k.clock.time);
    ASSERT_TRUE(rt.Step(1).ok);
    EXPECT_EQ(rt.GetTick(), 100001U);
    {
        PhysicsGeneralizedState gen_replayed_100k;
        ASSERT_TRUE(rt.QueryGeneralizedState(&gen_replayed_100k));
        ExpectGeneralizedStatesBitExact(gen_100k_plus_1, gen_replayed_100k, "long_run_100k_replay_gen");
        ExpectObservationsBitExact(obs_100k_plus_1, rt.GetObservation(), true, "long_run_100k_replay_obs");
    }

    ASSERT_TRUE(rt.RestoreCheckpoint(cp_60k));
    EXPECT_EQ(rt.GetTick(), 60000U);
    EXPECT_DOUBLE_EQ(rt.GetSimTime(), cp_60k.clock.time);
    ASSERT_TRUE(rt.Step(1).ok);
    EXPECT_EQ(rt.GetTick(), 60001U);
    {
        PhysicsGeneralizedState gen_replayed_60k;
        ASSERT_TRUE(rt.QueryGeneralizedState(&gen_replayed_60k));
        ExpectGeneralizedStatesBitExact(gen_60k_plus_1, gen_replayed_60k, "long_run_60k_replay_gen");
        ExpectObservationsBitExact(obs_60k_plus_1, rt.GetObservation(), true, "long_run_60k_replay_obs");
    }
}

TEST(SceneBundleRuntimeTest, live_simulation_server_trajectory_parity) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend not compiled in.";
    }

    TempDirGuard tmp("sim_parity");
    TempProject proj("sim_parity");
    Node3D* root = CreateRuntimeTestWorkcell();

    const auto bundle_dir = tmp.dir / "bundle";
    std::string export_err;
    ASSERT_TRUE(ExportWorkcellBundle(root, bundle_dir, true, &export_err)) << export_err;

    // Build live SimulationServer from the exact same Node3D scene.
    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, /*register_singleton=*/false);
    ASSERT_TRUE(sim.BuildWorldFromScene(root)) << sim.GetLastError();

    // Load standalone SceneBundleRuntime from exported bundle (completely decoupled from root).
    SceneBundleRuntime runtime;
    ASSERT_TRUE(runtime.Load(bundle_dir.string(), MakeRuntimeLoadOptions(/*start_paused=*/true)).ok);

    constexpr double tol = 1.0e-12;

    auto compare_world_vs_runtime = [&](const std::string& stage) {
        SCOPED_TRACE(stage);
        const PhysicsSceneState& sim_state = sim.GetWorld()->GetSceneState();
        const BundleRuntimeObservation obs = runtime.GetObservation();
        ASSERT_EQ(sim_state.robots.size(), obs.robots.size());
        for (std::size_t ri = 0; ri < sim_state.robots.size(); ++ri) {
            const auto& sr = sim_state.robots[ri];
            const auto& br = obs.robots[ri];
            EXPECT_EQ(sr.name, br.name);
            ASSERT_EQ(sr.joints.size(), br.joints.size());
            for (std::size_t ji = 0; ji < sr.joints.size(); ++ji) {
                EXPECT_NEAR(static_cast<double>(sr.joints[ji].position), br.joints[ji].position, tol);
                EXPECT_NEAR(static_cast<double>(sr.joints[ji].velocity), br.joints[ji].velocity, tol);
                EXPECT_NEAR(static_cast<double>(sr.joints[ji].effort), br.joints[ji].effort, tol);
            }
            ASSERT_EQ(sr.links.size(), br.links.size());
            for (std::size_t li = 0; li < sr.links.size(); ++li) {
                const Vector3 sp = sr.links[li].global_transform.translation();
                EXPECT_NEAR(static_cast<double>(sp.x()), br.links[li].position_m[0], tol);
                EXPECT_NEAR(static_cast<double>(sp.y()), br.links[li].position_m[1], tol);
                EXPECT_NEAR(static_cast<double>(sp.z()), br.links[li].position_m[2], tol);
                EXPECT_NEAR(static_cast<double>(sr.links[li].linear_velocity.x()),
                            br.links[li].linear_velocity_world_mps[0], tol);
                EXPECT_NEAR(static_cast<double>(sr.links[li].linear_velocity.y()),
                            br.links[li].linear_velocity_world_mps[1], tol);
                EXPECT_NEAR(static_cast<double>(sr.links[li].linear_velocity.z()),
                            br.links[li].linear_velocity_world_mps[2], tol);
            }
            ASSERT_EQ(sr.sensors.size(), br.sensors.size());
            for (std::size_t si = 0; si < sr.sensors.size(); ++si) {
                EXPECT_EQ(sr.sensors[si].sensor_name, br.sensors[si].name);
                EXPECT_EQ(sr.sensors[si].enabled, br.sensors[si].enabled);
                EXPECT_EQ(sr.sensors[si].valid, br.sensors[si].valid);
                EXPECT_FALSE(br.sensors[si].descriptor_incomplete);
                EXPECT_EQ(sr.sensors[si].channel_names, br.sensors[si].channel_names);
                EXPECT_EQ(sr.sensors[si].sample_count, br.sensors[si].sample_count);
                EXPECT_EQ(sr.sensors[si].sample_tick, br.sensors[si].sample_tick);
                EXPECT_EQ(sr.sensors[si].timing_domain, br.sensors[si].timing_domain);
                EXPECT_NEAR(static_cast<double>(sr.sensors[si].timestamp), br.sensors[si].timestamp_s, tol);
                ASSERT_EQ(sr.sensors[si].values.size(), br.sensors[si].values.size());
                if (sr.sensors[si].sensor_name == "wrist_imu") {
                    EXPECT_TRUE(br.sensors[si].valid);
                    EXPECT_EQ(br.sensors[si].values.size(), 13u);
                }
                for (std::size_t vi = 0; vi < sr.sensors[si].values.size(); ++vi) {
                    EXPECT_NEAR(static_cast<double>(sr.sensors[si].values[vi]), br.sensors[si].values[vi], tol);
                }
            }
        }
        EXPECT_EQ(sim_state.contacts.size(), obs.contacts.size());
    };

    // Phase 1: Passive / default authored-drive 30-tick parity.
    for (int t = 0; t < 30; ++t) {
        ASSERT_TRUE(sim.StepOnce()) << sim.GetLastError();
        ASSERT_TRUE(runtime.Step(1).ok) << runtime.GetLastError();
        compare_world_vs_runtime("passive_tick_" + std::to_string(t + 1));
    }

    // Reset both and run Phase 2: Active control + external force + attachment pad 40-tick parity.
    ASSERT_TRUE(sim.Reset()) << sim.GetLastError();
    ASSERT_TRUE(runtime.Reset()) << runtime.GetLastError();

    for (int t = 0; t < 40; ++t) {
        if (t == 0) {
            ASSERT_TRUE(sim.GetWorld()->SetJointControl("arm_bot", "shoulder_joint", PhysicsJointControlMode::Position, static_cast<RealType>(0.55)));
            ASSERT_TRUE(runtime.SetJointControl("arm_bot", "shoulder_joint", PhysicsJointControlMode::Position, 0.55));
            ASSERT_TRUE(sim.GetWorld()->SetJointControl("arm_bot", "wrist_joint", PhysicsJointControlMode::Effort, static_cast<RealType>(1.5)));
            ASSERT_TRUE(runtime.SetJointControl("arm_bot", "wrist_joint", PhysicsJointControlMode::Effort, 1.5));
        } else if (t == 5) {
            ASSERT_TRUE(sim.GetWorld()->AttachAttachmentPad({"gantry_bot", "suction_pad"}).IsValid());
            ASSERT_TRUE(runtime.AttachAttachmentPad({"gantry_bot", "suction_pad"}).IsValid());
            ASSERT_TRUE(sim.GetWorld()->SetJointControl("gantry_bot", "lift_joint", PhysicsJointControlMode::Position, static_cast<RealType>(0.10)));
            ASSERT_TRUE(runtime.SetJointControl("gantry_bot", "lift_joint", PhysicsJointControlMode::Position, 0.10));
        } else if (t == 15) {
            ASSERT_TRUE(sim.GetWorld()->SetLinkExternalForce("payload_box", "payload_box", Vector3(static_cast<RealType>(0.90), 0.0, static_cast<RealType>(0.12)), Vector3(static_cast<RealType>(2.0), static_cast<RealType>(-1.0), 0.0)));
            ASSERT_TRUE(runtime.SetLinkExternalForce("payload_box", "payload_box", {0.90, 0.0, 0.12}, {2.0, -1.0, 0.0}));
        } else if (t == 25) {
            sim.GetWorld()->ClearExternalForces();
            runtime.ClearExternalForces();
        }
        ASSERT_TRUE(sim.StepOnce()) << sim.GetLastError();
        ASSERT_TRUE(runtime.Step(1).ok) << runtime.GetLastError();
        compare_world_vs_runtime("active_tick_" + std::to_string(t + 1));
    }

    sim.ClearWorld();
    Object::Delete(root);
}

#ifndef _WIN32
// Child entry invoked exclusively by hermetic_standalone_no_source_project_and_no_display_subprocess
// with DISPLAY / WAYLAND_DISPLAY / XDG_SESSION_TYPE unset and the original source project deleted.
TEST(SceneBundleRuntimeTest, DISABLED_HermeticChildEntry) {
    const char* bundle_dir_env = std::getenv("GOBOT_HERMETIC_BUNDLE_DIR");
    ASSERT_NE(bundle_dir_env, nullptr);

    // Verify strictly display-free environment.
    EXPECT_EQ(std::getenv("DISPLAY"), nullptr);
    EXPECT_EQ(std::getenv("WAYLAND_DISPLAY"), nullptr);
    EXPECT_EQ(std::getenv("XDG_SESSION_TYPE"), nullptr);

    SceneBundleRuntime runtime;
    SceneBundleRuntimeLoadOptions opts;
    opts.allow_f32_preview = false;
    opts.start_paused = true;
    const auto load_res = runtime.Load(bundle_dir_env, opts);

    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        EXPECT_FALSE(load_res.ok);
        EXPECT_EQ(load_res.error_code, SceneBundleLoadErrorCode::BackendUnavailable);
        return;
    }

    ASSERT_TRUE(load_res.ok) << load_res.error;
    EXPECT_TRUE(runtime.IsPaused());
    EXPECT_EQ(runtime.GetTick(), 0U);
    EXPECT_DOUBLE_EQ(runtime.GetFixedTimeStep(), static_cast<double>(static_cast<RealType>(0.004)));

    // Pause -> Advance(0 ticks) -> Step(5) -> Play -> Advance(15) -> Reset -> Repeat
    EXPECT_EQ(runtime.Advance(0.1).ticks_executed, 0U);
    ASSERT_TRUE(runtime.Step(5).ok);
    ASSERT_TRUE(runtime.Play());
    ASSERT_EQ(runtime.Advance(15.0 * runtime.GetFixedTimeStep(), 20).ticks_executed, 15U);
    EXPECT_EQ(runtime.GetTick(), 20U);

    const BundleRuntimeObservation obs_ep0 = runtime.GetObservation();
    PhysicsGeneralizedState gen_ep0;
    ASSERT_TRUE(runtime.QueryGeneralizedState(&gen_ep0));

    ASSERT_TRUE(runtime.Reset());
    ASSERT_TRUE(runtime.Pause());
    ASSERT_TRUE(runtime.Step(20).ok);

    const BundleRuntimeObservation obs_ep1 = runtime.GetObservation();
    PhysicsGeneralizedState gen_ep1;
    ASSERT_TRUE(runtime.QueryGeneralizedState(&gen_ep1));
    ExpectGeneralizedStatesBitExact(gen_ep0, gen_ep1, "hermetic_child_reset_gen");
    ExpectObservationsBitExact(obs_ep0, obs_ep1, /*compare_episode=*/false, "hermetic_child_reset_obs");
}

TEST(SceneBundleRuntimeTest, hermetic_standalone_no_source_project_and_no_display_subprocess) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend not compiled in (MuJoCo-OFF fail-closed checked in unloaded_and_fail_closed_gates).";
    }

    TempDirGuard tmp("hermetic");
    const auto src_proj_dir = tmp.dir / "source_project";
    const auto src_bundle_dir = tmp.dir / "source_bundle";
    const auto isolated_bundle_dir = tmp.dir / "isolated_bundle";
    const auto child_home = tmp.dir / "child_home";
    const auto child_cwd = tmp.dir / "child_cwd";
    std::filesystem::create_directories(src_proj_dir);
    std::filesystem::create_directories(child_home);
    std::filesystem::create_directories(child_cwd);

    // 1. Author and save a real .jscn project on disk, then export a verified bundle from it.
    {
        ProjectSettings settings{true};
        ASSERT_TRUE(settings.SetProjectPath(src_proj_dir.string()));
        SceneInitializer::Init();

        Node3D* root = CreateRuntimeTestWorkcell();
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(root));
        const std::string scene_path = (src_proj_dir / "workcell.jscn").string();
        ASSERT_TRUE(ResourceSaver::Save(packed, scene_path));
        Object::Delete(root);

        ReadOnlySceneExportOptions eopts;
        eopts.require_double_precision = true;
        eopts.include_compiled_mujoco_artifact = true;
        eopts.require_authored_stable_ids = true;
        eopts.check_initial_self_contacts = false;
        const ReadOnlySceneExportResult exported =
                ReadOnlySceneExtractor::LoadAndExtractFromPath(scene_path, eopts);
        ASSERT_TRUE(exported.ok) << exported.error;
        std::string werr;
        ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(exported, src_bundle_dir.string(), &werr)) << werr;

        SceneInitializer::Destroy();
    }

    // 2. Copy bundle to a standalone isolated directory and COMPLETELY DELETE the source project!
    std::filesystem::copy(src_bundle_dir, isolated_bundle_dir, std::filesystem::copy_options::recursive);
    std::filesystem::remove_all(src_proj_dir);
    std::filesystem::remove_all(src_bundle_dir);
    ASSERT_FALSE(std::filesystem::exists(src_proj_dir));
    ASSERT_FALSE(std::filesystem::exists(src_bundle_dir));
    ASSERT_TRUE(std::filesystem::exists(isolated_bundle_dir / "manifest.sha256"));

    // 3. Spawn a child process of this test binary with DISPLAY/WAYLAND_DISPLAY/XDG_SESSION_TYPE unset
    //    and isolated empty HOME & CWD.
    const std::filesystem::path self_exe = std::filesystem::read_symlink("/proc/self/exe");
    ASSERT_TRUE(std::filesystem::exists(self_exe));

    const pid_t pid = ::fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
        ::unsetenv("DISPLAY");
        ::unsetenv("WAYLAND_DISPLAY");
        ::unsetenv("XDG_SESSION_TYPE");
        ::setenv("HOME", child_home.c_str(), 1);
        ::setenv("GOBOT_HERMETIC_BUNDLE_DIR", isolated_bundle_dir.c_str(), 1);
        if (::chdir(child_cwd.c_str()) != 0) {
            ::_exit(97);
        }
        std::string exe_str = self_exe.string();
        std::string filter_arg = "--gtest_filter=SceneBundleRuntimeTest.DISABLED_HermeticChildEntry";
        std::string run_disabled = "--gtest_also_run_disabled_tests";
        char* argv[] = {exe_str.data(), filter_arg.data(), run_disabled.data(), nullptr};
        ::execv(exe_str.c_str(), argv);
        ::_exit(98);
    }

    int status = 0;
    ASSERT_EQ(::waitpid(pid, &status, 0), pid);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0);

    // Verify zero imgui.ini leakage in child HOME or CWD.
    EXPECT_FALSE(std::filesystem::exists(child_home / "imgui.ini"));
    EXPECT_FALSE(std::filesystem::exists(child_cwd / "imgui.ini"));
}

#ifdef GOBOT_BUNDLE_RUN_BIN
namespace {

struct CliSubprocessResult {
    int exit_code{-1};
    std::string stdout_text;
    std::string stderr_text;
};

CliSubprocessResult RunCliDisplayFree(const std::vector<std::string>& args,
                                      const std::filesystem::path& home_dir,
                                      const std::filesystem::path& cwd_dir) {
    CliSubprocessResult res;
    const std::filesystem::path out_file = home_dir / "cli_stdout.tmp";
    const std::filesystem::path err_file = home_dir / "cli_stderr.tmp";
    std::error_code ec;
    std::filesystem::remove(out_file, ec);
    std::filesystem::remove(err_file, ec);

    const pid_t pid = ::fork();
    if (pid == 0) {
        ::unsetenv("DISPLAY");
        ::unsetenv("WAYLAND_DISPLAY");
        ::unsetenv("XDG_SESSION_TYPE");
        ::setenv("HOME", home_dir.c_str(), 1);
        if (::chdir(cwd_dir.c_str()) != 0) {
            ::_exit(97);
        }
        FILE* fout = std::freopen(out_file.c_str(), "wb", stdout);
        FILE* ferr = std::freopen(err_file.c_str(), "wb", stderr);
        if (!fout || !ferr) {
            ::_exit(96);
        }
        std::vector<std::string> owned_args = args;
        std::vector<char*> argv;
        argv.reserve(owned_args.size() + 1);
        for (std::string& a : owned_args) {
            argv.push_back(a.data());
        }
        argv.push_back(nullptr);
        ::execv(argv[0], argv.data());
        ::_exit(98);
    }
    int status = 0;
    if (pid > 0 && ::waitpid(pid, &status, 0) == pid && WIFEXITED(status)) {
        res.exit_code = WEXITSTATUS(status);
    }
    if (std::filesystem::exists(out_file)) {
        res.stdout_text = ReadWholeFile(out_file);
    }
    if (std::filesystem::exists(err_file)) {
        res.stderr_text = ReadWholeFile(err_file);
    }
    return res;
}

} // namespace

TEST(SceneBundleRuntimeTest, cli_and_cpp_produce_bit_exact_tick_by_tick_parity_and_standalone_hermetic_run) {
    const std::string cli_bin = GOBOT_BUNDLE_RUN_BIN;
    ASSERT_TRUE(std::filesystem::is_regular_file(cli_bin)) << cli_bin;

    TempDirGuard root_guard("s47b3_cli_parity");
    const std::filesystem::path home_dir = root_guard.dir / "home";
    const std::filesystem::path cwd_dir = root_guard.dir / "cwd";
    std::filesystem::create_directories(home_dir);
    std::filesystem::create_directories(cwd_dir);

    // 1. Always verify `info --json` and invalid argument exit code 2 (both MuJoCo ON and OFF).
    const CliSubprocessResult info_res = RunCliDisplayFree({cli_bin, "info", "--json"}, home_dir, cwd_dir);
    ASSERT_EQ(info_res.exit_code, 0) << info_res.stderr_text;
    EXPECT_TRUE(info_res.stderr_text.empty());
    const Json info_doc = Json::parse(info_res.stdout_text);
    EXPECT_TRUE(info_doc["ok"].get<bool>());
    EXPECT_EQ(info_doc["tool"].get<std::string>(), "gobot_bundle_run");
    EXPECT_EQ(info_doc["schema_version"].get<std::uint32_t>(), 1U);
    EXPECT_EQ(info_doc["bundle_format_version"].get<std::uint32_t>(), 1U);
    EXPECT_EQ(info_doc["build_real_precision"].get<std::string>(), "f64");
    EXPECT_TRUE(info_doc["is_double_precision_build"].get<bool>());
    EXPECT_EQ(info_doc["real_t_bytes"].get<std::uint32_t>(), 8U);
    EXPECT_EQ(info_doc["mujoco_enabled"].get<bool>(),
              PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu));

    const CliSubprocessResult bad_res = RunCliDisplayFree({cli_bin, "bogus"}, home_dir, cwd_dir);
    EXPECT_EQ(bad_res.exit_code, 2);

    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        EXPECT_FALSE(info_doc["capabilities"]["run_f64_bundle"].get<bool>());
        EXPECT_FALSE(std::filesystem::exists(home_dir / "imgui.ini"));
        EXPECT_FALSE(std::filesystem::exists(cwd_dir / "imgui.ini"));
        return;
    }

    // 2. Export the full workcell bundle, relocate to standalone directory, and delete source project!
    const std::filesystem::path src_proj_dir = root_guard.dir / "authoring_proj";
    const std::filesystem::path src_bundle_dir = root_guard.dir / "exported_bundle";
    const std::filesystem::path isolated_bundle_dir = root_guard.dir / "standalone_bundle";
    std::filesystem::create_directories(src_proj_dir);

    {
        ProjectSettings ps{false};
        ProjectSettings::Scope ps_scope(&ps);
        ASSERT_TRUE(ps.SetProjectPath(src_proj_dir.string()));
        SceneInitializer::Init();

        Node3D* workcell = CreateRuntimeTestWorkcell();
        ASSERT_NE(workcell, nullptr);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(workcell));
        ASSERT_TRUE(ResourceSaver::Save(packed, (src_proj_dir / "workcell.jscn").string()));
        delete workcell;

        ReadOnlySceneExportOptions exp_opts;
        exp_opts.require_double_precision = true;
        exp_opts.include_compiled_mujoco_artifact = true;
        exp_opts.check_initial_self_contacts = false;
        const ReadOnlySceneExportResult exported =
                ReadOnlySceneExtractor::LoadAndExtractFromPath("res://workcell.jscn", exp_opts);
        ASSERT_TRUE(exported.ok) << exported.error;
        std::string werr;
        ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(exported, src_bundle_dir.string(), &werr)) << werr;

        SceneInitializer::Destroy();
    }

    std::filesystem::copy(src_bundle_dir, isolated_bundle_dir, std::filesystem::copy_options::recursive);
    std::filesystem::remove_all(src_proj_dir);
    std::filesystem::remove_all(src_bundle_dir);
    ASSERT_FALSE(std::filesystem::exists(src_proj_dir));
    ASSERT_FALSE(std::filesystem::exists(src_bundle_dir));

    // 3. Write deterministic active-control + gains + external-force schedule.
    const Json controls_doc{
            {"schema_version", 1},
            {"actions",
             Json::array({
                     Json{{"tick", 0},
                          {"op", "set_joint_gains"},
                          {"robot", "arm_bot"},
                          {"joint", "shoulder_joint"},
                          {"gains", Json{{"position_stiffness", 80.0}, {"velocity_damping", 7.5}}}},
                     Json{{"tick", 0},
                          {"op", "set_joint_control"},
                          {"robot", "arm_bot"},
                          {"joint", "shoulder_joint"},
                          {"mode", "position"},
                          {"target", 0.4}},
                     Json{{"tick", 5},
                          {"op", "set_joint_command"},
                          {"robot", "arm_bot"},
                          {"joint", "wrist_joint"},
                          {"command", Json{{"mode", "effort"}, {"target_effort", 1.75}}}},
                     Json{{"tick", 9},
                          {"op", "set_link_external_force"},
                          {"robot", "payload_box"},
                          {"link", "payload_box"},
                          {"point_world_m", Json::array({0.9, 0.0, 0.1})},
                          {"force_world_n", Json::array({1.25, -0.5, 0.0})}},
                     Json{{"tick", 14}, {"op", "clear_external_forces"}},
                     Json{{"tick", 16},
                          {"op", "clear_joint_gains"},
                          {"robot", "arm_bot"},
                          {"joint", "shoulder_joint"}},
             })},
    };
    const std::filesystem::path controls_path = root_guard.dir / "controls.json";
    WriteWholeFile(controls_path, controls_doc.dump(2) + "\n");

    // 4. Execute CLI `verify` and `run` (--steps 20 --pause-at 8 --reset-check --record-trajectory --include-generalized-state).
    const std::vector<std::string> verify_args = {cli_bin, "verify", "--bundle", isolated_bundle_dir.string()};
    const CliSubprocessResult verify_res = RunCliDisplayFree(verify_args, home_dir, cwd_dir);
    ASSERT_EQ(verify_res.exit_code, 0) << verify_res.stderr_text;
    const Json verify_doc = Json::parse(verify_res.stdout_text);
    EXPECT_TRUE(verify_doc["ok"].get<bool>());
    EXPECT_TRUE(verify_doc["physics_verified"].get<bool>());

    const std::filesystem::path cli_json_out = root_guard.dir / "cli_run_report.json";
    std::vector<std::string> run_args = {
            cli_bin,
            "run",
            "--bundle",
            isolated_bundle_dir.string(),
            "--steps",
            "20",
            "--pause-at",
            "8",
            "--reset-check",
            "--record-trajectory",
            "--include-generalized-state",
            "--controls",
            controls_path.string(),
            "--json-out",
            cli_json_out.string(),
    };
    const CliSubprocessResult run_res = RunCliDisplayFree(run_args, home_dir, cwd_dir);
    ASSERT_EQ(run_res.exit_code, 0) << run_res.stderr_text;
    ASSERT_TRUE(std::filesystem::is_regular_file(cli_json_out));
    const Json cli_report = Json::parse(ReadWholeFile(cli_json_out));
    EXPECT_TRUE(cli_report["ok"].get<bool>());
    EXPECT_TRUE(cli_report["pause_check"]["executed"].get<bool>());
    EXPECT_TRUE(cli_report["pause_check"]["passed"].get<bool>());
    EXPECT_EQ(cli_report["pause_check"]["paused_advance_ticks_executed"].get<std::uint64_t>(), 0U);
    EXPECT_TRUE(cli_report["reset_check"]["passed"].get<bool>());
    EXPECT_TRUE(cli_report["reset_check"]["trajectory_checked"].get<bool>());
    ASSERT_TRUE(cli_report["reset_check"]["trajectory_exact"].is_boolean());
    EXPECT_TRUE(cli_report["reset_check"]["trajectory_exact"].get<bool>());
    EXPECT_TRUE(cli_report["controls"]["provided"].get<bool>());
    EXPECT_FALSE(cli_report["controls"]["allow_truncated"].get<bool>());
    EXPECT_EQ(cli_report["controls"]["total_actions"].get<std::uint64_t>(), 6U);
    EXPECT_EQ(cli_report["controls"]["executed_actions"].get<std::uint64_t>(), 6U);
    EXPECT_EQ(cli_report["controls"]["unexecuted_actions"].get<std::uint64_t>(), 0U);
    ASSERT_EQ(cli_report["trajectory"].size(), 21U);

    // 5. Execute C++ SceneBundleRuntime with the exact same continuous schedule and compare every tick 0..20 bit-for-bit!
    SceneBundleRuntime cpp_rt;
    SceneBundleRuntimeLoadOptions opts;
    opts.allow_f32_preview = false;
    opts.start_paused = true;
    const SceneBundleRuntimeLoadResult load_res = cpp_rt.Load(isolated_bundle_dir.string(), opts);
    ASSERT_TRUE(load_res.ok) << load_res.error;

    auto compare_tick = [&](std::uint64_t tick_idx) {
        Json cpp_obs = SceneBundleRuntime::ToJson(cpp_rt.GetObservation());
        PhysicsGeneralizedState cpp_gen;
        ASSERT_TRUE(cpp_rt.QueryGeneralizedState(&cpp_gen));
        cpp_obs["generalized_state"] = SceneBundleRuntime::ToJson(cpp_gen);
        cpp_obs["paused"] = false;

        Json cli_obs = cli_report["trajectory"][static_cast<std::size_t>(tick_idx)];
        cli_obs["paused"] = false;
        EXPECT_EQ(cpp_obs, cli_obs) << "Bit-exact C++ vs CLI mismatch at tick " << tick_idx;
    };

    compare_tick(0);
    for (std::uint64_t t = 0; t < 20; ++t) {
        if (t == 0) {
            JointControllerGains g;
            g.position_stiffness = static_cast<RealType>(80.0);
            g.velocity_damping = static_cast<RealType>(7.5);
            ASSERT_TRUE(cpp_rt.SetJointGains("arm_bot", "shoulder_joint", g));
            ASSERT_TRUE(cpp_rt.SetJointControl("arm_bot", "shoulder_joint", PhysicsJointControlMode::Position, 0.4));
        } else if (t == 5) {
            JointControllerCommand cmd;
            cmd.mode = PhysicsJointControlMode::Effort;
            cmd.target_effort = static_cast<RealType>(1.75);
            ASSERT_TRUE(cpp_rt.SetJointCommand("arm_bot", "wrist_joint", cmd));
        } else if (t == 9) {
            ASSERT_TRUE(cpp_rt.SetLinkExternalForce(
                    "payload_box", "payload_box", {0.9, 0.0, 0.1}, {1.25, -0.5, 0.0}));
        } else if (t == 14) {
            cpp_rt.ClearExternalForces();
        } else if (t == 16) {
            ASSERT_TRUE(cpp_rt.ClearJointGains("arm_bot", "shoulder_joint"));
        }
        const BundleRuntimeStepResult sr = cpp_rt.Step(1);
        ASSERT_TRUE(sr.ok) << sr.error;
        compare_tick(t + 1);
    }

    EXPECT_FALSE(std::filesystem::exists(home_dir / "imgui.ini"));
    EXPECT_FALSE(std::filesystem::exists(cwd_dir / "imgui.ini"));
}

TEST(SceneBundleRuntimeTest, cli_rejects_out_of_range_controls_and_distinguishes_unchecked_trajectory) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    const std::string cli_bin = GOBOT_BUNDLE_RUN_BIN;
    ASSERT_TRUE(std::filesystem::is_regular_file(cli_bin)) << cli_bin;

    TempDirGuard root_guard("s47b3_cli_p2_guards");
    const std::filesystem::path src_proj_dir = root_guard.dir / "authoring_proj";
    const std::filesystem::path bundle_dir = root_guard.dir / "standalone_bundle";
    const std::filesystem::path home_dir = root_guard.dir / "home";
    const std::filesystem::path cwd_dir = root_guard.dir / "cwd";
    std::filesystem::create_directories(src_proj_dir);
    std::filesystem::create_directories(home_dir);
    std::filesystem::create_directories(cwd_dir);

    {
        ProjectSettings ps{false};
        ProjectSettings::Scope ps_scope(&ps);
        ASSERT_TRUE(ps.SetProjectPath(src_proj_dir.string()));
        SceneInitializer::Init();

        Node3D* workcell = CreateRuntimeTestWorkcell();
        ASSERT_NE(workcell, nullptr);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(workcell));
        ASSERT_TRUE(ResourceSaver::Save(packed, (src_proj_dir / "workcell.jscn").string()));
        delete workcell;

        ReadOnlySceneExportOptions exp_opts;
        exp_opts.require_double_precision = true;
        exp_opts.include_compiled_mujoco_artifact = true;
        exp_opts.check_initial_self_contacts = false;
        const ReadOnlySceneExportResult exported =
                ReadOnlySceneExtractor::LoadAndExtractFromPath("res://workcell.jscn", exp_opts);
        ASSERT_TRUE(exported.ok) << exported.error;
        std::string werr;
        ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(exported, bundle_dir.string(), &werr)) << werr;

        SceneInitializer::Destroy();
    }
    std::filesystem::remove_all(src_proj_dir);

    auto make_run_args = [&](std::vector<std::string> extra) {
        std::vector<std::string> args = {cli_bin, "run", "--bundle", bundle_dir.string()};
        args.insert(args.end(), extra.begin(), extra.end());
        return args;
    };

    // P2-1a: Default rejects control action at tick == steps (even if action targets an invalid joint).
    const std::filesystem::path oob_controls_path = root_guard.dir / "controls_oob.json";
    const Json oob_controls{
            {"schema_version", 1},
            {"actions",
             Json::array({
                     Json{{"tick", 0},
                          {"op", "set_joint_control"},
                          {"robot", "arm_bot"},
                          {"joint", "shoulder_joint"},
                          {"mode", "position"},
                          {"target", 0.2}},
                     Json{{"tick", 16},
                          {"op", "set_joint_control"},
                          {"robot", "arm_bot"},
                          {"joint", "nonexistent_joint"},
                          {"mode", "position"},
                          {"target", 0.5}},
                     Json{{"tick", 20}, {"op", "clear_external_forces"}},
             })},
    };
    WriteWholeFile(oob_controls_path, oob_controls.dump(2) + "\n");

    const CliSubprocessResult reject_oob = RunCliDisplayFree(
            make_run_args({"--steps", "16", "--controls", oob_controls_path.string()}),
            home_dir,
            cwd_dir);
    EXPECT_EQ(reject_oob.exit_code, 2);
    EXPECT_NE(reject_oob.stderr_text.find("tick >= --steps"), std::string::npos) << reject_oob.stderr_text;
    EXPECT_NE(reject_oob.stderr_text.find("--allow-truncated-controls"), std::string::npos)
            << reject_oob.stderr_text;

    // P2-1b: --steps 0 rejects action at tick == 0 by default.
    const std::filesystem::path tick0_controls_path = root_guard.dir / "controls_tick0.json";
    const Json tick0_controls{
            {"schema_version", 1},
            {"actions",
             Json::array({
                     Json{{"tick", 0}, {"op", "clear_external_forces"}},
             })},
    };
    WriteWholeFile(tick0_controls_path, tick0_controls.dump(2) + "\n");

    const CliSubprocessResult reject_steps0 = RunCliDisplayFree(
            make_run_args({"--steps", "0", "--controls", tick0_controls_path.string()}),
            home_dir,
            cwd_dir);
    EXPECT_EQ(reject_steps0.exit_code, 2);

    // P2-1c: Explicit --allow-truncated-controls executes in-range actions and reports unexecuted count.
    const CliSubprocessResult allow_oob = RunCliDisplayFree(
            make_run_args({"--steps",
                           "16",
                           "--controls",
                           oob_controls_path.string(),
                           "--allow-truncated-controls"}),
            home_dir,
            cwd_dir);
    ASSERT_EQ(allow_oob.exit_code, 0) << allow_oob.stderr_text;
    const Json allow_oob_doc = Json::parse(allow_oob.stdout_text);
    EXPECT_TRUE(allow_oob_doc["ok"].get<bool>());
    EXPECT_TRUE(allow_oob_doc["controls"]["provided"].get<bool>());
    EXPECT_TRUE(allow_oob_doc["controls"]["allow_truncated"].get<bool>());
    EXPECT_EQ(allow_oob_doc["controls"]["total_actions"].get<std::uint64_t>(), 3U);
    EXPECT_EQ(allow_oob_doc["controls"]["executed_actions"].get<std::uint64_t>(), 1U);
    EXPECT_EQ(allow_oob_doc["controls"]["unexecuted_actions"].get<std::uint64_t>(), 2U);
    EXPECT_FALSE(allow_oob_doc["reset_check"]["requested"].get<bool>());
    EXPECT_FALSE(allow_oob_doc["reset_check"]["trajectory_checked"].get<bool>());
    EXPECT_TRUE(allow_oob_doc["reset_check"]["trajectory_exact"].is_null());

    // P2-1d: Boundary action at tick == steps - 1 (15) still executes and fails on nonexistent joint.
    const std::filesystem::path bad_t15_path = root_guard.dir / "controls_bad_t15.json";
    const Json bad_t15_controls{
            {"schema_version", 1},
            {"actions",
             Json::array({
                     Json{{"tick", 15},
                          {"op", "set_joint_control"},
                          {"robot", "arm_bot"},
                          {"joint", "nonexistent_joint"},
                          {"mode", "position"},
                          {"target", 0.5}},
             })},
    };
    WriteWholeFile(bad_t15_path, bad_t15_controls.dump(2) + "\n");

    const CliSubprocessResult bad_t15_res = RunCliDisplayFree(
            make_run_args({"--steps", "16", "--controls", bad_t15_path.string()}),
            home_dir,
            cwd_dir);
    EXPECT_EQ(bad_t15_res.exit_code, 1);
    const Json bad_t15_doc = Json::parse(bad_t15_res.stdout_text);
    EXPECT_FALSE(bad_t15_doc["ok"].get<bool>());
    EXPECT_EQ(bad_t15_doc["error_code"].get<std::string>(), "runtime_step_error");

    // P2-2a: --reset-check WITHOUT --record-trajectory reports trajectory_checked=false, trajectory_exact=null.
    const CliSubprocessResult reset_no_traj = RunCliDisplayFree(
            make_run_args({"--steps", "10", "--reset-check"}),
            home_dir,
            cwd_dir);
    ASSERT_EQ(reset_no_traj.exit_code, 0) << reset_no_traj.stderr_text;
    const Json reset_no_traj_doc = Json::parse(reset_no_traj.stdout_text);
    EXPECT_TRUE(reset_no_traj_doc["ok"].get<bool>());
    EXPECT_TRUE(reset_no_traj_doc["reset_check"]["requested"].get<bool>());
    EXPECT_TRUE(reset_no_traj_doc["reset_check"]["passed"].get<bool>());
    EXPECT_TRUE(reset_no_traj_doc["reset_check"]["initial_state_exact"].get<bool>());
    EXPECT_TRUE(reset_no_traj_doc["reset_check"]["final_state_exact"].get<bool>());
    EXPECT_FALSE(reset_no_traj_doc["reset_check"]["trajectory_checked"].get<bool>());
    EXPECT_TRUE(reset_no_traj_doc["reset_check"]["trajectory_exact"].is_null());

    // P2-2b: --reset-check WITH --record-trajectory reports trajectory_checked=true, trajectory_exact=true.
    const CliSubprocessResult reset_with_traj = RunCliDisplayFree(
            make_run_args({"--steps", "10", "--reset-check", "--record-trajectory"}),
            home_dir,
            cwd_dir);
    ASSERT_EQ(reset_with_traj.exit_code, 0) << reset_with_traj.stderr_text;
    const Json reset_with_traj_doc = Json::parse(reset_with_traj.stdout_text);
    EXPECT_TRUE(reset_with_traj_doc["ok"].get<bool>());
    EXPECT_TRUE(reset_with_traj_doc["reset_check"]["requested"].get<bool>());
    EXPECT_TRUE(reset_with_traj_doc["reset_check"]["passed"].get<bool>());
    EXPECT_TRUE(reset_with_traj_doc["reset_check"]["initial_state_exact"].get<bool>());
    EXPECT_TRUE(reset_with_traj_doc["reset_check"]["final_state_exact"].get<bool>());
    EXPECT_TRUE(reset_with_traj_doc["reset_check"]["trajectory_checked"].get<bool>());
    ASSERT_TRUE(reset_with_traj_doc["reset_check"]["trajectory_exact"].is_boolean());
    EXPECT_TRUE(reset_with_traj_doc["reset_check"]["trajectory_exact"].get<bool>());

    EXPECT_FALSE(std::filesystem::exists(home_dir / "imgui.ini"));
    EXPECT_FALSE(std::filesystem::exists(cwd_dir / "imgui.ini"));
}

TEST(SceneBundleRuntimeTest, cross_precision_f64_bundle_reset_preserves_bit_exact_initial_qacc) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    TempProject proj("cross_prec_reset");
    TempDirGuard tmp("cross_prec_reset_bundle");

    // Use exact dyadic (power-of-two) link coordinates & joint angles so geometry is exact in both
    // f32 and f64, with a horizontal arm so gravity (-9.80665) produces non-zero initial qacc[0].
    auto* root = Object::New<Node3D>();
    root->SetName("CrossPrecScene");
    root->SetStableId("cross_prec_scene");

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetFixedTimeStep(static_cast<RealType>(0.004));
    ps->SetGravity(Vector3(0.0, 0.0, static_cast<RealType>(-9.80665)));
    root->AddChild(ps);

    auto* robot = Object::New<Robot3D>();
    robot->SetName("pendulum_bot");
    robot->SetStableId("pendulum_bot");
    root->AddChild(robot);

    auto* base = Object::New<Link3D>();
    base->SetName("base_link");
    base->SetStableId("base_link");
    base->SetPosition(Vector3(0.0, 0.0, static_cast<RealType>(0.5)));
    base->SetHasInertial(true);
    base->SetMass(static_cast<RealType>(4.0));
    base->SetInertiaDiagonal(Vector3(0.0625, 0.0625, 0.0625));
    auto* base_col = Object::New<CollisionShape3D>();
    base_col->SetName("base_col");
    base_col->SetStableId("base_col");
    base_col->SetShape(MakeBox(0.125, 0.125, 0.125));
    base->AddChild(base_col);
    robot->AddChild(base);

    auto* arm = Object::New<Link3D>();
    arm->SetName("arm_link");
    arm->SetStableId("arm_link");
    arm->SetPosition(Vector3(static_cast<RealType>(0.25), 0.0, 0.0));
    arm->SetHasInertial(true);
    arm->SetMass(static_cast<RealType>(1.0));
    arm->SetInertiaDiagonal(Vector3(0.03125, 0.03125, 0.03125));
    auto* arm_col = Object::New<CollisionShape3D>();
    arm_col->SetName("arm_col");
    arm_col->SetStableId("arm_col");
    arm_col->SetShape(MakeBox(0.25, 0.0625, 0.0625));
    arm->AddChild(arm_col);
    base->AddChild(arm);

    auto* hinge = Object::New<Joint3D>();
    hinge->SetName("hinge");
    hinge->SetStableId("hinge");
    hinge->SetParentLink("base_link");
    hinge->SetChildLink("arm_link");
    hinge->SetJointType(JointType::Revolute);
    hinge->SetAxis(Vector3(0.0, 1.0, 0.0));
    hinge->SetPosition(Vector3(static_cast<RealType>(-0.125), 0.0, 0.0));
    hinge->SetLowerLimit(static_cast<RealType>(-1.5));
    hinge->SetUpperLimit(static_cast<RealType>(1.5));
    hinge->SetDriveMode(JointDriveMode::Position);
    hinge->SetDriveStiffness(static_cast<RealType>(32.0));
    hinge->SetDriveDamping(static_cast<RealType>(4.0));
    hinge->SetInitialPosition(static_cast<RealType>(0.25));
    arm->AddChild(hinge);

    const std::filesystem::path bundle_dir = tmp.dir / "bundle_f64_strict";
    std::string export_err;
    ASSERT_TRUE(ExportWorkcellBundle(root, bundle_dir, /*include_mujoco_artifact=*/true, &export_err))
            << export_err;
    Object::Delete(root);

    // Ensure the bundle encodes exact non-float32-representable double gravity (-9.80665) and
    // timestep (0.004) in both XML and descriptor as a strict f64 bundle so f32 builds exercise
    // cross-precision Load() vs Reset() mjOption preservation.
    std::string xml = ReadWholeFile(bundle_dir / "compiled_model.xml");
    const std::regex gravity_re(R"(gravity="[^"]*")");
    const std::regex timestep_re(R"(timestep="[^"]*")");
    ASSERT_TRUE(std::regex_search(xml, gravity_re));
    ASSERT_TRUE(std::regex_search(xml, timestep_re));
    xml = std::regex_replace(xml, gravity_re, "gravity=\"0 0 -9.80665\"", std::regex_constants::format_first_only);
    xml = std::regex_replace(xml, timestep_re, "timestep=\"0.004\"", std::regex_constants::format_first_only);
    WriteWholeFile(bundle_dir / "compiled_model.xml", xml);

    Json desc = Json::parse(ReadWholeFile(bundle_dir / "scene_descriptor.v1.json"));
    desc["physics_settings"]["gravity_mps2"] = Json::array({0.0, 0.0, -9.80665});
    desc["physics_settings"]["fixed_time_step_s"] = 0.004;
    desc["provenance"]["build_real_precision"] = "f64";
    desc["provenance"]["allow_f32_preview"] = false;
    desc["compiled_physics_artifact"]["xml_sha256"] = ReadOnlySceneExtractor::ComputeSha256Hex(xml);
    WriteWholeFile(bundle_dir / "scene_descriptor.v1.json", desc.dump(2) + "\n");

    Json manifest = Json::parse(ReadWholeFile(bundle_dir / "manifest.json"));
    manifest["build_real_precision"] = "f64";
    manifest["allow_f32_preview"] = false;
    WriteWholeFile(bundle_dir / "manifest.json", manifest.dump(2) + "\n");
    ReSignBundleDirectory(bundle_dir);

    SceneBundleRuntime rt;
    SceneBundleRuntimeLoadOptions opts;
    opts.allow_f32_preview = false; // Strict f64 acceptance on both f32 and f64 builds!
    opts.start_paused = true;
    const SceneBundleRuntimeLoadResult load_res = rt.Load(bundle_dir.string(), opts);
    ASSERT_TRUE(load_res.ok) << load_res.error;

    PhysicsGeneralizedState gen_load_t0;
    ASSERT_TRUE(rt.QueryGeneralizedState(&gen_load_t0));
    ASSERT_FALSE(gen_load_t0.qacc.empty());
    EXPECT_GT(std::abs(gen_load_t0.qacc[0]), 0.1);
    ASSERT_TRUE(rt.Step(10).ok);
    PhysicsGeneralizedState gen_ep0_t10;
    ASSERT_TRUE(rt.QueryGeneralizedState(&gen_ep0_t10));

    ASSERT_TRUE(rt.Reset());
    PhysicsGeneralizedState gen_reset_t0;
    ASSERT_TRUE(rt.QueryGeneralizedState(&gen_reset_t0));

    EXPECT_EQ(gen_load_t0.qpos0, gen_reset_t0.qpos0);
    EXPECT_EQ(gen_load_t0.qpos, gen_reset_t0.qpos);
    EXPECT_EQ(gen_load_t0.qvel, gen_reset_t0.qvel);
    EXPECT_EQ(gen_load_t0.ctrl, gen_reset_t0.ctrl);
    EXPECT_EQ(gen_load_t0.qacc, gen_reset_t0.qacc);

    ASSERT_TRUE(rt.Step(10).ok);
    PhysicsGeneralizedState gen_ep1_t10;
    ASSERT_TRUE(rt.QueryGeneralizedState(&gen_ep1_t10));
    EXPECT_EQ(gen_ep0_t10.qpos, gen_ep1_t10.qpos);
    EXPECT_EQ(gen_ep0_t10.qvel, gen_ep1_t10.qvel);
    EXPECT_EQ(gen_ep0_t10.qacc, gen_ep1_t10.qacc);
}
#endif
#endif

TEST(SceneBundleRuntimeTest, multisensor_live_vs_bundle_parity_across_all_types_noise_terrain_and_reset) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend not compiled in.";
    }

    TempDirGuard tmp("multisensor_parity");
    TempProject proj("multisensor_parity");

    auto* root = Object::New<Node3D>();
    root->SetName("MultiSensorWorkcell");
    root->SetStableId("multisensor_workcell");

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetFixedTimeStep(static_cast<RealType>(0.004));
    ps->SetGravity(Vector3(0.0, 0.0, static_cast<RealType>(-9.81)));
    root->AddChild(ps);

    // 1. Box terrain under the robot at z_top = 0.0
    auto* box_terrain = Object::New<Terrain3D>();
    box_terrain->SetName("terrain_box_pad");
    box_terrain->SetStableId("terrain_box_pad");
    TerrainBox tb;
    tb.center = Vector3(0.0, 0.0, -0.5);
    tb.size = Vector3(3.0, 3.0, 1.0);
    box_terrain->SetBoxes({tb});
    root->AddChild(box_terrain);

    // 2. Sloped 3x3 heightfield terrain at x = 2.5
    auto* hf_terrain = Object::New<Terrain3D>();
    hf_terrain->SetName("terrain_slope_hf");
    hf_terrain->SetStableId("terrain_slope_hf");
    TerrainHeightField hf;
    hf.center = Vector3(2.5, 0.0, 0.0);
    hf.size = Vector2(2.0, 2.0);
    hf.rows = 3;
    hf.cols = 3;
    hf.heights = {
            0.0, 0.2, 0.4,
            0.0, 0.2, 0.4,
            0.0, 0.2, 0.4,
    };
    hf.base_thickness = 0.2;
    hf_terrain->SetHeightFields({hf});
    root->AddChild(hf_terrain);

    // 3. Sloped mesh patch terrain at x = -2.5
    auto* mesh_terrain = Object::New<Terrain3D>();
    mesh_terrain->SetName("terrain_wedge_mesh");
    mesh_terrain->SetStableId("terrain_wedge_mesh");
    TerrainMeshPatch patch;
    patch.center = Vector3(-2.5, 0.0, 0.0);
    patch.vertices = {
            Vector3(-0.8, -0.8, 0.0),
            Vector3(0.8, -0.8, 0.4),
            Vector3(0.8, 0.8, 0.4),
            Vector3(-0.8, 0.8, 0.0),
            Vector3(-0.8, -0.8, -0.2),
            Vector3(0.8, -0.8, -0.2),
            Vector3(0.8, 0.8, -0.2),
            Vector3(-0.8, 0.8, -0.2),
    };
    patch.indices = {
            0, 1, 2, 0, 2, 3,
            4, 6, 5, 4, 7, 6,
            0, 4, 5, 0, 5, 1,
            1, 5, 6, 1, 6, 2,
            2, 6, 7, 2, 7, 3,
            3, 7, 4, 3, 4, 0,
    };
    mesh_terrain->SetMeshPatches({patch});
    root->AddChild(mesh_terrain);

    // 4. Non-terrain loose obstacle directly between sensors and terrains (must be ignored by mj_ray terrain filter!)
    auto* blocker = Object::New<CollisionShape3D>();
    blocker->SetName("overhead_blocker");
    blocker->SetStableId("overhead_blocker");
    blocker->SetPosition(Vector3(2.5, 0.0, 1.0));
    blocker->SetShape(MakeBox(1.5, 1.5, 0.1));
    root->AddChild(blocker);

    // 5. Robot with foot resting on box terrain + moving arm carrying all 6 sensor types
    auto* robot = Object::New<Robot3D>();
    robot->SetName("field_bot");
    robot->SetStableId("field_bot");
    root->AddChild(robot);

    auto* foot = Object::New<Link3D>();
    foot->SetName("foot_link");
    foot->SetStableId("field_foot");
    foot->SetPosition(Vector3(0.0, 0.0, 0.05));
    foot->SetHasInertial(true);
    foot->SetMass(static_cast<RealType>(3.0));
    foot->SetInertiaDiagonal(Vector3(0.02, 0.02, 0.02));
    auto* foot_col = Object::New<CollisionShape3D>();
    foot_col->SetName("foot_col");
    foot_col->SetStableId("field_foot_col");
    foot_col->SetShape(MakeBox(0.20, 0.20, 0.10));
    foot->AddChild(foot_col);
    robot->AddChild(foot);

    auto* foot_free = Object::New<Joint3D>();
    foot_free->SetName("root_free");
    foot_free->SetStableId("field_root_free");
    foot_free->SetChildLink("foot_link");
    foot_free->SetJointType(JointType::Floating);
    foot->AddChild(foot_free);

    auto* arm = Object::New<Link3D>();
    arm->SetName("arm_link");
    arm->SetStableId("field_arm");
    arm->SetPosition(Vector3(0.0, 0.0, 0.45));
    arm->SetHasInertial(true);
    arm->SetMass(static_cast<RealType>(1.2));
    arm->SetInertiaDiagonal(Vector3(0.01, 0.01, 0.01));
    auto* arm_col = Object::New<CollisionShape3D>();
    arm_col->SetName("arm_col");
    arm_col->SetStableId("field_arm_col");
    arm_col->SetShape(MakeBox(0.10, 0.10, 0.20));
    arm->AddChild(arm_col);
    foot->AddChild(arm);

    auto* hinge = Object::New<Joint3D>();
    hinge->SetName("arm_hinge");
    hinge->SetStableId("field_arm_hinge");
    hinge->SetParentLink("foot_link");
    hinge->SetChildLink("arm_link");
    hinge->SetJointType(JointType::Revolute);
    hinge->SetAxis(Vector3(0.0, 1.0, 0.0));
    hinge->SetLowerLimit(static_cast<RealType>(-1.2));
    hinge->SetUpperLimit(static_cast<RealType>(1.2));
    hinge->SetDriveMode(JointDriveMode::Position);
    hinge->SetDriveStiffness(static_cast<RealType>(30.0));
    hinge->SetDriveDamping(static_cast<RealType>(3.0));
    hinge->SetInitialPosition(static_cast<RealType>(0.15));
    arm->AddChild(hinge);

    // Sensor 1: IMU with full SensorNoiseModel + period 0.008
    auto* imu = Object::New<IMUSensor3D>();
    imu->SetName("imu_main");
    imu->SetStableId("field_imu_main");
    imu->SetPosition(Vector3(0.02, -0.01, 0.04));
    imu->SetQuaternion(Quaternion(Eigen::AngleAxis<RealType>(static_cast<RealType>(0.2), Vector3(0.0, 0.0, 1.0))));
    imu->SetSensorPeriod(static_cast<RealType>(0.008));
    auto imu_noise = MakeRef<SensorNoiseModel>();
    imu_noise->SetWhiteNoiseStddev(static_cast<RealType>(0.004));
    imu_noise->SetBiasMean(static_cast<RealType>(0.02));
    imu_noise->SetBiasStddev(static_cast<RealType>(0.003));
    imu_noise->SetRandomWalkStddev(static_cast<RealType>(0.001));
    imu_noise->SetQuantizationStep(static_cast<RealType>(0.0005));
    imu_noise->SetClipMin(static_cast<RealType>(-50.0));
    imu_noise->SetClipMax(static_cast<RealType>(50.0));
    imu_noise->SetSeedOffset(19u);
    imu->SetNoiseModel(imu_noise);
    arm->AddChild(imu);

    // Sensor 2: AngularMomentum
    auto* angmom = Object::New<AngularMomentumSensor3D>();
    angmom->SetName("angmom_main");
    angmom->SetStableId("field_angmom");
    angmom->SetSensorPeriod(static_cast<RealType>(0.004));
    arm->AddChild(angmom);

    // Sensor 3: ContactSensor on foot bottom (min_threshold=0.2, max_threshold=50.0, radius=0.06)
    auto* contact = Object::New<ContactSensor3D>();
    contact->SetName("foot_touch");
    contact->SetStableId("field_foot_touch");
    contact->SetPosition(Vector3(0.0, 0.0, -0.05));
    contact->SetRadius(static_cast<RealType>(0.06));
    contact->SetMinThreshold(static_cast<RealType>(0.2));
    contact->SetMaxThreshold(static_cast<RealType>(50.0));
    foot->AddChild(contact);

    // Sensor 4: RayCastSensor3D aiming at box terrain and mesh terrain
    auto* ray = Object::New<RayCastSensor3D>();
    ray->SetName("arm_ray");
    ray->SetStableId("field_arm_ray");
    ray->SetSampleOffsets({Vector3(0.0, 0.0, 0.0), Vector3(-2.5, 0.0, 0.5)});
    ray->SetRayDirection(Vector3(0.0, 0.0, -1.0));
    ray->SetRayDirectionWorldSpace(true);
    ray->SetRayAlignment(RayAlignmentMode::World);
    ray->SetMaxDistance(static_cast<RealType>(5.0));
    arm->AddChild(ray);

    // Sensor 5: TerrainHeightSensor3D over heightfield (through overhead blocker!)
    auto* th = Object::New<TerrainHeightSensor3D>();
    th->SetName("hf_height");
    th->SetStableId("field_hf_height");
    th->SetSampleOffsets({Vector3(2.5, 0.0, 1.0), Vector3(2.8, 0.0, 1.0)});
    th->SetRayDirection(Vector3(0.0, 0.0, -1.0));
    th->SetRayDirectionWorldSpace(true);
    th->SetRayAlignment(RayAlignmentMode::World);
    th->SetReductionMode(RayReductionMode::Min);
    th->SetMaxDistance(static_cast<RealType>(5.0));
    arm->AddChild(th);

    // Sensor 6: HeightScanner3D grid over box terrain
    auto* hs = Object::New<HeightScanner3D>();
    hs->SetName("box_grid");
    hs->SetStableId("field_box_grid");
    hs->SetPatternMode(RayPatternMode::Grid);
    hs->SetGridSize(Vector2(static_cast<RealType>(0.2), static_cast<RealType>(0.2)));
    hs->SetGridResolution(static_cast<RealType>(0.2));
    hs->SetReductionMode(RayReductionMode::None);
    hs->SetRayAlignment(RayAlignmentMode::Yaw);
    hs->SetMaxDistance(static_cast<RealType>(4.0));
    arm->AddChild(hs);

    // Sensor 7: Loose world-attached RayCastSensor3D hitting heightfield (through blocker) and mesh patch
    auto* loose_ray = Object::New<RayCastSensor3D>();
    loose_ray->SetName("world_scanner");
    loose_ray->SetStableId("field_world_scanner");
    loose_ray->SetPosition(Vector3(0.0, 0.0, 2.0));
    loose_ray->SetSampleOffsets({Vector3(2.5, 0.0, 0.0), Vector3(-2.5, 0.0, 0.0)});
    loose_ray->SetRayDirection(Vector3(0.0, 0.0, -1.0));
    loose_ray->SetRayDirectionWorldSpace(true);
    loose_ray->SetRayAlignment(RayAlignmentMode::World);
    loose_ray->SetMaxDistance(static_cast<RealType>(5.0));
    auto loose_noise = MakeRef<SensorNoiseModel>();
    loose_noise->SetWhiteNoiseStddev(static_cast<RealType>(0.002));
    loose_noise->SetSeedOffset(31u);
    loose_ray->SetNoiseModel(loose_noise);
    root->AddChild(loose_ray);

    const auto bundle_dir = tmp.dir / "multisensor_bundle";
    std::string export_err;
    ASSERT_TRUE(ExportWorkcellBundle(root, bundle_dir, true, &export_err)) << export_err;

    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, /*register_singleton=*/false);
    ASSERT_TRUE(sim.BuildWorldFromScene(root)) << sim.GetLastError();

    SceneBundleRuntime rt;
    SceneBundleRuntimeLoadOptions load_opts = MakeRuntimeLoadOptions(/*start_paused=*/true);
    load_opts.require_complete_sensor_descriptors = true;
    const auto load_res = rt.Load(bundle_dir.string(), load_opts);
    ASSERT_TRUE(load_res.ok) << load_res.error;
    EXPECT_FALSE(rt.HasIncompleteSensors());
    EXPECT_TRUE(rt.GetSensorDiagnostics().empty());

    std::string req_err;
    EXPECT_TRUE(rt.ValidateRequiredSensorsForClosedLoop(
            {"field_bot::imu_main", "field_bot::arm_link::angmom_main", "field_bot::foot_touch",
             "field_bot::arm_ray", "field_bot::hf_height", "field_bot::box_grid", "world_scanner"},
            &req_err))
            << req_err;

    constexpr double tol = 1.0e-12;
    auto compare_sensor = [&](const PhysicsSensorState& s_live,
                              const BundleRuntimeSensorObservation& s_bun,
                              const std::string& label) {
        SCOPED_TRACE(label);
        EXPECT_EQ(s_live.sensor_name, s_bun.name);
        EXPECT_EQ(s_live.enabled, s_bun.enabled);
        EXPECT_EQ(s_live.valid, s_bun.valid);
        EXPECT_TRUE(s_bun.valid);
        EXPECT_FALSE(s_bun.descriptor_incomplete);
        EXPECT_EQ(s_live.channel_names, s_bun.channel_names);
        EXPECT_EQ(s_live.sample_count, s_bun.sample_count);
        EXPECT_EQ(s_live.sample_tick, s_bun.sample_tick);
        EXPECT_EQ(s_live.timing_domain, s_bun.timing_domain);
        EXPECT_NEAR(static_cast<double>(s_live.timestamp), s_bun.timestamp_s, tol);
        EXPECT_NEAR(static_cast<double>(s_live.state_time_s), s_bun.state_time_s, tol);
        EXPECT_NEAR(static_cast<double>(s_live.dynamics_interval_start_time_s),
                    s_bun.dynamics_interval_start_time_s, tol);
        EXPECT_NEAR(static_cast<double>(s_live.dynamics_interval_end_time_s),
                    s_bun.dynamics_interval_end_time_s, tol);
        ASSERT_EQ(s_live.values.size(), s_bun.values.size());
        EXPECT_FALSE(s_bun.values.empty());
        for (std::size_t i = 0; i < s_live.values.size(); ++i) {
            EXPECT_NEAR(static_cast<double>(s_live.values[i]), s_bun.values[i], tol);
        }
        ASSERT_EQ(s_live.hits.size(), s_bun.hits.size());
        for (std::size_t hi = 0; hi < s_live.hits.size(); ++hi) {
            EXPECT_EQ(s_live.hits[hi].hit, s_bun.hits[hi].hit);
            EXPECT_EQ(s_live.hits[hi].terrain_name, s_bun.hits[hi].terrain_name);
            EXPECT_NEAR(static_cast<double>(s_live.hits[hi].distance), s_bun.hits[hi].distance_m, tol);
            for (int k = 0; k < 3; ++k) {
                EXPECT_NEAR(static_cast<double>(s_live.hits[hi].origin[k]),
                            s_bun.hits[hi].origin_m[static_cast<std::size_t>(k)], tol);
                EXPECT_NEAR(static_cast<double>(s_live.hits[hi].point[k]),
                            s_bun.hits[hi].point_m[static_cast<std::size_t>(k)], tol);
                EXPECT_NEAR(static_cast<double>(s_live.hits[hi].normal[k]),
                            s_bun.hits[hi].normal[static_cast<std::size_t>(k)], tol);
            }
        }
    };

    auto compare_all = [&](const std::string& stage) {
        SCOPED_TRACE(stage);
        const PhysicsSceneState& sim_state = sim.GetWorld()->GetSceneState();
        const BundleRuntimeObservation obs = rt.GetObservation();
        ASSERT_EQ(sim_state.robots.size(), obs.robots.size());
        ASSERT_EQ(sim_state.robots[0].sensors.size(), obs.robots[0].sensors.size());
        ASSERT_EQ(obs.robots[0].sensors.size(), 6u);
        for (std::size_t si = 0; si < obs.robots[0].sensors.size(); ++si) {
            compare_sensor(sim_state.robots[0].sensors[si], obs.robots[0].sensors[si],
                           stage + "::robot_sensor_" + obs.robots[0].sensors[si].name);
        }
        ASSERT_EQ(sim_state.loose_sensors.size(), obs.loose_sensors.size());
        ASSERT_EQ(obs.loose_sensors.size(), 1u);
        compare_sensor(sim_state.loose_sensors[0], obs.loose_sensors[0], stage + "::loose_world_scanner");

        // Verify authored terrain_name resolution across box, heightfield, and mesh patch!
        const auto& loose_hits = obs.loose_sensors[0].hits;
        ASSERT_EQ(loose_hits.size(), 2u);
        EXPECT_TRUE(loose_hits[0].hit);
        EXPECT_EQ(loose_hits[0].terrain_name, "terrain_slope_hf");
        EXPECT_NEAR(loose_hits[0].point_m[2], 0.2, 1.0e-6); // Center of 0.0..0.4 linear slope!
        EXPECT_TRUE(loose_hits[1].hit);
        EXPECT_EQ(loose_hits[1].terrain_name, "terrain_wedge_mesh");
        EXPECT_NEAR(loose_hits[1].point_m[2], 0.2, 1.0e-6); // Center of 0.0..0.4 mesh wedge!
    };

    compare_all("t0");
    bool saw_contact_force = false;
    for (int t = 0; t < 25; ++t) {
        if (t == 5) {
            ASSERT_TRUE(sim.GetWorld()->SetJointControl("field_bot", "arm_hinge", PhysicsJointControlMode::Position, -0.35));
            ASSERT_TRUE(rt.SetJointControl("field_bot", "arm_hinge", PhysicsJointControlMode::Position, -0.35));
        }
        ASSERT_TRUE(sim.StepOnce()) << sim.GetLastError();
        ASSERT_TRUE(rt.Step(1).ok) << rt.GetLastError();
        compare_all("step_" + std::to_string(t + 1));
        const auto obs = rt.GetObservation();
        if (!obs.robots[0].sensors[2].values.empty() && obs.robots[0].sensors[2].values[0] > 0.2) {
            saw_contact_force = true;
        }
    }
    EXPECT_TRUE(saw_contact_force);

    // Reset and verify exact parity for 10 more ticks (including deterministic noise RNG reset!).
    ASSERT_TRUE(sim.Reset()) << sim.GetLastError();
    ASSERT_TRUE(rt.Reset()) << rt.GetLastError();
    compare_all("post_reset_t0");
    for (int t = 0; t < 10; ++t) {
        ASSERT_TRUE(sim.StepOnce()) << sim.GetLastError();
        ASSERT_TRUE(rt.Step(1).ok) << rt.GetLastError();
        compare_all("post_reset_step_" + std::to_string(t + 1));
    }

    sim.ClearWorld();
    Object::Delete(root);
}

TEST(SceneBundleRuntimeTest, legacy_v1_bundle_sensor_compat_and_fail_closed_gates) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend not compiled in.";
    }

    TempDirGuard tmp("legacy_v1_sensors");
    TempProject proj("legacy_v1_sensors");

    auto* root = Object::New<Node3D>();
    root->SetName("LegacySensorScene");
    root->SetStableId("legacy_sensor_scene");

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetFixedTimeStep(static_cast<RealType>(0.005));
    root->AddChild(ps);

    auto* terrain = Object::New<Terrain3D>();
    terrain->SetName("legacy_floor");
    terrain->SetStableId("legacy_floor");
    TerrainBox tb;
    tb.center = Vector3(0.0, 0.0, -0.5);
    tb.size = Vector3(4.0, 4.0, 1.0);
    terrain->SetBoxes({tb});
    root->AddChild(terrain);

    auto* robot = Object::New<Robot3D>();
    robot->SetName("legacy_bot");
    robot->SetStableId("legacy_bot");
    root->AddChild(robot);

    auto* base = Object::New<Link3D>();
    base->SetName("base_link");
    base->SetStableId("legacy_base");
    base->SetPosition(Vector3(0.0, 0.0, 0.25));
    base->SetHasInertial(true);
    base->SetMass(static_cast<RealType>(2.0));
    base->SetInertiaDiagonal(Vector3(0.02, 0.02, 0.02));
    auto* base_col = Object::New<CollisionShape3D>();
    base_col->SetName("base_col");
    base_col->SetStableId("legacy_base_col");
    base_col->SetShape(MakeBox(0.2, 0.2, 0.2));
    base->AddChild(base_col);
    robot->AddChild(base);

    // 1. Clean un-noised IMU (fully recoverable in legacy v1!)
    auto* clean_imu = Object::New<IMUSensor3D>();
    clean_imu->SetName("clean_imu");
    clean_imu->SetStableId("legacy_clean_imu");
    base->AddChild(clean_imu);

    // 2. Noisy IMU (has_noise_model=true -> unrecoverable when noise_model stripped)
    auto* noisy_imu = Object::New<IMUSensor3D>();
    noisy_imu->SetName("noisy_imu");
    noisy_imu->SetStableId("legacy_noisy_imu");
    auto nm = MakeRef<SensorNoiseModel>();
    nm->SetWhiteNoiseStddev(static_cast<RealType>(0.01));
    nm->SetBiasMean(static_cast<RealType>(0.05));
    noisy_imu->SetNoiseModel(nm);
    base->AddChild(noisy_imu);

    // 3. Contact sensor (unrecoverable when contact block stripped)
    auto* contact = Object::New<ContactSensor3D>();
    contact->SetName("foot_contact");
    contact->SetStableId("legacy_foot_contact");
    contact->SetRadius(static_cast<RealType>(0.03));
    contact->SetMinThreshold(static_cast<RealType>(0.5));
    contact->SetMaxThreshold(static_cast<RealType>(40.0));
    base->AddChild(contact);

    // 4. Raycast sensor (unrecoverable when raycast block stripped)
    auto* ray = Object::New<RayCastSensor3D>();
    ray->SetName("down_ray");
    ray->SetStableId("legacy_down_ray");
    ray->SetSampleOffsets({Vector3(0.0, 0.0, 0.0), Vector3(0.1, 0.0, 0.0)});
    ray->SetMaxDistance(static_cast<RealType>(3.0));
    base->AddChild(ray);

    const auto bundle_dir = tmp.dir / "legacy_bundle";
    std::string export_err;
    ASSERT_TRUE(ExportWorkcellBundle(root, bundle_dir, true, &export_err)) << export_err;
    Object::Delete(root);

    // Simulate a genuine pre-S4.7c.1b legacy v1 bundle by stripping all new optional sensor extensions
    // and required_features from both scene_descriptor.v1.json and manifest.json, then re-signing.
    {
        Json desc = Json::parse(ReadWholeFile(bundle_dir / "scene_descriptor.v1.json"));
        desc["provenance"].erase("required_features");
        desc.erase("loose_sensors");
        for (Json& r : desc["robots"]) {
            for (Json& s : r["sensors"]) {
                s.erase("channel_names");
                s.erase("noise_model");
                s.erase("contact");
                s.erase("raycast");
            }
        }
        WriteWholeFile(bundle_dir / "scene_descriptor.v1.json", desc.dump(2) + "\n");

        Json manifest = Json::parse(ReadWholeFile(bundle_dir / "manifest.json"));
        manifest.erase("required_features");
        WriteWholeFile(bundle_dir / "manifest.json", manifest.dump(2) + "\n");
        ReSignBundleDirectory(bundle_dir);
    }

    // 1. SceneBundleReader still accepts legacy v1 bundles cleanly.
    SceneBundleLoadOptions reader_opts;
    reader_opts.allow_f32_preview = false;
    const auto reader_res = SceneBundleReader::LoadVerified(bundle_dir.string(), reader_opts);
    ASSERT_TRUE(reader_res.ok) << reader_res.error;
    EXPECT_TRUE(reader_res.bundle.required_features.empty());

    // 2. Strict runtime load gate rejects truncated legacy v1 bundle fail-closed.
    {
        SceneBundleRuntime strict_rt;
        SceneBundleRuntimeLoadOptions strict_opts = MakeRuntimeLoadOptions(true);
        strict_opts.require_complete_sensor_descriptors = true;
        const auto strict_res = strict_rt.Load(bundle_dir.string(), strict_opts);
        EXPECT_FALSE(strict_res.ok);
        EXPECT_EQ(strict_res.error_code, SceneBundleLoadErrorCode::ValidationError) << strict_res.error;
        EXPECT_FALSE(strict_rt.IsLoaded());
    }

    // 3. Default inspection/read-only mode loads cleanly, keeps clean_imu valid, and marks the 3 truncated
    //    sensors valid=false, descriptor_incomplete=true with empty values across t=0, Step, and Reset.
    SceneBundleRuntime rt;
    const auto load_res = rt.Load(bundle_dir.string(), MakeRuntimeLoadOptions(true));
    ASSERT_TRUE(load_res.ok) << load_res.error;
    EXPECT_TRUE(rt.HasIncompleteSensors());
    EXPECT_EQ(rt.GetSensorDiagnostics().size(), 3u);

    auto verify_legacy_obs = [&](const std::string& stage) {
        SCOPED_TRACE(stage);
        const BundleRuntimeObservation obs = rt.GetObservation();
        EXPECT_EQ(obs.sensor_diagnostics.size(), 3u);
        ASSERT_EQ(obs.robots.size(), 1u);
        ASSERT_EQ(obs.robots[0].sensors.size(), 4u);

        const auto& s_clean = obs.robots[0].sensors[0];
        EXPECT_EQ(s_clean.name, "clean_imu");
        EXPECT_TRUE(s_clean.valid);
        EXPECT_FALSE(s_clean.descriptor_incomplete);
        EXPECT_TRUE(s_clean.diagnostic.empty());
        EXPECT_EQ(s_clean.channel_names.size(), 13u);
        EXPECT_EQ(s_clean.values.size(), 13u);
        EXPECT_GT(s_clean.sample_count, 0u);

        for (std::size_t idx : {1u, 2u, 3u}) {
            const auto& s_trunc = obs.robots[0].sensors[idx];
            EXPECT_FALSE(s_trunc.valid) << s_trunc.name;
            EXPECT_TRUE(s_trunc.descriptor_incomplete) << s_trunc.name;
            EXPECT_FALSE(s_trunc.diagnostic.empty()) << s_trunc.name;
            EXPECT_EQ(s_trunc.sample_count, 0u) << s_trunc.name;
            EXPECT_TRUE(s_trunc.values.empty()) << s_trunc.name;
            EXPECT_TRUE(s_trunc.hits.empty()) << s_trunc.name;
        }
    };

    verify_legacy_obs("t0");
    ASSERT_TRUE(rt.Step(5).ok);
    verify_legacy_obs("step5");
    ASSERT_TRUE(rt.Reset());
    verify_legacy_obs("reset");

    // 4. Closed-loop required sensor validation passes for clean_imu and fails closed for any truncated sensor.
    std::string cl_err;
    EXPECT_TRUE(rt.ValidateRequiredSensorsForClosedLoop({"legacy_bot::clean_imu"}, &cl_err)) << cl_err;
    EXPECT_FALSE(rt.ValidateRequiredSensorsForClosedLoop({"legacy_bot::noisy_imu"}, &cl_err));
    EXPECT_NE(cl_err.find("legacy v1"), std::string::npos) << cl_err;
    EXPECT_FALSE(rt.ValidateRequiredSensorsForClosedLoop({"legacy_bot::foot_contact"}, &cl_err));
    EXPECT_FALSE(rt.ValidateRequiredSensorsForClosedLoop({"legacy_bot::down_ray"}, &cl_err));
    EXPECT_FALSE(rt.ValidateRequiredSensorsForClosedLoop({"legacy_bot::clean_imu", "legacy_bot::down_ray"}, &cl_err));

#if !defined(_WIN32) && defined(GOBOT_BUNDLE_RUN_BIN)
    // 5. CLI --strict-sensors rejects legacy truncated bundle; default CLI succeeds with diagnostics.
    const std::string cli_bin = GOBOT_BUNDLE_RUN_BIN;
    const std::filesystem::path cli_home = tmp.dir / "cli_home";
    const std::filesystem::path cli_cwd = tmp.dir / "cli_cwd";
    std::filesystem::create_directories(cli_home);
    std::filesystem::create_directories(cli_cwd);

    const CliSubprocessResult strict_cli = RunCliDisplayFree(
            {cli_bin, "run", "--bundle", bundle_dir.string(), "--steps", "3", "--strict-sensors"},
            cli_home, cli_cwd);
    EXPECT_NE(strict_cli.exit_code, 0);

    const CliSubprocessResult default_cli = RunCliDisplayFree(
            {cli_bin, "run", "--bundle", bundle_dir.string(), "--steps", "3"},
            cli_home, cli_cwd);
    ASSERT_EQ(default_cli.exit_code, 0) << default_cli.stderr_text;
    const Json cli_doc = Json::parse(default_cli.stdout_text);
    EXPECT_TRUE(cli_doc["ok"].get<bool>());
    ASSERT_TRUE(cli_doc["final_observation"].contains("sensor_diagnostics"));
    EXPECT_EQ(cli_doc["final_observation"]["sensor_diagnostics"].size(), 3u);
    const Json& cli_sensors = cli_doc["final_observation"]["robots"][0]["sensors"];
    ASSERT_EQ(cli_sensors.size(), 4u);
    EXPECT_TRUE(cli_sensors[0]["valid"].get<bool>());
    EXPECT_EQ(cli_sensors[0]["values"].size(), 13u);
    EXPECT_FALSE(cli_sensors[1]["valid"].get<bool>());
    EXPECT_TRUE(cli_sensors[1]["descriptor_incomplete"].get<bool>());
    EXPECT_TRUE(cli_sensors[1]["values"].empty());
    EXPECT_FALSE(std::filesystem::exists(cli_home / "imgui.ini"));
    EXPECT_FALSE(std::filesystem::exists(cli_cwd / "imgui.ini"));
#endif
}
