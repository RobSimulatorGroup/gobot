/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/resource_format_scene.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/io/resource_saver.hpp"
#include "gobot/physics/backends/mujoco_physics_world.hpp"
#include "gobot/physics/physics_scene_compiler.hpp"
#include "gobot/physics/physics_server.hpp"
#include "gobot/scene/attachment_pad_3d.hpp"
#include "gobot/scene/collision_shape_3d.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/resources/box_shape_3d.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/rigid_body_3d.hpp"
#include "gobot/scene/robot_3d.hpp"

namespace {

using namespace gobot;

void EnsureSceneFormatRegistered() {
    static bool registered = false;
    if (registered) return;
    static Ref<ResourceFormatSaverScene> saver = MakeRef<ResourceFormatSaverScene>();
    static Ref<ResourceFormatLoaderScene> loader = MakeRef<ResourceFormatLoaderScene>();
    ResourceSaver::AddResourceFormatSaver(saver, true);
    ResourceLoader::AddResourceFormatLoader(loader, true);
    registered = true;
}

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(const std::string& tag) {
        dir = std::filesystem::temp_directory_path() / ("gobot_s32a_" + tag);
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

Link3D* MakePhysicalLink(const std::string& name, const Vector3& pos, RealType mass = 1.0) {
    auto* link = Object::New<Link3D>();
    link->SetName(name);
    link->SetPosition(pos);
    link->SetHasInertial(true);
    link->SetMass(mass);
    link->SetInertiaDiagonal(Vector3(0.01, 0.01, 0.01));
    auto* shape = Object::New<CollisionShape3D>();
    shape->SetName(name + "_shape");
    auto box = MakeRef<BoxShape3D>();
    box->SetSize(Vector3(0.1, 0.1, 0.1));
    shape->SetShape(box);
    link->AddChild(shape);
    return link;
}

TEST(TestAttachmentPad3D, DefaultsValidationAndPropertyGuards) {
    auto* pad = Object::New<AttachmentPad3D>();
    pad->SetName("EndPad");

    EXPECT_TRUE(pad->IsEnabled());
    EXPECT_EQ(pad->GetMechanism(), AttachmentPadMechanism::Vacuum);
    EXPECT_EQ(pad->GetConstraintType(), AttachmentPadConstraintType::Weld);
    EXPECT_NEAR((pad->GetPadNormal() - Vector3(0.0, 0.0, 1.0)).norm(), 0.0, 1e-6);
    EXPECT_GT(pad->GetPadRadius(), 0.0);
    ASSERT_EQ(pad->GetContactPointOffsets().size(), 1u);
    EXPECT_NEAR(pad->GetContactPointOffsets()[0].norm(), 0.0, 1e-6);
    EXPECT_EQ(pad->GetMinEngagedPoints(), 1u);
    EXPECT_GT(pad->GetMaxNormalTensionN(), 0.0);
    EXPECT_GT(pad->GetMaxTangentialShearN(), 0.0);
    EXPECT_DOUBLE_EQ(static_cast<double>(pad->GetMaxTotalForceN()), 0.0);
    EXPECT_GT(pad->GetMaxPeelMomentNm(), 0.0);
    EXPECT_GT(pad->GetMaxTwistMomentNm(), 0.0);
    EXPECT_DOUBLE_EQ(static_cast<double>(pad->GetMaxTotalTorqueNm()), 0.0);
    EXPECT_GE(pad->GetOverloadBreakTimeS(), 0.0);
    EXPECT_EQ(pad->GetConstraintImpedance().size(), 5u);

    // Non-unit pad_normal is normalized; zero / NaN rejected.
    Variant accepted;
    EXPECT_TRUE(pad->ValidatePropertyValue("pad_normal", Variant(Vector3(0.0, 3.0, 4.0)), &accepted));
    EXPECT_NEAR((accepted.get_value<Vector3>() - Vector3(0.0, 0.6, 0.8)).norm(), 0.0, 1e-6);
    EXPECT_FALSE(pad->ValidatePropertyValue("pad_normal", Variant(Vector3(Vector3::Zero()))));
    const RealType nan_val = std::numeric_limits<RealType>::quiet_NaN();
    EXPECT_FALSE(pad->ValidatePropertyValue("pad_normal", Variant(Vector3(nan_val, 0.0, 1.0))));

    // Positive / bounded / non-empty checks.
    EXPECT_FALSE(pad->ValidatePropertyValue("pad_radius", Variant(RealType(0.0))));
    EXPECT_FALSE(pad->ValidatePropertyValue("pad_radius", Variant(RealType(-0.01))));
    EXPECT_FALSE(pad->ValidatePropertyValue("engagement_distance", Variant(RealType(0.0))));
    EXPECT_FALSE(pad->ValidatePropertyValue("max_alignment_angle_deg", Variant(RealType(0.0))));
    EXPECT_FALSE(pad->ValidatePropertyValue("max_alignment_angle_deg", Variant(RealType(95.0))));
    EXPECT_TRUE(pad->ValidatePropertyValue("max_alignment_angle_deg", Variant(RealType(90.0))));
    EXPECT_FALSE(pad->ValidatePropertyValue("min_engaged_points", Variant(std::uint32_t{0})));
    EXPECT_TRUE(pad->ValidatePropertyValue("min_engaged_points", Variant(std::uint32_t{3})));
    EXPECT_FALSE(pad->ValidatePropertyValue("contact_point_offsets", Variant(std::vector<Vector3>{})));
    EXPECT_FALSE(pad->ValidatePropertyValue(
            "contact_point_offsets", Variant(std::vector<Vector3>{Vector3(nan_val, 0.0, 0.0)})));
    EXPECT_FALSE(pad->ValidatePropertyValue("max_normal_tension_n", Variant(RealType(0.0))));
    EXPECT_FALSE(pad->ValidatePropertyValue("max_tangential_shear_n", Variant(RealType(-1.0))));
    EXPECT_TRUE(pad->ValidatePropertyValue("max_total_force_n", Variant(RealType(0.0))));
    EXPECT_TRUE(pad->ValidatePropertyValue("max_total_force_n", Variant(RealType(80.0))));
    EXPECT_FALSE(pad->ValidatePropertyValue("max_total_force_n", Variant(RealType(-0.1))));
    EXPECT_FALSE(pad->ValidatePropertyValue("max_total_force_n", Variant(nan_val)));
    EXPECT_FALSE(pad->ValidatePropertyValue("max_peel_moment_nm", Variant(RealType(0.0))));
    EXPECT_FALSE(pad->ValidatePropertyValue("max_twist_moment_nm", Variant(RealType(-2.0))));
    EXPECT_TRUE(pad->ValidatePropertyValue("max_total_torque_nm", Variant(RealType(0.0))));
    EXPECT_TRUE(pad->ValidatePropertyValue("max_total_torque_nm", Variant(RealType(4.0))));
    EXPECT_FALSE(pad->ValidatePropertyValue("max_total_torque_nm", Variant(RealType(-0.1))));
    EXPECT_FALSE(pad->ValidatePropertyValue("max_total_torque_nm", Variant(nan_val)));
    EXPECT_FALSE(pad->ValidatePropertyValue("overload_break_time_s", Variant(RealType(-0.001))));
    EXPECT_TRUE(pad->ValidatePropertyValue("overload_break_time_s", Variant(RealType(0.0))));
    EXPECT_FALSE(pad->ValidatePropertyValue("constraint_time_constant", Variant(RealType(0.0))));
    EXPECT_FALSE(pad->ValidatePropertyValue("constraint_damping_ratio", Variant(RealType(0.0))));
    EXPECT_FALSE(pad->ValidatePropertyValue("constraint_torque_scale", Variant(RealType(0.0))));
    EXPECT_FALSE(pad->ValidatePropertyValue(
            "constraint_impedance", Variant(std::vector<RealType>{0.9, 0.95})));
    EXPECT_TRUE(pad->ValidatePropertyValue(
            "constraint_impedance", Variant(std::vector<RealType>{0.85, 0.98, 0.002, 0.5, 2.0})));

    // Setters reject invalid mutations while preserving previous state.
    pad->SetPadNormal(Vector3(0.0, 0.0, -2.0));
    EXPECT_NEAR((pad->GetPadNormal() - Vector3(0.0, 0.0, -1.0)).norm(), 0.0, 1e-6);
    pad->SetPadNormal(Vector3::Zero());
    EXPECT_NEAR((pad->GetPadNormal() - Vector3(0.0, 0.0, -1.0)).norm(), 0.0, 1e-6);

    pad->SetPadRadius(0.04);
    pad->SetPadRadius(-1.0);
    EXPECT_NEAR(pad->GetPadRadius(), 0.04, 1e-6);

    pad->SetMaxTotalForceN(80.0);
    pad->SetMaxTotalForceN(-5.0);
    EXPECT_NEAR(pad->GetMaxTotalForceN(), 80.0, 1e-6);
    pad->SetMaxTotalForceN(0.0);
    EXPECT_DOUBLE_EQ(static_cast<double>(pad->GetMaxTotalForceN()), 0.0);

    pad->SetMaxTotalTorqueNm(4.0);
    pad->SetMaxTotalTorqueNm(-1.0);
    EXPECT_NEAR(pad->GetMaxTotalTorqueNm(), 4.0, 1e-6);
    pad->SetMaxTotalTorqueNm(0.0);
    EXPECT_DOUBLE_EQ(static_cast<double>(pad->GetMaxTotalTorqueNm()), 0.0);

    Object::Delete(pad);
}

TEST(TestAttachmentPad3D, JscnPackedSceneRoundTripAndMultiReloadStability) {
    EnsureSceneFormatRegistered();
    TempDirGuard tmp("roundtrip");
    ProjectSettings settings;
    settings.SetProjectPath(tmp.dir.string());
    ProjectSettings::Scope scope(&settings);

    auto* root = Object::New<Node3D>();
    root->SetName("WorkstationRoot");
    auto* robot = Object::New<Robot3D>();
    robot->SetName("ArmBot");
    root->AddChild(robot);
    auto* flange = MakePhysicalLink("flange", Vector3(0.0, 0.0, 0.8), 2.0);
    robot->AddChild(flange);

    auto* pad = Object::New<AttachmentPad3D>();
    pad->SetName("QuadPad");
    pad->SetPosition(Vector3(0.0, 0.0, -0.05));
    pad->SetMechanism(AttachmentPadMechanism::Magnetic);
    pad->SetConstraintType(AttachmentPadConstraintType::Connect);
    pad->SetPadNormal(Vector3(0.0, 0.0, -1.0));
    pad->SetPadRadius(0.032);
    pad->SetContactPointOffsets({
            Vector3(-0.04, -0.03, 0.0),
            Vector3(0.04, -0.03, 0.0),
            Vector3(-0.04, 0.03, 0.0),
            Vector3(0.04, 0.03, 0.0),
    });
    pad->SetEngagementDistance(0.022);
    pad->SetMaxAlignmentAngleDeg(18.5);
    pad->SetMinEngagedPoints(3);
    pad->SetMaxNormalTensionN(120.0);
    pad->SetMaxTangentialShearN(65.0);
    pad->SetMaxTotalForceN(95.0);
    pad->SetMaxPeelMomentNm(6.5);
    pad->SetMaxTwistMomentNm(5.2);
    pad->SetMaxTotalTorqueNm(7.25);
    pad->SetOverloadBreakTimeS(0.08);
    pad->SetConstraintTimeConstant(0.006);
    pad->SetConstraintDampingRatio(0.95);
    pad->SetConstraintImpedance({0.92, 0.98, 0.002, 0.45, 2.5});
    pad->SetConstraintTorqueScale(1.75);
    pad->SetVisualizeDebug(false);
    flange->AddChild(pad);

    const std::string path_v1 = (tmp.dir / "pad_scene_v1.jscn").string();
    const std::string path_v2 = (tmp.dir / "pad_scene_v2.jscn").string();
    auto packed = MakeRef<PackedScene>();
    ASSERT_TRUE(packed->Pack(root));
    ASSERT_TRUE(ResourceSaver::Save(packed, path_v1));
    Object::Delete(root);

    // Reload -> verify every property -> re-pack -> save v2 -> reload v2 (zero drift).
    auto loaded1 = dynamic_pointer_cast<PackedScene>(ResourceLoader::Load(path_v1));
    ASSERT_TRUE(loaded1.IsValid());
    Node* inst1 = loaded1->Instantiate();
    ASSERT_NE(inst1, nullptr);

    auto packed2 = MakeRef<PackedScene>();
    ASSERT_TRUE(packed2->Pack(inst1));
    ASSERT_TRUE(ResourceSaver::Save(packed2, path_v2));
    Object::Delete(inst1);

    auto loaded2 = dynamic_pointer_cast<PackedScene>(ResourceLoader::Load(path_v2));
    ASSERT_TRUE(loaded2.IsValid());
    Node* inst2 = loaded2->Instantiate();
    ASSERT_NE(inst2, nullptr);

    auto* reloaded_pad = Object::PointerCastTo<AttachmentPad3D>(
            inst2->GetNode(NodePath("ArmBot/flange/QuadPad")));
    ASSERT_NE(reloaded_pad, nullptr);
    EXPECT_TRUE(reloaded_pad->IsEnabled());
    EXPECT_EQ(reloaded_pad->GetMechanism(), AttachmentPadMechanism::Magnetic);
    EXPECT_EQ(reloaded_pad->GetConstraintType(), AttachmentPadConstraintType::Connect);
    EXPECT_NEAR((reloaded_pad->GetPosition() - Vector3(0.0, 0.0, -0.05)).norm(), 0.0, 1e-5);
    EXPECT_NEAR((reloaded_pad->GetPadNormal() - Vector3(0.0, 0.0, -1.0)).norm(), 0.0, 1e-5);
    EXPECT_NEAR(reloaded_pad->GetPadRadius(), 0.032, 1e-5);
    ASSERT_EQ(reloaded_pad->GetContactPointOffsets().size(), 4u);
    EXPECT_NEAR((reloaded_pad->GetContactPointOffsets()[3] - Vector3(0.04, 0.03, 0.0)).norm(), 0.0, 1e-5);
    EXPECT_NEAR(reloaded_pad->GetEngagementDistance(), 0.022, 1e-5);
    EXPECT_NEAR(reloaded_pad->GetMaxAlignmentAngleDeg(), 18.5, 1e-4);
    EXPECT_EQ(reloaded_pad->GetMinEngagedPoints(), 3u);
    EXPECT_NEAR(reloaded_pad->GetMaxNormalTensionN(), 120.0, 1e-4);
    EXPECT_NEAR(reloaded_pad->GetMaxTangentialShearN(), 65.0, 1e-4);
    EXPECT_NEAR(reloaded_pad->GetMaxTotalForceN(), 95.0, 1e-4);
    EXPECT_NEAR(reloaded_pad->GetMaxPeelMomentNm(), 6.5, 1e-4);
    EXPECT_NEAR(reloaded_pad->GetMaxTwistMomentNm(), 5.2, 1e-4);
    EXPECT_NEAR(reloaded_pad->GetMaxTotalTorqueNm(), 7.25, 1e-4);
    EXPECT_NEAR(reloaded_pad->GetOverloadBreakTimeS(), 0.08, 1e-5);
    EXPECT_NEAR(reloaded_pad->GetConstraintTimeConstant(), 0.006, 1e-5);
    EXPECT_NEAR(reloaded_pad->GetConstraintDampingRatio(), 0.95, 1e-5);
    ASSERT_EQ(reloaded_pad->GetConstraintImpedance().size(), 5u);
    EXPECT_NEAR(reloaded_pad->GetConstraintImpedance()[0], 0.92, 1e-5);
    EXPECT_NEAR(reloaded_pad->GetConstraintImpedance()[4], 2.5, 1e-5);
    EXPECT_NEAR(reloaded_pad->GetConstraintTorqueScale(), 1.75, 1e-5);
    EXPECT_FALSE(reloaded_pad->ShouldVisualizeDebug());

    Object::Delete(inst2);

    // Backward compatibility: legacy .jscn without max_total_force_n / max_total_torque_nm loads cleanly as 0.0.
    {
        std::ifstream in(path_v1);
        gobot::Json doc;
        in >> doc;
        for (auto& node : doc["__NODES__"]) {
            if (node.value("type", "") == "AttachmentPad3D" && node.contains("properties")) {
                node["properties"].erase("max_total_force_n");
                node["properties"].erase("max_total_torque_nm");
            }
        }
        const std::string legacy_path = (tmp.dir / "pad_scene_legacy.jscn").string();
        std::ofstream out(legacy_path);
        out << doc.dump(2);
        out.close();

        auto loaded_legacy = dynamic_pointer_cast<PackedScene>(ResourceLoader::Load(legacy_path));
        ASSERT_TRUE(loaded_legacy.IsValid());
        Node* legacy_inst = loaded_legacy->Instantiate();
        ASSERT_NE(legacy_inst, nullptr);
        auto* legacy_pad = Object::PointerCastTo<AttachmentPad3D>(
                legacy_inst->GetNode(NodePath("ArmBot/flange/QuadPad")));
        ASSERT_NE(legacy_pad, nullptr);
        EXPECT_DOUBLE_EQ(static_cast<double>(legacy_pad->GetMaxTotalForceN()), 0.0);
        EXPECT_DOUBLE_EQ(static_cast<double>(legacy_pad->GetMaxTotalTorqueNm()), 0.0);
        Object::Delete(legacy_inst);
    }
}

TEST(TestAttachmentPad3D, PhysicsSceneCompilerScopingAutoPoolDemandAndDiagnostics) {
    EnsureSceneFormatRegistered();
    TempDirGuard tmp("compiler");
    ProjectSettings settings;
    settings.SetProjectPath(tmp.dir.string());
    ProjectSettings::Scope scope(&settings);

    // 1. Save a reusable tool scene containing one Link3D + intermediate Node3D + 4-cup AttachmentPad3D.
    {
        auto* tool = Object::New<Robot3D>();
        tool->SetName("VacuumTool");
        auto* palm = MakePhysicalLink("palm", Vector3::Zero(), 0.5);
        tool->AddChild(palm);

        auto* mount_frame = Object::New<Node3D>();
        mount_frame->SetName("PadMount");
        mount_frame->SetPosition(Vector3(0.0, 0.0, -0.04));
        palm->AddChild(mount_frame);

        auto* pad = Object::New<AttachmentPad3D>();
        pad->SetName("MainPad");
        pad->SetPosition(Vector3(0.0, 0.0, -0.02));
        pad->SetPadNormal(Vector3(0.0, 0.0, -1.0));
        pad->SetContactPointOffsets({
                Vector3(-0.03, -0.03, 0.0),
                Vector3(0.03, -0.03, 0.0),
                Vector3(-0.03, 0.03, 0.0),
                Vector3(0.03, 0.03, 0.0),
        });
        pad->SetMinEngagedPoints(2);
        mount_frame->AddChild(pad);

        auto packed_tool = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_tool->Pack(tool));
        ASSERT_TRUE(ResourceSaver::Save(packed_tool, (tmp.dir / "vacuum_tool.jscn").string()));
        Object::Delete(tool);
    }

    auto tool_res = dynamic_pointer_cast<PackedScene>(ResourceLoader::Load("res://vacuum_tool.jscn"));
    ASSERT_TRUE(tool_res.IsValid());

    // 2. Mount the SAME tool asset onto both left and right arms of a dual-arm Robot3D,
    //    plus add one enabled Connect pad and one disabled Weld pad on the torso.
    auto* root = Object::New<Node3D>();
    root->SetName("DualArmCell");
    auto* bot = Object::New<Robot3D>();
    bot->SetName("DualBot");
    root->AddChild(bot);

    auto* base = MakePhysicalLink("base_link", Vector3(0.0, 0.0, 1.0), 5.0);
    bot->AddChild(base);

    auto* left_mount = Object::New<Joint3D>();
    left_mount->SetName("left_tool");
    left_mount->SetJointType(JointType::Fixed);
    left_mount->SetPosition(Vector3(-0.3, 0.0, 0.0));
    base->AddChild(left_mount);
    Node* left_tool_inst = tool_res->Instantiate();
    ASSERT_NE(left_tool_inst, nullptr);
    left_mount->AddChild(left_tool_inst);

    auto* right_mount = Object::New<Joint3D>();
    right_mount->SetName("right_tool");
    right_mount->SetJointType(JointType::Fixed);
    right_mount->SetPosition(Vector3(0.3, 0.0, 0.0));
    base->AddChild(right_mount);
    Node* right_tool_inst = tool_res->Instantiate();
    ASSERT_NE(right_tool_inst, nullptr);
    right_mount->AddChild(right_tool_inst);

    auto* aux_connect = Object::New<AttachmentPad3D>();
    aux_connect->SetName("AuxConnect");
    aux_connect->SetConstraintType(AttachmentPadConstraintType::Connect);
    base->AddChild(aux_connect);

    auto* disabled_pad = Object::New<AttachmentPad3D>();
    disabled_pad->SetName("DisabledPad");
    disabled_pad->SetEnabled(false);
    base->AddChild(disabled_pad);

    CompiledPhysicsScene compiled;
    std::string err;
    ASSERT_TRUE(PhysicsSceneCompiler::Compile(root, &compiled, &err)) << err;
    ASSERT_EQ(compiled.snapshot.robots.size(), 1u);
    const auto& robot_snap = compiled.snapshot.robots[0];
    ASSERT_EQ(robot_snap.attachment_pads.size(), 4u);
    EXPECT_EQ(compiled.snapshot.total_attachment_pad_count, 4u);

    // Auto pool demand: 2 enabled Weld (left_tool/MainPad + right_tool/MainPad),
    //                   1 enabled Connect (AuxConnect), 0 for DisabledPad!
    EXPECT_EQ(compiled.snapshot.required_dynamic_weld_slots, 2u);
    EXPECT_EQ(compiled.snapshot.required_dynamic_connect_slots, 1u);

    bool found_left = false;
    bool found_right = false;
    for (const auto& pad : robot_snap.attachment_pads) {
        EXPECT_NE(pad.stable_id, 0u);
        if (pad.name == "left_tool/MainPad") {
            found_left = true;
            EXPECT_EQ(pad.link_name, "left_tool/palm");
            // local_transform must accumulate intermediate PadMount (-0.04) + MainPad (-0.02) = -0.06 in palm frame!
            EXPECT_NEAR((pad.local_transform.translation() - Vector3(0.0, 0.0, -0.06)).norm(), 0.0, 1e-5);
            EXPECT_EQ(pad.contact_point_offsets.size(), 4u);
            EXPECT_EQ(pad.min_engaged_points, 2u);
        } else if (pad.name == "right_tool/MainPad") {
            found_right = true;
            EXPECT_EQ(pad.link_name, "right_tool/palm");
            EXPECT_NEAR((pad.local_transform.translation() - Vector3(0.0, 0.0, -0.06)).norm(), 0.0, 1e-5);
        }
    }
    EXPECT_TRUE(found_left);
    EXPECT_TRUE(found_right);

    // End-to-end Auto pool check on MuJoCoPhysicsWorld (default pool mode == Auto!).
    if (MuJoCoPhysicsWorld::IsBackendAvailable()) {
        PhysicsWorldSettings world_settings;
        EXPECT_EQ(world_settings.dynamic_attachment_pool.mode, DynamicAttachmentPoolMode::Auto);
        auto world = PhysicsServer::CreateWorld(PhysicsBackendType::MuJoCoCpu, world_settings);
        ASSERT_TRUE(world.IsValid());
        ASSERT_TRUE(world->Build(compiled.snapshot)) << world->GetLastError();
        EXPECT_EQ(world->GetDynamicAttachmentPoolCapacity(), (DynamicAttachmentPoolCapacity{2, 1}));
    }
    Object::Delete(root);

    // 3. Compile diagnostics: loose AttachmentPad3D outside Link3D MUST fail compilation.
    {
        auto* bad_root = Object::New<Node3D>();
        bad_root->SetName("BadLooseRoot");
        auto* loose_pad = Object::New<AttachmentPad3D>();
        loose_pad->SetName("OrphanPad");
        bad_root->AddChild(loose_pad);
        CompiledPhysicsScene bad_compiled;
        EXPECT_FALSE(PhysicsSceneCompiler::Compile(bad_root, &bad_compiled, &err));
        EXPECT_FALSE(err.empty());
        Object::Delete(bad_root);
    }

    // 4. Compile diagnostics: min_engaged_points > contact_point_offsets.size() MUST fail compilation.
    {
        auto* bad_root = Object::New<Node3D>();
        bad_root->SetName("BadPointsRoot");
        auto* bad_bot = Object::New<Robot3D>();
        bad_bot->SetName("Bot");
        bad_root->AddChild(bad_bot);
        auto* link = MakePhysicalLink("link", Vector3::Zero(), 1.0);
        bad_bot->AddChild(link);
        auto* bad_pad = Object::New<AttachmentPad3D>();
        bad_pad->SetName("TooManyRequired");
        bad_pad->SetMinEngagedPoints(4); // only 1 default contact point!
        link->AddChild(bad_pad);
        CompiledPhysicsScene bad_compiled;
        EXPECT_FALSE(PhysicsSceneCompiler::Compile(bad_root, &bad_compiled, &err));
        EXPECT_NE(err.find("min_engaged_points"), std::string::npos);
        Object::Delete(bad_root);
    }

    // 5. Compile diagnostics: AttachmentPad3D under VirtualRoot Link3D MUST fail compilation.
    {
        auto* bad_root = Object::New<Node3D>();
        bad_root->SetName("BadVRoot");
        auto* bad_bot = Object::New<Robot3D>();
        bad_bot->SetName("Bot");
        bad_root->AddChild(bad_bot);
        auto* vroot = Object::New<Link3D>();
        vroot->SetName("virtual_root");
        vroot->SetRole(LinkRole::VirtualRoot);
        bad_bot->AddChild(vroot);
        auto* bad_pad = Object::New<AttachmentPad3D>();
        bad_pad->SetName("VirtualPad");
        vroot->AddChild(bad_pad);
        CompiledPhysicsScene bad_compiled;
        EXPECT_FALSE(PhysicsSceneCompiler::Compile(bad_root, &bad_compiled, &err));
        EXPECT_NE(err.find("VirtualRoot"), std::string::npos);
        Object::Delete(bad_root);
    }
}

} // namespace
