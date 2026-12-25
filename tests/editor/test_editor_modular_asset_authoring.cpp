/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "editor_test_helpers.hpp"

#include <gobot/editor/scene_authoring.hpp>
#include <gobot/physics/physics_scene_compiler.hpp>
#include <gobot/scene/attachment_pad_3d.hpp>
#include <gobot/scene/camera_3d.hpp>
#include <gobot/scene/collision_shape_3d.hpp>
#include <gobot/scene/deformable_attachment_3d.hpp>
#include <gobot/scene/rigid_body_3d.hpp>
#include <gobot/scene/scene_identity.hpp>

#include <cerrno>
#include <fstream>
#include <sstream>
#include <unordered_map>
#if defined(__linux__)
#include <sys/syscall.h>
#elif defined(__APPLE__)
#include <stdio.h>
#endif

namespace {

using namespace gobot;

void AddBoxVisualAndCollision(Node3D* parent,
                              const std::string& prefix,
                              const Vector3& size,
                              const Vector3& local_pos = Vector3::Zero()) {
    auto* visual = Object::New<MeshInstance3D>();
    visual->SetName(prefix + "_visual");
    auto mesh = MakeRef<BoxMesh>();
    mesh->SetSize(size);
    visual->SetMesh(mesh);
    visual->SetPosition(local_pos);
    parent->AddChild(visual);

    auto* collision = Object::New<CollisionShape3D>();
    collision->SetName(prefix + "_collision");
    auto shape = MakeRef<BoxShape3D>();
    shape->SetSize(size);
    collision->SetShape(shape);
    collision->SetPosition(local_pos);
    parent->AddChild(collision);
}

std::string ReadWholeFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

struct ModularAuthoringFixture {
    std::filesystem::path temp_dir;
    ProjectSettings settings;
    SimulationServer simulation_server;
    RenderServer render_server;
    Ref<ResourceFormatLoaderScene> scene_loader;
    Ref<ResourceFormatSaverScene> scene_saver;
    SceneTree* tree{nullptr};
    Editor* editor{nullptr};
    Node* edited_parent{nullptr};

    explicit ModularAuthoringFixture(const std::string& folder_name) {
        temp_dir = std::filesystem::temp_directory_path() / folder_name;
        std::error_code ec;
        std::filesystem::remove_all(temp_dir, ec);
        std::filesystem::create_directories(temp_dir / "assets", ec);
        EXPECT_FALSE(ec);
        EXPECT_TRUE(settings.SetProjectPath(temp_dir.string()));

        scene_loader = MakeRef<ResourceFormatLoaderScene>();
        scene_saver = MakeRef<ResourceFormatSaverScene>();
        ResourceLoader::AddResourceFormatLoader(scene_loader, true);
        ResourceSaver::AddResourceFormatSaver(scene_saver, true);

        tree = Object::New<SceneTree>();
        tree->Initialize();
        editor = Object::New<Editor>();
        tree->GetRoot()->AddChild(editor);

        Node* edited_root = editor->GetEditedSceneRoot();
        EXPECT_NE(edited_root, nullptr);
        if (edited_root != nullptr) {
            edited_parent = edited_root->GetParent();
            if (edited_parent != nullptr) {
                editor->RemoveChild(edited_parent);
                tree->GetRoot()->AddChild(edited_parent);
            }
        }
    }

    ~ModularAuthoringFixture() {
        if (editor != nullptr) {
            editor->StopScenePlaySession();
            if (edited_parent != nullptr && tree != nullptr) {
                tree->GetRoot()->RemoveChild(edited_parent);
                editor->AddChild(edited_parent);
            }
            Object::Delete(editor);
        }
        if (tree != nullptr) {
            tree->Finalize();
            Object::Delete(tree);
        }
        SceneAuthoring::InvalidateAssetCache();
        if (scene_saver.IsValid()) {
            ResourceSaver::RemoveResourceFormatSaver(scene_saver);
        }
        if (scene_loader.IsValid()) {
            ResourceLoader::RemoveResourceFormatLoader(scene_loader);
        }
        std::error_code ec;
        std::filesystem::permissions(temp_dir,
                                     std::filesystem::perms::owner_all,
                                     std::filesystem::perm_options::add,
                                     ec);
        std::filesystem::remove_all(temp_dir, ec);
    }

    Node3D* Root() const { return editor->GetEditedSceneRoot(); }
    EngineContext* Context() const { return editor->GetEngineContext(); }
};

Robot3D* BuildLocalDualArmBotWithLocalGripper(Node3D* parent,
                                              Joint3D** out_left_mount = nullptr,
                                              Joint3D** out_right_mount = nullptr,
                                              Robot3D** out_local_gripper = nullptr) {
    auto* bot = Object::New<Robot3D>();
    bot->SetName("DualArmBot");
    bot->SetStableId("dual_arm_bot");
    bot->SetMode(RobotMode::Assembly);

    auto* torso = Object::New<Link3D>();
    torso->SetName("torso");
    torso->SetStableId("torso");
    torso->SetMass(static_cast<RealType>(12.0));
    torso->SetInertiaDiagonal(Vector3(0.4, 0.4, 0.4));
    AddBoxVisualAndCollision(torso, "torso", Vector3(0.30, 0.30, 0.80), Vector3(0.0, 0.0, 0.40));
    bot->AddChild(torso);

    auto build_arm = [&](const std::string& side, RealType y_sign) -> Joint3D* {
        auto* shoulder = Object::New<Joint3D>();
        shoulder->SetName(side + "_shoulder");
        shoulder->SetStableId(side + "_shoulder");
        shoulder->SetJointType(JointType::Revolute);
        shoulder->SetAxis(Vector3(0.0, 1.0, 0.0));
        shoulder->SetPosition(Vector3(0.15, y_sign * 0.22, 0.72));
        shoulder->SetLowerLimit(static_cast<RealType>(-1.5));
        shoulder->SetUpperLimit(static_cast<RealType>(1.5));
        shoulder->SetDriveStiffness(static_cast<RealType>(80.0));
        shoulder->SetDriveDamping(static_cast<RealType>(8.0));
        shoulder->SetChildLink(side + "_arm");
        torso->AddChild(shoulder);

        auto* arm = Object::New<Link3D>();
        arm->SetName(side + "_arm");
        arm->SetStableId(side + "_arm");
        arm->SetMass(static_cast<RealType>(2.2));
        arm->SetInertiaDiagonal(Vector3(0.02, 0.02, 0.02));
        AddBoxVisualAndCollision(arm, side + "_arm", Vector3(0.32, 0.08, 0.08), Vector3(0.16, 0.0, 0.0));
        shoulder->AddChild(arm);

        auto* mount = Object::New<Joint3D>();
        mount->SetName(side + "_tool_mount");
        mount->SetStableId(side + "_tool_mount");
        mount->SetJointType(JointType::Fixed);
        mount->SetPosition(Vector3(0.32, 0.0, 0.0));
        arm->AddChild(mount);
        return mount;
    };

    Joint3D* left_mount = build_arm("left", static_cast<RealType>(1.0));
    Joint3D* right_mount = build_arm("right", static_cast<RealType>(-1.0));

    // Build a rich local end-effector Robot3D mounted on left_tool_mount:
    // non-zero local offset + authored stable_ids + actuated jaw + mimic follower + pad + wrist camera.
    auto* gripper = Object::New<Robot3D>();
    gripper->SetName("LeftEndEffector");
    gripper->SetStableId("left_end_effector");
    gripper->SetMode(RobotMode::Assembly);
    gripper->SetPosition(Vector3(0.02, 0.01, -0.01));
    gripper->SetEulerDegree(Vector3(0.0, 0.0, 15.0));
    gripper->SetSemanticLabel("end_effector");
    gripper->AddToGroup("manipulator_tools", true);

    auto* palm = Object::New<Link3D>();
    palm->SetName("palm");
    palm->SetStableId("left_palm_role");
    palm->SetMass(static_cast<RealType>(0.65));
    palm->SetInertiaDiagonal(Vector3(0.004, 0.004, 0.004));
    AddBoxVisualAndCollision(palm, "palm", Vector3(0.08, 0.12, 0.06), Vector3(0.04, 0.0, 0.0));
    gripper->AddChild(palm);

    auto* jaw_joint = Object::New<Joint3D>();
    jaw_joint->SetName("jaw_joint");
    jaw_joint->SetStableId("left_jaw_actuator");
    jaw_joint->SetJointType(JointType::Prismatic);
    jaw_joint->SetAxis(Vector3(0.0, 1.0, 0.0));
    jaw_joint->SetPosition(Vector3(0.08, 0.03, 0.0));
    jaw_joint->SetLowerLimit(static_cast<RealType>(-0.02));
    jaw_joint->SetUpperLimit(static_cast<RealType>(0.04));
    jaw_joint->SetDriveStiffness(static_cast<RealType>(120.0));
    jaw_joint->SetDriveDamping(static_cast<RealType>(12.0));
    jaw_joint->SetChildLink("moving_jaw");
    palm->AddChild(jaw_joint);

    auto* moving_jaw = Object::New<Link3D>();
    moving_jaw->SetName("moving_jaw");
    moving_jaw->SetStableId("left_moving_jaw");
    moving_jaw->SetMass(static_cast<RealType>(0.18));
    moving_jaw->SetInertiaDiagonal(Vector3(0.001, 0.001, 0.001));
    AddBoxVisualAndCollision(moving_jaw, "moving_jaw", Vector3(0.06, 0.02, 0.04), Vector3(0.03, 0.0, 0.0));
    jaw_joint->AddChild(moving_jaw);

    auto* follower_joint = Object::New<Joint3D>();
    follower_joint->SetName("follower_jaw_joint");
    follower_joint->SetStableId("left_follower_jaw");
    follower_joint->SetJointType(JointType::Prismatic);
    follower_joint->SetAxis(Vector3(0.0, -1.0, 0.0));
    follower_joint->SetPosition(Vector3(0.08, -0.03, 0.0));
    follower_joint->SetLowerLimit(static_cast<RealType>(-0.02));
    follower_joint->SetUpperLimit(static_cast<RealType>(0.04));
    follower_joint->SetMimicJoint("jaw_joint");
    follower_joint->SetMimicMultiplier(static_cast<RealType>(1.0));
    follower_joint->SetChildLink("follower_jaw");
    palm->AddChild(follower_joint);

    auto* follower_jaw = Object::New<Link3D>();
    follower_jaw->SetName("follower_jaw");
    follower_jaw->SetMass(static_cast<RealType>(0.18));
    follower_jaw->SetInertiaDiagonal(Vector3(0.001, 0.001, 0.001));
    AddBoxVisualAndCollision(follower_jaw, "follower_jaw", Vector3(0.06, 0.02, 0.04), Vector3(0.03, 0.0, 0.0));
    follower_joint->AddChild(follower_jaw);

    auto* pad = Object::New<AttachmentPad3D>();
    pad->SetName("vacuum_pad");
    pad->SetStableId("left_vacuum_pad");
    pad->SetPosition(Vector3(0.08, 0.0, -0.02));
    pad->SetMaxNormalTensionN(static_cast<RealType>(80.0));
    pad->SetMaxPeelMomentNm(static_cast<RealType>(4.0));
    pad->SetOverloadBreakTimeS(static_cast<RealType>(0.05));
    palm->AddChild(pad);

    auto* wrist_cam = Object::New<Camera3D>();
    wrist_cam->SetName("wrist_camera");
    wrist_cam->SetStableId("left_wrist_cam");
    wrist_cam->SetPosition(Vector3(0.05, 0.0, 0.05));
    palm->AddChild(wrist_cam);

    left_mount->SetChildLink("palm");
    left_mount->AddChild(gripper);
    parent->AddChild(bot);

    if (out_left_mount != nullptr) *out_left_mount = left_mount;
    if (out_right_mount != nullptr) *out_right_mount = right_mount;
    if (out_local_gripper != nullptr) *out_local_gripper = gripper;
    return bot;
}

std::unordered_map<std::string, ResolvedStableIdentity> SnapshotSubtreeIdentities(
        const Node* subtree_root,
        const Node* scene_root) {
    std::unordered_map<std::string, ResolvedStableIdentity> out;
    auto visit = [&](const Node* node, auto&& self_ref) -> void {
        if (node == nullptr) return;
        const std::string rel = (node == subtree_root)
                ? std::string(".")
                : static_cast<std::string>(subtree_root->GetPathTo(node));
        out.emplace(rel, ResolveNodeStableIdentity(node, scene_root));
        for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
            self_ref(node->GetChild(static_cast<int>(i)), self_ref);
        }
    };
    visit(subtree_root, visit);
    return out;
}

} // namespace

TEST(TestEditorModularAssetAuthoring, S44c_1_SaveBranchAsSceneIdentityContinuityPhysicsParityAndUndoRedo) {
    ModularAuthoringFixture f("gobot_s44c_1_save_branch");
    ASSERT_NE(f.Root(), nullptr);
    ASSERT_NE(f.Context(), nullptr);

    Joint3D* left_mount = nullptr;
    Joint3D* right_mount = nullptr;
    Robot3D* local_gripper = nullptr;
    BuildLocalDualArmBotWithLocalGripper(f.Root(), &left_mount, &right_mount, &local_gripper);
    ASSERT_NE(left_mount, nullptr);
    ASSERT_NE(right_mount, nullptr);
    ASSERT_NE(local_gripper, nullptr);

    // Save initial workstation scene and open it so current_scene_path_ / owner_scene_path are set.
    const std::string workstation_path = "res://workstation.jscn";
    ASSERT_TRUE(f.editor->SaveEditedScene(workstation_path));
    ASSERT_TRUE(f.editor->OpenSceneFromPath(workstation_path));
    left_mount = Object::PointerCastTo<Joint3D>(
            f.Root()->GetNodeOrNull(NodePath("DualArmBot/torso/left_shoulder/left_arm/left_tool_mount")));
    right_mount = Object::PointerCastTo<Joint3D>(
            f.Root()->GetNodeOrNull(NodePath("DualArmBot/torso/right_shoulder/right_arm/right_tool_mount")));
    local_gripper = Object::PointerCastTo<Robot3D>(left_mount->GetNodeOrNull(NodePath("LeftEndEffector")));
    ASSERT_NE(left_mount, nullptr);
    ASSERT_NE(right_mount, nullptr);
    ASSERT_NE(local_gripper, nullptr);
    EXPECT_FALSE(local_gripper->GetSceneInstance().IsValid());

    // Snapshot pre-extraction physics compilation & resolved identities.
    CompiledPhysicsScene physics_before;
    std::string compile_err_before;
    ASSERT_TRUE(PhysicsSceneCompiler::Compile(f.Root(), &physics_before, &compile_err_before))
            << compile_err_before;
    ASSERT_EQ(physics_before.snapshot.robots.size(), 1u);
    const auto ids_before = SnapshotSubtreeIdentities(local_gripper, f.Root());
    const Vector3 gripper_world_pos_before = local_gripper->GetGlobalPosition();
    const Affine3 gripper_world_tf_before = local_gripper->GetGlobalTransform();

    // 1. Refuse overwriting currently open scene even when allow_overwrite=true.
    {
        SaveBranchAsSceneOptions overwrite_self;
        overwrite_self.allow_overwrite = true;
        std::string err;
        EXPECT_FALSE(f.editor->SaveBranchAsScene(local_gripper, workstation_path, overwrite_self, nullptr, &err));
        EXPECT_NE(err.find("currently open"), std::string::npos) << err;
    }

    // 2. Extract mounted local gripper branch into res://assets/extracted_gripper.jscn.
    const std::string extracted_path = "res://assets/extracted_gripper.jscn";
    SaveBranchAsSceneOptions opts;
    opts.normalize_root_transform = true;
    opts.replace_with_instance = true;
    opts.preserve_existing_identities = true;

    SaveBranchAsSceneReport report;
    std::string save_err;
    ASSERT_TRUE(f.editor->SaveBranchAsScene(local_gripper, extracted_path, opts, &report, &save_err))
            << save_err;
    EXPECT_EQ(report.saved_scene_path, extracted_path);
    EXPECT_TRUE(report.replaced_with_instance);
    EXPECT_GT(report.preserved_identity_override_count, 0u);

    auto* replaced_gripper = Object::PointerCastTo<Robot3D>(left_mount->GetNodeOrNull(NodePath("LeftEndEffector")));
    ASSERT_NE(replaced_gripper, nullptr);
    EXPECT_EQ(replaced_gripper->GetInstanceId(), report.new_node_id);
    ASSERT_TRUE(replaced_gripper->GetSceneInstance().IsValid());
    EXPECT_EQ(replaced_gripper->GetSceneInstance()->GetPath(), extracted_path);
    EXPECT_EQ(f.editor->GetSelected(), replaced_gripper);

    // 3. Verify saved .jscn has normalized identity root transform while in-scene pose is unchanged.
    EXPECT_NEAR((replaced_gripper->GetGlobalPosition() - gripper_world_pos_before).norm(), 0.0, 1e-6);
    EXPECT_NEAR((replaced_gripper->GetGlobalTransform().matrix() - gripper_world_tf_before.matrix()).norm(),
                0.0,
                1e-6);
    {
        const SceneAssetSummary summary = SceneAuthoring::InspectSceneAsset(extracted_path);
        ASSERT_TRUE(summary.valid) << summary.error_message;
        EXPECT_TRUE(summary.root_is_robot3d);
        EXPECT_EQ(summary.single_root_link_name, "palm");
        EXPECT_NEAR((summary.root_default_local_transform.matrix() - Affine3::Identity().matrix()).norm(),
                    0.0,
                    1e-6);
    }

    // 4. Verify strict identity continuity: every authored stable_id & stable_key is 100% preserved!
    const auto ids_after = SnapshotSubtreeIdentities(replaced_gripper, f.Root());
    for (const auto& [rel, before_id] : ids_before) {
        ASSERT_TRUE(ids_after.contains(rel)) << "Missing relative node after extraction: " << rel;
        const ResolvedStableIdentity& after_id = ids_after.at(rel);
        if (before_id.source == StableIdentitySource::Authored) {
            EXPECT_EQ(after_id.stable_key, before_id.stable_key) << "rel=" << rel;
            EXPECT_EQ(after_id.stable_id, before_id.stable_id) << "rel=" << rel;
            EXPECT_EQ(after_id.source, StableIdentitySource::Authored) << "rel=" << rel;
        }
    }

    // 5. Verify physics snapshot equivalence (masses, inertias, links, joints, mimic, pads).
    CompiledPhysicsScene physics_after;
    std::string compile_err_after;
    ASSERT_TRUE(PhysicsSceneCompiler::Compile(f.Root(), &physics_after, &compile_err_after))
            << compile_err_after;
    ASSERT_EQ(physics_after.snapshot.robots.size(), physics_before.snapshot.robots.size());
    const auto& rb_before = physics_before.snapshot.robots[0];
    const auto& rb_after = physics_after.snapshot.robots[0];
    EXPECT_EQ(rb_after.links.size(), rb_before.links.size());
    EXPECT_EQ(rb_after.joints.size(), rb_before.joints.size());
    EXPECT_EQ(rb_after.attachment_pads.size(), rb_before.attachment_pads.size());
    for (std::size_t i = 0; i < rb_before.links.size(); ++i) {
        EXPECT_EQ(rb_after.links[i].name, rb_before.links[i].name);
        EXPECT_NEAR(static_cast<double>(rb_after.links[i].mass),
                    static_cast<double>(rb_before.links[i].mass),
                    1e-9);
        EXPECT_NEAR((rb_after.links[i].local_transform.matrix() -
                     rb_before.links[i].local_transform.matrix())
                            .norm(),
                    0.0,
                    1e-5);
    }
    for (std::size_t i = 0; i < rb_before.joints.size(); ++i) {
        EXPECT_EQ(rb_after.joints[i].name, rb_before.joints[i].name);
        EXPECT_EQ(rb_after.joints[i].mimic_joint, rb_before.joints[i].mimic_joint);
    }
    for (std::size_t i = 0; i < rb_before.attachment_pads.size(); ++i) {
        EXPECT_EQ(rb_after.attachment_pads[i].name, rb_before.attachment_pads[i].name);
        EXPECT_NEAR((rb_after.attachment_pads[i].local_transform.matrix() -
                     rb_before.attachment_pads[i].local_transform.matrix())
                            .norm(),
                    0.0,
                    1e-6);
    }

    // 6. Verify extracted .jscn can immediately be reused on right_tool_mount independently!
    {
        std::string add_err;
        ASSERT_TRUE(f.editor->AddSceneToEditedScene(extracted_path, right_mount, &add_err)) << add_err;
        ASSERT_EQ(right_mount->GetChildCount(), 1u);
        auto* right_tool = Object::PointerCastTo<Robot3D>(right_mount->GetChild(0));
        ASSERT_NE(right_tool, nullptr);
        ASSERT_TRUE(right_tool->GetSceneInstance().IsValid());
        EXPECT_EQ(right_tool->GetSceneInstance()->GetPath(), extracted_path);
        // Undo mounting right_tool before testing Undo of SaveBranchAsScene itself.
        ASSERT_TRUE(f.Context()->UndoSceneCommand());
        EXPECT_EQ(right_mount->GetChildCount(), 0u);
    }

    // 7. Verify 1-step Undo restores the exact original local subtree, and Redo re-links the instance!
    ASSERT_TRUE(f.Context()->UndoSceneCommand());
    auto* undone_node = Object::PointerCastTo<Robot3D>(left_mount->GetNodeOrNull(NodePath("LeftEndEffector")));
    ASSERT_NE(undone_node, nullptr);
    EXPECT_EQ(undone_node->GetInstanceId(), report.old_node_id);
    EXPECT_FALSE(undone_node->GetSceneInstance().IsValid());
    EXPECT_NEAR((undone_node->GetGlobalTransform().matrix() - gripper_world_tf_before.matrix()).norm(),
                0.0,
                1e-6);

    ASSERT_TRUE(f.Context()->RedoSceneCommand());
    auto* redone_node = Object::PointerCastTo<Robot3D>(left_mount->GetNodeOrNull(NodePath("LeftEndEffector")));
    ASSERT_NE(redone_node, nullptr);
    EXPECT_EQ(redone_node->GetInstanceId(), report.new_node_id);
    ASSERT_TRUE(redone_node->GetSceneInstance().IsValid());
    EXPECT_EQ(redone_node->GetSceneInstance()->GetPath(), extracted_path);

    // 8. Save workstation & reload from disk -> identities and linked instance survive round-trip.
    ASSERT_TRUE(f.editor->SaveEditedScene(workstation_path));
    ASSERT_TRUE(f.editor->LoadEditedScene(workstation_path));
    auto* reloaded_gripper = Object::PointerCastTo<Robot3D>(f.Root()->GetNodeOrNull(
            NodePath("DualArmBot/torso/left_shoulder/left_arm/left_tool_mount/LeftEndEffector")));
    ASSERT_NE(reloaded_gripper, nullptr);
    ASSERT_TRUE(reloaded_gripper->GetSceneInstance().IsValid());
    EXPECT_EQ(reloaded_gripper->GetSceneInstance()->GetPath(), extracted_path);
    const auto ids_reloaded = SnapshotSubtreeIdentities(reloaded_gripper, f.Root());
    for (const auto& [rel, before_id] : ids_before) {
        if (before_id.source == StableIdentitySource::Authored) {
            ASSERT_TRUE(ids_reloaded.contains(rel));
            EXPECT_EQ(ids_reloaded.at(rel).stable_key, before_id.stable_key);
            EXPECT_EQ(ids_reloaded.at(rel).stable_id, before_id.stable_id);
        }
    }
}

TEST(TestEditorModularAssetAuthoring, S44c_1_SaveBranchPrechecksExternalRefsAndRecoversOnFailure) {
    ModularAuthoringFixture f("gobot_s44c_1_precheck_recovery");
    ASSERT_NE(f.Root(), nullptr);
    ASSERT_NE(f.Context(), nullptr);

    // 1. Outgoing NodePath reference must be blocked before writing anything to disk.
    auto* external_anchor = Object::New<Node3D>();
    external_anchor->SetName("ExternalAnchor");
    f.Root()->AddChild(external_anchor);

    auto* bad_branch = Object::New<Node3D>();
    bad_branch->SetName("BadBranch");
    auto* attachment = Object::New<DeformableAttachment3D>();
    attachment->SetName("CrossLink");
    bad_branch->AddChild(attachment);
    f.Root()->AddChild(bad_branch);
    attachment->SetRigidLinkPath(attachment->GetPathTo(external_anchor));

    const std::string blocked_path = "res://assets/should_not_exist.jscn";
    {
        const SaveBranchAsScenePreview preview = SceneAuthoring::InspectSaveBranchAsScene(
                bad_branch, blocked_path, f.Root(), "", false);
        EXPECT_FALSE(preview.valid);
        ASSERT_FALSE(preview.blocking_external_references.empty());
        EXPECT_EQ(preview.blocking_external_references.front().property_name, "rigid_link_path");

        std::string err;
        EXPECT_FALSE(f.editor->SaveBranchAsScene(bad_branch, blocked_path, {}, nullptr, &err));
        EXPECT_FALSE(std::filesystem::exists(f.temp_dir / "assets/should_not_exist.jscn"));
        EXPECT_FALSE(bad_branch->GetSceneInstance().IsValid());
    }

    // 2. Outgoing Joint3D mimic_joint pointing to a joint outside the extracted branch must be blocked.
    Joint3D* left_mount = nullptr;
    Robot3D* local_gripper = nullptr;
    BuildLocalDualArmBotWithLocalGripper(f.Root(), &left_mount, nullptr, &local_gripper);
    auto* follower_joint = Object::PointerCastTo<Joint3D>(
            local_gripper->GetNodeOrNull(NodePath("palm/follower_jaw_joint")));
    ASSERT_NE(follower_joint, nullptr);
    {
        const SaveBranchAsScenePreview preview = SceneAuthoring::InspectSaveBranchAsScene(
                follower_joint, "res://assets/broken_mimic.jscn", f.Root(), "", false);
        EXPECT_FALSE(preview.valid);
        ASSERT_FALSE(preview.blocking_external_references.empty());
        EXPECT_EQ(preview.blocking_external_references.front().property_name, "mimic_joint");
    }

    // 3. Existing target overwrite is blocked by default when allow_overwrite=false.
    const std::string existing_path = "res://assets/existing_prop.jscn";
    const std::filesystem::path existing_fs = f.temp_dir / "assets/existing_prop.jscn";
    {
        std::ofstream out(existing_fs, std::ios::binary);
        out << "{\"sentinel\":\"original_bytes\"}";
    }
    const std::string original_existing_bytes = ReadWholeFile(existing_fs);

    auto* prop = Object::New<Node3D>();
    prop->SetName("CleanProp");
    prop->SetStableId("clean_prop");
    prop->SetPosition(Vector3(1.0, 2.0, 0.5));
    f.Root()->AddChild(prop);

    {
        SaveBranchAsSceneOptions no_overwrite;
        no_overwrite.allow_overwrite = false;
        std::string err;
        EXPECT_FALSE(f.editor->SaveBranchAsScene(prop, existing_path, no_overwrite, nullptr, &err));
        EXPECT_EQ(ReadWholeFile(existing_fs), original_existing_bytes);
        EXPECT_FALSE(prop->GetSceneInstance().IsValid());
    }

    // 4. Multi-file save failure recovery: make parent scene file read-only so Stage 4 fails!
    //    Verify BOTH:
    //    (a) New target .jscn is removed on rollback AND live branch is restored to local node.
    //    (b) Overwritten pre-existing target .jscn is restored byte-for-byte on rollback!
    const std::string parent_scene_path = "res://locked_parent/parent_scene.jscn";
    const std::filesystem::path locked_dir = f.temp_dir / "locked_parent";
    const std::filesystem::path parent_fs = locked_dir / "parent_scene.jscn";
    std::filesystem::create_directories(locked_dir);
    ASSERT_TRUE(f.editor->SaveEditedScene(parent_scene_path));
    ASSERT_TRUE(f.editor->OpenSceneFromPath(parent_scene_path));
    prop = Object::PointerCastTo<Node3D>(f.Root()->GetNodeOrNull(NodePath("CleanProp")));
    ASSERT_NE(prop, nullptr);
    const std::string original_parent_bytes = ReadWholeFile(parent_fs);

    // Lock parent_fs (read-only file) and locked_dir (read+exec only) so ResourceSaver::Save on parent fails!
    std::error_code perm_ec;
    std::filesystem::permissions(parent_fs,
                                 std::filesystem::perms::owner_read,
                                 std::filesystem::perm_options::replace,
                                 perm_ec);
    std::filesystem::permissions(locked_dir,
                                 std::filesystem::perms::owner_read | std::filesystem::perms::owner_exec,
                                 std::filesystem::perm_options::replace,
                                 perm_ec);
    ASSERT_FALSE(perm_ec);

    // (a) Brand-new target rolled back cleanly when parent save fails.
    {
        const std::string brand_new_path = "res://assets/rolled_back_new.jscn";
        const std::filesystem::path brand_new_fs = f.temp_dir / "assets/rolled_back_new.jscn";
        SaveBranchAsSceneOptions opts;
        opts.replace_with_instance = true;
        opts.save_parent_scene = true;
        std::string err;
        EXPECT_FALSE(f.editor->SaveBranchAsScene(prop, brand_new_path, opts, nullptr, &err));
        EXPECT_NE(err.find("rolled back"), std::string::npos) << err;
        EXPECT_FALSE(std::filesystem::exists(brand_new_fs));
        EXPECT_FALSE(f.Context()->CanRedoSceneCommand());
        auto* live_prop = f.Root()->GetNodeOrNull(NodePath("CleanProp"));
        ASSERT_NE(live_prop, nullptr);
        EXPECT_FALSE(live_prop->GetSceneInstance().IsValid());
        EXPECT_EQ(ReadWholeFile(parent_fs), original_parent_bytes);
    }

    // (b) Pre-existing target (with allow_overwrite=true) restored byte-for-byte when parent save fails.
    {
        SaveBranchAsSceneOptions opts;
        opts.replace_with_instance = true;
        opts.allow_overwrite = true;
        opts.save_parent_scene = true;
        std::string err;
        EXPECT_FALSE(f.editor->SaveBranchAsScene(prop, existing_path, opts, nullptr, &err));
        EXPECT_NE(err.find("rolled back"), std::string::npos) << err;
        EXPECT_EQ(ReadWholeFile(existing_fs), original_existing_bytes);
        EXPECT_FALSE(f.Context()->CanRedoSceneCommand());
        auto* live_prop = f.Root()->GetNodeOrNull(NodePath("CleanProp"));
        ASSERT_NE(live_prop, nullptr);
        EXPECT_FALSE(live_prop->GetSceneInstance().IsValid());
        EXPECT_EQ(ReadWholeFile(parent_fs), original_parent_bytes);
    }

    // Restore permissions so teardown can clean temp_dir cleanly.
    std::filesystem::permissions(locked_dir,
                                 std::filesystem::perms::owner_all,
                                 std::filesystem::perm_options::replace,
                                 perm_ec);
    std::filesystem::permissions(parent_fs,
                                 std::filesystem::perms::owner_read | std::filesystem::perms::owner_write,
                                 std::filesystem::perm_options::replace,
                                 perm_ec);
}

TEST(TestEditorModularAssetAuthoring, S44c_1b_SaveBranchRollbackExclusiveTempBackupAndConcurrencyGuards) {
    ModularAuthoringFixture f("gobot_s44c_1b_rollback_safety");
    ASSERT_NE(f.Root(), nullptr);
    ASSERT_NE(f.Context(), nullptr);

    struct ScopedHooksAndPerms {
        std::vector<std::filesystem::path> restore_dirs;
        std::vector<std::filesystem::path> restore_files;
        std::vector<std::filesystem::path> cleanup_backups;
        ~ScopedHooksAndPerms() {
            Editor::SetSaveBranchTestHooksForTesting({});
            std::error_code ec;
            for (const auto& d : restore_dirs) {
                std::filesystem::permissions(
                        d, std::filesystem::perms::owner_all, std::filesystem::perm_options::replace, ec);
            }
            for (const auto& p : restore_files) {
                std::filesystem::permissions(
                        p,
                        std::filesystem::perms::owner_read | std::filesystem::perms::owner_write,
                        std::filesystem::perm_options::replace,
                        ec);
            }
            for (const auto& b : cleanup_backups) {
                std::filesystem::remove(b, ec);
            }
        }
    } guard;

    auto* prop = Object::New<Node3D>();
    prop->SetName("SafeProp");
    prop->SetStableId("safe_prop");
    prop->SetPosition(Vector3(0.5, -0.25, 0.75));
    f.Root()->AddChild(prop);

    const std::string parent_scene_path = "res://locked_parent/parent_scene.jscn";
    const std::filesystem::path locked_parent_dir = f.temp_dir / "locked_parent";
    const std::filesystem::path parent_fs = locked_parent_dir / "parent_scene.jscn";
    std::filesystem::create_directories(locked_parent_dir);
    ASSERT_TRUE(f.editor->SaveEditedScene(parent_scene_path));
    ASSERT_TRUE(f.editor->OpenSceneFromPath(parent_scene_path));
    prop = Object::PointerCastTo<Node3D>(f.Root()->GetNodeOrNull(NodePath("SafeProp")));
    ASSERT_NE(prop, nullptr);

    // Lock parent scene directory so Stage 4 parent save deterministically fails and triggers rollback.
    guard.restore_dirs.push_back(locked_parent_dir);
    guard.restore_files.push_back(parent_fs);
    std::error_code perm_ec;
    std::filesystem::permissions(
            parent_fs, std::filesystem::perms::owner_read, std::filesystem::perm_options::replace, perm_ec);
    std::filesystem::permissions(
            locked_parent_dir,
            std::filesystem::perms::owner_read | std::filesystem::perms::owner_exec,
            std::filesystem::perm_options::replace,
            perm_ec);
    ASSERT_FALSE(perm_ec);

    // Case 1: Pre-existing fixed-name temp file (.gobot-rollback-<name>) must NEVER be overwritten!
    {
        const std::string target_path = "res://assets/collision_check.jscn";
        const std::filesystem::path target_dir = f.temp_dir / "assets";
        const std::filesystem::path target_fs = target_dir / "collision_check.jscn";
        const std::filesystem::path colliding_name = target_dir / ".gobot-rollback-collision_check.jscn";
        const std::string original_target = "{\"sentinel\":\"original_collision_check\"}";
        const std::string user_dotfile = "USER_SENTINEL_DO_NOT_OVERWRITE_ROLLBACK_DOTFILE";
        {
            std::ofstream out(target_fs, std::ios::binary);
            out << original_target;
        }
        {
            std::ofstream out(colliding_name, std::ios::binary);
            out << user_dotfile;
        }

        SaveBranchAsSceneOptions opts;
        opts.replace_with_instance = true;
        opts.allow_overwrite = true;
        opts.save_parent_scene = true;
        SaveBranchAsSceneReport report;
        std::string err;
        EXPECT_FALSE(f.editor->SaveBranchAsScene(prop, target_path, opts, &report, &err));
        EXPECT_TRUE(report.rollback_attempted);
        EXPECT_TRUE(report.rollback_succeeded);
        EXPECT_TRUE(report.rollback_errors.empty());
        EXPECT_TRUE(report.recovery_backup_paths.empty());
        EXPECT_EQ(ReadWholeFile(target_fs), original_target);
        EXPECT_EQ(ReadWholeFile(colliding_name), user_dotfile);
        // No stray rollback temp files left behind.
        for (const auto& entry : std::filesystem::directory_iterator(target_dir)) {
            const std::string fname = entry.path().filename().string();
            EXPECT_FALSE(fname.starts_with(".gobot-rollback-collision_check.jscn-")) << fname;
        }
        prop = Object::PointerCastTo<Node3D>(f.Root()->GetNodeOrNull(NodePath("SafeProp")));
        ASSERT_NE(prop, nullptr);
    }

    // Case 2a: Rollback write failure via OS directory lock (target dir becomes read-only after save)
    //          must report rollback failure AND preserve a recoverable backup in fallback temp_dir!
    {
        const std::filesystem::path lockable_dir = f.temp_dir / "lockable_target";
        std::filesystem::create_directories(lockable_dir);
        guard.restore_dirs.push_back(lockable_dir);
        const std::string target_path = "res://lockable_target/tool.jscn";
        const std::filesystem::path target_fs = lockable_dir / "tool.jscn";
        const std::string original_target = "{\"sentinel\":\"original_locked_dir_tool\"}";
        {
            std::ofstream out(target_fs, std::ios::binary);
            out << original_target;
        }

        Editor::SaveBranchTestHooksForTesting hooks;
        hooks.after_target_saved = [&](const std::string& saved_path) {
            EXPECT_EQ(std::filesystem::path(saved_path), target_fs);
            std::error_code ec;
            std::filesystem::permissions(
                    lockable_dir,
                    std::filesystem::perms::owner_read | std::filesystem::perms::owner_exec,
                    std::filesystem::perm_options::replace,
                    ec);
        };
        Editor::SetSaveBranchTestHooksForTesting(hooks);

        SaveBranchAsSceneOptions opts;
        opts.replace_with_instance = true;
        opts.allow_overwrite = true;
        opts.save_parent_scene = true;
        SaveBranchAsSceneReport report;
        std::string err;
        EXPECT_FALSE(f.editor->SaveBranchAsScene(prop, target_path, opts, &report, &err));
        Editor::SetSaveBranchTestHooksForTesting({});

        EXPECT_TRUE(report.rollback_attempted);
        EXPECT_FALSE(report.rollback_succeeded);
        ASSERT_FALSE(report.rollback_errors.empty());
        ASSERT_EQ(report.recovery_backup_paths.size(), 1u);
        const std::filesystem::path backup_path(report.recovery_backup_paths.front());
        guard.cleanup_backups.push_back(backup_path);
        ASSERT_TRUE(std::filesystem::exists(backup_path)) << backup_path.string();
        EXPECT_EQ(ReadWholeFile(backup_path), original_target);
        EXPECT_NE(err.find("ROLLBACK FAILED"), std::string::npos) << err;
        EXPECT_NE(err.find(backup_path.string()), std::string::npos) << err;
        EXPECT_TRUE(f.editor->GetAuthoringStatusNotice().is_error);
        EXPECT_NE(f.editor->GetAuthoringStatusNotice().message.find(backup_path.string()), std::string::npos);

        std::filesystem::permissions(
                lockable_dir, std::filesystem::perms::owner_all, std::filesystem::perm_options::replace, perm_ec);
        prop = Object::PointerCastTo<Node3D>(f.Root()->GetNodeOrNull(NodePath("SafeProp")));
        ASSERT_NE(prop, nullptr);
    }

    // Case 2b: Injected rollback write failure while target dir is writable preserves unique sibling backup.
    {
        const std::string target_path = "res://assets/injected_fail.jscn";
        const std::filesystem::path target_fs = f.temp_dir / "assets/injected_fail.jscn";
        const std::string original_target = "{\"sentinel\":\"original_injected_fail\"}";
        {
            std::ofstream out(target_fs, std::ios::binary);
            out << original_target;
        }

        Editor::SaveBranchTestHooksForTesting hooks;
        hooks.inject_rollback_failure = [&](const std::string& p) -> std::string {
            if (std::filesystem::path(p) == target_fs) {
                return "simulated disk full during rollback";
            }
            return {};
        };
        Editor::SetSaveBranchTestHooksForTesting(hooks);

        SaveBranchAsSceneOptions opts;
        opts.replace_with_instance = true;
        opts.allow_overwrite = true;
        opts.save_parent_scene = true;
        SaveBranchAsSceneReport report;
        std::string err;
        EXPECT_FALSE(f.editor->SaveBranchAsScene(prop, target_path, opts, &report, &err));
        Editor::SetSaveBranchTestHooksForTesting({});

        EXPECT_TRUE(report.rollback_attempted);
        EXPECT_FALSE(report.rollback_succeeded);
        ASSERT_EQ(report.recovery_backup_paths.size(), 1u);
        const std::filesystem::path backup_path(report.recovery_backup_paths.front());
        guard.cleanup_backups.push_back(backup_path);
        EXPECT_EQ(backup_path.parent_path(), target_fs.parent_path());
        EXPECT_EQ(ReadWholeFile(backup_path), original_target);
        EXPECT_NE(err.find("simulated disk full during rollback"), std::string::npos) << err;
        EXPECT_NE(err.find(backup_path.string()), std::string::npos) << err;
        prop = Object::PointerCastTo<Node3D>(f.Root()->GetNodeOrNull(NodePath("SafeProp")));
        ASSERT_NE(prop, nullptr);
    }

    // Case 3a: Concurrent modification of newly created target during transaction (even with valid JSON
    //          so Stage 3 succeeds and Stage 4 parent save triggers rollback!) must NOT delete user's file!
    {
        const std::string target_path = "res://assets/concurrent_new.jscn";
        const std::filesystem::path target_fs = f.temp_dir / "assets/concurrent_new.jscn";
        std::string expected_concurrent_bytes;

        Editor::SaveBranchTestHooksForTesting hooks;
        hooks.after_target_saved = [&](const std::string& saved_path) {
            std::string existing = ReadWholeFile(saved_path);
            existing += "\n   \n";  // Valid JSON trailing whitespace -> Stage 3 succeeds, Stage 4 fails!
            expected_concurrent_bytes = existing;
            std::ofstream out(saved_path, std::ios::binary | std::ios::trunc);
            out << existing;
        };
        Editor::SetSaveBranchTestHooksForTesting(hooks);

        SaveBranchAsSceneOptions opts;
        opts.replace_with_instance = true;
        opts.allow_overwrite = false;
        opts.save_parent_scene = true;
        SaveBranchAsSceneReport report;
        std::string err;
        EXPECT_FALSE(f.editor->SaveBranchAsScene(prop, target_path, opts, &report, &err));
        Editor::SetSaveBranchTestHooksForTesting({});

        EXPECT_TRUE(report.rollback_attempted);
        EXPECT_FALSE(report.rollback_succeeded);
        ASSERT_FALSE(report.rollback_errors.empty());
        ASSERT_TRUE(std::filesystem::exists(target_fs));
        EXPECT_EQ(ReadWholeFile(target_fs), expected_concurrent_bytes);
        EXPECT_NE(err.find("Failed to save parent scene"), std::string::npos) << err;
        EXPECT_NE(err.find("ROLLBACK FAILED"), std::string::npos) << err;
        EXPECT_NE(err.find("concurrently"), std::string::npos) << err;
        EXPECT_FALSE(f.Context()->CanRedoSceneCommand());
        prop = Object::PointerCastTo<Node3D>(f.Root()->GetNodeOrNull(NodePath("SafeProp")));
        ASSERT_NE(prop, nullptr);
        EXPECT_FALSE(prop->GetSceneInstance().IsValid());
    }

    // Case 3b: Concurrent modification of overwritten pre-existing target must preserve BOTH
    //          the concurrent edit on disk AND a recoverable backup of the original bytes!
    {
        const std::string target_path = "res://assets/concurrent_overwrite.jscn";
        const std::filesystem::path target_fs = f.temp_dir / "assets/concurrent_overwrite.jscn";
        const std::string original_target = "{\"sentinel\":\"original_before_concurrent_overwrite\"}";
        const std::string concurrent_bytes = "{\"concurrent_external_overwrite\":42}";
        {
            std::ofstream out(target_fs, std::ios::binary);
            out << original_target;
        }

        Editor::SaveBranchTestHooksForTesting hooks;
        hooks.after_target_saved = [&](const std::string& saved_path) {
            std::ofstream out(saved_path, std::ios::binary | std::ios::trunc);
            out << concurrent_bytes;
        };
        Editor::SetSaveBranchTestHooksForTesting(hooks);

        SaveBranchAsSceneOptions opts;
        opts.replace_with_instance = true;
        opts.allow_overwrite = true;
        opts.save_parent_scene = true;
        SaveBranchAsSceneReport report;
        std::string err;
        EXPECT_FALSE(f.editor->SaveBranchAsScene(prop, target_path, opts, &report, &err));
        Editor::SetSaveBranchTestHooksForTesting({});

        EXPECT_TRUE(report.rollback_attempted);
        EXPECT_FALSE(report.rollback_succeeded);
        EXPECT_EQ(ReadWholeFile(target_fs), concurrent_bytes);
        ASSERT_EQ(report.recovery_backup_paths.size(), 1u);
        const std::filesystem::path backup_path(report.recovery_backup_paths.front());
        guard.cleanup_backups.push_back(backup_path);
        EXPECT_EQ(ReadWholeFile(backup_path), original_target);
        EXPECT_NE(err.find("concurrently modified"), std::string::npos) << err;
        EXPECT_NE(err.find(backup_path.string()), std::string::npos) << err;
        prop = Object::PointerCastTo<Node3D>(f.Root()->GetNodeOrNull(NodePath("SafeProp")));
        ASSERT_NE(prop, nullptr);
    }

    // Case 3c: Concurrent replacement of newly created target with a symlink must NOT follow/delete symlink or victim.
    {
        const std::string target_path = "res://assets/concurrent_symlink.jscn";
        const std::filesystem::path target_fs = f.temp_dir / "assets/concurrent_symlink.jscn";
        const std::filesystem::path victim_fs = f.temp_dir / "assets/victim_keep.txt";
        const std::string victim_bytes = "VICTIM_MUST_SURVIVE";
        {
            std::ofstream out(victim_fs, std::ios::binary);
            out << victim_bytes;
        }

        Editor::SaveBranchTestHooksForTesting hooks;
        hooks.after_target_saved = [&](const std::string& saved_path) {
            std::error_code ec;
            std::filesystem::remove(saved_path, ec);
            std::filesystem::create_symlink(victim_fs, saved_path, ec);
        };
        Editor::SetSaveBranchTestHooksForTesting(hooks);

        SaveBranchAsSceneOptions opts;
        opts.replace_with_instance = true;
        opts.allow_overwrite = false;
        opts.save_parent_scene = true;
        SaveBranchAsSceneReport report;
        std::string err;
        EXPECT_FALSE(f.editor->SaveBranchAsScene(prop, target_path, opts, &report, &err));
        Editor::SetSaveBranchTestHooksForTesting({});

        EXPECT_TRUE(report.rollback_attempted);
        EXPECT_FALSE(report.rollback_succeeded);
        EXPECT_TRUE(std::filesystem::is_symlink(target_fs));
        EXPECT_EQ(ReadWholeFile(victim_fs), victim_bytes);
        EXPECT_NE(err.find("non-regular"), std::string::npos) << err;
    }
}

TEST(TestEditorModularAssetAuthoring, S44c_1c_SaveBranchPrePublishAndPostPublishOwnershipWindowGuards) {
    ModularAuthoringFixture f("gobot_s44c_1c_ownership_window_guards");
    ASSERT_NE(f.Root(), nullptr);
    ASSERT_NE(f.Context(), nullptr);

    struct ScopedCleanup {
        std::vector<std::filesystem::path> cleanup_backups;
        ~ScopedCleanup() {
            Editor::SetSaveBranchTestHooksForTesting({});
            std::error_code ec;
            for (const auto& b : cleanup_backups) {
                std::filesystem::remove(b, ec);
            }
        }
    } guard;

    auto* prop = Object::New<Node3D>();
    prop->SetName("OwnershipProp");
    prop->SetStableId("ownership_prop");
    prop->SetPosition(Vector3(0.25, 0.5, 0.75));
    f.Root()->AddChild(prop);

    const std::string parent_scene_path = "res://workstation/parent.jscn";
    const std::filesystem::path parent_dir = f.temp_dir / "workstation";
    const std::filesystem::path parent_fs = parent_dir / "parent.jscn";
    std::filesystem::create_directories(parent_dir);
    ASSERT_TRUE(f.editor->SaveEditedScene(parent_scene_path));
    ASSERT_TRUE(f.editor->OpenSceneFromPath(parent_scene_path));
    prop = Object::PointerCastTo<Node3D>(f.Root()->GetNodeOrNull(NodePath("OwnershipProp")));
    ASSERT_NE(prop, nullptr);

    auto assert_no_stray_staging_files = [](const std::filesystem::path& dir) {
        for (const auto& entry : std::filesystem::directory_iterator(dir)) {
            const std::string fname = entry.path().filename().string();
            EXPECT_FALSE(fname.starts_with(".gobot-stage-")) << fname;
        }
    };

    // Case 4a: Brand-new target created concurrently AFTER staging/verification and BEFORE publish.
    //          Must refuse to publish, keep the external file untouched, and leave no staging temp files.
    {
        const std::string target_path = "res://assets/prepub_new_race.jscn";
        const std::filesystem::path target_dir = f.temp_dir / "assets";
        const std::filesystem::path target_fs = target_dir / "prepub_new_race.jscn";
        const std::string external_bytes = "{\"external_new_file\":\"do_not_clobber\"}";
        bool saw_stage_file = false;

        Editor::SaveBranchTestHooksForTesting hooks;
        hooks.before_target_publish = [&](const std::string& stage_path, const std::string& target_global) {
            saw_stage_file = std::filesystem::exists(stage_path);
            EXPECT_NE(std::filesystem::path(stage_path), std::filesystem::path(target_global));
            EXPECT_FALSE(std::filesystem::exists(target_global));
            std::ofstream out(target_global, std::ios::binary | std::ios::trunc);
            out << external_bytes;
        };
        Editor::SetSaveBranchTestHooksForTesting(hooks);

        SaveBranchAsSceneOptions opts;
        opts.replace_with_instance = true;
        opts.allow_overwrite = false;
        opts.save_parent_scene = false;
        SaveBranchAsSceneReport report;
        std::string err;
        EXPECT_FALSE(f.editor->SaveBranchAsScene(prop, target_path, opts, &report, &err));
        Editor::SetSaveBranchTestHooksForTesting({});

        EXPECT_TRUE(saw_stage_file);
        EXPECT_FALSE(report.rollback_attempted);
        EXPECT_EQ(ReadWholeFile(target_fs), external_bytes);
        EXPECT_NE(err.find("created concurrently before publish"), std::string::npos) << err;
        EXPECT_FALSE(prop->GetSceneInstance().IsValid());
        assert_no_stray_staging_files(target_dir);
    }

    // Case 4b: Pre-existing target (allow_overwrite=true) modified concurrently BEFORE publish.
    //          Pre-publish initial-snapshot check must reject overwrite and preserve external edit.
    {
        const std::string target_path = "res://assets/prepub_overwrite_race.jscn";
        const std::filesystem::path target_dir = f.temp_dir / "assets";
        const std::filesystem::path target_fs = target_dir / "prepub_overwrite_race.jscn";
        const std::string initial_bytes = "{\"version\":\"v1\"}";
        const std::string concurrent_bytes = "{\"version\":\"v2_external_before_publish\"}";
        {
            std::ofstream out(target_fs, std::ios::binary);
            out << initial_bytes;
        }

        Editor::SaveBranchTestHooksForTesting hooks;
        hooks.before_target_publish = [&](const std::string&, const std::string& target_global) {
            std::ofstream out(target_global, std::ios::binary | std::ios::trunc);
            out << concurrent_bytes;
        };
        Editor::SetSaveBranchTestHooksForTesting(hooks);

        SaveBranchAsSceneOptions opts;
        opts.replace_with_instance = true;
        opts.allow_overwrite = true;
        opts.save_parent_scene = false;
        SaveBranchAsSceneReport report;
        std::string err;
        EXPECT_FALSE(f.editor->SaveBranchAsScene(prop, target_path, opts, &report, &err));
        Editor::SetSaveBranchTestHooksForTesting({});

        EXPECT_FALSE(report.rollback_attempted);
        EXPECT_EQ(ReadWholeFile(target_fs), concurrent_bytes);
        EXPECT_NE(err.find("modified concurrently before publish"), std::string::npos) << err;
        EXPECT_FALSE(prop->GetSceneInstance().IsValid());
        assert_no_stray_staging_files(target_dir);
    }

    // Case 4c: Parent scene modified concurrently BEFORE Stage 4 parent publish.
    //          Stage 4 must refuse to overwrite parent_fs, preserve external parent edit untouched,
    //          cancel live scene transaction, and cleanly roll back the newly published target .jscn!
    {
        const std::string original_parent_bytes = ReadWholeFile(parent_fs);
        const std::string external_parent_bytes = original_parent_bytes + "\n  \n";
        const std::string target_path = "res://assets/prepub_parent_race_target.jscn";
        const std::filesystem::path target_dir = f.temp_dir / "assets";
        const std::filesystem::path target_fs = target_dir / "prepub_parent_race_target.jscn";

        Editor::SaveBranchTestHooksForTesting hooks;
        hooks.before_parent_publish = [&](const std::string& stage_path, const std::string& parent_global) {
            EXPECT_TRUE(std::filesystem::exists(stage_path));
            EXPECT_EQ(std::filesystem::path(parent_global), parent_fs);
            std::ofstream out(parent_global, std::ios::binary | std::ios::trunc);
            out << external_parent_bytes;
        };
        Editor::SetSaveBranchTestHooksForTesting(hooks);

        SaveBranchAsSceneOptions opts;
        opts.replace_with_instance = true;
        opts.allow_overwrite = false;
        opts.save_parent_scene = true;
        SaveBranchAsSceneReport report;
        std::string err;
        EXPECT_FALSE(f.editor->SaveBranchAsScene(prop, target_path, opts, &report, &err));
        Editor::SetSaveBranchTestHooksForTesting({});

        EXPECT_TRUE(report.rollback_attempted);
        EXPECT_TRUE(report.rollback_succeeded);
        EXPECT_TRUE(report.rollback_errors.empty());
        EXPECT_FALSE(std::filesystem::exists(target_fs));
        EXPECT_EQ(ReadWholeFile(parent_fs), external_parent_bytes);
        EXPECT_NE(err.find("modified concurrently before publish"), std::string::npos) << err;
        EXPECT_FALSE(f.Context()->CanRedoSceneCommand());
        prop = Object::PointerCastTo<Node3D>(f.Root()->GetNodeOrNull(NodePath("OwnershipProp")));
        ASSERT_NE(prop, nullptr);
        EXPECT_FALSE(prop->GetSceneInstance().IsValid());
        assert_no_stray_staging_files(target_dir);
        assert_no_stray_staging_files(parent_dir);

        // Restore clean parent bytes for subsequent test cases.
        std::ofstream out(parent_fs, std::ios::binary | std::ios::trunc);
        out << original_parent_bytes;
    }

    // Case 4d: Immediate post-publish concurrent edit of pre-existing target with valid JSON
    //          (right after atomic publish, eliminating the historical save->re-read ownership window).
    //          Stage 3 succeeds on valid JSON, then Stage 4 fails -> rollback MUST detect the
    //          external edit against the deterministic in-memory serialized bytes, preserve the
    //          external edit on disk, and emit a recoverable backup of the original target bytes.
    {
        const std::string target_path = "res://assets/postpub_target_valid_json.jscn";
        const std::filesystem::path target_fs = f.temp_dir / "assets/postpub_target_valid_json.jscn";
        const std::string initial_target_bytes = "{\"sentinel\":\"original_pre_postpub\"}";
        std::string concurrent_valid_bytes;
        {
            std::ofstream out(target_fs, std::ios::binary);
            out << initial_target_bytes;
        }

        Editor::SaveBranchTestHooksForTesting hooks;
        hooks.after_target_saved = [&](const std::string& saved_path) {
            std::string written = ReadWholeFile(saved_path);
            written += "\n  \n";  // Distinct bytes, still valid .jscn so Stage 3 reload succeeds.
            concurrent_valid_bytes = written;
            std::ofstream out(saved_path, std::ios::binary | std::ios::trunc);
            out << written;
        };
        hooks.before_parent_publish = [&](const std::string&, const std::string& parent_global) {
            // Trigger clean parent pre-publish abort so rollback runs on target_snap.
            std::string p = ReadWholeFile(parent_global);
            std::ofstream out(parent_global, std::ios::binary | std::ios::trunc);
            out << (p + "\n");
        };
        const std::string original_parent_bytes = ReadWholeFile(parent_fs);
        Editor::SetSaveBranchTestHooksForTesting(hooks);

        SaveBranchAsSceneOptions opts;
        opts.replace_with_instance = true;
        opts.allow_overwrite = true;
        opts.save_parent_scene = true;
        SaveBranchAsSceneReport report;
        std::string err;
        EXPECT_FALSE(f.editor->SaveBranchAsScene(prop, target_path, opts, &report, &err));
        Editor::SetSaveBranchTestHooksForTesting({});

        EXPECT_TRUE(report.rollback_attempted);
        EXPECT_FALSE(report.rollback_succeeded);
        EXPECT_EQ(ReadWholeFile(target_fs), concurrent_valid_bytes);
        ASSERT_EQ(report.recovery_backup_paths.size(), 1u);
        const std::filesystem::path backup_path(report.recovery_backup_paths.front());
        guard.cleanup_backups.push_back(backup_path);
        EXPECT_EQ(ReadWholeFile(backup_path), initial_target_bytes);
        EXPECT_NE(err.find("concurrently modified"), std::string::npos) << err;

        std::ofstream out(parent_fs, std::ios::binary | std::ios::trunc);
        out << original_parent_bytes;
        prop = Object::PointerCastTo<Node3D>(f.Root()->GetNodeOrNull(NodePath("OwnershipProp")));
        ASSERT_NE(prop, nullptr);
    }

    // Case 4e: Immediate post-publish concurrent edit of parent scene right after Stage 4 publish,
    //          followed by a post-publish commit failure. Proves parent ownership is also anchored
    //          strictly in deterministic serialized bytes (zero save->re-read window): parent rollback
    //          refuses to overwrite external parent edit, writes recoverable backup of original parent,
    //          and cleanly rolls back the newly created target .jscn!
    {
        const std::string original_parent_bytes = ReadWholeFile(parent_fs);
        const std::string target_path = "res://assets/postpub_parent_race_target.jscn";
        const std::filesystem::path target_fs = f.temp_dir / "assets/postpub_parent_race_target.jscn";
        std::string concurrent_parent_bytes;

        Editor::SaveBranchTestHooksForTesting hooks;
        hooks.after_parent_saved = [&](const std::string& parent_global) {
            std::string written = ReadWholeFile(parent_global);
            written += "\n    \n";
            concurrent_parent_bytes = written;
            std::ofstream out(parent_global, std::ios::binary | std::ios::trunc);
            out << written;
        };
        hooks.inject_post_parent_save_failure = []() -> std::string {
            return "simulated post-parent-publish transaction abort";
        };
        Editor::SetSaveBranchTestHooksForTesting(hooks);

        SaveBranchAsSceneOptions opts;
        opts.replace_with_instance = true;
        opts.allow_overwrite = false;
        opts.save_parent_scene = true;
        SaveBranchAsSceneReport report;
        std::string err;
        EXPECT_FALSE(f.editor->SaveBranchAsScene(prop, target_path, opts, &report, &err));
        Editor::SetSaveBranchTestHooksForTesting({});

        EXPECT_TRUE(report.rollback_attempted);
        EXPECT_FALSE(report.rollback_succeeded);
        EXPECT_FALSE(std::filesystem::exists(target_fs));
        EXPECT_EQ(ReadWholeFile(parent_fs), concurrent_parent_bytes);
        ASSERT_EQ(report.recovery_backup_paths.size(), 1u);
        const std::filesystem::path parent_backup(report.recovery_backup_paths.front());
        guard.cleanup_backups.push_back(parent_backup);
        EXPECT_EQ(ReadWholeFile(parent_backup), original_parent_bytes);
        EXPECT_NE(err.find("concurrently modified"), std::string::npos) << err;
        EXPECT_NE(err.find(parent_backup.string()), std::string::npos) << err;
        EXPECT_FALSE(f.Context()->CanRedoSceneCommand());
        prop = Object::PointerCastTo<Node3D>(f.Root()->GetNodeOrNull(NodePath("OwnershipProp")));
        ASSERT_NE(prop, nullptr);
        EXPECT_FALSE(prop->GetSceneInstance().IsValid());
        assert_no_stray_staging_files(f.temp_dir / "assets");
        assert_no_stray_staging_files(parent_dir);
    }

#ifndef _WIN32
    // Case 4f: Simulated filesystem without atomic no-replace rename AND without hard links
    //          (e.g., renameat2=ENOSYS/ENOTSUP and link=EPERM/ENOTSUP).
    //          Must NEVER degrade to lstat()+rename(); must reject cleanly with an explicit error,
    //          clean up staging files, and leave live scene & disk untouched (including when an
    //          external file concurrently appears right before publish).
    {
        for (const int simulated_link_err : {EPERM, ENOTSUP, EXDEV}) {
            const std::string target_path =
                    "res://assets/no_exclusive_publish_" + std::to_string(simulated_link_err) + ".jscn";
            const std::filesystem::path target_fs =
                    f.temp_dir / ("assets/no_exclusive_publish_" + std::to_string(simulated_link_err) + ".jscn");
            bool rename_hook_called = false;
            bool link_hook_called = false;

            Editor::SaveBranchTestHooksForTesting hooks;
            hooks.inject_exclusive_rename_errno = [&](const std::string&, const std::string&) {
                rename_hook_called = true;
                return ENOSYS;
            };
            hooks.inject_exclusive_link_errno = [&](const std::string&, const std::string&) {
                link_hook_called = true;
                return simulated_link_err;
            };
            Editor::SetSaveBranchTestHooksForTesting(hooks);

            SaveBranchAsSceneOptions opts;
            opts.replace_with_instance = true;
            opts.allow_overwrite = false;
            opts.save_parent_scene = false;
            SaveBranchAsSceneReport report;
            std::string err;
            EXPECT_FALSE(f.editor->SaveBranchAsScene(prop, target_path, opts, &report, &err));
            Editor::SetSaveBranchTestHooksForTesting({});

            EXPECT_TRUE(rename_hook_called);
            EXPECT_TRUE(link_hook_called);
            EXPECT_FALSE(report.rollback_attempted);
            EXPECT_FALSE(std::filesystem::exists(target_fs));
            EXPECT_NE(err.find("cannot guarantee atomic exclusive file publish"), std::string::npos) << err;
            EXPECT_FALSE(prop->GetSceneInstance().IsValid());
            assert_no_stray_staging_files(f.temp_dir / "assets");
        }
    }

    // Case 4g: Concurrent target creation AFTER pre-publish snapshot verification and IMMEDIATELY
    //          before the real kernel publish syscall. Verify BOTH the primary atomic no-replace
    //          rename path AND the POSIX link() fallback path fail atomically with EEXIST and never
    //          clobber the concurrent file.
    {
        // 4g-1: Primary atomic no-replace rename path (real syscall).
        {
            const std::string target_path = "res://assets/kernel_race_rename_noreplace.jscn";
            const std::filesystem::path target_fs =
                    f.temp_dir / "assets/kernel_race_rename_noreplace.jscn";
            const std::string external_bytes = "{\"concurrent\":\"created_before_renameat2\"}";

            Editor::SaveBranchTestHooksForTesting hooks;
            hooks.inject_exclusive_rename_errno = [&](const std::string&, const std::string& target_global) {
                std::ofstream out(target_global, std::ios::binary | std::ios::trunc);
                out << external_bytes;
                return 0;  // Let the real renameat2(RENAME_NOREPLACE)/renamex_np(RENAME_EXCL) execute.
            };
            Editor::SetSaveBranchTestHooksForTesting(hooks);

            SaveBranchAsSceneOptions opts;
            opts.replace_with_instance = true;
            opts.allow_overwrite = false;
            opts.save_parent_scene = false;
            SaveBranchAsSceneReport report;
            std::string err;
            EXPECT_FALSE(f.editor->SaveBranchAsScene(prop, target_path, opts, &report, &err));
            Editor::SetSaveBranchTestHooksForTesting({});

            EXPECT_FALSE(report.rollback_attempted);
            EXPECT_EQ(ReadWholeFile(target_fs), external_bytes);
            EXPECT_NE(err.find("created concurrently before publish"), std::string::npos) << err;
            assert_no_stray_staging_files(f.temp_dir / "assets");
        }

        // 4g-2: POSIX hard-link fallback when atomic no-replace rename reports ENOSYS (real ::link()).
        {
            const std::string target_path = "res://assets/kernel_race_link_fallback.jscn";
            const std::filesystem::path target_fs =
                    f.temp_dir / "assets/kernel_race_link_fallback.jscn";
            const std::string external_bytes = "{\"concurrent\":\"created_before_link\"}";

            Editor::SaveBranchTestHooksForTesting hooks;
            hooks.inject_exclusive_rename_errno = [](const std::string&, const std::string&) {
                return ENOSYS;
            };
            hooks.inject_exclusive_link_errno = [&](const std::string&, const std::string& target_global) {
                std::ofstream out(target_global, std::ios::binary | std::ios::trunc);
                out << external_bytes;
                return 0;  // Let the real ::link() execute and fail atomically with EEXIST.
            };
            Editor::SetSaveBranchTestHooksForTesting(hooks);

            SaveBranchAsSceneOptions opts;
            opts.replace_with_instance = true;
            opts.allow_overwrite = false;
            opts.save_parent_scene = false;
            SaveBranchAsSceneReport report;
            std::string err;
            EXPECT_FALSE(f.editor->SaveBranchAsScene(prop, target_path, opts, &report, &err));
            Editor::SetSaveBranchTestHooksForTesting({});

            EXPECT_FALSE(report.rollback_attempted);
            EXPECT_EQ(ReadWholeFile(target_fs), external_bytes);
            EXPECT_NE(err.find("created concurrently before publish"), std::string::npos) << err;
            assert_no_stray_staging_files(f.temp_dir / "assets");
        }

        // 4g-3: Hard links unavailable (EPERM), while atomic no-replace rename IS available ->
        //       succeeds atomically via primary renameat2(RENAME_NOREPLACE)/renamex_np without calling link().
#if (defined(__linux__) && defined(SYS_renameat2)) || (defined(__APPLE__) && defined(RENAME_EXCL))
        {
            const std::string target_path = "res://assets/rename_noreplace_without_hardlinks.jscn";
            const std::filesystem::path target_fs =
                    f.temp_dir / "assets/rename_noreplace_without_hardlinks.jscn";
            bool link_hook_called = false;

            Editor::SaveBranchTestHooksForTesting hooks;
            hooks.inject_exclusive_link_errno = [&](const std::string&, const std::string&) {
                link_hook_called = true;
                return EPERM;
            };
            Editor::SetSaveBranchTestHooksForTesting(hooks);

            SaveBranchAsSceneOptions opts;
            opts.replace_with_instance = false;
            opts.allow_overwrite = false;
            opts.save_parent_scene = false;
            SaveBranchAsSceneReport report;
            std::string err;
            EXPECT_TRUE(f.editor->SaveBranchAsScene(prop, target_path, opts, &report, &err)) << err;
            Editor::SetSaveBranchTestHooksForTesting({});

            EXPECT_FALSE(link_hook_called);
            EXPECT_TRUE(std::filesystem::exists(target_fs));
            assert_no_stray_staging_files(f.temp_dir / "assets");
        }
#endif
    }
#endif
}

TEST(TestEditorModularAssetAuthoring, S44c_2_ResolvedIdentityScopeValidationDuplicateDetectionAndBatchAssign) {
    ModularAuthoringFixture f("gobot_s44c_2_resolved_identity");
    ASSERT_NE(f.Root(), nullptr);
    ASSERT_NE(f.Context(), nullptr);

    // 1. Create a reusable tool .jscn with authored child stable_ids (empty root stable_id).
    const std::string tool_path = "res://assets/vacuum_tool.jscn";
    {
        auto* tool = Object::New<Robot3D>();
        tool->SetName("VacuumTool");
        tool->SetMode(RobotMode::Assembly);

        auto* palm = Object::New<Link3D>();
        palm->SetName("palm");
        palm->SetStableId("palm");
        palm->SetMass(static_cast<RealType>(0.5));
        palm->SetInertiaDiagonal(Vector3(0.002, 0.002, 0.002));
        tool->AddChild(palm);

        auto* pad = Object::New<AttachmentPad3D>();
        pad->SetName("main_pad");
        pad->SetStableId("main_pad");
        palm->AddChild(pad);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(tool));
        ASSERT_TRUE(ResourceSaver::Save(packed, tool_path));
        Object::Delete(tool);
    }

    // 2. Build a scene with local unnamed entities + two instances of the SAME tool (LeftTool & RightTool).
    auto* pedestal = Object::New<Node3D>();
    pedestal->SetName("Pedestal");
    auto* table_col = Object::New<CollisionShape3D>();
    table_col->SetName("Work Surface!");
    auto* existing_cam = Object::New<Camera3D>();
    existing_cam->SetName("OverheadCam");
    existing_cam->SetStableId("keep_my_custom_cam_id");
    pedestal->AddChild(table_col);
    pedestal->AddChild(existing_cam);
    f.Root()->AddChild(pedestal);

    ASSERT_TRUE(f.editor->AddSceneToEditedScene(tool_path, f.Root()));
    ASSERT_TRUE(f.editor->AddSceneToEditedScene(tool_path, f.Root()));
    auto* left_tool = Object::PointerCastTo<Robot3D>(f.Root()->GetChild(1));
    auto* right_tool = Object::PointerCastTo<Robot3D>(f.Root()->GetChild(2));
    ASSERT_NE(left_tool, nullptr);
    ASSERT_NE(right_tool, nullptr);
    left_tool->SetName("LeftTool");
    right_tool->SetName("RightTool");
    f.Context()->MarkSceneClean();

    // 3. Before assigning IDs: local static collider is PathFallback with SourceLocalNode scope;
    //    inherited pad inside LeftTool reports InheritedNodeOverride scope.
    {
        Variant var_col(table_col);
        auto* insp = Object::New<EditorInspector>(var_col);
        const InspectorIdentitySummary id_sum = insp->InspectIdentity(f.Root());
        EXPECT_TRUE(id_sum.visible);
        EXPECT_FALSE(id_sum.read_only);
        EXPECT_EQ(id_sum.edit_scope.kind, InspectorEditScopeKind::SourceLocalNode);
        EXPECT_EQ(id_sum.source, StableIdentitySource::PathFallback);
        EXPECT_EQ(id_sum.resolved_stable_key, "/Scene/Pedestal/WorkSurface!");
        EXPECT_FALSE(id_sum.has_duplicate_resolved_id);

        // Invalid stable_ids must fail closed without mutating node or dirtying scene!
        EXPECT_FALSE(insp->SetStableIdOnTargets("bad::id"));
        EXPECT_FALSE(insp->GetIdentityErrorNotice().empty());
        EXPECT_FALSE(insp->SetStableIdOnTargets(" leading"));
        EXPECT_TRUE(table_col->GetStableId().empty());
        EXPECT_FALSE(f.Context()->IsSceneDirty());
        Object::Delete(insp);
    }

    // 4. Non-destructive Assign Missing Stable IDs on whole scene:
    //    - Preserves existing_cam's authored "keep_my_custom_cam_id".
    //    - Assigns deterministic slugs to table_col ("work_surface"), LeftTool ("left_tool"), RightTool ("right_tool").
    //    - Skips inherited children inside LeftTool/RightTool (zero noisy child overrides!).
    //    - Immediately upgrades inherited pads to unique InstanceScoped keys ("left_tool::main_pad" vs "right_tool::main_pad").
    std::size_t assigned_count = 0;
    std::string assign_err;
    ASSERT_TRUE(f.editor->AssignMissingStableIds(f.Root(), &assigned_count, &assign_err)) << assign_err;
    EXPECT_EQ(assigned_count, 3u);
    EXPECT_EQ(existing_cam->GetStableId(), "keep_my_custom_cam_id");
    EXPECT_EQ(table_col->GetStableId(), "work_surface");
    EXPECT_EQ(left_tool->GetStableId(), "left_tool");
    EXPECT_EQ(right_tool->GetStableId(), "right_tool");

    auto* left_pad = Object::PointerCastTo<AttachmentPad3D>(left_tool->GetNodeOrNull(NodePath("palm/main_pad")));
    auto* right_pad = Object::PointerCastTo<AttachmentPad3D>(right_tool->GetNodeOrNull(NodePath("palm/main_pad")));
    ASSERT_NE(left_pad, nullptr);
    ASSERT_NE(right_pad, nullptr);
    EXPECT_FALSE(left_tool->HasPropertyOverride(NodePath("palm/main_pad"), "stable_id"));
    EXPECT_FALSE(right_tool->HasPropertyOverride(NodePath("palm/main_pad"), "stable_id"));

    {
        Variant var_lpad(left_pad);
        auto* insp_lpad = Object::New<EditorInspector>(var_lpad);
        const InspectorIdentitySummary l_sum = insp_lpad->InspectIdentity(f.Root());
        EXPECT_EQ(l_sum.edit_scope.kind, InspectorEditScopeKind::InheritedNodeOverride);
        EXPECT_EQ(l_sum.edit_scope.owning_instance_name, "LeftTool");
        EXPECT_EQ(l_sum.edit_scope.source_scene_path, tool_path);
        EXPECT_EQ(l_sum.source, StableIdentitySource::InstanceScoped);
        EXPECT_EQ(l_sum.resolved_stable_key, "left_tool::main_pad");
        EXPECT_FALSE(l_sum.has_duplicate_resolved_id);

        // Editing stable_id on LeftTool's inherited pad writes an instance-only override on LeftTool
        // and MUST NOT modify RightTool's pad!
        ASSERT_TRUE(insp_lpad->SetStableIdOnTargets("custom_left_pad"));
        const InspectorIdentitySummary l_ov = insp_lpad->InspectIdentity(f.Root());
        EXPECT_EQ(l_ov.source, StableIdentitySource::Authored);
        EXPECT_EQ(l_ov.resolved_stable_key, "custom_left_pad");
        EXPECT_TRUE(l_ov.can_revert_stable_id_to_source);
        EXPECT_EQ(ResolveNodeStableIdentity(right_pad, f.Root()).stable_key, "right_tool::main_pad");

        // Revert restores inherited InstanceScoped identity!
        ASSERT_TRUE(insp_lpad->RevertStableIdToSource());
        EXPECT_EQ(ResolveNodeStableIdentity(left_pad, f.Root()).stable_key, "left_tool::main_pad");
        Object::Delete(insp_lpad);
    }

    // 5. Duplicate resolved stable_id collision detection!
    {
        Variant var_rt(right_tool);
        auto* insp_rt = Object::New<EditorInspector>(var_rt);
        ASSERT_TRUE(insp_rt->SetStableIdOnTargets("left_tool"));
        const InspectorIdentitySummary dup_sum = insp_rt->InspectIdentity(f.Root());
        EXPECT_TRUE(dup_sum.has_duplicate_resolved_id);
        ASSERT_FALSE(dup_sum.duplicate_node_paths.empty());
        // Undo duplicate edit.
        ASSERT_TRUE(f.Context()->UndoSceneCommand());
        EXPECT_FALSE(insp_rt->InspectIdentity(f.Root()).has_duplicate_resolved_id);
        Object::Delete(insp_rt);
    }

    // 6. Headless ImGui render check on Identity section with ID-conflict checking enabled!
    {
        ImGuiIO& io = ImGui::GetIO();
        const bool prev_conflict = io.ConfigDebugHighlightIdConflicts;
        io.ConfigDebugHighlightIdConflicts = true;
        io.DisplaySize = ImVec2(1280.0f, 720.0f);
        io.DeltaTime = 1.0f / 60.0f;
        if (!io.Fonts->IsBuilt()) {
            unsigned char* pixels = nullptr;
            int w = 0;
            int h = 0;
            io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
        }

        f.editor->SetSelected(left_pad);
        auto* inspector_panel = Object::New<InspectorPanel>();
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({10.0f, 10.0f}, ImGuiCond_Always);
        ImGui::SetNextWindowSize({380.0f, 600.0f}, ImGuiCond_Always);
        if (ImGui::Begin("InspectorS44c2")) {
            inspector_panel->OnImGuiContent();
            if (auto* ei = inspector_panel->GetEditorInspector()) {
                ei->OnImGuiContent();
            }
        }
        ImGui::End();
        ImGui::Render();

        io.ConfigDebugHighlightIdConflicts = prev_conflict;
        Object::Delete(inspector_panel);
    }

    // 7. 1-step Undo of AssignMissingStableIds reverts all 3 assigned IDs cleanly (existing_cam untouched).
    // Note: Undo twice for the override+revert commands above, or check undo back to Assign Missing Stable IDs.
    ASSERT_TRUE(f.Context()->UndoSceneCommand()); // undo revert
    ASSERT_TRUE(f.Context()->UndoSceneCommand()); // undo SetStableId("custom_left_pad")
    ASSERT_TRUE(f.Context()->UndoSceneCommand()); // undo Assign Missing Stable IDs (3 nodes)
    EXPECT_TRUE(table_col->GetStableId().empty());
    EXPECT_TRUE(left_tool->GetStableId().empty());
    EXPECT_TRUE(right_tool->GetStableId().empty());
    EXPECT_EQ(existing_cam->GetStableId(), "keep_my_custom_cam_id");
    ASSERT_TRUE(f.Context()->RedoSceneCommand());
    EXPECT_EQ(table_col->GetStableId(), "work_surface");
    EXPECT_EQ(left_tool->GetStableId(), "left_tool");
    EXPECT_EQ(right_tool->GetStableId(), "right_tool");
}

TEST(TestEditorModularAssetAuthoring, S44c_3_GroupsAndSemanticLabelsInheritanceSiblingIsolationAndReload) {
    ModularAuthoringFixture f("gobot_s44c_3_groups_semantic");
    ASSERT_NE(f.Root(), nullptr);
    ASSERT_NE(f.Context(), nullptr);

    // 1. Create a reusable shared tool asset with source persistent groups & semantic labels.
    const std::string tool_path = "res://assets/shared_vacuum_tool.jscn";
    const std::filesystem::path tool_fs = f.temp_dir / "assets/shared_vacuum_tool.jscn";
    {
        auto* tool = Object::New<Robot3D>();
        tool->SetName("SharedTool");
        tool->SetMode(RobotMode::Assembly);
        tool->SetSemanticLabel("end_effector");
        ASSERT_TRUE(tool->AddToGroup("manipulator_tools", true));

        auto* palm = Object::New<Link3D>();
        palm->SetName("palm");
        palm->SetStableId("palm");
        palm->SetSemanticLabel("palm_link");
        ASSERT_TRUE(palm->AddToGroup("tool_palms", true));
        palm->SetMass(static_cast<RealType>(0.5));
        palm->SetInertiaDiagonal(Vector3(0.002, 0.002, 0.002));
        tool->AddChild(palm);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(tool));
        ASSERT_TRUE(ResourceSaver::Save(packed, tool_path));
        Object::Delete(tool);
    }
    const std::string original_tool_bytes = ReadWholeFile(tool_fs);

    // 2. Mount two sibling instances (LeftTool & RightTool) of the SAME shared tool in workstation.jscn.
    ASSERT_TRUE(f.editor->AddSceneToEditedScene(tool_path, f.Root()));
    ASSERT_TRUE(f.editor->AddSceneToEditedScene(tool_path, f.Root()));
    auto* left_tool = Object::PointerCastTo<Robot3D>(f.Root()->GetChild(0));
    auto* right_tool = Object::PointerCastTo<Robot3D>(f.Root()->GetChild(1));
    ASSERT_NE(left_tool, nullptr);
    ASSERT_NE(right_tool, nullptr);
    left_tool->SetName("LeftTool");
    right_tool->SetName("RightTool");
    left_tool->SetStableId("left_tool");
    right_tool->SetStableId("right_tool");

    auto* left_palm = Object::PointerCastTo<Link3D>(left_tool->GetNodeOrNull(NodePath("palm")));
    auto* right_palm = Object::PointerCastTo<Link3D>(right_tool->GetNodeOrNull(NodePath("palm")));
    ASSERT_NE(left_palm, nullptr);
    ASSERT_NE(right_palm, nullptr);

    // 3. Edit LeftTool & LeftTool/palm via Inspector APIs; verify explicit Instance Override scope
    //    AND strict isolation from RightTool & source asset file!
    {
        Variant var_lt(left_tool);
        auto* insp_lt = Object::New<EditorInspector>(var_lt);
        const InspectorGroupsSummary g0 = insp_lt->InspectGroups(f.Root());
        EXPECT_EQ(g0.edit_scope.kind, InspectorEditScopeKind::InstanceRootOverride);
        EXPECT_EQ(g0.edit_scope.owning_instance_name, "LeftTool");
        EXPECT_EQ(g0.provenance, PropertyProvenance::InheritedValue);

        const InspectorSemanticLabelSummary s0 = insp_lt->InspectSemanticLabel(f.Root());
        EXPECT_EQ(s0.edit_scope.kind, InspectorEditScopeKind::InstanceRootOverride);
        EXPECT_EQ(s0.value, "end_effector");
        EXPECT_EQ(s0.provenance, PropertyProvenance::InheritedValue);
        EXPECT_FALSE(s0.can_revert_to_source);

        // Reject invalid control characters in semantic_label without mutating.
        EXPECT_FALSE(insp_lt->SetSemanticLabelOnTargets("bad\nlabel"));
        EXPECT_FALSE(insp_lt->GetSemanticLabelErrorNotice().empty());
        EXPECT_EQ(left_tool->GetSemanticLabel(), "end_effector");

        ASSERT_TRUE(insp_lt->AddPersistentGroupToTargets("left_arm_only"));
        ASSERT_TRUE(insp_lt->RemovePersistentGroupFromTargets("manipulator_tools"));
        ASSERT_TRUE(insp_lt->SetSemanticLabelOnTargets("left_ee_custom"));

        const InspectorSemanticLabelSummary s1 = insp_lt->InspectSemanticLabel(f.Root());
        EXPECT_EQ(s1.value, "left_ee_custom");
        EXPECT_EQ(s1.provenance, PropertyProvenance::AuthoredOverride);
        EXPECT_TRUE(s1.can_revert_to_source);
        Object::Delete(insp_lt);
    }

    {
        Variant var_lp(left_palm);
        auto* insp_lp = Object::New<EditorInspector>(var_lp);
        const InspectorGroupsSummary gp0 = insp_lp->InspectGroups(f.Root());
        EXPECT_EQ(gp0.edit_scope.kind, InspectorEditScopeKind::InheritedNodeOverride);
        EXPECT_EQ(gp0.edit_scope.owning_instance_name, "LeftTool");
        EXPECT_EQ(gp0.edit_scope.source_scene_path, tool_path);

        // Explicit empty override on LeftTool/palm groups + custom semantic_label override.
        ASSERT_TRUE(insp_lp->ClearPersistentGroupsOnTargets());
        ASSERT_TRUE(insp_lp->SetSemanticLabelOnTargets("left_palm_custom"));
        EXPECT_TRUE(left_palm->GetPersistentGroups().empty());
        EXPECT_TRUE(insp_lp->InspectGroups(f.Root()).has_explicit_empty_override);
        Object::Delete(insp_lp);
    }

    // Sibling RightTool & RightTool/palm + on-disk shared_vacuum_tool.jscn MUST be 100% untouched!
    EXPECT_EQ(right_tool->GetPersistentGroups(), (std::vector<std::string>{"manipulator_tools"}));
    EXPECT_EQ(right_tool->GetSemanticLabel(), "end_effector");
    EXPECT_EQ(right_palm->GetPersistentGroups(), (std::vector<std::string>{"tool_palms"}));
    EXPECT_EQ(right_palm->GetSemanticLabel(), "palm_link");
    EXPECT_EQ(ReadWholeFile(tool_fs), original_tool_bytes);

    // 4. Save workstation.jscn and reload -> all overrides (including explicit empty groups) persist!
    const std::string ws_path = "res://workstation_s44c3.jscn";
    ASSERT_TRUE(f.editor->SaveEditedScene(ws_path));
    ASSERT_TRUE(f.editor->OpenSceneFromPath(ws_path));

    left_tool = Object::PointerCastTo<Robot3D>(f.Root()->GetNodeOrNull(NodePath("LeftTool")));
    right_tool = Object::PointerCastTo<Robot3D>(f.Root()->GetNodeOrNull(NodePath("RightTool")));
    left_palm = Object::PointerCastTo<Link3D>(left_tool->GetNodeOrNull(NodePath("palm")));
    right_palm = Object::PointerCastTo<Link3D>(right_tool->GetNodeOrNull(NodePath("palm")));
    ASSERT_NE(left_tool, nullptr);
    ASSERT_NE(right_tool, nullptr);
    ASSERT_NE(left_palm, nullptr);
    ASSERT_NE(right_palm, nullptr);

    EXPECT_EQ(left_tool->GetPersistentGroups(), (std::vector<std::string>{"left_arm_only"}));
    EXPECT_EQ(left_tool->GetSemanticLabel(), "left_ee_custom");
    EXPECT_TRUE(left_palm->GetPersistentGroups().empty());
    EXPECT_EQ(left_palm->GetSemanticLabel(), "left_palm_custom");
    EXPECT_EQ(right_tool->GetPersistentGroups(), (std::vector<std::string>{"manipulator_tools"}));
    EXPECT_EQ(right_tool->GetSemanticLabel(), "end_effector");

    // 5. Update source asset shared_vacuum_tool.jscn on disk and reload workstation:
    //    - RightTool (un-overridden) automatically inherits updated source groups & semantic_label!
    //    - LeftTool (overridden) preserves its local instance overrides!
    {
        Ref<Resource> res = ResourceLoader::Load(tool_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore);
        Ref<PackedScene> src_packed = dynamic_pointer_cast<PackedScene>(res);
        ASSERT_TRUE(src_packed.IsValid());
        Node* src_root = src_packed->Instantiate();
        ASSERT_NE(src_root, nullptr);
        src_root->SetSemanticLabel("end_effector_v2");
        ASSERT_TRUE(src_root->AddToGroup("tool_v2", true));
        Node* src_palm = src_root->GetNodeOrNull(NodePath("palm"));
        ASSERT_NE(src_palm, nullptr);
        ASSERT_TRUE(src_palm->AddToGroup("palm_v2", true));
        auto updated_packed = MakeRef<PackedScene>();
        ASSERT_TRUE(updated_packed->Pack(src_root));
        ASSERT_TRUE(ResourceSaver::Save(updated_packed, tool_path));
        Object::Delete(src_root);
        ResourceLoader::Load(tool_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace);
    }

    ASSERT_TRUE(f.editor->OpenSceneFromPath(ws_path));
    left_tool = Object::PointerCastTo<Robot3D>(f.Root()->GetNodeOrNull(NodePath("LeftTool")));
    right_tool = Object::PointerCastTo<Robot3D>(f.Root()->GetNodeOrNull(NodePath("RightTool")));
    left_palm = Object::PointerCastTo<Link3D>(left_tool->GetNodeOrNull(NodePath("palm")));
    right_palm = Object::PointerCastTo<Link3D>(right_tool->GetNodeOrNull(NodePath("palm")));

    // RightTool inherits updated source values automatically.
    EXPECT_EQ(right_tool->GetSemanticLabel(), "end_effector_v2");
    EXPECT_TRUE(right_tool->IsInPersistentGroup("manipulator_tools"));
    EXPECT_TRUE(right_tool->IsInPersistentGroup("tool_v2"));
    EXPECT_TRUE(right_palm->IsInPersistentGroup("palm_v2"));

    // LeftTool keeps its isolated overrides.
    EXPECT_EQ(left_tool->GetSemanticLabel(), "left_ee_custom");
    EXPECT_EQ(left_tool->GetPersistentGroups(), (std::vector<std::string>{"left_arm_only"}));
    EXPECT_TRUE(left_palm->GetPersistentGroups().empty());

    // 6. Revert LeftTool semantic_label & groups -> inherits v2 source values; Undo restores overrides!
    {
        Variant var_lt(left_tool);
        auto* insp_lt = Object::New<EditorInspector>(var_lt);
        ASSERT_TRUE(insp_lt->RevertSemanticLabelToSource());
        EXPECT_EQ(left_tool->GetSemanticLabel(), "end_effector_v2");
        ASSERT_TRUE(insp_lt->RevertGroupsToSource());
        EXPECT_TRUE(left_tool->IsInPersistentGroup("tool_v2"));
        ASSERT_TRUE(f.Context()->UndoSceneCommand());
        EXPECT_EQ(left_tool->GetPersistentGroups(), (std::vector<std::string>{"left_arm_only"}));
        ASSERT_TRUE(f.Context()->UndoSceneCommand());
        EXPECT_EQ(left_tool->GetSemanticLabel(), "left_ee_custom");
        Object::Delete(insp_lt);
    }

    // 7. Multi-selection semantic_label inspection & headless ImGui render (zero ID conflicts).
    {
        std::vector<Variant> both{Variant(left_tool), Variant(right_tool)};
        auto* insp_both = Object::New<EditorInspector>(std::move(both));
        const InspectorSemanticLabelSummary multi = insp_both->InspectSemanticLabel(f.Root());
        EXPECT_TRUE(multi.is_multi_target);
        EXPECT_TRUE(multi.is_mixed_value);
        EXPECT_EQ(multi.edit_scope.kind, InspectorEditScopeKind::MixedMultiSelection);

        ImGuiIO& io = ImGui::GetIO();
        const bool prev_conflict = io.ConfigDebugHighlightIdConflicts;
        io.ConfigDebugHighlightIdConflicts = true;
        io.DisplaySize = ImVec2(1280.0f, 720.0f);
        io.DeltaTime = 1.0f / 60.0f;
        if (!io.Fonts->IsBuilt()) {
            unsigned char* pixels = nullptr;
            int w = 0, h = 0;
            io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
        }

        f.editor->SetSelectedNodes({left_tool, right_tool}, left_tool);
        auto* inspector_panel = Object::New<InspectorPanel>();
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({10.0f, 10.0f}, ImGuiCond_Always);
        ImGui::SetNextWindowSize({380.0f, 640.0f}, ImGuiCond_Always);
        if (ImGui::Begin("InspectorS44c3")) {
            inspector_panel->OnImGuiContent();
            if (auto* ei = inspector_panel->GetEditorInspector()) {
                ei->OnImGuiContent();
            }
        }
        ImGui::End();
        ImGui::Render();

        io.ConfigDebugHighlightIdConflicts = prev_conflict;
        Object::Delete(inspector_panel);
        Object::Delete(insp_both);
    }
}

TEST(TestEditorModularAssetAuthoring, S44c_4_FindSceneReferencesForwardReverseTransitiveMissingAndCycles) {
    ModularAuthoringFixture f("gobot_s44c_4_find_references");
    ASSERT_NE(f.Root(), nullptr);
    std::error_code ec;
    std::filesystem::create_directories(f.temp_dir / "parts", ec);
    std::filesystem::create_directories(f.temp_dir / "tools", ec);
    std::filesystem::create_directories(f.temp_dir / "worlds", ec);
    std::filesystem::create_directories(f.temp_dir / "cycles", ec);

    // 1. Leaf part: res://parts/pad_module.jscn
    const std::string pad_path = "res://parts/pad_module.jscn";
    {
        auto* pad = Object::New<AttachmentPad3D>();
        pad->SetName("PadModule");
        pad->SetStableId("pad_module");
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(pad));
        ASSERT_TRUE(ResourceSaver::Save(packed, pad_path));
        Object::Delete(pad);
    }

    // 2. Mid-level tool: res://tools/dual_pad_tool.jscn instantiating pad_module twice (PadA, PadB)
    const std::string tool_path = "res://tools/dual_pad_tool.jscn";
    {
        Ref<PackedScene> pad_packed = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(pad_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(pad_packed.IsValid());

        auto* tool = Object::New<Robot3D>();
        tool->SetName("DualPadTool");
        auto* palm = Object::New<Link3D>();
        palm->SetName("palm");
        palm->SetMass(static_cast<RealType>(0.5));
        palm->SetInertiaDiagonal(Vector3(0.002, 0.002, 0.002));
        tool->AddChild(palm);

        auto* pad_a = pad_packed->Instantiate();
        pad_a->SetName("PadA");
        pad_a->SetSceneInstance(pad_packed);
        pad_a->SetPropertyOverride(NodePath("."), "stable_id", Variant(std::string("pad_a")));
        palm->AddChild(pad_a);

        auto* pad_b = pad_packed->Instantiate();
        pad_b->SetName("PadB");
        pad_b->SetSceneInstance(pad_packed);
        pad_b->SetPropertyOverride(NodePath("."), "stable_id", Variant(std::string("pad_b")));
        palm->AddChild(pad_b);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(tool));
        ASSERT_TRUE(ResourceSaver::Save(packed, tool_path));
        Object::Delete(tool);
    }

    // 3. Top-level workstations: cell_alpha.jscn (2x tool) & cell_beta.jscn (1x tool)
    const std::string cell_alpha = "res://worlds/cell_alpha.jscn";
    const std::string cell_beta = "res://worlds/cell_beta.jscn";
    {
        Ref<PackedScene> tool_packed = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(tool_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(tool_packed.IsValid());

        auto save_cell = [&](const std::string& path, const std::vector<std::string>& tool_names) {
            auto* root = Object::New<Node3D>();
            root->SetName("Cell");
            for (const std::string& name : tool_names) {
                Node* inst = tool_packed->Instantiate();
                inst->SetName(name);
                inst->SetSceneInstance(tool_packed);
                root->AddChild(inst);
            }
            auto packed = MakeRef<PackedScene>();
            ASSERT_TRUE(packed->Pack(root));
            ASSERT_TRUE(ResourceSaver::Save(packed, path));
            Object::Delete(root);
        };
        save_cell(cell_alpha, {"LeftTool", "RightTool"});
        save_cell(cell_beta, {"SingleTool"});
    }

    // 4. Broken scene referencing a missing .jscn file on disk.
    const std::string missing_part = "res://parts/deleted_sensor.jscn";
    const std::string broken_cell = "res://worlds/broken_cell.jscn";
    {
        std::ofstream out(f.temp_dir / "worlds/broken_cell.jscn", std::ios::binary);
        out << R"JSON({
  "__VERSION__": 1,
  "__META_TYPE__": "SCENE",
  "__TYPE__": "PackedScene",
  "__EXT_RESOURCES__": [
    {"__ID__": "ext_missing", "__TYPE__": "PackedScene", "__PATH__": "res://parts/deleted_sensor.jscn"}
  ],
  "__NODES__": [
    {"type": "Node3D", "name": "BrokenCell", "parent": -1, "properties": {}},
    {"type": "Node3D", "name": "MissingSensor", "parent": 0, "instance": "ExtResource(ext_missing)"}
  ]
})JSON";
    }

    // 5. Mutual cyclic scene pair (cycle_a.jscn <-> cycle_b.jscn) on disk.
    const std::string cycle_a = "res://cycles/cycle_a.jscn";
    const std::string cycle_b = "res://cycles/cycle_b.jscn";
    {
        std::ofstream out_a(f.temp_dir / "cycles/cycle_a.jscn", std::ios::binary);
        out_a << R"JSON({
  "__VERSION__": 1,
  "__META_TYPE__": "SCENE",
  "__TYPE__": "PackedScene",
  "__EXT_RESOURCES__": [
    {"__ID__": "ext_b", "__TYPE__": "PackedScene", "__PATH__": "res://cycles/cycle_b.jscn"}
  ],
  "__NODES__": [
    {"type": "Node3D", "name": "CycleA", "parent": -1, "properties": {}},
    {"type": "Node3D", "name": "RefB", "parent": 0, "instance": "ExtResource(ext_b)"}
  ]
})JSON";
        std::ofstream out_b(f.temp_dir / "cycles/cycle_b.jscn", std::ios::binary);
        out_b << R"JSON({
  "__VERSION__": 1,
  "__META_TYPE__": "SCENE",
  "__TYPE__": "PackedScene",
  "__EXT_RESOURCES__": [
    {"__ID__": "ext_a", "__TYPE__": "PackedScene", "__PATH__": "res://cycles/cycle_a.jscn"}
  ],
  "__NODES__": [
    {"type": "Node3D", "name": "CycleB", "parent": -1, "properties": {}},
    {"type": "Node3D", "name": "RefA", "parent": 0, "instance": "ExtResource(ext_a)"}
  ]
})JSON";
    }

    // Verify leaf part reverse references: 2 direct (PadA, PadB in dual_pad_tool) + transitive (cell_alpha, cell_beta).
    {
        const SceneReferencesReport rep = SceneAuthoring::FindSceneReferences(pad_path);
        EXPECT_TRUE(rep.target_exists);
        EXPECT_GE(rep.scanned_scene_count, 7u);
        EXPECT_TRUE(rep.forward_direct.empty());
        EXPECT_TRUE(rep.forward_transitive.empty());
        ASSERT_EQ(rep.reverse_direct.size(), 2u);
        EXPECT_EQ(rep.reverse_direct[0].referrer_scene_path, tool_path);
        EXPECT_EQ(rep.reverse_direct[0].node_path, "/DualPadTool/palm/PadA");
        EXPECT_EQ(rep.reverse_direct[0].node_stable_id, "pad_a");
        EXPECT_EQ(rep.reverse_direct[1].node_path, "/DualPadTool/palm/PadB");
        EXPECT_EQ(rep.reverse_direct[1].node_stable_id, "pad_b");

        EXPECT_EQ(rep.reverse_transitive.size(), 3u); // LeftTool, RightTool in cell_alpha + SingleTool in cell_beta
        bool saw_alpha = false;
        bool saw_beta = false;
        for (const auto& t : rep.reverse_transitive) {
            EXPECT_FALSE(t.is_direct);
            ASSERT_EQ(t.dependency_chain.size(), 3u);
            EXPECT_EQ(t.dependency_chain[1], tool_path);
            EXPECT_EQ(t.dependency_chain[2], pad_path);
            if (t.referrer_scene_path == cell_alpha) saw_alpha = true;
            if (t.referrer_scene_path == cell_beta) saw_beta = true;
        }
        EXPECT_TRUE(saw_alpha);
        EXPECT_TRUE(saw_beta);
        EXPECT_TRUE(rep.issues.empty());
    }

    // Verify top-level cell_alpha forward dependencies: 2 direct (dual_pad_tool) + 2 transitive (pad_module).
    {
        const SceneReferencesReport rep = SceneAuthoring::FindSceneReferences(cell_alpha);
        EXPECT_TRUE(rep.target_exists);
        ASSERT_EQ(rep.forward_direct.size(), 2u);
        EXPECT_EQ(rep.forward_direct[0].target_scene_path, tool_path);
        EXPECT_EQ(rep.forward_direct[0].node_path, "/Cell/LeftTool");
        EXPECT_EQ(rep.forward_direct[1].node_path, "/Cell/RightTool");
        ASSERT_EQ(rep.forward_transitive.size(), 2u);
        EXPECT_EQ(rep.forward_transitive[0].target_scene_path, pad_path);
        EXPECT_EQ(rep.forward_transitive[0].dependency_chain,
                  (std::vector<std::string>{cell_alpha, tool_path, pad_path}));
        EXPECT_TRUE(rep.reverse_direct.empty());
        EXPECT_TRUE(rep.issues.empty());
    }

    // Verify missing reference diagnostics from both broken_cell and the missing target itself!
    {
        const SceneReferencesReport broken_rep = SceneAuthoring::FindSceneReferences(broken_cell);
        ASSERT_EQ(broken_rep.forward_direct.size(), 1u);
        EXPECT_TRUE(broken_rep.forward_direct[0].target_missing);
        EXPECT_EQ(broken_rep.forward_direct[0].target_scene_path, missing_part);
        EXPECT_EQ(broken_rep.forward_direct[0].node_path, "/BrokenCell/MissingSensor");
        ASSERT_EQ(broken_rep.issues.size(), 1u);
        EXPECT_EQ(broken_rep.issues[0].kind, SceneReferenceIssueKind::MissingReferencedScene);
        EXPECT_EQ(broken_rep.issues[0].node_path, "/BrokenCell/MissingSensor");

        const SceneReferencesReport missing_rep = SceneAuthoring::FindSceneReferences(missing_part);
        EXPECT_FALSE(missing_rep.target_exists);
        ASSERT_EQ(missing_rep.reverse_direct.size(), 1u);
        EXPECT_EQ(missing_rep.reverse_direct[0].referrer_scene_path, broken_cell);
        EXPECT_EQ(missing_rep.reverse_direct[0].node_path, "/BrokenCell/MissingSensor");
        ASSERT_EQ(missing_rep.issues.size(), 1u);
        EXPECT_EQ(missing_rep.issues[0].kind, SceneReferenceIssueKind::MissingReferencedScene);
    }

    // Verify cycle detection terminates cleanly and reports CyclicSceneReference.
    {
        const SceneReferencesReport cyc_rep = SceneAuthoring::FindSceneReferences(cycle_a);
        ASSERT_EQ(cyc_rep.forward_direct.size(), 1u);
        EXPECT_EQ(cyc_rep.forward_direct[0].node_path, "/CycleA/RefB");
        const bool has_cycle_issue = std::any_of(
                cyc_rep.issues.begin(),
                cyc_rep.issues.end(),
                [](const SceneReferenceIssue& i) {
                    return i.kind == SceneReferenceIssueKind::CyclicSceneReference &&
                           i.node_path == "/CycleB/RefA";
                });
        EXPECT_TRUE(has_cycle_issue);
    }

    // Verify project-wide diagnostics scan catches both missing reference and cyclic pair.
    {
        const std::vector<SceneReferenceIssue> all_issues = SceneAuthoring::ScanProjectSceneReferenceIssues();
        const bool has_missing = std::any_of(all_issues.begin(), all_issues.end(), [](const auto& i) {
            return i.kind == SceneReferenceIssueKind::MissingReferencedScene;
        });
        const bool has_cycle = std::any_of(all_issues.begin(), all_issues.end(), [](const auto& i) {
            return i.kind == SceneReferenceIssueKind::CyclicSceneReference;
        });
        EXPECT_TRUE(has_missing);
        EXPECT_TRUE(has_cycle);
    }

    // Verify Editor::RequestShowSceneReferences + DrawSceneReferencesDialog headless ImGui render (zero ID conflicts).
    {
        ImGuiIO& io = ImGui::GetIO();
        const bool prev_conflict = io.ConfigDebugHighlightIdConflicts;
        io.ConfigDebugHighlightIdConflicts = true;
        io.DisplaySize = ImVec2(1280.0f, 720.0f);
        io.DeltaTime = 1.0f / 60.0f;
        if (!io.Fonts->IsBuilt()) {
            unsigned char* pixels = nullptr;
            int w = 0, h = 0;
            io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
        }

        f.editor->RequestShowSceneReferences(pad_path);
        EXPECT_TRUE(f.editor->IsSceneReferencesDialogOpen());
        EXPECT_EQ(f.editor->GetLastSceneReferencesReport().reverse_direct.size(), 2u);

        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0.0f, 0.0f}, ImGuiCond_Always);
        ImGui::SetNextWindowSize({1280.0f, 720.0f}, ImGuiCond_Always);
        if (ImGui::Begin("EditorHostS44c4")) {
            f.editor->OnImGuiContent();
        }
        ImGui::End();
        ImGui::Render();

        io.ConfigDebugHighlightIdConflicts = prev_conflict;
    }
}
