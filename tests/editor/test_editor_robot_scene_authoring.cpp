/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "editor_test_helpers.hpp"

#include <gobot/editor/scene_authoring.hpp>
#include <gobot/scene/collision_shape_3d.hpp>
#include <gobot/scene/rigid_body_3d.hpp>

namespace {

using namespace gobot;

void AddBoxVisualAndCollision(Node3D* parent,
                              const std::string& prefix,
                              const Vector3& size,
                              const Vector3& local_pos = Vector3::Zero(),
                              const Color& color = Color(0.55f, 0.62f, 0.72f, 1.0f)) {
    auto* visual = Object::New<MeshInstance3D>();
    visual->SetName(prefix + "_visual");
    auto mesh = MakeRef<BoxMesh>();
    mesh->SetSize(size);
    visual->SetMesh(mesh);
    visual->SetSurfaceColor(color);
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

bool SaveNodeAsJscn(Node* root, const std::string& res_path) {
    auto packed = MakeRef<PackedScene>();
    if (!packed->Pack(root)) {
        Object::Delete(root);
        return false;
    }
    const bool ok = ResourceSaver::Save(packed, res_path);
    Object::Delete(root);
    return ok;
}

struct AuthoringTestAssets {
    std::string bot_path{"res://assets/dual_arm_bot.jscn"};
    std::string gripper_path{"res://assets/parallel_gripper.jscn"};
    std::string clamp_path{"res://assets/rotary_clamp.jscn"};
    std::string bad_multi_root_path{"res://assets/bad_multi_root_tool.jscn"};
    std::string table_path{"res://assets/work_table.jscn"};
    std::string platform_path{"res://assets/drop_platform.jscn"};
    std::string box_path{"res://assets/cargo_box.jscn"};
};

AuthoringTestAssets CreateAuthoringTestAssets(const std::filesystem::path& project_dir) {
    std::error_code ec;
    std::filesystem::create_directories(project_dir / "assets", ec);

    AuthoringTestAssets assets;

    // 1. Dual-arm Robot3D with two terminal Fixed mount Joint3D nodes (left_tool_mount, right_tool_mount).
    {
        auto* bot = Object::New<Robot3D>();
        bot->SetName("DualArmBot");
        bot->SetMode(RobotMode::Assembly);

        auto* torso = Object::New<Link3D>();
        torso->SetName("torso");
        torso->SetMass(static_cast<RealType>(12.0));
        torso->SetInertiaDiagonal(Vector3(0.4, 0.4, 0.4));
        AddBoxVisualAndCollision(torso, "torso", Vector3(0.32, 0.32, 0.90), Vector3(0.0, 0.0, 0.45));

        // Put torso behind a 2-joint planar chain (base_x_joint -> base_y_joint -> torso) to exercise
        // multi-joint bodies and prove intermediate chain joints are NOT treated as mount sockets.
        auto* world_anchor = Object::New<Link3D>();
        world_anchor->SetName("world_anchor");
        world_anchor->SetRole(LinkRole::VirtualRoot);
        bot->AddChild(world_anchor);

        auto* base_x = Object::New<Joint3D>();
        base_x->SetName("base_x_joint");
        base_x->SetJointType(JointType::Prismatic);
        base_x->SetAxis(Vector3(1.0, 0.0, 0.0));
        base_x->SetLowerLimit(static_cast<RealType>(-2.0));
        base_x->SetUpperLimit(static_cast<RealType>(2.0));
        base_x->SetDriveStiffness(static_cast<RealType>(200.0));
        base_x->SetDriveDamping(static_cast<RealType>(20.0));
        world_anchor->AddChild(base_x);

        auto* base_y = Object::New<Joint3D>();
        base_y->SetName("base_y_joint");
        base_y->SetJointType(JointType::Prismatic);
        base_y->SetAxis(Vector3(0.0, 1.0, 0.0));
        base_y->SetLowerLimit(static_cast<RealType>(-2.0));
        base_y->SetUpperLimit(static_cast<RealType>(2.0));
        base_y->SetDriveStiffness(static_cast<RealType>(200.0));
        base_y->SetDriveDamping(static_cast<RealType>(20.0));
        base_y->SetChildLink("torso");
        base_x->AddChild(base_y);
        base_y->AddChild(torso);

        auto build_arm = [&](const std::string& side, RealType y_sign) {
            auto* shoulder = Object::New<Joint3D>();
            shoulder->SetName(side + "_shoulder");
            shoulder->SetJointType(JointType::Revolute);
            shoulder->SetAxis(Vector3(0.0, 1.0, 0.0));
            shoulder->SetPosition(Vector3(0.16, y_sign * 0.22, 0.80));
            shoulder->SetLowerLimit(static_cast<RealType>(-1.5));
            shoulder->SetUpperLimit(static_cast<RealType>(1.5));
            shoulder->SetDriveStiffness(static_cast<RealType>(80.0));
            shoulder->SetDriveDamping(static_cast<RealType>(8.0));
            shoulder->SetChildLink(side + "_arm");
            torso->AddChild(shoulder);

            auto* arm = Object::New<Link3D>();
            arm->SetName(side + "_arm");
            arm->SetMass(static_cast<RealType>(2.5));
            arm->SetInertiaDiagonal(Vector3(0.03, 0.03, 0.03));
            AddBoxVisualAndCollision(arm, side + "_arm", Vector3(0.36, 0.08, 0.08), Vector3(0.18, 0.0, 0.0));
            shoulder->AddChild(arm);

            auto* mount = Object::New<Joint3D>();
            mount->SetName(side + "_tool_mount");
            mount->SetJointType(JointType::Fixed);
            mount->SetPosition(Vector3(0.36, 0.0, 0.0));
            arm->AddChild(mount);
        };
        build_arm("left", static_cast<RealType>(1.0));
        build_arm("right", static_cast<RealType>(-1.0));

        EXPECT_TRUE(SaveNodeAsJscn(bot, assets.bot_path));
    }

    // 2. Parallel gripper Robot3D (single root Link3D 'palm', actuated prismatic jaw_joint).
    {
        auto* gripper = Object::New<Robot3D>();
        gripper->SetName("ParallelGripper");
        gripper->SetMode(RobotMode::Assembly);

        auto* palm = Object::New<Link3D>();
        palm->SetName("palm");
        palm->SetMass(static_cast<RealType>(0.6));
        palm->SetInertiaDiagonal(Vector3(0.004, 0.004, 0.004));
        AddBoxVisualAndCollision(palm, "palm", Vector3(0.08, 0.12, 0.06), Vector3(0.04, 0.0, 0.0),
                                 Color(0.28f, 0.56f, 0.85f, 1.0f));
        gripper->AddChild(palm);

        auto* jaw_joint = Object::New<Joint3D>();
        jaw_joint->SetName("jaw_joint");
        jaw_joint->SetJointType(JointType::Prismatic);
        jaw_joint->SetAxis(Vector3(0.0, 1.0, 0.0));
        jaw_joint->SetPosition(Vector3(0.08, 0.03, 0.0));
        jaw_joint->SetLowerLimit(static_cast<RealType>(-0.02));
        jaw_joint->SetUpperLimit(static_cast<RealType>(0.04));
        jaw_joint->SetDriveStiffness(static_cast<RealType>(50.0));
        jaw_joint->SetDriveDamping(static_cast<RealType>(5.0));
        jaw_joint->SetDamping(static_cast<RealType>(0.2));
        jaw_joint->SetChildLink("jaw_link");
        palm->AddChild(jaw_joint);

        auto* jaw_link = Object::New<Link3D>();
        jaw_link->SetName("jaw_link");
        jaw_link->SetMass(static_cast<RealType>(0.15));
        jaw_link->SetInertiaDiagonal(Vector3(0.001, 0.001, 0.001));
        AddBoxVisualAndCollision(jaw_link, "jaw", Vector3(0.08, 0.02, 0.04), Vector3(0.04, 0.0, 0.0));
        jaw_joint->AddChild(jaw_link);

        EXPECT_TRUE(SaveNodeAsJscn(gripper, assets.gripper_path));
    }

    // 3. Alternate tool Robot3D: rotary clamp (single root Link3D 'clamp_base', revolute finger_joint).
    {
        auto* clamp = Object::New<Robot3D>();
        clamp->SetName("RotaryClamp");
        clamp->SetMode(RobotMode::Assembly);

        auto* base = Object::New<Link3D>();
        base->SetName("clamp_base");
        base->SetMass(static_cast<RealType>(0.7));
        base->SetInertiaDiagonal(Vector3(0.005, 0.005, 0.005));
        AddBoxVisualAndCollision(base, "clamp_base", Vector3(0.10, 0.10, 0.08), Vector3(0.05, 0.0, 0.0),
                                 Color(0.86f, 0.52f, 0.24f, 1.0f));
        clamp->AddChild(base);

        auto* finger_joint = Object::New<Joint3D>();
        finger_joint->SetName("finger_joint");
        finger_joint->SetJointType(JointType::Revolute);
        finger_joint->SetAxis(Vector3(0.0, 0.0, 1.0));
        finger_joint->SetPosition(Vector3(0.10, 0.0, 0.0));
        finger_joint->SetLowerLimit(static_cast<RealType>(-0.8));
        finger_joint->SetUpperLimit(static_cast<RealType>(0.8));
        finger_joint->SetDriveStiffness(static_cast<RealType>(60.0));
        finger_joint->SetDriveDamping(static_cast<RealType>(4.0));
        finger_joint->SetArmature(static_cast<RealType>(0.05));
        finger_joint->SetChildLink("finger_link");
        base->AddChild(finger_joint);

        auto* finger_link = Object::New<Link3D>();
        finger_link->SetName("finger_link");
        finger_link->SetMass(static_cast<RealType>(0.2));
        finger_link->SetInertiaDiagonal(Vector3(0.002, 0.002, 0.002));
        AddBoxVisualAndCollision(finger_link, "finger", Vector3(0.09, 0.03, 0.03), Vector3(0.045, 0.0, 0.0));
        finger_joint->AddChild(finger_link);

        EXPECT_TRUE(SaveNodeAsJscn(clamp, assets.clamp_path));
    }

    // 4. Invalid multi-root Robot3D (two top-level Link3D roots -> invalid for Joint3D mounting).
    {
        auto* bad = Object::New<Robot3D>();
        bad->SetName("MultiRootTool");
        auto* link_a = Object::New<Link3D>();
        link_a->SetName("root_a");
        link_a->SetMass(static_cast<RealType>(0.5));
        link_a->SetInertiaDiagonal(Vector3(0.002, 0.002, 0.002));
        bad->AddChild(link_a);

        auto* link_b = Object::New<Link3D>();
        link_b->SetName("root_b");
        link_b->SetMass(static_cast<RealType>(0.5));
        link_b->SetInertiaDiagonal(Vector3(0.002, 0.002, 0.002));
        bad->AddChild(link_b);

        EXPECT_TRUE(SaveNodeAsJscn(bad, assets.bad_multi_root_path));
    }

    // 5. Work table (static Node3D with top surface at z = 0.75 m, bottom at z = 0.0 m).
    {
        auto* table = Object::New<Node3D>();
        table->SetName("WorkTable");
        AddBoxVisualAndCollision(table, "table_body", Vector3(0.80, 1.20, 0.75), Vector3(0.0, 0.0, 0.375),
                                 Color(0.62f, 0.48f, 0.34f, 1.0f));
        EXPECT_TRUE(SaveNodeAsJscn(table, assets.table_path));
    }

    // 6. Drop platform (static Node3D with top surface at z = 0.16 m, bottom at z = 0.0 m).
    {
        auto* platform = Object::New<Node3D>();
        platform->SetName("DropPlatform");
        AddBoxVisualAndCollision(platform, "platform_body", Vector3(0.80, 0.80, 0.16), Vector3(0.0, 0.0, 0.08),
                                 Color(0.45f, 0.55f, 0.42f, 1.0f));
        EXPECT_TRUE(SaveNodeAsJscn(platform, assets.platform_path));
    }

    // 7. Dynamic cargo box (RigidBody3D centered at origin, 0.24 m cube -> local_bounds_min.z = -0.12).
    {
        auto* box = Object::New<RigidBody3D>();
        box->SetName("CargoBox");
        box->SetMass(static_cast<RealType>(1.0));
        box->SetInertiaDiagonal(Vector3(0.01, 0.01, 0.01));
        AddBoxVisualAndCollision(box, "box", Vector3(0.24, 0.24, 0.24), Vector3::Zero(),
                                 Color(0.76f, 0.60f, 0.38f, 1.0f));
        EXPECT_TRUE(SaveNodeAsJscn(box, assets.box_path));
    }

    SceneAuthoring::InvalidateAssetCache();
    return assets;
}

struct AuthoringEditorFixture {
    std::filesystem::path temp_dir;
    ProjectSettings settings;
    SimulationServer simulation_server;
    RenderServer render_server;
    Ref<ResourceFormatLoaderScene> scene_loader;
    Ref<ResourceFormatSaverScene> scene_saver;
    SceneTree* tree{nullptr};
    Editor* editor{nullptr};
    Node* edited_parent{nullptr};
    AuthoringTestAssets assets;

    explicit AuthoringEditorFixture(const std::string& folder_name) {
        temp_dir = std::filesystem::temp_directory_path() / folder_name;
        std::error_code ec;
        std::filesystem::remove_all(temp_dir, ec);
        std::filesystem::create_directories(temp_dir, ec);
        EXPECT_FALSE(ec);
        EXPECT_TRUE(settings.SetProjectPath(temp_dir.string()));

        scene_loader = MakeRef<ResourceFormatLoaderScene>();
        scene_saver = MakeRef<ResourceFormatSaverScene>();
        ResourceLoader::AddResourceFormatLoader(scene_loader, true);
        ResourceSaver::AddResourceFormatSaver(scene_saver, true);

        assets = CreateAuthoringTestAssets(temp_dir);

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

    ~AuthoringEditorFixture() {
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
        std::filesystem::remove_all(temp_dir, ec);
    }

    Node3D* Root() const { return editor->GetEditedSceneRoot(); }
    EngineContext* Context() const { return editor->GetEngineContext(); }
};

Camera3D* CreateLookAtCamera(const Vector3& eye, const Vector3& target) {
    auto* cam = Object::New<Camera3D>();
    cam->SetAspect(static_cast<RealType>(16.0 / 9.0));
    cam->SetFovy(static_cast<RealType>(50.0));
    cam->SetNear(static_cast<RealType>(0.05));
    cam->SetFar(static_cast<RealType>(100.0));
    cam->SetViewMatrix(eye, target, Vector3(0.0, 0.0, 1.0));
    return cam;
}

} // namespace

TEST(TestEditorRobotSceneAuthoring, S24_1_ViewportAndSceneTreeDropValidationAndSurfacePlacement) {
    AuthoringEditorFixture f("gobot_s24_1_viewport_drop");
    ASSERT_NE(f.Root(), nullptr);
    ASSERT_NE(f.Context(), nullptr);

    // 1. Asset inspection & caching verifies type metadata, root links, local bounds, and preview meshes.
    const SceneAssetSummary gripper_info = SceneAuthoring::InspectSceneAsset(f.assets.gripper_path);
    ASSERT_TRUE(gripper_info.valid) << gripper_info.error_message;
    EXPECT_TRUE(gripper_info.root_is_robot3d);
    EXPECT_EQ(gripper_info.root_physical_link_count, 1u);
    EXPECT_EQ(gripper_info.single_root_link_name, "palm");
    EXPECT_FALSE(gripper_info.preview_meshes.empty());

    const SceneAssetSummary box_info = SceneAuthoring::InspectSceneAsset(f.assets.box_path);
    ASSERT_TRUE(box_info.valid);
    EXPECT_FALSE(box_info.root_is_robot3d);
    EXPECT_TRUE(box_info.has_local_bounds);
    EXPECT_NEAR(static_cast<double>(box_info.local_bounds_min.z()), -0.12, 1e-4);

    // Project scene discovery lists all saved .jscn files cleanly.
    const std::vector<std::string> project_scenes = SceneAuthoring::FindProjectSceneFiles();
    EXPECT_GE(project_scenes.size(), 7u);
    EXPECT_NE(std::find(project_scenes.begin(), project_scenes.end(), f.assets.bot_path), project_scenes.end());

    // 2. Viewport drop onto z = 0 ground plane places WorkTable flush on ground, and lifts centered CargoBox.
    Camera3D* cam = CreateLookAtCamera(Vector3(2.8, -2.6, 2.2), Vector3(0.8, 0.0, 0.0));
    f.Root()->AddChild(cam);
    EditorViewportRenderer renderer;
    const ImVec2 vp_pos{0.0f, 0.0f};
    const ImVec2 vp_size{1280.0f, 720.0f};

    ImVec2 ground_screen{};
    ASSERT_TRUE(EditorViewportRenderer::ProjectWorldPoint(cam, Vector3(0.8, 0.0, 0.0), vp_pos, vp_size, &ground_screen));

    const ViewportSceneDropResult table_drop = SceneAuthoring::ResolveViewportSceneDrop(
            f.assets.table_path, f.Root(), cam, vp_pos, vp_size, ground_screen, &renderer, "", false);
    ASSERT_TRUE(table_drop.validation.valid) << table_drop.validation.reason;
    EXPECT_FALSE(table_drop.snapped_to_mount_joint);
    EXPECT_NEAR(static_cast<double>(table_drop.placement_point.x()), 0.8, 1e-2);
    EXPECT_NEAR(static_cast<double>(table_drop.placement_point.y()), 0.0, 1e-2);
    EXPECT_NEAR(static_cast<double>(table_drop.placement_point.z()), 0.0, 1e-4);

    // Non-mutating ghost preview generates overlay meshes & coordinate axes without mutating SceneTree.
    const std::size_t children_before_preview = f.Root()->GetChildCount();
    std::vector<VisualMeshRenderItem> ghost_meshes;
    DebugPrimitivesData ghost_prims;
    SceneAuthoring::BuildDropPreviewOverlays(table_drop, &ghost_meshes, &ghost_prims);
    EXPECT_FALSE(ghost_meshes.empty());
    EXPECT_GE(ghost_prims.lines.size(), 3u);
    EXPECT_EQ(f.Root()->GetChildCount(), children_before_preview);

    // Commit table placement via atomic Editor transaction.
    std::string err;
    ASSERT_TRUE(f.editor->AddSceneToEditedSceneAtTransform(
            f.assets.table_path, f.Root(), table_drop.ghost_world_transform, /*apply_world_transform=*/true, &err))
            << err;
    auto* placed_table = Object::PointerCastTo<Node3D>(f.editor->GetSelected());
    ASSERT_NE(placed_table, nullptr);
    EXPECT_NEAR(static_cast<double>(placed_table->GetGlobalPosition().x()), 0.8, 1e-2);
    EXPECT_NEAR(static_cast<double>(placed_table->GetGlobalPosition().z()), 0.0, 1e-4);
    EXPECT_TRUE(placed_table->HasPropertyOverride(NodePath("."), "position"));

    // 3. Dropping CargoBox over the WorkTable's top surface (z = 0.75) snaps bottom flush on top -> center z = 0.87!
    ImVec2 tabletop_screen{};
    ASSERT_TRUE(EditorViewportRenderer::ProjectWorldPoint(
            cam, Vector3(0.8, 0.0, 0.75), vp_pos, vp_size, &tabletop_screen));
    const ViewportSceneDropResult box_drop = SceneAuthoring::ResolveViewportSceneDrop(
            f.assets.box_path, f.Root(), cam, vp_pos, vp_size, tabletop_screen, &renderer, "", false);
    ASSERT_TRUE(box_drop.validation.valid) << box_drop.validation.reason;
    EXPECT_TRUE(box_drop.hit_surface);
    EXPECT_NEAR(static_cast<double>(box_drop.placement_point.z()), 0.75 + 0.12, 2e-2);

    ASSERT_TRUE(f.editor->AddSceneToEditedSceneAtTransform(
            f.assets.box_path, f.Root(), box_drop.ghost_world_transform, /*apply_world_transform=*/true, &err))
            << err;
    auto* placed_box = Object::PointerCastTo<Node3D>(f.editor->GetSelected());
    ASSERT_NE(placed_box, nullptr);
    const std::string box_name = placed_box->GetName();
    EXPECT_NEAR(static_cast<double>(placed_box->GetGlobalPosition().z()), 0.87, 2e-2);

    // 4. Single Undo removes the dropped box atomically (both Add + SetTransform), Redo restores exact position.
    ASSERT_TRUE(f.Context()->UndoSceneCommand());
    EXPECT_EQ(f.Root()->GetNodeOrNull(NodePath(box_name)), nullptr);
    ASSERT_TRUE(f.Context()->RedoSceneCommand());
    auto* redone_box = Object::PointerCastTo<Node3D>(f.Root()->GetNodeOrNull(NodePath(box_name)));
    ASSERT_NE(redone_box, nullptr);
    EXPECT_NEAR(static_cast<double>(redone_box->GetGlobalPosition().z()), 0.87, 2e-2);
}

TEST(TestEditorRobotSceneAuthoring, S24_2_Joint3DAutoMountViewportSnapAndGuardDiagnostics) {
    AuthoringEditorFixture f("gobot_s24_2_joint_mount");
    ASSERT_NE(f.Root(), nullptr);

    std::string err;
    ASSERT_TRUE(f.editor->AddSceneToEditedScene(f.assets.bot_path, f.Root(), &err)) << err;
    auto* bot = Object::PointerCastTo<Robot3D>(f.editor->GetSelected());
    ASSERT_NE(bot, nullptr);

    auto* left_mount = Object::PointerCastTo<Joint3D>(
            bot->GetNodeOrNull(NodePath("world_anchor/base_x_joint/base_y_joint/torso/left_shoulder/left_arm/left_tool_mount")));
    auto* right_mount = Object::PointerCastTo<Joint3D>(
            bot->GetNodeOrNull(NodePath("world_anchor/base_x_joint/base_y_joint/torso/right_shoulder/right_arm/right_tool_mount")));
    auto* left_shoulder = Object::PointerCastTo<Joint3D>(
            bot->GetNodeOrNull(NodePath("world_anchor/base_x_joint/base_y_joint/torso/left_shoulder")));
    auto* base_x_joint = Object::PointerCastTo<Joint3D>(
            bot->GetNodeOrNull(NodePath("world_anchor/base_x_joint")));
    ASSERT_NE(left_mount, nullptr);
    ASSERT_NE(right_mount, nullptr);
    ASSERT_NE(left_shoulder, nullptr);
    ASSERT_NE(base_x_joint, nullptr);

    // 1. CollectMountJointCandidates identifies only terminal flange Joint3D nodes
    // (excluding both internal arm joints AND intermediate multi-joint chain joints like base_x_joint!).
    const std::vector<SceneMountCandidate> candidates = SceneAuthoring::CollectMountJointCandidates(f.Root());
    ASSERT_EQ(candidates.size(), 2u);
    for (const auto& c : candidates) {
        EXPECT_NE(c.joint_name, "base_x_joint");
        EXPECT_NE(c.joint_name, "base_y_joint");
    }

    // Direct drop onto intermediate multi-joint chain joint (base_x_joint) must be explicitly rejected.
    const SceneDropValidation chain_drop = SceneAuthoring::InspectSceneResourceDrop(
            f.assets.gripper_path, base_x_joint, f.Root(), "", false);
    EXPECT_FALSE(chain_drop.valid);
    EXPECT_NE(chain_drop.reason.find("multi-joint chain"), std::string::npos) << chain_drop.reason;

    // 2. Dragging parallel_gripper.jscn near left_tool_mount in the 3D Viewport snaps & validates as MountRobotOnJoint.
    Camera3D* cam = CreateLookAtCamera(Vector3(2.0, 0.0, 1.4), left_mount->GetGlobalPosition());
    f.Root()->AddChild(cam);
    EditorViewportRenderer renderer;
    const ImVec2 vp_pos{0.0f, 0.0f};
    const ImVec2 vp_size{1280.0f, 720.0f};

    ImVec2 left_mount_screen{};
    ASSERT_TRUE(EditorViewportRenderer::ProjectWorldPoint(
            cam, left_mount->GetGlobalPosition(), vp_pos, vp_size, &left_mount_screen));
    const ImVec2 near_mount{left_mount_screen.x + 6.0f, left_mount_screen.y - 4.0f};

    const ViewportSceneDropResult mount_drop = SceneAuthoring::ResolveViewportSceneDrop(
            f.assets.gripper_path, f.Root(), cam, vp_pos, vp_size, near_mount, &renderer, "", false);
    ASSERT_TRUE(mount_drop.snapped_to_mount_joint);
    ASSERT_TRUE(mount_drop.validation.valid) << mount_drop.validation.reason;
    EXPECT_EQ(mount_drop.validation.action_kind, SceneDropActionKind::MountRobotOnJoint);
    EXPECT_EQ(mount_drop.validation.target_parent_id, left_mount->GetInstanceId());

    ASSERT_TRUE(f.editor->AddSceneToEditedScene(f.assets.gripper_path, left_mount, &err)) << err;
    auto* left_tool = Object::PointerCastTo<Robot3D>(f.editor->GetSelected());
    ASSERT_NE(left_tool, nullptr);
    EXPECT_EQ(left_tool->GetParent(), left_mount);
    EXPECT_TRUE(left_tool->IsMountedSubRobot());
    EXPECT_EQ(Robot3D::FindOwningRobot(left_tool), bot);
    EXPECT_TRUE(Node::IsLocalChildInsideSceneInstance(left_tool, f.Root()));

    // 3. Guard: dropping a second Robot3D onto occupied left_tool_mount is rejected with clear reason.
    const SceneDropValidation dup_drop = SceneAuthoring::InspectSceneResourceDrop(
            f.assets.clamp_path, left_mount, f.Root(), "", false);
    EXPECT_FALSE(dup_drop.valid);
    EXPECT_NE(dup_drop.reason.find("already mounts"), std::string::npos) << dup_drop.reason;
    EXPECT_FALSE(f.editor->AddSceneToEditedScene(f.assets.clamp_path, left_mount, &err));

    // 4. Guard: dropping a tool onto an internal joint driving a Link3D is rejected.
    const SceneDropValidation internal_drop = SceneAuthoring::InspectSceneResourceDrop(
            f.assets.gripper_path, left_shoulder, f.Root(), "", false);
    EXPECT_FALSE(internal_drop.valid);
    EXPECT_NE(internal_drop.reason.find("Link3D"), std::string::npos) << internal_drop.reason;

    // 5. Guard: dropping a multi-root Robot3D onto right_tool_mount is rejected.
    const SceneDropValidation multi_root_drop = SceneAuthoring::InspectSceneResourceDrop(
            f.assets.bad_multi_root_path, right_mount, f.Root(), "", false);
    EXPECT_FALSE(multi_root_drop.valid);
    EXPECT_NE(multi_root_drop.reason.find("exactly one root Link3D"), std::string::npos) << multi_root_drop.reason;

    // 6. Guard: Motion-mode lock rejects articulated tool mount with exact mode error.
    bot->SetMode(RobotMode::Motion);
    left_shoulder->SetJointPosition(static_cast<RealType>(0.25));
    const SceneDropValidation motion_drop = SceneAuthoring::InspectSceneResourceDrop(
            f.assets.gripper_path, right_mount, f.Root(), "", false);
    EXPECT_FALSE(motion_drop.valid);
    EXPECT_NE(motion_drop.reason.find("Motion mode"), std::string::npos) << motion_drop.reason;
    left_shoulder->SetJointPosition(static_cast<RealType>(0.0));
    bot->SetMode(RobotMode::Assembly);

    // 7. Mount on right_tool_mount with stale authored child_link auto-updates child_link in ONE atomic Undo step.
    ASSERT_TRUE(f.Context()->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            right_mount->GetInstanceId(), "child_link", Variant(std::string("stale_old_root")))));
    ASSERT_TRUE(f.editor->AddSceneToEditedScene(f.assets.clamp_path, right_mount, &err)) << err;
    EXPECT_EQ(right_mount->GetChildLink(), "clamp_base");
    ASSERT_TRUE(f.Context()->UndoSceneCommand());
    EXPECT_EQ(right_mount->GetChildLink(), "stale_old_root");
    EXPECT_EQ(right_mount->GetChildCount(), 0u);

    // 8. Guard: cyclic dependency check rejects dropping the current workstation into itself.
    ASSERT_TRUE(f.editor->SaveEditedScene("res://workstation_cycle_test.jscn"));
    const SceneDropValidation cycle_drop = SceneAuthoring::InspectSceneResourceDrop(
            "res://workstation_cycle_test.jscn", f.Root(), f.Root(), "res://workstation_cycle_test.jscn", false);
    EXPECT_FALSE(cycle_drop.valid);
    EXPECT_NE(cycle_drop.reason.find("Cyclic"), std::string::npos) << cycle_drop.reason;
}

TEST(TestEditorRobotSceneAuthoring, S24_3_ReplaceSceneInstanceToolSwapOverridesAndAtomicUndoRedo) {
    AuthoringEditorFixture f("gobot_s24_3_replace_instance");
    ASSERT_NE(f.Root(), nullptr);

    std::string err;
    ASSERT_TRUE(f.editor->AddSceneToEditedScene(f.assets.bot_path, f.Root(), &err)) << err;
    auto* bot = Object::PointerCastTo<Robot3D>(f.editor->GetSelected());
    ASSERT_NE(bot, nullptr);
    auto* left_mount = Object::PointerCastTo<Joint3D>(
            bot->GetNodeOrNull(NodePath("world_anchor/base_x_joint/base_y_joint/torso/left_shoulder/left_arm/left_tool_mount")));
    auto* right_mount = Object::PointerCastTo<Joint3D>(
            bot->GetNodeOrNull(NodePath("world_anchor/base_x_joint/base_y_joint/torso/right_shoulder/right_arm/right_tool_mount")));
    ASSERT_NE(left_mount, nullptr);
    ASSERT_NE(right_mount, nullptr);

    // Mount parallel_gripper on both arms.
    ASSERT_TRUE(f.editor->AddSceneToEditedScene(f.assets.gripper_path, left_mount, &err)) << err;
    auto* left_tool = Object::PointerCastTo<Robot3D>(f.editor->GetSelected());
    ASSERT_TRUE(f.editor->AddSceneToEditedScene(f.assets.gripper_path, right_mount, &err)) << err;
    auto* right_tool = Object::PointerCastTo<Robot3D>(f.editor->GetSelected());
    ASSERT_NE(left_tool, nullptr);
    ASSERT_NE(right_tool, nullptr);

    // Author root transform override + gripper-specific kp override on left tool, and distinct kp on right tool.
    ASSERT_TRUE(f.Context()->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            left_tool->GetInstanceId(), "position", Variant(Vector3(0.02, 0.0, 0.0)))));
    auto* left_jaw = left_tool->GetNodeOrNull(NodePath("palm/jaw_joint"));
    auto* right_jaw = right_tool->GetNodeOrNull(NodePath("palm/jaw_joint"));
    ASSERT_NE(left_jaw, nullptr);
    ASSERT_NE(right_jaw, nullptr);
    ASSERT_TRUE(f.Context()->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            left_jaw->GetInstanceId(), "drive_stiffness", Variant(static_cast<RealType>(123.0)))));
    ASSERT_TRUE(f.Context()->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            right_jaw->GetInstanceId(), "drive_stiffness", Variant(static_cast<RealType>(77.0)))));

    // Preview replacement on left tool: root position is compatible, jaw_joint:kp is explicitly incompatible.
    const ReplaceSceneInstancePreview preview = SceneAuthoring::InspectReplaceSceneInstance(
            left_tool, f.assets.clamp_path, f.Root(), "", false);
    ASSERT_TRUE(preview.valid) << preview.reason;
    EXPECT_TRUE(preview.is_joint_mount_replacement);
    EXPECT_EQ(preview.compatible_override_count, 1u);
    ASSERT_EQ(preview.incompatible_overrides.size(), 1u);
    EXPECT_EQ(preview.incompatible_overrides.front(), "palm/jaw_joint:drive_stiffness");

    // Execute replacement on left tool (also give left_mount explicit child_link 'palm' to test atomic update).
    ASSERT_TRUE(f.Context()->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            left_mount->GetInstanceId(), "child_link", Variant(std::string("palm")))));
    const ObjectID old_left_id = left_tool->GetInstanceId();
    ReplaceSceneInstanceReport report;
    ASSERT_TRUE(f.editor->ReplaceSceneInstance(left_tool, f.assets.clamp_path, &report, &err)) << err;
    EXPECT_EQ(report.old_node_id, old_left_id);
    EXPECT_EQ(report.preserved_override_count, 1u);
    ASSERT_EQ(report.dropped_incompatible_overrides.size(), 1u);
    EXPECT_EQ(report.dropped_incompatible_overrides.front(), "palm/jaw_joint:drive_stiffness");
    EXPECT_EQ(left_mount->GetChildLink(), "clamp_base");

    auto* new_left = Object::PointerCastTo<Robot3D>(ObjectDB::GetInstance(report.new_node_id));
    ASSERT_NE(new_left, nullptr);
    EXPECT_EQ(new_left->GetParent(), left_mount);
    EXPECT_EQ(left_mount->GetChildCount(), 1u);
    EXPECT_NEAR(static_cast<double>(new_left->GetPosition().x()), 0.02, 1e-5);
    EXPECT_NE(new_left->GetNodeOrNull(NodePath("clamp_base/finger_joint")), nullptr);

    // Opposite right arm tool and its overrides are 100% untouched.
    EXPECT_EQ(right_tool->GetParent(), right_mount);
    EXPECT_NEAR(static_cast<double>(Object::PointerCastTo<Joint3D>(right_jaw)->GetDriveStiffness()), 77.0, 1e-5);

    // Scene compiles cleanly with 0 errors and 0 warnings after replacement.
    const SceneAssemblyReport after_swap = SceneAuthoring::ValidateSceneAssembly(f.Root());
    EXPECT_TRUE(after_swap.compile_ok);
    EXPECT_EQ(after_swap.error_count, 0u);
    EXPECT_EQ(after_swap.warning_count, 0u);

    // Single Undo restores original parallel_gripper (exact ObjectID + jaw_joint:kp override + mount child_link).
    ASSERT_TRUE(f.Context()->UndoSceneCommand());
    EXPECT_EQ(left_mount->GetChildCount(), 1u);
    EXPECT_EQ(left_mount->GetChild(0)->GetInstanceId(), old_left_id);
    EXPECT_EQ(left_mount->GetChildLink(), "palm");
    EXPECT_NEAR(static_cast<double>(Object::PointerCastTo<Joint3D>(left_jaw)->GetDriveStiffness()), 123.0, 1e-5);

    // Redo re-applies rotary_clamp cleanly.
    ASSERT_TRUE(f.Context()->RedoSceneCommand());
    EXPECT_EQ(left_mount->GetChildCount(), 1u);
    EXPECT_EQ(left_mount->GetChild(0)->GetInstanceId(), report.new_node_id);
    EXPECT_EQ(left_mount->GetChildLink(), "clamp_base");
}

TEST(TestEditorRobotSceneAuthoring, S24_4_InstanceOverridesDisplaySingleRevertAndRevertAllUndoRedo) {
    AuthoringEditorFixture f("gobot_s24_4_instance_overrides");
    ASSERT_NE(f.Root(), nullptr);

    std::string err;
    ASSERT_TRUE(f.editor->AddSceneToEditedScene(f.assets.bot_path, f.Root(), &err)) << err;
    auto* bot = Object::PointerCastTo<Robot3D>(f.editor->GetSelected());
    auto* left_mount = Object::PointerCastTo<Joint3D>(
            bot->GetNodeOrNull(NodePath("world_anchor/base_x_joint/base_y_joint/torso/left_shoulder/left_arm/left_tool_mount")));
    ASSERT_NE(left_mount, nullptr);

    ASSERT_TRUE(f.editor->AddSceneToEditedScene(f.assets.gripper_path, left_mount, &err)) << err;
    auto* gripper = Object::PointerCastTo<Robot3D>(f.editor->GetSelected());
    auto* jaw = Object::PointerCastTo<Joint3D>(gripper->GetNodeOrNull(NodePath("palm/jaw_joint")));
    ASSERT_NE(gripper, nullptr);
    ASSERT_NE(jaw, nullptr);

    // Author 3 overrides: root position + jaw kp + jaw damping.
    ASSERT_TRUE(f.Context()->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            gripper->GetInstanceId(), "position", Variant(Vector3(0.03, -0.01, 0.0)))));
    ASSERT_TRUE(f.Context()->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            jaw->GetInstanceId(), "drive_stiffness", Variant(static_cast<RealType>(140.0)))));
    ASSERT_TRUE(f.Context()->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            jaw->GetInstanceId(), "damping", Variant(static_cast<RealType>(1.5)))));

    // Inspect active overrides on root (all 3) vs descendant jaw_joint (2).
    const auto root_overrides = EditorInspector::CollectActiveOverrides(gripper, f.Root());
    EXPECT_EQ(root_overrides.size(), 3u);
    const auto jaw_overrides = EditorInspector::CollectActiveOverrides(jaw, f.Root());
    EXPECT_EQ(jaw_overrides.size(), 2u);

    // Single-property revert on jaw_joint:kp leaves 2 overrides; Undo restores it to 3.
    ASSERT_TRUE(EditorInspector::DeleteOverrideWarning(gripper, NodePath("palm/jaw_joint"), "drive_stiffness", f.Context()));
    EXPECT_EQ(EditorInspector::CollectActiveOverrides(gripper, f.Root()).size(), 2u);
    EXPECT_NEAR(static_cast<double>(jaw->GetDriveStiffness()), 50.0, 1e-5);
    ASSERT_TRUE(f.Context()->UndoSceneCommand());
    EXPECT_EQ(EditorInspector::CollectActiveOverrides(gripper, f.Root()).size(), 3u);
    EXPECT_NEAR(static_cast<double>(jaw->GetDriveStiffness()), 140.0, 1e-5);

    // RevertNodeOverridesToSource on jaw_joint clears only jaw's 2 overrides while keeping root position override.
    ASSERT_TRUE(EditorInspector::RevertNodeOverridesToSource(jaw, f.Root(), f.Context()));
    EXPECT_EQ(EditorInspector::CollectActiveOverrides(jaw, f.Root()).size(), 0u);
    EXPECT_EQ(EditorInspector::CollectActiveOverrides(gripper, f.Root()).size(), 1u);
    EXPECT_NEAR(static_cast<double>(gripper->GetPosition().x()), 0.03, 1e-5);

    // Single Undo restores both jaw overrides atomically.
    ASSERT_TRUE(f.Context()->UndoSceneCommand());
    EXPECT_EQ(EditorInspector::CollectActiveOverrides(gripper, f.Root()).size(), 3u);
    EXPECT_NEAR(static_cast<double>(jaw->GetDriveStiffness()), 140.0, 1e-5);
    EXPECT_NEAR(static_cast<double>(jaw->GetDamping()), 1.5, 1e-5);

    // RevertAllInstanceOverrides reverts ALL 3 overrides in ONE atomic Undo step.
    ASSERT_TRUE(EditorInspector::RevertAllInstanceOverrides(gripper, f.Context()));
    EXPECT_EQ(EditorInspector::CollectActiveOverrides(gripper, f.Root()).size(), 0u);
    EXPECT_NEAR(static_cast<double>(gripper->GetPosition().x()), 0.0, 1e-5);
    EXPECT_NEAR(static_cast<double>(jaw->GetDriveStiffness()), 50.0, 1e-5);
    EXPECT_NEAR(static_cast<double>(jaw->GetDamping()), 0.2, 1e-5);

    ASSERT_TRUE(f.Context()->UndoSceneCommand());
    EXPECT_EQ(EditorInspector::CollectActiveOverrides(gripper, f.Root()).size(), 3u);
    EXPECT_NEAR(static_cast<double>(gripper->GetPosition().x()), 0.03, 1e-5);
    EXPECT_NEAR(static_cast<double>(jaw->GetDriveStiffness()), 140.0, 1e-5);

    // Headless ImGui render check for InspectorPanel + EditorInspector active overrides section (0 ID conflicts).
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1280.0f, 720.0f);
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);
    const bool prev_conflict_flag = io.ConfigDebugHighlightIdConflicts;
    io.ConfigDebugHighlightIdConflicts = true;

    f.editor->SetSelected(gripper);
    auto* inspector_panel = Object::New<InspectorPanel>();
    inspector_panel->SyncSelection({gripper});
    ImGui::NewFrame();
    if (inspector_panel->Begin()) {
        inspector_panel->OnImGuiContent();
        if (auto* inner = inspector_panel->GetEditorInspector()) {
            if (inner->Begin()) {
                inner->OnImGuiContent();
                inner->End();
            }
        }
        inspector_panel->End();
    }
    ImGui::EndFrame();

    io.ConfigDebugHighlightIdConflicts = prev_conflict_flag;
    Object::Delete(inspector_panel);
}

TEST(TestEditorRobotSceneAuthoring, S24_5_EndToEndModularWorkstationAuthoringSaveReloadPlay) {
    AuthoringEditorFixture f("gobot_s24_5_e2e_workstation");
    ASSERT_TRUE(f.editor->NewEditedScene());
    ASSERT_NE(f.Root(), nullptr);

    // Start from an empty scene and assemble a full dual-arm workstation purely via Editor authoring APIs:
    // Ground + DualArmBot + Left/Right ParallelGripper mounts + WorkTable + DropPlatform + 3 CargoBoxes.
    ASSERT_TRUE(f.editor->AddGroundToEditedScene());

    Camera3D* cam = CreateLookAtCamera(Vector3(3.2, -2.8, 2.4), Vector3(0.5, 0.0, 0.4));
    f.Root()->AddChild(cam);
    EditorViewportRenderer renderer;
    const ImVec2 vp_pos{0.0f, 0.0f};
    const ImVec2 vp_size{1280.0f, 720.0f};

    std::string err;
    auto drop_at_world = [&](const std::string& asset_path, const Vector3& target_world) -> Node3D* {
        ImVec2 screen{};
        EXPECT_TRUE(EditorViewportRenderer::ProjectWorldPoint(cam, target_world, vp_pos, vp_size, &screen));
        const ViewportSceneDropResult drop = SceneAuthoring::ResolveViewportSceneDrop(
                asset_path, f.Root(), cam, vp_pos, vp_size, screen, &renderer, "", false);
        EXPECT_TRUE(drop.validation.valid) << drop.validation.reason;
        const bool apply_world = drop.validation.action_kind != SceneDropActionKind::MountRobotOnJoint;
        Node* parent = Object::PointerCastTo<Node>(ObjectDB::GetInstance(drop.validation.target_parent_id));
        EXPECT_TRUE(f.editor->AddSceneToEditedSceneAtTransform(
                asset_path, parent, drop.ghost_world_transform, apply_world, &err))
                << err;
        return Object::PointerCastTo<Node3D>(f.editor->GetSelected());
    };

    // 1. Drop robot at origin, work table in front, drop platform to the side.
    auto* bot = Object::PointerCastTo<Robot3D>(drop_at_world(f.assets.bot_path, Vector3(0.0, 0.0, 0.0)));
    ASSERT_NE(bot, nullptr);
    auto* table = drop_at_world(f.assets.table_path, Vector3(0.95, 0.0, 0.0));
    ASSERT_NE(table, nullptr);
    auto* platform = drop_at_world(f.assets.platform_path, Vector3(0.0, -1.15, 0.0));
    ASSERT_NE(platform, nullptr);

    // 2. Mount shared parallel_gripper.jscn onto both left & right tool mounts via viewport mount snap.
    auto* left_mount = Object::PointerCastTo<Joint3D>(
            bot->GetNodeOrNull(NodePath("world_anchor/base_x_joint/base_y_joint/torso/left_shoulder/left_arm/left_tool_mount")));
    auto* right_mount = Object::PointerCastTo<Joint3D>(
            bot->GetNodeOrNull(NodePath("world_anchor/base_x_joint/base_y_joint/torso/right_shoulder/right_arm/right_tool_mount")));
    ASSERT_NE(left_mount, nullptr);
    ASSERT_NE(right_mount, nullptr);

    auto* left_gripper = Object::PointerCastTo<Robot3D>(
            drop_at_world(f.assets.gripper_path, left_mount->GetGlobalPosition()));
    ASSERT_NE(left_gripper, nullptr);
    EXPECT_EQ(left_gripper->GetParent(), left_mount);

    auto* right_gripper = Object::PointerCastTo<Robot3D>(
            drop_at_world(f.assets.gripper_path, right_mount->GetGlobalPosition()));
    ASSERT_NE(right_gripper, nullptr);
    EXPECT_EQ(right_gripper->GetParent(), right_mount);

    // 3. Drop 3 cargo boxes onto WorkTable top surface (spaced along Y).
    std::vector<Node3D*> boxes;
    for (RealType y_off : {static_cast<RealType>(-0.32), static_cast<RealType>(0.0), static_cast<RealType>(0.32)}) {
        auto* box = drop_at_world(f.assets.box_path, Vector3(0.95, y_off, 0.75));
        ASSERT_NE(box, nullptr);
        EXPECT_NEAR(static_cast<double>(box->GetGlobalPosition().z()), 0.87, 2.5e-2);
        boxes.push_back(box);
    }

    // 4. Author distinct per-arm override to verify persistence through save & reload.
    auto* left_jaw = left_gripper->GetNodeOrNull(NodePath("palm/jaw_joint"));
    ASSERT_NE(left_jaw, nullptr);
    ASSERT_TRUE(f.Context()->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            left_jaw->GetInstanceId(), "drive_stiffness", Variant(static_cast<RealType>(95.0)))));

    // Remove temporary camera helper before saving workstation.
    f.Root()->RemoveChild(cam);
    Object::Delete(cam);

    // 5. Assembly diagnostics report clean scene (0 errors, 0 warnings).
    const SceneAssemblyReport pre_save_diag = SceneAuthoring::ValidateSceneAssembly(f.Root());
    EXPECT_TRUE(pre_save_diag.compile_ok);
    EXPECT_EQ(pre_save_diag.error_count, 0u);
    EXPECT_EQ(pre_save_diag.warning_count, 0u);

    // Verify diagnostics catch both an intentional broken collision exclusion (warning)
    // and an intentional broken mimic_joint (hard compile error), then recover cleanly.
    bot->SetCollisionExclusions({{"torso", "missing_link_name"}});
    const SceneAssemblyReport excl_fault_diag = SceneAuthoring::ValidateSceneAssembly(f.Root());
    EXPECT_GT(excl_fault_diag.warning_count + excl_fault_diag.error_count, 0u);
    bot->SetCollisionExclusions({});

    auto* left_shoulder = Object::PointerCastTo<Joint3D>(
            bot->GetNodeOrNull(NodePath("world_anchor/base_x_joint/base_y_joint/torso/left_shoulder")));
    ASSERT_NE(left_shoulder, nullptr);
    left_shoulder->SetMimicJoint("nonexistent_mimic_target");
    const SceneAssemblyReport mimic_fault_diag = SceneAuthoring::ValidateSceneAssembly(f.Root());
    EXPECT_FALSE(mimic_fault_diag.compile_ok);
    EXPECT_GT(mimic_fault_diag.error_count, 0u);
    left_shoulder->SetMimicJoint("");

    // 6. Save workstation .jscn and cold-reload via Editor::OpenSceneFromPath.
    const std::string workstation_path = "res://authored_workstation.jscn";
    ASSERT_TRUE(f.editor->SaveEditedScene(workstation_path));
    ASSERT_TRUE(f.editor->OpenSceneFromPath(workstation_path));

    Node3D* reloaded_root = f.Root();
    ASSERT_NE(reloaded_root, nullptr);
    auto* reloaded_bot = Object::PointerCastTo<Robot3D>(reloaded_root->GetNodeOrNull(NodePath("DualArmBot")));
    ASSERT_NE(reloaded_bot, nullptr);
    auto* reloaded_left_mount = Object::PointerCastTo<Joint3D>(
            reloaded_bot->GetNodeOrNull(NodePath("world_anchor/base_x_joint/base_y_joint/torso/left_shoulder/left_arm/left_tool_mount")));
    auto* reloaded_right_mount = Object::PointerCastTo<Joint3D>(
            reloaded_bot->GetNodeOrNull(NodePath("world_anchor/base_x_joint/base_y_joint/torso/right_shoulder/right_arm/right_tool_mount")));
    ASSERT_NE(reloaded_left_mount, nullptr);
    ASSERT_NE(reloaded_right_mount, nullptr);
    ASSERT_EQ(reloaded_left_mount->GetChildCount(), 1u);
    ASSERT_EQ(reloaded_right_mount->GetChildCount(), 1u);

    auto* reloaded_left_jaw = Object::PointerCastTo<Joint3D>(
            reloaded_left_mount->GetChild(0)->GetNodeOrNull(NodePath("palm/jaw_joint")));
    auto* reloaded_right_jaw = Object::PointerCastTo<Joint3D>(
            reloaded_right_mount->GetChild(0)->GetNodeOrNull(NodePath("palm/jaw_joint")));
    ASSERT_NE(reloaded_left_jaw, nullptr);
    ASSERT_NE(reloaded_right_jaw, nullptr);
    EXPECT_NEAR(static_cast<double>(reloaded_left_jaw->GetDriveStiffness()), 95.0, 1e-5);
    EXPECT_NEAR(static_cast<double>(reloaded_right_jaw->GetDriveStiffness()), 50.0, 1e-5);

    const SceneAssemblyReport reloaded_diag = SceneAuthoring::ValidateSceneAssembly(reloaded_root);
    EXPECT_TRUE(reloaded_diag.compile_ok);
    EXPECT_EQ(reloaded_diag.error_count, 0u);
    EXPECT_EQ(reloaded_diag.warning_count, 0u);

#if defined(GOBOT_HAS_MUJOCO)
    // 7. Launch Play Mode (MuJoCo simulation) directly on the reloaded authored workstation!
    // Also verify entering Play Mode dismisses any stale edit-mode authoring toast.
    f.editor->SetAuthoringStatusNotice(false, "Pre-play edit notice");
    ASSERT_TRUE(f.editor->GetAuthoringStatusNotice().active);
    ScenePlayStartOptions play_opts;
    play_opts.override_backend = PhysicsBackendType::MuJoCoCpu;
    ASSERT_TRUE(f.editor->StartScenePlaySession(play_opts)) << f.editor->GetScenePlaySessionLastError();
    EXPECT_TRUE(f.editor->IsScenePlaySessionRunning());
    EXPECT_FALSE(f.editor->GetAuthoringStatusNotice().active);

    for (int step = 0; step < 30; ++step) {
        EXPECT_GE(f.editor->AdvancePlayPhysics(1.0 / 60.0), 0);
    }
    EXPECT_TRUE(f.editor->GetScenePlaySessionLastError().empty())
            << f.editor->GetScenePlaySessionLastError();

    // Stop Play Mode and confirm edited scene remains completely intact and editable.
    f.editor->StopScenePlaySession();
    EXPECT_FALSE(f.editor->IsScenePlaySessionRunning());
    EXPECT_FALSE(f.editor->IsSceneTreeReadOnly());
    EXPECT_EQ(reloaded_left_mount->GetChildCount(), 1u);
    EXPECT_EQ(reloaded_right_mount->GetChildCount(), 1u);
#endif
}

TEST(TestEditorRobotSceneAuthoring, S24_6_UnifiedLossyReplaceConfirmationAndLocalChildUndo) {
    AuthoringEditorFixture f("gobot_s24_6_lossy_replace_confirm");
    ASSERT_NE(f.Root(), nullptr);

    std::string err;
    ASSERT_TRUE(f.editor->AddSceneToEditedScene(f.assets.bot_path, f.Root(), &err)) << err;
    auto* bot = Object::PointerCastTo<Robot3D>(f.editor->GetSelected());
    ASSERT_NE(bot, nullptr);
    auto* left_mount = Object::PointerCastTo<Joint3D>(
            bot->GetNodeOrNull(NodePath("world_anchor/base_x_joint/base_y_joint/torso/left_shoulder/left_arm/left_tool_mount")));
    ASSERT_NE(left_mount, nullptr);

    // 1. Mount ParallelGripper with no incompatible overrides and no local children -> lossless replace executes immediately.
    ASSERT_TRUE(f.editor->AddSceneToEditedScene(f.assets.gripper_path, left_mount, &err)) << err;
    auto* left_tool = Object::PointerCastTo<Robot3D>(f.editor->GetSelected());
    ASSERT_NE(left_tool, nullptr);
    ASSERT_TRUE(f.Context()->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            left_tool->GetInstanceId(), "position", Variant(Vector3(0.015, 0.0, 0.0)))));

    bool awaiting_confirm = true;
    ASSERT_TRUE(f.editor->RequestReplaceSceneInstance(left_tool, f.assets.clamp_path, &awaiting_confirm, &err)) << err;
    EXPECT_FALSE(awaiting_confirm);
    EXPECT_FALSE(f.editor->HasPendingLossyReplaceConfirmation());
    ASSERT_EQ(left_mount->GetChildCount(), 1u);
    EXPECT_NE(left_mount->GetChild(0)->GetNodeOrNull(NodePath("clamp_base/finger_joint")), nullptr);
    EXPECT_NEAR(static_cast<double>(Object::PointerCastTo<Node3D>(left_mount->GetChild(0))->GetPosition().x()), 0.015, 1e-5);

    // Undo restores ParallelGripper cleanly.
    ASSERT_TRUE(f.Context()->UndoSceneCommand());
    ASSERT_EQ(left_mount->GetChildCount(), 1u);
    EXPECT_EQ(left_mount->GetChild(0), left_tool);

    // 2. Attach a local child inside ParallelGripper ONLY (0 incompatible overrides) -> must require confirmation!
    auto* palm = left_tool->GetNodeOrNull(NodePath("palm"));
    ASSERT_NE(palm, nullptr);
    auto* local_marker = Object::New<Node3D>();
    local_marker->SetName("LocalWristSensor");
    local_marker->SetPosition(Vector3(0.04, 0.02, 0.01));
    ASSERT_TRUE(f.Context()->ExecuteSceneCommand(std::make_unique<AddChildNodeCommand>(
            palm->GetInstanceId(), local_marker->GetInstanceId(), true)));
    const ObjectID local_marker_id = local_marker->GetInstanceId();

    awaiting_confirm = false;
    ASSERT_TRUE(f.editor->RequestReplaceSceneInstance(left_tool, f.assets.clamp_path, &awaiting_confirm, &err)) << err;
    EXPECT_TRUE(awaiting_confirm);
    EXPECT_TRUE(f.editor->HasPendingLossyReplaceConfirmation());
    EXPECT_EQ(left_mount->GetChild(0), left_tool); // Not mutated before confirmation!
    EXPECT_EQ(f.editor->GetPendingLossyReplacePreview().local_child_count, 1u);
    ASSERT_EQ(f.editor->GetPendingLossyReplacePreview().local_child_paths.size(), 1u);
    EXPECT_EQ(f.editor->GetPendingLossyReplacePreview().local_child_paths.front(), "palm/LocalWristSensor");
    EXPECT_TRUE(f.editor->GetPendingLossyReplacePreview().incompatible_overrides.empty());

    // Cancel leaves instance and local child untouched.
    f.editor->CancelPendingLossyReplace();
    EXPECT_FALSE(f.editor->HasPendingLossyReplaceConfirmation());
    EXPECT_EQ(left_mount->GetChild(0), left_tool);
    EXPECT_EQ(left_tool->GetNodeOrNull(NodePath("palm/LocalWristSensor")), local_marker);

    // 3. Also add an incompatible override on jaw_joint -> confirmation reports BOTH override and local child.
    auto* jaw = Object::PointerCastTo<Joint3D>(left_tool->GetNodeOrNull(NodePath("palm/jaw_joint")));
    ASSERT_NE(jaw, nullptr);
    ASSERT_TRUE(f.Context()->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            jaw->GetInstanceId(), "drive_stiffness", Variant(static_cast<RealType>(145.0)))));

    awaiting_confirm = false;
    ASSERT_TRUE(f.editor->RequestReplaceSceneInstance(left_tool, f.assets.clamp_path, &awaiting_confirm, &err)) << err;
    EXPECT_TRUE(awaiting_confirm);
    ASSERT_TRUE(f.editor->HasPendingLossyReplaceConfirmation());
    const ReplaceSceneInstancePreview& pending_preview = f.editor->GetPendingLossyReplacePreview();
    EXPECT_TRUE(pending_preview.HasPotentialDataLoss());
    EXPECT_EQ(pending_preview.compatible_override_count, 1u);
    ASSERT_EQ(pending_preview.incompatible_overrides.size(), 1u);
    EXPECT_EQ(pending_preview.incompatible_overrides.front(), "palm/jaw_joint:drive_stiffness");
    EXPECT_EQ(pending_preview.local_child_count, 1u);

    // Confirm replaces the instance, detaches the old instance + local child, and updates status notice.
    const ObjectID old_tool_id = left_tool->GetInstanceId();
    ReplaceSceneInstanceReport report;
    ASSERT_TRUE(f.editor->ConfirmPendingLossyReplace(&report, &err)) << err;
    EXPECT_FALSE(f.editor->HasPendingLossyReplaceConfirmation());
    EXPECT_EQ(report.old_node_id, old_tool_id);
    EXPECT_EQ(report.preserved_override_count, 1u);
    EXPECT_EQ(report.dropped_incompatible_overrides.size(), 1u);
    EXPECT_EQ(report.detached_local_child_count, 1u);
    EXPECT_NE(f.editor->GetAuthoringStatusNotice().message.find("local child"), std::string::npos);
    ASSERT_EQ(left_mount->GetChildCount(), 1u);
    EXPECT_EQ(left_mount->GetChild(0)->GetInstanceId(), report.new_node_id);
    EXPECT_TRUE(local_marker->IsDeletedInUndo());

    // Single Undo restores original instance, incompatible override, AND the local child with exact ObjectID & transform!
    ASSERT_TRUE(f.Context()->UndoSceneCommand());
    ASSERT_EQ(left_mount->GetChildCount(), 1u);
    EXPECT_EQ(left_mount->GetChild(0)->GetInstanceId(), old_tool_id);
    EXPECT_NEAR(static_cast<double>(jaw->GetDriveStiffness()), 145.0, 1e-5);
    auto* restored_marker = Object::PointerCastTo<Node3D>(left_tool->GetNodeOrNull(NodePath("palm/LocalWristSensor")));
    ASSERT_NE(restored_marker, nullptr);
    EXPECT_EQ(restored_marker->GetInstanceId(), local_marker_id);
    EXPECT_FALSE(restored_marker->IsDeletedInUndo());
    EXPECT_NEAR(static_cast<double>(restored_marker->GetPosition().x()), 0.04, 1e-5);

    // Redo cleanly re-applies RotaryClamp.
    ASSERT_TRUE(f.Context()->RedoSceneCommand());
    ASSERT_EQ(left_mount->GetChildCount(), 1u);
    EXPECT_EQ(left_mount->GetChild(0)->GetInstanceId(), report.new_node_id);
}

TEST(TestEditorRobotSceneAuthoring, S24_7_InteractiveMouseDragDropMountReplaceAndConfirmModalFlow) {
    AuthoringEditorFixture f("gobot_s24_7_mouse_drag_drop_flow");
    ASSERT_NE(f.Root(), nullptr);

    std::string err;
    ASSERT_TRUE(f.editor->AddSceneToEditedScene(f.assets.bot_path, f.Root(), &err)) << err;
    auto* bot = Object::PointerCastTo<Robot3D>(f.editor->GetSelected());
    ASSERT_NE(bot, nullptr);
    auto* left_mount = Object::PointerCastTo<Joint3D>(
            bot->GetNodeOrNull(NodePath("world_anchor/base_x_joint/base_y_joint/torso/left_shoulder/left_arm/left_tool_mount")));
    ASSERT_NE(left_mount, nullptr);

    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1440.0f, 900.0f);
    io.DeltaTime = 1.0f / 60.0f;
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);
    const bool prev_conflict_flag = io.ConfigDebugHighlightIdConflicts;
    io.ConfigDebugHighlightIdConflicts = true;

    auto* resource_panel = Object::New<ResourcePanel>();
    resource_panel->Refresh();
    resource_panel->SelectResource(f.assets.gripper_path);
    auto* scene_panel = Object::New<SceneEditorPanel>();
    auto* inspector_panel = Object::New<InspectorPanel>();

    auto render_panels = [&](bool draw_editor_modals) {
        ImGui::NewFrame();

        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(420.0f, 840.0f), ImGuiCond_Always);
        if (ImGui::Begin("TestResourcePanel")) {
            if (auto* root_dir = resource_panel->GetBaseProjectDirectory()) {
                resource_panel->DrawResourceTree(root_dir, true);
            }
        }
        ImGui::End();

        ImGui::SetNextWindowPos(ImVec2(440.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(460.0f, 840.0f), ImGuiCond_Always);
        if (scene_panel->Begin()) {
            scene_panel->OnImGuiContent();
            scene_panel->End();
        }

        ImGui::SetNextWindowPos(ImVec2(910.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(500.0f, 840.0f), ImGuiCond_Always);
        inspector_panel->SyncSelection(f.editor->GetSelectedNodes());
        if (inspector_panel->Begin()) {
            inspector_panel->OnImGuiContent();
            inspector_panel->End();
        }

        if (draw_editor_modals) {
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f), ImGuiCond_Always);
            ImGui::SetNextWindowSize(ImVec2(1440.0f, 900.0f), ImGuiCond_Always);
            if (ImGui::Begin("TestEditorModalHost", nullptr,
                             ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoBackground |
                             ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoBringToFrontOnFocus)) {
                f.editor->OnImGuiContent();
            }
            ImGui::End();
        }

        ImGui::Render();
    };

    // Expand SceneTree all the way to left_tool_mount by selecting it, and render warm-up frames.
    f.editor->SetSelected(left_mount);
    for (int i = 0; i < 3; ++i) {
        render_panels(false);
    }

    float src_min_x = 0, src_min_y = 0, src_max_x = 0, src_max_y = 0;
    ASSERT_TRUE(resource_panel->TryGetLastRenderedTreeItemRect(
            f.assets.gripper_path, &src_min_x, &src_min_y, &src_max_x, &src_max_y));
    float dst_min_x = 0, dst_min_y = 0, dst_max_x = 0, dst_max_y = 0;
    ASSERT_TRUE(scene_panel->TryGetLastRenderedNodeRowRect(
            left_mount->GetInstanceId(), &dst_min_x, &dst_min_y, &dst_max_x, &dst_max_y));

    const ImVec2 gripper_src_pos((src_min_x + src_max_x) * 0.5f, (src_min_y + src_max_y) * 0.5f);
    const ImVec2 mount_dst_pos((dst_min_x + dst_max_x) * 0.5f, (dst_min_y + dst_max_y) * 0.5f);

    // 1. Real ImGui mouse drag from Resource Tree 'parallel_gripper.jscn' -> SceneTree 'left_tool_mount' row!
    io.AddMousePosEvent(gripper_src_pos.x, gripper_src_pos.y);
    render_panels(false);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_panels(false);
    io.AddMousePosEvent(gripper_src_pos.x + 18.0f, gripper_src_pos.y + 4.0f);
    render_panels(false);

    // Confirm ImGui initiated a live GobotSceneResource drag payload directly from Resource Tree!
    const ImGuiPayload* live_payload = ImGui::GetDragDropPayload();
    ASSERT_NE(live_payload, nullptr);
    EXPECT_TRUE(live_payload->IsDataType("GobotSceneResource"));

    // Move cursor over left_tool_mount row and release to mount!
    io.AddMousePosEvent(mount_dst_pos.x, mount_dst_pos.y);
    render_panels(false);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_panels(false);
    render_panels(false);

    ASSERT_EQ(left_mount->GetChildCount(), 1u);
    auto* mounted_gripper = Object::PointerCastTo<Robot3D>(left_mount->GetChild(0));
    ASSERT_NE(mounted_gripper, nullptr);
    EXPECT_EQ(f.editor->GetSelected(), mounted_gripper);

    // 2a. Lossless Inspector provenance drag-drop replace: dragging rotary_clamp.jscn onto
    //     the right-hand region of the provenance row replaces immediately without confirmation.
    f.editor->SetSelected(mounted_gripper);
    resource_panel->SelectResource(f.assets.clamp_path);
    for (int i = 0; i < 3; ++i) {
        render_panels(true);
    }

    float clamp_min_x = 0, clamp_min_y = 0, clamp_max_x = 0, clamp_max_y = 0;
    ASSERT_TRUE(resource_panel->TryGetLastRenderedTreeItemRect(
            f.assets.clamp_path, &clamp_min_x, &clamp_min_y, &clamp_max_x, &clamp_max_y));
    float prov_min_x = 0, prov_min_y = 0, prov_max_x = 0, prov_max_y = 0;
    ASSERT_TRUE(inspector_panel->TryGetLastProvenanceDropRect(
            &prov_min_x, &prov_min_y, &prov_max_x, &prov_max_y));

    const ImVec2 clamp_src_pos((clamp_min_x + clamp_max_x) * 0.5f, (clamp_min_y + clamp_max_y) * 0.5f);
    // Drop near the right side of the provenance row (past text width) to verify expanded hit target!
    const ImVec2 prov_dst_pos(prov_min_x + (prov_max_x - prov_min_x) * 0.85f,
                              (prov_min_y + prov_max_y) * 0.5f);

    io.AddMousePosEvent(clamp_src_pos.x, clamp_src_pos.y);
    render_panels(true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_panels(true);
    io.AddMousePosEvent(clamp_src_pos.x + 20.0f, clamp_src_pos.y + 4.0f);
    render_panels(true);
    ASSERT_NE(ImGui::GetDragDropPayload(), nullptr);

    io.AddMousePosEvent(prov_dst_pos.x, prov_dst_pos.y);
    render_panels(true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_panels(true);
    render_panels(true);

    EXPECT_FALSE(f.editor->HasPendingLossyReplaceConfirmation());
    ASSERT_EQ(left_mount->GetChildCount(), 1u);
    EXPECT_NE(left_mount->GetChild(0), mounted_gripper);
    EXPECT_EQ(f.editor->GetSelected(), left_mount->GetChild(0));
    EXPECT_NE(left_mount->GetChild(0)->GetNodeOrNull(NodePath("clamp_base/finger_joint")), nullptr);

    // Undo restores mounted_gripper cleanly before lossy test.
    ASSERT_TRUE(f.Context()->UndoSceneCommand());
    ASSERT_EQ(left_mount->GetChildCount(), 1u);
    EXPECT_EQ(left_mount->GetChild(0), mounted_gripper);

    // 2b. Add incompatible override + local child, then drag rotary_clamp.jscn directly onto
    //     InspectorPanel's Provenance row -> MUST open lossy confirmation modal (not silently drop)!
    auto* jaw = Object::PointerCastTo<Joint3D>(mounted_gripper->GetNodeOrNull(NodePath("palm/jaw_joint")));
    ASSERT_NE(jaw, nullptr);
    ASSERT_TRUE(f.Context()->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            jaw->GetInstanceId(), "drive_stiffness", Variant(static_cast<RealType>(111.0)))));
    auto* local_child = Object::New<Node3D>();
    local_child->SetName("LocalTipFrame");
    ASSERT_TRUE(f.Context()->ExecuteSceneCommand(std::make_unique<AddChildNodeCommand>(
            mounted_gripper->GetNodeOrNull(NodePath("palm"))->GetInstanceId(),
            local_child->GetInstanceId(),
            true)));
    const ObjectID local_child_id = local_child->GetInstanceId();

    f.editor->SetSelected(mounted_gripper);
    // Advance past ImGui's MouseDoubleClickTime (0.30s) before starting a fresh drag from the same item.
    io.DeltaTime = 0.5f;
    render_panels(true);
    io.DeltaTime = 1.0f / 60.0f;
    for (int i = 0; i < 2; ++i) {
        render_panels(true);
    }

    io.AddMousePosEvent(clamp_src_pos.x, clamp_src_pos.y);
    render_panels(true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_panels(true);
    io.AddMousePosEvent(clamp_src_pos.x + 20.0f, clamp_src_pos.y + 4.0f);
    render_panels(true);
    ASSERT_NE(ImGui::GetDragDropPayload(), nullptr);

    io.AddMousePosEvent(prov_dst_pos.x, prov_dst_pos.y);
    render_panels(true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_panels(true);

    // Lossy drag-drop MUST queue confirmation without mutating the mounted gripper!
    EXPECT_TRUE(f.editor->HasPendingLossyReplaceConfirmation());
    EXPECT_EQ(left_mount->GetChild(0), mounted_gripper);

    // Render modal frame so "Confirm Scene Instance Replacement" opens, then press Escape to cancel safely!
    render_panels(true);
    EXPECT_TRUE(f.editor->HasPendingLossyReplaceConfirmation());
    io.AddKeyEvent(ImGuiKey_Escape, true);
    render_panels(true);
    io.AddKeyEvent(ImGuiKey_Escape, false);
    render_panels(true);
    EXPECT_FALSE(f.editor->HasPendingLossyReplaceConfirmation());
    EXPECT_EQ(left_mount->GetChild(0), mounted_gripper);

    // Re-trigger via drag-drop onto Inspector provenance row, then confirm replacement and test Undo/Redo!
    io.DeltaTime = 0.5f;
    render_panels(true);
    io.DeltaTime = 1.0f / 60.0f;
    io.AddMousePosEvent(clamp_src_pos.x, clamp_src_pos.y);
    render_panels(true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_panels(true);
    io.AddMousePosEvent(clamp_src_pos.x + 20.0f, clamp_src_pos.y + 4.0f);
    render_panels(true);
    io.AddMousePosEvent(prov_dst_pos.x, prov_dst_pos.y);
    render_panels(true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_panels(true);
    ASSERT_TRUE(f.editor->HasPendingLossyReplaceConfirmation());

    ASSERT_TRUE(f.editor->ConfirmPendingLossyReplace());
    ASSERT_EQ(left_mount->GetChildCount(), 1u);
    EXPECT_NE(left_mount->GetChild(0), mounted_gripper);
    EXPECT_EQ(f.editor->GetSelected(), left_mount->GetChild(0));
    EXPECT_NE(left_mount->GetChild(0)->GetNodeOrNull(NodePath("clamp_base/finger_joint")), nullptr);

    // Undo restores mounted_gripper, its incompatible override, and its local child!
    ASSERT_TRUE(f.Context()->UndoSceneCommand());
    ASSERT_EQ(left_mount->GetChildCount(), 1u);
    EXPECT_EQ(left_mount->GetChild(0), mounted_gripper);
    EXPECT_NEAR(static_cast<double>(jaw->GetDriveStiffness()), 111.0, 1e-5);
    auto* restored_tip = mounted_gripper->GetNodeOrNull(NodePath("palm/LocalTipFrame"));
    ASSERT_NE(restored_tip, nullptr);
    EXPECT_EQ(restored_tip->GetInstanceId(), local_child_id);

    io.ConfigDebugHighlightIdConflicts = prev_conflict_flag;
    Object::Delete(inspector_panel);
    Object::Delete(scene_panel);
    Object::Delete(resource_panel);
}
