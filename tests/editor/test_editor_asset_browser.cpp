/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "editor_test_helpers.hpp"
#include "imgui_internal.h"

#include <gobot/core/io/resource_format_mjcf.hpp>
#include <gobot/core/io/resource_format_urdf.hpp>
#include <gobot/editor/imgui/asset_browser_panel.hpp>
#include <gobot/editor/scene_authoring.hpp>
#include <gobot/scene/attachment_pad_3d.hpp>
#include <gobot/scene/collision_shape_3d.hpp>
#include <gobot/scene/rigid_body_3d.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <string>

namespace {

using namespace gobot;

void WriteTextFile(const std::filesystem::path& path, const std::string& content) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(ofs.is_open()) << "Failed to write " << path;
    ofs << content;
    ofs.flush();
}

std::set<std::string> SnapshotProjectFiles(const std::filesystem::path& root) {
    std::set<std::string> files;
    std::error_code ec;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(root, ec)) {
        if (entry.is_regular_file(ec)) {
            files.insert(entry.path().lexically_relative(root).generic_string());
        }
    }
    return files;
}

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

struct AssetBrowserFixture {
    std::filesystem::path base_dir;
    std::filesystem::path project_dir;
    std::filesystem::path thumb_cache_dir;
    ProjectSettings settings;
    SimulationServer simulation_server;
    RenderServer render_server;
    Ref<ResourceFormatLoaderScene> scene_loader;
    Ref<ResourceFormatSaverScene> scene_saver;
    Ref<ResourceFormatLoaderMesh> mesh_loader;
    Ref<ResourceFormatLoaderURDF> urdf_loader;
    Ref<ResourceFormatLoaderMJCF> mjcf_loader;
    SceneTree* tree{nullptr};
    Editor* editor{nullptr};
    Node* edited_parent{nullptr};

    std::string bot_path{"res://assets/dual_arm_bot.jscn"};
    std::string gripper_path{"res://assets/parallel_gripper.jscn"};
    std::string suction_path{"res://assets/suction_pad.jscn"};
    std::string bad_tool_path{"res://assets/bad_multi_root.jscn"};
    std::string box_path{"res://assets/cargo_box.jscn"};
    std::string mesh_path{"res://meshes/prop_wedge.obj"};
    std::string mat_path{"res://materials/safety_orange.jres"};
    std::string urdf_path{"res://models/mini_arm.urdf"};
    std::string mjcf_path{"res://models/mini_mjcf.xml"};
    std::string script_path{"res://scripts/helper.py"};

    explicit AssetBrowserFixture(const std::string& name) {
        base_dir = std::filesystem::temp_directory_path() / name;
        std::error_code ec;
        std::filesystem::remove_all(base_dir, ec);
        project_dir = base_dir / "project";
        thumb_cache_dir = base_dir / "thumb_cache";
        std::filesystem::create_directories(project_dir / "assets", ec);
        std::filesystem::create_directories(thumb_cache_dir, ec);
        EXPECT_FALSE(ec);
        EXPECT_TRUE(settings.SetProjectPath(project_dir.string()));

        scene_loader = MakeRef<ResourceFormatLoaderScene>();
        scene_saver = MakeRef<ResourceFormatSaverScene>();
        mesh_loader = MakeRef<ResourceFormatLoaderMesh>();
        urdf_loader = MakeRef<ResourceFormatLoaderURDF>();
        mjcf_loader = MakeRef<ResourceFormatLoaderMJCF>();
        ResourceLoader::AddResourceFormatLoader(scene_loader, true);
        ResourceLoader::AddResourceFormatLoader(mesh_loader, true);
        ResourceLoader::AddResourceFormatLoader(urdf_loader, true);
        ResourceLoader::AddResourceFormatLoader(mjcf_loader, true);
        ResourceSaver::AddResourceFormatSaver(scene_saver, true);

        PopulateAssets();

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

        AssetThumbnailServiceOptions thumb_opts;
        thumb_opts.disk_cache_options.cache_root_dir = thumb_cache_dir.string();
        thumb_opts.render_config.resolution_px = 64;
        Browser()->ReconfigureThumbnailService(thumb_opts);
        Browser()->NotifyProjectChanged(project_dir.string());
        EXPECT_TRUE(Browser()->WaitForIndexIdleForTesting());

        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.DisplaySize = ImVec2(1440.0f, 900.0f);
        io.DeltaTime = 1.0f / 60.0f;
        unsigned char* font_pixels = nullptr;
        int font_w = 0;
        int font_h = 0;
        io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);
    }

    ~AssetBrowserFixture() {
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
        ResourceSaver::RemoveResourceFormatSaver(scene_saver);
        ResourceLoader::RemoveResourceFormatLoader(mjcf_loader);
        ResourceLoader::RemoveResourceFormatLoader(urdf_loader);
        ResourceLoader::RemoveResourceFormatLoader(mesh_loader);
        ResourceLoader::RemoveResourceFormatLoader(scene_loader);
        std::error_code ec;
        std::filesystem::remove_all(base_dir, ec);
    }

    void PopulateAssets() const {
        // 1. Dual-arm Robot3D with two open terminal Fixed Joint3D mounts
        {
            auto* bot = Object::New<Robot3D>();
            bot->SetName("DualArmBot");
            bot->SetMode(RobotMode::Assembly);

            auto* torso = Object::New<Link3D>();
            torso->SetName("torso");
            torso->SetMass(static_cast<RealType>(10.0));
            torso->SetInertiaDiagonal(Vector3(0.3, 0.3, 0.3));
            AddBoxVisualAndCollision(torso, "torso", Vector3(0.3, 0.3, 0.8), Vector3(0.0, 0.0, 0.4));
            bot->AddChild(torso);

            auto add_arm = [&](const std::string& side, RealType y_sign) {
                auto* sh = Object::New<Joint3D>();
                sh->SetName(side + "_shoulder");
                sh->SetJointType(JointType::Revolute);
                sh->SetAxis(Vector3(0.0, 1.0, 0.0));
                sh->SetPosition(Vector3(0.15, y_sign * 0.20, 0.72));
                sh->SetLowerLimit(static_cast<RealType>(-1.5));
                sh->SetUpperLimit(static_cast<RealType>(1.5));
                sh->SetChildLink(side + "_arm");
                torso->AddChild(sh);

                auto* arm = Object::New<Link3D>();
                arm->SetName(side + "_arm");
                arm->SetMass(static_cast<RealType>(2.0));
                arm->SetInertiaDiagonal(Vector3(0.02, 0.02, 0.02));
                AddBoxVisualAndCollision(arm, side + "_arm", Vector3(0.34, 0.07, 0.07), Vector3(0.17, 0.0, 0.0));
                sh->AddChild(arm);

                auto* mount = Object::New<Joint3D>();
                mount->SetName(side + "_tool_mount");
                mount->SetJointType(JointType::Fixed);
                mount->SetPosition(Vector3(0.34, 0.0, 0.0));
                arm->AddChild(mount);
            };
            add_arm("left", static_cast<RealType>(1.0));
            add_arm("right", static_cast<RealType>(-1.0));
            EXPECT_TRUE(SaveNodeAsJscn(bot, bot_path));
        }

        // Internal sidecar mesh folder next to dual_arm_bot.jscn (must be suppressed by default!)
        WriteTextFile(project_dir / "assets/dual_arm_bot.meshes/hidden_sidecar.ply",
                      "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n1 0 0\n0 1 0\n");

        // 2. Mountable Parallel Gripper
        {
            auto* g = Object::New<Robot3D>();
            g->SetName("ParallelGripper");
            g->SetMode(RobotMode::Assembly);

            auto* palm = Object::New<Link3D>();
            palm->SetName("palm");
            palm->SetMass(static_cast<RealType>(0.5));
            palm->SetInertiaDiagonal(Vector3(0.004, 0.004, 0.004));
            AddBoxVisualAndCollision(palm, "palm", Vector3(0.08, 0.12, 0.06), Vector3(0.04, 0.0, 0.0));
            g->AddChild(palm);

            auto* jaw_j = Object::New<Joint3D>();
            jaw_j->SetName("jaw_joint");
            jaw_j->SetJointType(JointType::Prismatic);
            jaw_j->SetAxis(Vector3(0.0, 1.0, 0.0));
            jaw_j->SetLowerLimit(static_cast<RealType>(-0.02));
            jaw_j->SetUpperLimit(static_cast<RealType>(0.04));
            jaw_j->SetDriveStiffness(static_cast<RealType>(50.0));
            jaw_j->SetChildLink("jaw_link");
            palm->AddChild(jaw_j);

            auto* jaw_l = Object::New<Link3D>();
            jaw_l->SetName("jaw_link");
            jaw_l->SetMass(static_cast<RealType>(0.1));
            jaw_l->SetInertiaDiagonal(Vector3(0.001, 0.001, 0.001));
            AddBoxVisualAndCollision(jaw_l, "jaw", Vector3(0.06, 0.02, 0.04), Vector3(0.03, 0.0, 0.0));
            jaw_j->AddChild(jaw_l);
            EXPECT_TRUE(SaveNodeAsJscn(g, gripper_path));
        }

        // 3. Mountable Vacuum Suction Pad Tool
        {
            auto* s = Object::New<Robot3D>();
            s->SetName("SuctionPadTool");
            s->SetMode(RobotMode::Assembly);

            auto* base = Object::New<Link3D>();
            base->SetName("suction_base");
            base->SetMass(static_cast<RealType>(0.45));
            base->SetInertiaDiagonal(Vector3(0.003, 0.003, 0.003));
            AddBoxVisualAndCollision(base, "suction_base", Vector3(0.07, 0.10, 0.10), Vector3(0.035, 0.0, 0.0));
            s->AddChild(base);

            auto* pad = Object::New<AttachmentPad3D>();
            pad->SetName("vacuum_pad_0");
            pad->SetMechanism(AttachmentPadMechanism::Vacuum);
            pad->SetPosition(Vector3(0.07, 0.0, 0.0));
            base->AddChild(pad);
            EXPECT_TRUE(SaveNodeAsJscn(s, suction_path));
        }

        // 4. Invalid Multi-Root Robot3D (cannot mount on a single Joint3D)
        {
            auto* bad = Object::New<Robot3D>();
            bad->SetName("BadMultiRoot");
            auto* l1 = Object::New<Link3D>();
            l1->SetName("root_a");
            l1->SetMass(static_cast<RealType>(0.2));
            l1->SetInertiaDiagonal(Vector3(0.001, 0.001, 0.001));
            auto* l2 = Object::New<Link3D>();
            l2->SetName("root_b");
            l2->SetMass(static_cast<RealType>(0.2));
            l2->SetInertiaDiagonal(Vector3(0.001, 0.001, 0.001));
            bad->AddChild(l1);
            bad->AddChild(l2);
            EXPECT_TRUE(SaveNodeAsJscn(bad, bad_tool_path));
        }

        // 5. Prop RigidBody3D
        {
            auto* rb = Object::New<RigidBody3D>();
            rb->SetName("CargoBox");
            rb->SetMass(static_cast<RealType>(1.2));
            AddBoxVisualAndCollision(rb, "cargo", Vector3(0.24, 0.18, 0.16), Vector3(0.0, 0.0, 0.08));
            EXPECT_TRUE(SaveNodeAsJscn(rb, box_path));
        }

        // 6. External .obj mesh, .jres PBRMaterial3D, .urdf, .xml (MJCF), and .py script
        WriteTextFile(project_dir / "meshes/prop_wedge.obj",
                      "v 0.0 0.0 0.0\n"
                      "v 0.4 0.0 0.0\n"
                      "v 0.2 0.4 0.0\n"
                      "v 0.2 0.2 0.3\n"
                      "f 1 3 2\n"
                      "f 1 2 4\n"
                      "f 2 3 4\n"
                      "f 3 1 4\n");

        {
            auto mat = MakeRef<PBRMaterial3D>();
            mat->SetAlbedo(Color(0.92f, 0.38f, 0.10f, 1.0f));
            EXPECT_TRUE(ResourceSaver::Save(mat, mat_path));
        }

        WriteTextFile(project_dir / "models/mini_arm.urdf",
                      R"XML(<?xml version="1.0"?>
<robot name="mini_urdf_arm">
  <link name="base_link">
    <inertial><mass value="1.0"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
    <visual><geometry><box size="0.2 0.2 0.2"/></geometry></visual>
  </link>
  <link name="tip_link">
    <inertial><mass value="0.5"/><inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.005"/></inertial>
    <visual><geometry><box size="0.1 0.1 0.3"/></geometry></visual>
  </link>
  <joint name="joint_1" type="revolute">
    <parent link="base_link"/>
    <child link="tip_link"/>
    <origin xyz="0 0 0.15"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.5" upper="1.5" effort="20" velocity="2"/>
  </joint>
</robot>
)XML");

        WriteTextFile(project_dir / "models/mini_mjcf.xml",
                      R"XML(<mujoco model="mini_mjcf_box">
  <worldbody>
    <body name="mj_body" pos="0 0 0.2">
      <geom name="mj_geom" type="box" size="0.1 0.1 0.1" mass="1.0"/>
    </body>
  </worldbody>
</mujoco>
)XML");

        WriteTextFile(project_dir / "scripts/helper.py", "print('hello')\n");
    }

    Node3D* Root() const { return editor->GetEditedSceneRoot(); }
    EngineContext* Context() const { return editor->GetEngineContext(); }
    AssetBrowserPanel* Browser() const { return editor->GetAssetBrowserPanel(); }
    SceneEditorPanel* ScenePanel() const { return editor->GetSceneEditorPanel(); }
    InspectorPanel* Inspector() const { return editor->GetInspectorPanel(); }
};

void RenderEditorPanels(AssetBrowserFixture& f, bool draw_modals = true) {
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1440.0f, 900.0f);
    io.DeltaTime = 1.0f / 60.0f;
    ImGui::NewFrame();

    ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(420.0f, 460.0f), ImGuiCond_Always);
    if (f.ScenePanel()->Begin()) {
        f.ScenePanel()->OnImGuiContent();
        f.ScenePanel()->End();
    }

    ImGui::SetNextWindowPos(ImVec2(440.0f, 10.0f), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(460.0f, 460.0f), ImGuiCond_Always);
    f.Inspector()->SyncSelection(f.editor->GetSelectedNodes());
    if (f.Inspector()->Begin()) {
        f.Inspector()->OnImGuiContent();
        f.Inspector()->End();
    }

    ImGui::SetNextWindowPos(ImVec2(10.0f, 480.0f), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(1420.0f, 400.0f), ImGuiCond_Always);
    if (f.Browser()->Begin()) {
        f.Browser()->OnImGuiContent();
        f.Browser()->End();
    }

    if (draw_modals) {
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(1440.0f, 900.0f), ImGuiCond_Always);
        if (ImGui::Begin("TestAssetBrowserModalHost", nullptr,
                         ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoBackground |
                                 ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoBringToFrontOnFocus)) {
            f.editor->OnImGuiContent();
        }
        ImGui::End();
    }

    ImGui::Render();
}

void PerformImGuiMouseDrag(AssetBrowserFixture& f, const ImVec2& src, const ImVec2& dst) {
    ImGuiIO& io = ImGui::GetIO();
    // Advance past ImGui double-click threshold so consecutive drags from similar coords stay single drags.
    io.DeltaTime = 0.5f;
    RenderEditorPanels(f);
    io.DeltaTime = 1.0f / 60.0f;

    io.AddMousePosEvent(src.x, src.y);
    RenderEditorPanels(f);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    RenderEditorPanels(f);
    io.AddMousePosEvent(src.x + 18.0f, src.y + 4.0f);
    RenderEditorPanels(f);
    ASSERT_NE(ImGui::GetDragDropPayload(), nullptr)
            << "ImGui drag payload failed to initiate from Asset Browser at ("
            << src.x << "," << src.y << ") hovered_win="
            << (ImGui::GetCurrentContext()->HoveredWindow ? ImGui::GetCurrentContext()->HoveredWindow->Name : "<null>")
            << " active_id=" << ImGui::GetCurrentContext()->ActiveId
            << " mouse_down=" << io.MouseDown[0];

    io.AddMousePosEvent(dst.x, dst.y);
    RenderEditorPanels(f);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    RenderEditorPanels(f);
    RenderEditorPanels(f);
}

TEST(TestEditorAssetBrowser, S246c_1_IndexingFilteringFavoritesDetailsAndZeroIdConflicts) {
    AssetBrowserFixture f("gobot_s246c_1_browser_ui");
    const auto project_before = SnapshotProjectFiles(f.project_dir);

    ImGuiIO& io = ImGui::GetIO();
    const bool prev_conflicts = io.ConfigDebugHighlightIdConflicts;
    io.ConfigDebugHighlightIdConflicts = true;

    // Default view suppresses hidden_sidecar.ply under dual_arm_bot.meshes/
    RenderEditorPanels(f);
    const auto snap = f.Browser()->GetSnapshot();
    ASSERT_NE(snap, nullptr);
    EXPECT_TRUE(snap->ok);

    auto filtered_paths = [&]() {
        std::set<std::string> out;
        for (std::size_t idx : f.Browser()->GetFilteredEntryIndices()) {
            out.insert(snap->entries[idx].res_path);
        }
        return out;
    };

    const auto default_paths = filtered_paths();
    EXPECT_EQ(default_paths.count("res://assets/dual_arm_bot.meshes/hidden_sidecar.ply"), 0u);
    EXPECT_EQ(default_paths.count(f.bot_path), 1u);
    EXPECT_EQ(default_paths.count(f.gripper_path), 1u);
    EXPECT_EQ(default_paths.count(f.suction_path), 1u);

    // Toggling Show Internal Sidecars reveals the sidecar mesh.
    f.Browser()->SetShowInternalSidecars(true);
    RenderEditorPanels(f);
    EXPECT_EQ(filtered_paths().count("res://assets/dual_arm_bot.meshes/hidden_sidecar.ply"), 1u);
    f.Browser()->SetShowInternalSidecars(false);

    // Tool mechanism filter: Vacuum returns only suction_pad.jscn.
    f.Browser()->SetCategoryFilter(RoboticsAssetCategory::EndEffectorTool);
    f.Browser()->SetToolMechanismMask(ToolMechanism_Vacuum);
    RenderEditorPanels(f);
    EXPECT_EQ(filtered_paths(), std::set<std::string>({f.suction_path}));
    f.Browser()->SetToolMechanismMask(ToolMechanism_None);
    f.Browser()->SetCategoryFilter(RoboticsAssetCategory::All);

    // Favorites filter + Details drawer + Grid/List mode switch with zero ImGui ID conflicts.
    f.Browser()->SetFavorite(f.suction_path, true);
    f.Browser()->SetFavoritesOnly(true);
    f.Browser()->SetSelectedAssetPath(f.suction_path);
    RenderEditorPanels(f);
    EXPECT_EQ(filtered_paths(), std::set<std::string>({f.suction_path}));

    f.Browser()->SetViewMode(AssetBrowserPanel::ViewMode::List);
    RenderEditorPanels(f);
    float lx0 = 0, ly0 = 0, lx1 = 0, ly1 = 0;
    EXPECT_TRUE(f.Browser()->TryGetLastRenderedItemRect(f.suction_path, &lx0, &ly0, &lx1, &ly1));
    EXPECT_GT(lx1, lx0);

    f.Browser()->SetViewMode(AssetBrowserPanel::ViewMode::Grid);
    f.Browser()->SetFavoritesOnly(false);

    // Selection-aware Compatible filter: add bot, select left_tool_mount -> ONLY valid mountable tools appear!
    ASSERT_TRUE(f.editor->AddSceneToEditedScene(f.bot_path, f.Root()));
    Node* bot = f.editor->GetSelected();
    ASSERT_NE(bot, nullptr);
    Node* left_mount = bot->GetNodeOrNull(NodePath("torso/left_shoulder/left_arm/left_tool_mount"));
    ASSERT_NE(left_mount, nullptr);
    f.editor->SetSelected(left_mount);
    f.Browser()->SetOnlyCompatibleWithSelection(true);
    RenderEditorPanels(f);
    const auto compat_paths = filtered_paths();
    EXPECT_EQ(compat_paths, std::set<std::string>({f.gripper_path, f.suction_path}));
    EXPECT_EQ(compat_paths.count(f.bad_tool_path), 0u);
    EXPECT_EQ(compat_paths.count(f.box_path), 0u);

    // Strict constraint: zero writes inside source project directory!
    EXPECT_EQ(SnapshotProjectFiles(f.project_dir), project_before);
    io.ConfigDebugHighlightIdConflicts = prev_conflicts;
}

TEST(TestEditorAssetBrowser, S246d_2_RealMouseDragMountSwapLossyConfirmAndAtomicUndoRedo) {
    AssetBrowserFixture f("gobot_s246d_2_mouse_drag_mount_swap");
    ImGuiIO& io = ImGui::GetIO();
    const bool prev_conflicts = io.ConfigDebugHighlightIdConflicts;
    io.ConfigDebugHighlightIdConflicts = true;

    ASSERT_TRUE(f.editor->AddSceneToEditedScene(f.bot_path, f.Root()));
    Node* bot = f.editor->GetSelected();
    ASSERT_NE(bot, nullptr);
    auto* left_mount = Object::PointerCastTo<Joint3D>(
            bot->GetNodeOrNull(NodePath("torso/left_shoulder/left_arm/left_tool_mount")));
    auto* right_mount = Object::PointerCastTo<Joint3D>(
            bot->GetNodeOrNull(NodePath("torso/right_shoulder/right_arm/right_tool_mount")));
    ASSERT_NE(left_mount, nullptr);
    ASSERT_NE(right_mount, nullptr);

    // Mount parallel_gripper on right arm first to verify right arm stays isolated during left swap.
    ASSERT_TRUE(f.editor->AddSceneToEditedScene(f.gripper_path, right_mount));
    Node* right_tool = right_mount->GetChild(0);
    ASSERT_NE(right_tool, nullptr);

    // Select left_mount & filter Compatible tools in Asset Browser Grid view.
    f.editor->SetSelected(left_mount);
    f.Browser()->SetOnlyCompatibleWithSelection(true);
    for (int i = 0; i < 3; ++i) {
        RenderEditorPanels(f);
    }

    float g_x0 = 0, g_y0 = 0, g_x1 = 0, g_y1 = 0;
    float m_x0 = 0, m_y0 = 0, m_x1 = 0, m_y1 = 0;
    ASSERT_TRUE(f.Browser()->TryGetLastRenderedItemRect(f.gripper_path, &g_x0, &g_y0, &g_x1, &g_y1));
    ASSERT_TRUE(f.ScenePanel()->TryGetLastRenderedNodeRowRect(
            left_mount->GetInstanceId(), &m_x0, &m_y0, &m_x1, &m_y1));

    // 1. Real ImGui mouse drag from Asset Browser grid card -> SceneTree left_tool_mount row!
    PerformImGuiMouseDrag(f, ImVec2((g_x0 + g_x1) * 0.5f, (g_y0 + g_y1) * 0.5f),
                          ImVec2((m_x0 + m_x1) * 0.5f, (m_y0 + m_y1) * 0.5f));

    ASSERT_EQ(left_mount->GetChildCount(), 1u);
    auto* left_gripper = Object::PointerCastTo<Robot3D>(left_mount->GetChild(0));
    ASSERT_NE(left_gripper, nullptr);
    ASSERT_TRUE(left_gripper->GetSceneInstance().IsValid());
    EXPECT_EQ(left_gripper->GetSceneInstance()->GetPath(), f.gripper_path);
    EXPECT_EQ(f.editor->GetSelected(), left_gripper);

    // 2. Real ImGui mouse drag of suction_pad.jscn from Asset Browser directly onto mounted left_gripper
    //    row in SceneTree -> lossless swap directly via RequestReplaceSceneInstance!
    f.Browser()->SetOnlyCompatibleWithSelection(false);
    f.Browser()->SetCategoryFilter(RoboticsAssetCategory::EndEffectorTool);
    for (int i = 0; i < 3; ++i) {
        RenderEditorPanels(f);
    }

    float s_x0 = 0, s_y0 = 0, s_x1 = 0, s_y1 = 0;
    float t_x0 = 0, t_y0 = 0, t_x1 = 0, t_y1 = 0;
    ASSERT_TRUE(f.Browser()->TryGetLastRenderedItemRect(f.suction_path, &s_x0, &s_y0, &s_x1, &s_y1));
    ASSERT_TRUE(f.ScenePanel()->TryGetLastRenderedNodeRowRect(
            left_gripper->GetInstanceId(), &t_x0, &t_y0, &t_x1, &t_y1));

    PerformImGuiMouseDrag(f, ImVec2((s_x0 + s_x1) * 0.5f, (s_y0 + s_y1) * 0.5f),
                          ImVec2((t_x0 + t_x1) * 0.5f, (t_y0 + t_y1) * 0.5f));

    EXPECT_FALSE(f.editor->HasPendingLossyReplaceConfirmation());
    ASSERT_EQ(left_mount->GetChildCount(), 1u);
    Node* left_suction = left_mount->GetChild(0);
    ASSERT_NE(left_suction, nullptr);
    EXPECT_NE(left_suction, left_gripper);
    ASSERT_TRUE(left_suction->GetSceneInstance().IsValid());
    EXPECT_EQ(left_suction->GetSceneInstance()->GetPath(), f.suction_path);
    EXPECT_EQ(right_mount->GetChild(0), right_tool);  // Right arm untouched!

    // Single Undo restores ParallelGripper; Redo restores SuctionPadTool!
    ASSERT_TRUE(f.Context()->UndoSceneCommand());
    EXPECT_EQ(left_mount->GetChild(0), left_gripper);
    ASSERT_TRUE(f.Context()->RedoSceneCommand());
    EXPECT_EQ(left_mount->GetChild(0), left_suction);

    // 3. Add a local child inside left_suction, then drag parallel_gripper.jscn from Asset Browser
    //    directly onto left_suction in SceneTree -> MUST queue lossy confirmation modal!
    auto* local_tip = Object::New<Node3D>();
    local_tip->SetName("LocalSuctionSensor");
    Node* suction_base = left_suction->GetNodeOrNull(NodePath("suction_base"));
    ASSERT_NE(suction_base, nullptr);
    ASSERT_TRUE(f.Context()->ExecuteSceneCommand(std::make_unique<AddChildNodeCommand>(
            suction_base->GetInstanceId(), local_tip->GetInstanceId(), true)));
    const ObjectID local_tip_id = local_tip->GetInstanceId();

    f.editor->SetSelected(left_suction);
    for (int i = 0; i < 3; ++i) {
        RenderEditorPanels(f);
    }
    ASSERT_TRUE(f.Browser()->TryGetLastRenderedItemRect(f.gripper_path, &g_x0, &g_y0, &g_x1, &g_y1));
    ASSERT_TRUE(f.ScenePanel()->TryGetLastRenderedNodeRowRect(
            left_suction->GetInstanceId(), &t_x0, &t_y0, &t_x1, &t_y1));

    PerformImGuiMouseDrag(f, ImVec2((g_x0 + g_x1) * 0.5f, (g_y0 + g_y1) * 0.5f),
                          ImVec2((t_x0 + t_x1) * 0.5f, (t_y0 + t_y1) * 0.5f));

    ASSERT_TRUE(f.editor->HasPendingLossyReplaceConfirmation());
    EXPECT_EQ(left_mount->GetChild(0), left_suction);  // Tree untouched prior to confirmation!

    ASSERT_TRUE(f.editor->ConfirmPendingLossyReplace());
    ASSERT_EQ(left_mount->GetChildCount(), 1u);
    EXPECT_EQ(left_mount->GetChild(0)->GetSceneInstance()->GetPath(), f.gripper_path);

    // Single Undo restores left_suction AND its local child!
    ASSERT_TRUE(f.Context()->UndoSceneCommand());
    EXPECT_EQ(left_mount->GetChild(0), left_suction);
    Node* restored_tip = left_suction->GetNodeOrNull(NodePath("suction_base/LocalSuctionSensor"));
    ASSERT_NE(restored_tip, nullptr);
    EXPECT_EQ(restored_tip->GetInstanceId(), local_tip_id);

    io.ConfigDebugHighlightIdConflicts = prev_conflicts;
}

TEST(TestEditorAssetBrowser, S246d_3_ViewportDragResolvesMountedToolReplacementAndGhostPreview) {
    AssetBrowserFixture f("gobot_s246d_3_viewport_replace");
    ASSERT_TRUE(f.editor->AddSceneToEditedScene(f.bot_path, f.Root()));
    Node* bot = f.editor->GetSelected();
    auto* left_mount = Object::PointerCastTo<Joint3D>(
            bot->GetNodeOrNull(NodePath("torso/left_shoulder/left_arm/left_tool_mount")));
    ASSERT_NE(left_mount, nullptr);
    ASSERT_TRUE(f.editor->AddSceneToEditedScene(f.gripper_path, left_mount));
    Node* mounted_gripper = left_mount->GetChild(0);
    ASSERT_NE(mounted_gripper, nullptr);

    Camera3D* cam = f.editor->GetNode3dEditor()->GetCamera3D();
    ASSERT_NE(cam, nullptr);
    const ImVec2 vp_pos(0.0f, 0.0f);
    const ImVec2 vp_size(1280.0f, 720.0f);
    ImVec2 mount_screen{};
    ASSERT_TRUE(EditorViewportRenderer::ProjectWorldPoint(
            cam, left_mount->GetGlobalPosition(), vp_pos, vp_size, &mount_screen));

    // Dragging suction_pad.jscn onto occupied left_tool_mount in 3D Viewport resolves as ReplaceMountedInstance!
    const ViewportSceneDropResult swap_drop = SceneAuthoring::ResolveViewportSceneDrop(
            f.suction_path, f.Root(), cam, vp_pos, vp_size, mount_screen, nullptr, "", false);
    EXPECT_TRUE(swap_drop.snapped_to_mount_joint);
    EXPECT_TRUE(swap_drop.validation.valid) << swap_drop.validation.reason;
    EXPECT_EQ(swap_drop.validation.action_kind, SceneDropActionKind::ReplaceMountedInstance);
    EXPECT_EQ(swap_drop.validation.replace_target_node_id, mounted_gripper->GetInstanceId());
    EXPECT_FALSE(swap_drop.validation.replace_requires_confirmation);

    // Ghost preview overlays build non-destructively without modifying SceneTree.
    std::vector<VisualMeshRenderItem> ghost_meshes;
    DebugPrimitivesData debug_prims;
    SceneAuthoring::BuildDropPreviewOverlays(swap_drop, &ghost_meshes, &debug_prims);
    EXPECT_FALSE(ghost_meshes.empty());
    EXPECT_FALSE(debug_prims.Empty());

    // Dragging the SAME scene already mounted is rejected clearly.
    const ViewportSceneDropResult same_drop = SceneAuthoring::ResolveViewportSceneDrop(
            f.gripper_path, f.Root(), cam, vp_pos, vp_size, mount_screen, nullptr, "", false);
    EXPECT_FALSE(same_drop.validation.valid);
    EXPECT_NE(same_drop.validation.reason.find("already mounts"), std::string::npos);

    // Dragging an incompatible multi-root Robot3D is rejected clearly.
    const ViewportSceneDropResult bad_drop = SceneAuthoring::ResolveViewportSceneDrop(
            f.bad_tool_path, f.Root(), cam, vp_pos, vp_size, mount_screen, nullptr, "", false);
    EXPECT_FALSE(bad_drop.validation.valid);
    EXPECT_NE(bad_drop.validation.reason.find("exactly one root Link3D"), std::string::npos);

    // Adding a local child makes Viewport replace preview flag replace_requires_confirmation = true!
    auto* local_child = Object::New<Node3D>();
    local_child->SetName("LocalPayloadFrame");
    ASSERT_TRUE(f.Context()->ExecuteSceneCommand(std::make_unique<AddChildNodeCommand>(
            mounted_gripper->GetNodeOrNull(NodePath("palm"))->GetInstanceId(),
            local_child->GetInstanceId(), true)));
    const ViewportSceneDropResult lossy_drop = SceneAuthoring::ResolveViewportSceneDrop(
            f.suction_path, f.Root(), cam, vp_pos, vp_size, mount_screen, nullptr, "", false);
    EXPECT_TRUE(lossy_drop.validation.valid);
    EXPECT_EQ(lossy_drop.validation.action_kind, SceneDropActionKind::ReplaceMountedInstance);
    EXPECT_TRUE(lossy_drop.validation.replace_requires_confirmation);
}

TEST(TestEditorAssetBrowser, S246d_4_MeshMaterialAndInMemoryUrdfMjcfDragDropUndoAndPlayGuard) {
    AssetBrowserFixture f("gobot_s246d_4_mesh_mat_urdf_mjcf");
    const auto project_before = SnapshotProjectFiles(f.project_dir);

    // 1. Real ImGui mouse drag of .obj Mesh from Asset Browser -> SceneTree root!
    f.Browser()->SetCategoryFilter(RoboticsAssetCategory::Mesh);
    for (int i = 0; i < 3; ++i) {
        RenderEditorPanels(f);
    }
    float mx0 = 0, my0 = 0, mx1 = 0, my1 = 0;
    float rx0 = 0, ry0 = 0, rx1 = 0, ry1 = 0;
    ASSERT_TRUE(f.Browser()->TryGetLastRenderedItemRect(f.mesh_path, &mx0, &my0, &mx1, &my1));
    ASSERT_TRUE(f.ScenePanel()->TryGetLastRenderedNodeRowRect(
            f.Root()->GetInstanceId(), &rx0, &ry0, &rx1, &ry1));

    PerformImGuiMouseDrag(f, ImVec2((mx0 + mx1) * 0.5f, (my0 + my1) * 0.5f),
                          ImVec2((rx0 + rx1) * 0.5f, (ry0 + ry1) * 0.5f));

    auto* mesh_node = Object::PointerCastTo<MeshInstance3D>(f.editor->GetSelected());
    ASSERT_NE(mesh_node, nullptr);
    ASSERT_TRUE(mesh_node->GetMesh().IsValid());
    EXPECT_EQ(mesh_node->GetMesh()->GetPath(), f.mesh_path);

    // Undo / Redo for mesh drag-drop!
    ASSERT_TRUE(f.Context()->UndoSceneCommand());
    EXPECT_EQ(f.Root()->GetChildCount(), 0u);
    ASSERT_TRUE(f.Context()->RedoSceneCommand());
    EXPECT_EQ(f.Root()->GetChildCount(), 1u);
    mesh_node = Object::PointerCastTo<MeshInstance3D>(f.Root()->GetChild(0));
    ASSERT_NE(mesh_node, nullptr);

    // 2. Real ImGui mouse drag of .jres Material from Asset Browser -> MeshInstance3D row in SceneTree!
    f.Browser()->SetCategoryFilter(RoboticsAssetCategory::Material);
    for (int i = 0; i < 3; ++i) {
        RenderEditorPanels(f);
    }
    float mat_x0 = 0, mat_y0 = 0, mat_x1 = 0, mat_y1 = 0;
    float mn_x0 = 0, mn_y0 = 0, mn_x1 = 0, mn_y1 = 0;
    ASSERT_TRUE(f.Browser()->TryGetLastRenderedItemRect(f.mat_path, &mat_x0, &mat_y0, &mat_x1, &mat_y1));
    ASSERT_TRUE(f.ScenePanel()->TryGetLastRenderedNodeRowRect(
            mesh_node->GetInstanceId(), &mn_x0, &mn_y0, &mn_x1, &mn_y1));

    EXPECT_FALSE(mesh_node->GetMaterial().IsValid());
    PerformImGuiMouseDrag(f, ImVec2((mat_x0 + mat_x1) * 0.5f, (mat_y0 + mat_y1) * 0.5f),
                          ImVec2((mn_x0 + mn_x1) * 0.5f, (mn_y0 + mn_y1) * 0.5f));

    ASSERT_TRUE(mesh_node->GetMaterial().IsValid());
    EXPECT_EQ(mesh_node->GetMaterial()->GetPath(), f.mat_path);

    // Undo restores cleared material; dropping material onto non-MeshInstance3D root fails cleanly.
    ASSERT_TRUE(f.Context()->UndoSceneCommand());
    EXPECT_FALSE(mesh_node->GetMaterial().IsValid());
    std::string mat_err;
    EXPECT_FALSE(f.editor->ApplyMaterialToNode(f.Root(), f.mat_path, &mat_err));
    EXPECT_FALSE(mat_err.empty());

    // 3. Real ImGui mouse drag of URDF from Asset Browser -> SceneTree root (in-memory, zero disk writes!).
    f.Browser()->SetCategoryFilter(RoboticsAssetCategory::RobotModelSource);
    for (int i = 0; i < 3; ++i) {
        RenderEditorPanels(f);
    }
    float ux0 = 0, uy0 = 0, ux1 = 0, uy1 = 0;
    ASSERT_TRUE(f.Browser()->TryGetLastRenderedItemRect(f.urdf_path, &ux0, &uy0, &ux1, &uy1));
    ASSERT_TRUE(f.ScenePanel()->TryGetLastRenderedNodeRowRect(
            f.Root()->GetInstanceId(), &rx0, &ry0, &rx1, &ry1));

    PerformImGuiMouseDrag(f, ImVec2((ux0 + ux1) * 0.5f, (uy0 + uy1) * 0.5f),
                          ImVec2((rx0 + rx1) * 0.5f, (ry0 + ry1) * 0.5f));

    Node* imported_urdf = f.editor->GetSelected();
    ASSERT_NE(imported_urdf, nullptr);
    EXPECT_NE(Object::PointerCastTo<Robot3D>(imported_urdf), nullptr);
    EXPECT_FALSE(imported_urdf->GetSceneInstance().IsValid());  // D3 Option A: in-memory, not fake .jscn ref
    EXPECT_EQ(SnapshotProjectFiles(f.project_dir), project_before);  // Zero implicit .jscn written!

    // Single Undo removes imported URDF robot cleanly.
    const std::size_t children_after_urdf = f.Root()->GetChildCount();
    ASSERT_TRUE(f.Context()->UndoSceneCommand());
    EXPECT_EQ(f.Root()->GetChildCount(), children_after_urdf - 1u);

    // 4. MJCF handling: works in-memory with zero disk writes when MuJoCo is enabled, else explicitly disabled.
    const auto* mjcf_entry = f.Browser()->GetSnapshot()->FindByResPath(f.mjcf_path);
    ASSERT_NE(mjcf_entry, nullptr);
    std::string mjcf_err;
    if (ResourceFormatLoaderMJCF::IsMuJoCoAvailable()) {
        EXPECT_TRUE(AssetBrowserPanel::IsAssetDragSupported(*mjcf_entry, &mjcf_err));
        ASSERT_TRUE(f.editor->ImportRobotModelToEditedSceneAtTransform(
                f.mjcf_path, f.Root(), Affine3::Identity(), false, &mjcf_err))
                << mjcf_err;
        EXPECT_EQ(SnapshotProjectFiles(f.project_dir), project_before);
        ASSERT_TRUE(f.Context()->UndoSceneCommand());
    } else {
        EXPECT_FALSE(AssetBrowserPanel::IsAssetDragSupported(*mjcf_entry, &mjcf_err));
        EXPECT_NE(mjcf_err.find("GOB_BUILD_MUJOCO=ON"), std::string::npos);
        EXPECT_FALSE(f.editor->ImportRobotModelToEditedSceneAtTransform(
                f.mjcf_path, f.Root(), Affine3::Identity(), false, &mjcf_err));
        EXPECT_NE(mjcf_err.find("GOB_BUILD_MUJOCO=ON"), std::string::npos);
    }

    // 5. Play Mode guard blocks all Asset Browser scene-mutation drop operations cleanly.
    ASSERT_TRUE(f.editor->StartScenePlaySession());
    std::string play_err;
    EXPECT_FALSE(f.editor->AddMeshToEditedSceneAtTransform(
            f.mesh_path, f.Root(), Affine3::Identity(), false, &play_err));
    EXPECT_FALSE(f.editor->ApplyMaterialToNode(mesh_node, f.mat_path, &play_err));
    EXPECT_FALSE(f.editor->ImportRobotModelToEditedSceneAtTransform(
            f.urdf_path, f.Root(), Affine3::Identity(), false, &play_err));
    f.editor->StopScenePlaySession();

    EXPECT_EQ(SnapshotProjectFiles(f.project_dir), project_before);
}

TEST(TestEditorAssetBrowser, S246d_5_ExternalModificationDeleteRecreateRefreshInvalidatesTransitiveThumbnails) {
    AssetBrowserFixture f("gobot_s246d_5_refresh_invalidation");

    // Author a 4-level real .jscn/.obj chain:
    //   Mesh (jaw_part.obj) -> Tool (mesh_tool.jscn) -> Robot (chain_robot.jscn) -> Workstation (chain_workstation.jscn)
    // plus an unrelated control asset (cargo_box.jscn).
    const std::string jaw_mesh_res = "res://meshes/jaw_part.obj";
    const std::string mesh_tool_res = "res://assets/mesh_tool.jscn";
    const std::string chain_robot_res = "res://assets/chain_robot.jscn";
    const std::string chain_ws_res = "res://assets/chain_workstation.jscn";
    const std::filesystem::path jaw_mesh_fs = f.project_dir / "meshes/jaw_part.obj";

    WriteTextFile(jaw_mesh_fs,
                  "v 0.0 0.0 0.0\n"
                  "v 0.2 0.0 0.0\n"
                  "v 0.1 0.2 0.0\n"
                  "f 1 2 3\n");

    {
        Ref<Mesh> jaw_mesh = dynamic_pointer_cast<Mesh>(
                ResourceLoader::Load(jaw_mesh_res, "Mesh", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(jaw_mesh.IsValid());
        jaw_mesh->SetPathWithoutCache(jaw_mesh_res);

        auto* tool = Object::New<Robot3D>();
        tool->SetName("MeshTool");
        tool->SetMode(RobotMode::Assembly);
        auto* palm = Object::New<Link3D>();
        palm->SetName("palm");
        palm->SetMass(static_cast<RealType>(0.4));
        palm->SetInertiaDiagonal(Vector3(0.002, 0.002, 0.002));
        auto* mi = Object::New<MeshInstance3D>();
        mi->SetName("jaw_visual");
        mi->SetMesh(jaw_mesh);
        palm->AddChild(mi);
        tool->AddChild(palm);
        ASSERT_TRUE(SaveNodeAsJscn(tool, mesh_tool_res));
    }
    {
        Ref<PackedScene> packed_tool = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(mesh_tool_res, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(packed_tool.IsValid());
        packed_tool->SetPathWithoutCache(mesh_tool_res);

        auto* robot = Object::New<Robot3D>();
        robot->SetName("ChainRobot");
        robot->SetMode(RobotMode::Assembly);
        auto* base = Object::New<Link3D>();
        base->SetName("base");
        base->SetMass(static_cast<RealType>(4.0));
        base->SetInertiaDiagonal(Vector3(0.05, 0.05, 0.05));
        robot->AddChild(base);
        auto* mount = Object::New<Joint3D>();
        mount->SetName("tool_mount");
        mount->SetJointType(JointType::Fixed);
        base->AddChild(mount);
        Node* tool_inst = packed_tool->Instantiate();
        ASSERT_NE(tool_inst, nullptr);
        tool_inst->SetSceneInstance(packed_tool);
        mount->AddChild(tool_inst);
        ASSERT_TRUE(SaveNodeAsJscn(robot, chain_robot_res));
    }
    {
        Ref<PackedScene> packed_robot = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(chain_robot_res, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(packed_robot.IsValid());
        packed_robot->SetPathWithoutCache(chain_robot_res);

        auto* ws = Object::New<Node3D>();
        ws->SetName("ChainWorkstation");
        Node* robot_inst = packed_robot->Instantiate();
        ASSERT_NE(robot_inst, nullptr);
        robot_inst->SetSceneInstance(packed_robot);
        ws->AddChild(robot_inst);
        ASSERT_TRUE(SaveNodeAsJscn(ws, chain_ws_res));
    }

    // Reconfigure thumbnail service with deterministic pixel renderer counting exact GPU renders per asset.
    AssetThumbnailServiceOptions thumb_opts;
    thumb_opts.disk_cache_options.cache_root_dir = (f.base_dir / "refresh_thumb_cache").string();
    thumb_opts.render_config.resolution_px = 32;
    thumb_opts.main_thread_frame_budget_ms = 0.0;
    thumb_opts.max_gpu_renders_per_tick = 8u;
    f.Browser()->ReconfigureThumbnailService(thumb_opts);

    std::map<std::string, int> render_counts;
    f.Browser()->GetThumbnailService().SetPixelRendererOverrideForTesting(
            [&](const std::string&,
                const std::string& res_path,
                AssetFileKind,
                const ThumbnailRenderConfig& cfg,
                ThumbnailPixelBuffer* out,
                std::string*) -> bool {
                const int n = ++render_counts[res_path];
                const int px = static_cast<int>(cfg.ClampedResolutionPx());
                out->width = px;
                out->height = px;
                out->channels = 3;
                out->pixels.assign(
                        static_cast<std::size_t>(px) * static_cast<std::size_t>(px) * 3u,
                        static_cast<std::uint8_t>((n * 37) & 0xFF));
                return true;
            });

    // Show all assets at compact tile size so the entire chain + control asset are visible in Grid view.
    f.Browser()->SetCategoryFilter(RoboticsAssetCategory::All);
    f.Browser()->SetTileSize(64.0f);
    f.Browser()->RefreshIndex(/*force_reparse=*/false);
    ASSERT_TRUE(f.Browser()->WaitForIndexIdleForTesting());

    const auto snap0 = f.Browser()->GetSnapshot();
    ASSERT_NE(snap0, nullptr);
    EXPECT_EQ(snap0->GetTransitiveReverseAssetReferences(jaw_mesh_res),
              std::vector<std::string>({chain_robot_res, chain_ws_res, mesh_tool_res}));

    const std::vector<std::string> all_five = {
            jaw_mesh_res, mesh_tool_res, chain_robot_res, chain_ws_res, f.box_path};
    const std::vector<std::string> parents_and_ctrl = {
            mesh_tool_res, chain_robot_res, chain_ws_res, f.box_path};

    auto drain_ready = [&](const std::vector<std::string>& paths) {
        auto all_ready = [&]() -> bool {
            const auto snap = f.Browser()->GetSnapshot();
            if (!snap) return false;
            for (const std::string& p : paths) {
                const auto* e = snap->FindByResPath(p);
                if (e == nullptr) return false;
                if (f.Browser()->GetThumbnailService().RequestOrGet(p, e->file_kind).state !=
                    AssetThumbnailState::Ready) {
                    return false;
                }
            }
            return true;
        };
        for (int iter = 0; iter < 24; ++iter) {
            RenderEditorPanels(f);
            ASSERT_TRUE(f.Browser()->WaitForThumbnailsIdleForTesting());
            RenderEditorPanels(f);
            if (all_ready()) {
                return;
            }
        }
        ADD_FAILURE() << "Timed out waiting for Asset Browser thumbnails to reach Ready.";
    };

    auto get_key = [&](const std::string& p) -> std::string {
        const auto* e = f.Browser()->GetSnapshot()->FindByResPath(p);
        if (e == nullptr) return {};
        return f.Browser()->GetThumbnailService().RequestOrGet(p, e->file_kind).cache_key;
    };

    // Initial render: all 5 become Ready with 1 render each.
    drain_ready(all_five);
    std::map<std::string, std::string> keys_v1;
    for (const std::string& p : all_five) {
        float x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        EXPECT_TRUE(f.Browser()->TryGetLastRenderedItemRect(p, &x0, &y0, &x1, &y1)) << p;
        EXPECT_EQ(render_counts[p], 1) << p;
        keys_v1[p] = get_key(p);
        EXPECT_FALSE(keys_v1[p].empty()) << p;
    }

    // 1. External edit of leaf mesh (e.g. Blender) + manual RefreshIndex(false) without NotifyAssetModified():
    //    Mesh -> Tool -> Robot -> Workstation MUST all invalidate and re-render; cargo_box MUST stay cached!
    WriteTextFile(jaw_mesh_fs,
                  "v 0.0 0.0 0.0\n"
                  "v 0.5 0.0 0.0\n"
                  "v 0.25 0.5 0.0\n"
                  "f 1 2 3\n# blender v2\n");
    std::filesystem::last_write_time(
            jaw_mesh_fs, std::filesystem::last_write_time(jaw_mesh_fs) + std::chrono::seconds(2));

    f.Browser()->RefreshIndex(/*force_reparse=*/false);
    ASSERT_TRUE(f.Browser()->WaitForIndexIdleForTesting());
    drain_ready(all_five);

    std::map<std::string, std::string> keys_v2;
    for (const std::string& p : {jaw_mesh_res, mesh_tool_res, chain_robot_res, chain_ws_res}) {
        EXPECT_EQ(render_counts[p], 2) << "Expected transitive refresh re-render for " << p;
        keys_v2[p] = get_key(p);
        EXPECT_NE(keys_v2[p], keys_v1[p]) << "Expected updated cache key after external edit for " << p;
    }
    EXPECT_EQ(render_counts[f.box_path], 1) << "Unrelated asset must NOT be spuriously re-rendered!";
    EXPECT_EQ(get_key(f.box_path), keys_v1[f.box_path]);

    // 2. External deletion of leaf mesh + manual RefreshIndex(false):
    //    Tool, Robot, and Workstation MUST invalidate and re-render with updated fallback closure keys.
    ASSERT_TRUE(std::filesystem::remove(jaw_mesh_fs));
    f.Browser()->RefreshIndex(/*force_reparse=*/false);
    ASSERT_TRUE(f.Browser()->WaitForIndexIdleForTesting());
    EXPECT_EQ(f.Browser()->GetSnapshot()->FindByResPath(jaw_mesh_res), nullptr);
    drain_ready(parents_and_ctrl);

    std::map<std::string, std::string> keys_del;
    for (const std::string& p : {mesh_tool_res, chain_robot_res, chain_ws_res}) {
        EXPECT_EQ(render_counts[p], 3) << "Expected transitive invalidation on leaf delete for " << p;
        keys_del[p] = get_key(p);
        EXPECT_NE(keys_del[p], keys_v2[p]) << p;
    }
    EXPECT_EQ(render_counts[f.box_path], 1);

    // 3. External recreation of leaf mesh with v3 content + manual RefreshIndex(false):
    //    Recreated Mesh + Tool + Robot + Workstation MUST all invalidate and render fresh v3 thumbnails!
    WriteTextFile(jaw_mesh_fs,
                  "v 0.0 0.0 0.0\n"
                  "v 0.9 0.0 0.0\n"
                  "v 0.45 0.9 0.0\n"
                  "f 1 2 3\n# recreated v3 geometry\n");
    f.Browser()->RefreshIndex(/*force_reparse=*/false);
    ASSERT_TRUE(f.Browser()->WaitForIndexIdleForTesting());
    ASSERT_NE(f.Browser()->GetSnapshot()->FindByResPath(jaw_mesh_res), nullptr);
    drain_ready(all_five);

    std::map<std::string, std::string> keys_v3;
    EXPECT_EQ(render_counts[jaw_mesh_res], 3);
    keys_v3[jaw_mesh_res] = get_key(jaw_mesh_res);
    EXPECT_NE(keys_v3[jaw_mesh_res], keys_v2[jaw_mesh_res]);
    for (const std::string& p : {mesh_tool_res, chain_robot_res, chain_ws_res}) {
        EXPECT_EQ(render_counts[p], 4) << "Expected transitive invalidation on leaf recreate for " << p;
        keys_v3[p] = get_key(p);
        EXPECT_NE(keys_v3[p], keys_del[p]) << p;
        EXPECT_NE(keys_v3[p], keys_v2[p]) << p;
    }
    EXPECT_EQ(render_counts[f.box_path], 1);

    // 4. Same-size + same-mtime external edit caught by explicit force_reparse=true (Shift+Click Refresh),
    //    while unrelated cargo_box hits content-addressed disk/GPU cache with ZERO extra GPU renders!
    const auto saved_mtime = std::filesystem::last_write_time(jaw_mesh_fs);
    WriteTextFile(jaw_mesh_fs,
                  "v 0.0 0.0 0.0\n"
                  "v 0.8 0.0 0.0\n"
                  "v 0.45 0.9 0.0\n"
                  "f 1 2 3\n# recreated v4 geometry\n");
    std::filesystem::last_write_time(jaw_mesh_fs, saved_mtime);

    f.Browser()->RefreshIndex(/*force_reparse=*/true);
    ASSERT_TRUE(f.Browser()->WaitForIndexIdleForTesting());
    drain_ready(all_five);

    EXPECT_EQ(render_counts[jaw_mesh_res], 4);
    EXPECT_NE(get_key(jaw_mesh_res), keys_v3[jaw_mesh_res]);
    for (const std::string& p : {mesh_tool_res, chain_robot_res, chain_ws_res}) {
        EXPECT_EQ(render_counts[p], 5) << p;
        EXPECT_NE(get_key(p), keys_v3[p]) << p;
    }
    EXPECT_EQ(render_counts[f.box_path], 1) << "Unchanged asset must hit cache with zero re-renders on forced refresh!";
}

TEST(TestEditorAssetBrowser, AssetCompatibilityThumbnailFilteringAndZeroRepeatedLoadErrors) {
    AssetBrowserFixture f("gobot_asset_compat_thumbnail_filter");
    ImGuiIO& io = ImGui::GetIO();
    const bool prev_conflicts = io.ConfigDebugHighlightIdConflicts;
    io.ConfigDebugHighlightIdConflicts = true;

    // Add valid Material base resource, non-Material .jres resources (including Texture2D & Shader
    // which share RoboticsAssetCategory::Material), invalid v3 .jres/.jscn, and enough entries to
    // require multi-row Grid and List scrolling + prefetch across all four thumbnail entry points.
    const std::string base_mat_res = "res://materials/base_material.jres";
    const std::string tex_jres_res = "res://materials/albedo_tex.jres";
    const std::string shader_jres_res = "res://materials/custom_shader.jres";
    const std::string phys_mat_res = "res://materials/friction_phys.jres";
    const std::string terrain_jres_res = "res://terrain/rough_terrain.jres";
    const std::string img_jres_res = "res://textures/parcel_img.jres";
    const std::string png_res = "res://textures/checker.png";
    const std::string invalid_v3_jres_res = "res://evaluation/eval_00.jres";
    const std::string invalid_v3_jscn_res = "res://evaluation/eval_00.jscn";

    WriteTextFile(f.project_dir / "materials/base_material.jres",
                  R"({"__VERSION__":1,"__META_TYPE__":"RESOURCE","__TYPE__":"Material","__RESOURCE__":{"resource_name":"BaseMat"}})");
    WriteTextFile(f.project_dir / "materials/albedo_tex.jres",
                  R"({"__VERSION__":1,"__META_TYPE__":"RESOURCE","__TYPE__":"Texture2D","__RESOURCE__":{"resource_name":"AlbedoTex"}})");
    WriteTextFile(f.project_dir / "materials/custom_shader.jres",
                  R"({"__VERSION__":1,"__META_TYPE__":"RESOURCE","__TYPE__":"Shader","__RESOURCE__":{"resource_name":"CustomShader"}})");
    WriteTextFile(f.project_dir / "materials/friction_phys.jres",
                  R"({"__VERSION__":1,"__META_TYPE__":"RESOURCE","__TYPE__":"PhysicsMaterial3D","__RESOURCE__":{"resource_name":"FrictionPhys"}})");
    WriteTextFile(f.project_dir / "terrain/rough_terrain.jres",
                  R"({"__VERSION__":1,"__META_TYPE__":"RESOURCE","__TYPE__":"TerrainGeneratorConfig","__RESOURCE__":{"seed":71}})");
    WriteTextFile(f.project_dir / "textures/parcel_img.jres",
                  R"({"__VERSION__":1,"__META_TYPE__":"RESOURCE","__TYPE__":"Image","__RESOURCE__":{}})");
    WriteTextFile(f.project_dir / "textures/checker.png", "PNG_STUB");

    std::vector<std::string> blocked_paths = {
            tex_jres_res,
            shader_jres_res,
            phys_mat_res,
            terrain_jres_res,
            img_jres_res,
            f.script_path,
    };
    for (int i = 0; i < 12; ++i) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "evaluation/eval_%02d.jres", i);
        WriteTextFile(f.project_dir / buf,
                      R"({"__VERSION__":3,"__META_TYPE__":"RESOURCE","__TYPE__":"TerrainGeneratorConfig","__RESOURCE__":{"seed":71}})");
        blocked_paths.push_back(std::string("res://") + buf);

        std::snprintf(buf, sizeof(buf), "evaluation/eval_%02d.jscn", i);
        WriteTextFile(f.project_dir / buf,
                      R"({"__VERSION__":3,"__META_TYPE__":"SCENE","__TYPE__":"PackedScene","__NODES__":[{"type":"Node3D","name":"Eval","parent":-1,"properties":{}}]})");
        blocked_paths.push_back(std::string("res://") + buf);
    }

    const auto project_before = SnapshotProjectFiles(f.project_dir);

    AssetThumbnailServiceOptions thumb_opts;
    thumb_opts.disk_cache_options.cache_root_dir = (f.base_dir / "compat_thumb_cache").string();
    thumb_opts.render_config.resolution_px = 32;
    thumb_opts.main_thread_frame_budget_ms = 0.0;
    thumb_opts.max_gpu_renders_per_tick = 16u;
    f.Browser()->ReconfigureThumbnailService(thumb_opts);

    std::mutex counts_mutex;
    std::map<std::string, int> lookup_counts;
    std::map<std::string, int> render_counts;
    f.Browser()->GetThumbnailService().SetLookupStartHookForTesting(
            [&](const ThumbnailLookupRequest& req) {
                std::lock_guard<std::mutex> lock(counts_mutex);
                ++lookup_counts[req.res_path];
            });
    f.Browser()->GetThumbnailService().SetPixelRendererOverrideForTesting(
            [&](const std::string&,
                const std::string& res_path,
                AssetFileKind,
                const ThumbnailRenderConfig& cfg,
                ThumbnailPixelBuffer* out,
                std::string*) -> bool {
                {
                    std::lock_guard<std::mutex> lock(counts_mutex);
                    ++render_counts[res_path];
                }
                const int px = static_cast<int>(cfg.ClampedResolutionPx());
                out->width = px;
                out->height = px;
                out->channels = 3;
                out->pixels.assign(static_cast<std::size_t>(px) * static_cast<std::size_t>(px) * 3u, 180u);
                return true;
            });

    f.Browser()->SetCategoryFilter(RoboticsAssetCategory::All);
    f.Browser()->SetSortField(AssetSortField::NameAsc);
    f.Browser()->SetTileSize(72.0f);
    f.Browser()->SetShowDetailsDrawer(true);
    f.Browser()->RefreshIndex(/*force_reparse=*/false);
    ASSERT_TRUE(f.Browser()->WaitForIndexIdleForTesting());

    const auto snap = f.Browser()->GetSnapshot();
    ASSERT_NE(snap, nullptr);

    // 1. Direct contract assertions on CanRequestThumbnail / IsAssetDragSupported / DragDropPayloadTypeForEntry.
    const auto* pbr_entry = snap->FindByResPath(f.mat_path);
    const auto* base_mat_entry = snap->FindByResPath(base_mat_res);
    const auto* tex_entry = snap->FindByResPath(tex_jres_res);
    const auto* shader_entry = snap->FindByResPath(shader_jres_res);
    const auto* phys_entry = snap->FindByResPath(phys_mat_res);
    const auto* terrain_entry = snap->FindByResPath(terrain_jres_res);
    const auto* img_jres_entry = snap->FindByResPath(img_jres_res);
    const auto* png_entry = snap->FindByResPath(png_res);
    const auto* mesh_entry = snap->FindByResPath(f.mesh_path);
    const auto* scene_entry = snap->FindByResPath(f.box_path);
    const auto* bad_jres_entry = snap->FindByResPath(invalid_v3_jres_res);
    const auto* bad_jscn_entry = snap->FindByResPath(invalid_v3_jscn_res);
    ASSERT_NE(pbr_entry, nullptr);
    ASSERT_NE(base_mat_entry, nullptr);
    ASSERT_NE(tex_entry, nullptr);
    ASSERT_NE(shader_entry, nullptr);
    ASSERT_NE(phys_entry, nullptr);
    ASSERT_NE(terrain_entry, nullptr);
    ASSERT_NE(img_jres_entry, nullptr);
    ASSERT_NE(png_entry, nullptr);
    ASSERT_NE(mesh_entry, nullptr);
    ASSERT_NE(scene_entry, nullptr);
    ASSERT_NE(bad_jres_entry, nullptr);
    ASSERT_NE(bad_jscn_entry, nullptr);

    // Allowed thumbnail candidates: valid scenes, meshes, images, and Material/derived .jres.
    EXPECT_TRUE(AssetBrowserPanel::CanRequestThumbnail(*pbr_entry));
    EXPECT_TRUE(AssetBrowserPanel::CanRequestThumbnail(*base_mat_entry));
    EXPECT_TRUE(AssetBrowserPanel::CanRequestThumbnail(*scene_entry));
    EXPECT_TRUE(AssetBrowserPanel::CanRequestThumbnail(*mesh_entry));
    EXPECT_TRUE(AssetBrowserPanel::CanRequestThumbnail(*png_entry));

    // Blocked thumbnail candidates: Texture/Shader .jres (despite Material category!), TerrainGeneratorConfig,
    // PhysicsMaterial3D, Image .jres, and every parse_ok=false document.
    EXPECT_EQ(tex_entry->category, RoboticsAssetCategory::Material);
    EXPECT_EQ(shader_entry->category, RoboticsAssetCategory::Material);
    EXPECT_FALSE(AssetBrowserPanel::CanRequestThumbnail(*tex_entry));
    EXPECT_FALSE(AssetBrowserPanel::CanRequestThumbnail(*shader_entry));
    EXPECT_FALSE(AssetBrowserPanel::CanRequestThumbnail(*phys_entry));
    EXPECT_FALSE(AssetBrowserPanel::CanRequestThumbnail(*terrain_entry));
    EXPECT_FALSE(AssetBrowserPanel::CanRequestThumbnail(*img_jres_entry));
    EXPECT_FALSE(bad_jres_entry->parse_ok);
    EXPECT_FALSE(bad_jscn_entry->parse_ok);
    EXPECT_FALSE(AssetBrowserPanel::CanRequestThumbnail(*bad_jres_entry));
    EXPECT_FALSE(AssetBrowserPanel::CanRequestThumbnail(*bad_jscn_entry));

    std::string reason;
    EXPECT_FALSE(AssetBrowserPanel::IsAssetDragSupported(*bad_jres_entry, &reason));
    EXPECT_FALSE(reason.empty());
    reason.clear();
    EXPECT_FALSE(AssetBrowserPanel::IsAssetDragSupported(*bad_jscn_entry, &reason));
    EXPECT_FALSE(reason.empty());
    EXPECT_STREQ(AssetBrowserPanel::DragDropPayloadTypeForEntry(*pbr_entry), "GobotMaterialResource");
    EXPECT_STREQ(AssetBrowserPanel::DragDropPayloadTypeForEntry(*tex_entry), "AssetFile");
    EXPECT_STREQ(AssetBrowserPanel::DragDropPayloadTypeForEntry(*shader_entry), "AssetFile");
    EXPECT_STREQ(AssetBrowserPanel::DragDropPayloadTypeForEntry(*phys_entry), "AssetFile");
    EXPECT_STREQ(AssetBrowserPanel::DragDropPayloadTypeForEntry(*bad_jscn_entry), "AssetFile");

    auto scroll_asset_browser = [&](float scroll_fraction) {
        ImGuiContext* ctx = ImGui::GetCurrentContext();
        if (ctx == nullptr) return;
        for (::ImGuiWindow* win : ctx->Windows) {
            if (win == nullptr || win->Name == nullptr) continue;
            const std::string_view name(win->Name);
            if (name.find("##AssetBrowserCenterPane") != std::string_view::npos ||
                name.find("##AssetBrowserListTable") != std::string_view::npos) {
                ImGui::SetScrollY(win, win->ScrollMax.y * scroll_fraction);
            }
        }
    };

    // 2. Continuous Grid scrolling (exercising both Visible cards and Prefetch rows),
    //    List view switching + scrolling, and Details preview selection across ALL blocked & valid assets.
    for (int cycle = 0; cycle < 2; ++cycle) {
        f.Browser()->SetViewMode(AssetBrowserPanel::ViewMode::Grid);
        for (float frac : {0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 0.5f, 0.0f}) {
            scroll_asset_browser(frac);
            RenderEditorPanels(f);
            ASSERT_TRUE(f.Browser()->WaitForThumbnailsIdleForTesting());
            RenderEditorPanels(f);
        }

        f.Browser()->SetViewMode(AssetBrowserPanel::ViewMode::List);
        for (float frac : {0.0f, 0.35f, 0.7f, 1.0f, 0.0f}) {
            scroll_asset_browser(frac);
            RenderEditorPanels(f);
            ASSERT_TRUE(f.Browser()->WaitForThumbnailsIdleForTesting());
            RenderEditorPanels(f);
        }

        for (const std::string& p : {invalid_v3_jres_res,
                                     invalid_v3_jscn_res,
                                     tex_jres_res,
                                     shader_jres_res,
                                     phys_mat_res,
                                     terrain_jres_res,
                                     img_jres_res,
                                     f.mat_path,
                                     base_mat_res,
                                     f.box_path,
                                     f.mesh_path,
                                     png_res}) {
            f.Browser()->SetSelectedAssetPath(p);
            RenderEditorPanels(f);
            ASSERT_TRUE(f.Browser()->WaitForThumbnailsIdleForTesting());
            RenderEditorPanels(f);
        }
    }

    // 3. Verify ZERO thumbnail lookup/render requests ever reached the service for invalid or unsupported assets,
    //    while valid Material, PBRMaterial3D, scene, mesh, and image assets reached Ready cleanly.
    {
        std::lock_guard<std::mutex> lock(counts_mutex);
        for (const std::string& p : blocked_paths) {
            EXPECT_EQ(lookup_counts[p], 0) << "Blocked asset must NEVER enter thumbnail queue: " << p;
            EXPECT_EQ(render_counts[p], 0) << "Blocked asset must NEVER be rendered: " << p;
        }
        for (const std::string& p : {f.mat_path, base_mat_res, f.box_path, f.mesh_path, png_res}) {
            EXPECT_GE(lookup_counts[p], 1) << "Valid asset should request thumbnail: " << p;
            EXPECT_GE(render_counts[p], 1) << "Valid asset should render thumbnail: " << p;
        }
    }
    for (const std::string& p : {f.mat_path, base_mat_res, f.box_path, f.mesh_path, png_res}) {
        const auto* e = snap->FindByResPath(p);
        ASSERT_NE(e, nullptr) << p;
        EXPECT_EQ(f.Browser()->GetThumbnailService().RequestOrGet(p, e->file_kind).state,
                  AssetThumbnailState::Ready) << p;
    }

    // 4. Fixing an invalid v3 .jres into a valid v1 PBRMaterial3D on disk + Refresh transitions cleanly to Ready.
    EXPECT_EQ(SnapshotProjectFiles(f.project_dir), project_before);
    WriteTextFile(f.project_dir / "evaluation/eval_00.jres",
                  R"({"__VERSION__":1,"__META_TYPE__":"RESOURCE","__TYPE__":"PBRMaterial3D","__RESOURCE__":{"resource_name":"FixedMat"}})");
    std::filesystem::last_write_time(
            f.project_dir / "evaluation/eval_00.jres",
            std::filesystem::last_write_time(f.project_dir / "evaluation/eval_00.jres") +
                    std::chrono::seconds(2));
    f.Browser()->RefreshIndex(/*force_reparse=*/false);
    ASSERT_TRUE(f.Browser()->WaitForIndexIdleForTesting());
    const auto snap_fixed = f.Browser()->GetSnapshot();
    ASSERT_NE(snap_fixed, nullptr);
    const auto* fixed_entry = snap_fixed->FindByResPath(invalid_v3_jres_res);
    ASSERT_NE(fixed_entry, nullptr);
    EXPECT_TRUE(fixed_entry->parse_ok);
    EXPECT_TRUE(AssetBrowserPanel::CanRequestThumbnail(*fixed_entry));
    f.Browser()->SetSelectedAssetPath(invalid_v3_jres_res);
    for (int iter = 0; iter < 8; ++iter) {
        RenderEditorPanels(f);
        ASSERT_TRUE(f.Browser()->WaitForThumbnailsIdleForTesting());
        RenderEditorPanels(f);
    }
    EXPECT_EQ(f.Browser()->GetThumbnailService()
                      .RequestOrGet(invalid_v3_jres_res, fixed_entry->file_kind)
                      .state,
              AssetThumbnailState::Ready);

    io.ConfigDebugHighlightIdConflicts = prev_conflicts;
}

} // namespace
