/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "editor_test_helpers.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

#include "gobot/core/os/input.hpp"
#include "gobot/editor/drag_transaction_controller.hpp"
#include "gobot/editor/motion_planning_session.hpp"
#include "gobot/editor/scene_play_session.hpp"
#include "gobot/physics/backends/null_physics_world.hpp"
#include "gobot/scene/camera_3d.hpp"
#include "gobot/scene/collision_shape_3d.hpp"
#include "gobot/scene/physics_settings.hpp"
#include "gobot/scene/resources/box_shape_3d.hpp"
#include "gobot/simulation/external_simulation_driver.hpp"

using gobot::test_editor::ContainsName;
using gobot::test_editor::FindInspectorPropertyEditor;

TEST(TestEditorInteractions, p13c_play_selection_tracks_object_id_and_clears_when_runtime_node_deleted) {
    using namespace gobot;

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    Node* edited_root = editor->GetEditedSceneRoot();

    auto* edited_mesh = Object::New<MeshInstance3D>();
    edited_mesh->SetName("MeshA");
    edited_mesh->SetMesh(MakeRef<BoxMesh>());
    edited_root->AddChild(edited_mesh);

    auto* edited_parent = edited_root->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);

    editor->SetSelected(edited_mesh);
    ASSERT_TRUE(editor->StartScenePlaySession());
    Node* runtime_root = editor->GetActiveSceneRoot();
    Node* runtime_mesh = editor->GetSelected();
    ASSERT_NE(runtime_root, nullptr);
    ASSERT_NE(runtime_mesh, nullptr);
    ASSERT_TRUE(editor->IsRuntimeNode(runtime_mesh));

    // 1. Deleting the currently selected runtime node must cause GetSelected() to return nullptr (never dangling).
    const ObjectID deleted_id = runtime_mesh->GetInstanceId();
    runtime_root->RemoveChild(runtime_mesh);
    Object::Delete(runtime_mesh);
    EXPECT_EQ(ObjectDB::GetInstance(deleted_id), nullptr);
    EXPECT_EQ(editor->GetSelected(), nullptr);

    // 2. Detaching a selected runtime node from the runtime tree also clears GetSelected() during Play Mode.
    auto* runtime_temp = Object::New<Node3D>();
    runtime_temp->SetName("RuntimeTemp");
    runtime_root->AddChild(runtime_temp);
    editor->SetSelected(runtime_temp);
    ASSERT_EQ(editor->GetSelected(), runtime_temp);
    runtime_root->RemoveChild(runtime_temp);
    EXPECT_EQ(editor->GetSelected(), nullptr);
    Object::Delete(runtime_temp);

    // 3. ResetScenePlaySession and StopScenePlaySession succeed safely after selected runtime node deletion.
    ASSERT_TRUE(editor->ResetScenePlaySession());
    EXPECT_EQ(editor->GetSelected(), nullptr);
    editor->StopScenePlaySession();
    EXPECT_EQ(editor->GetSelected(), edited_root);

    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, p13c_inspector_sharing_scan_skips_non_resource_containers) {
    using namespace gobot;

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    Node* edited_root = editor->GetEditedSceneRoot();

    auto mat = MakeRef<PBRMaterial3D>();
    auto* mesh_node = Object::New<MeshInstance3D>();
    mesh_node->SetName("HeroMesh");
    mesh_node->SetMesh(MakeRef<BoxMesh>());
    mesh_node->SetMaterial(mat);
    edited_root->AddChild(mesh_node);

    auto* terrain = Object::New<Terrain3D>();
    terrain->SetName("HeavyTerrain");
    TerrainMeshPatch patch;
    patch.vertices = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}};
    patch.indices = {0, 1, 2};
    terrain->SetMeshPatches({patch});
    edited_root->AddChild(terrain);

    auto* probe_node = Object::New<SharingScanContainerProbeNode>();
    probe_node->SetName("ContainerProbe");
    probe_node->SetHeavyPatches({patch});
    edited_root->AddChild(probe_node);

    SharingScanContainerProbeNode::non_resource_getter_calls = 0;
    SharingScanContainerProbeNode::resource_container_getter_calls = 0;

    // Scanning scene sharing must NOT invoke getters for non-resource containers like std::vector<TerrainMeshPatch>.
    const auto exclusive_info = EditorPropertyResource::InspectResourceSharing(
            mat.Get(), mesh_node, "material", edited_root);
    EXPECT_FALSE(exclusive_info.is_shared);
    EXPECT_EQ(SharingScanContainerProbeNode::non_resource_getter_calls, 0);
    EXPECT_GT(SharingScanContainerProbeNode::resource_container_getter_calls, 0);

    // Containers that DO hold Ref<Resource> elements are still scanned and lock shared resources.
    SharingScanContainerProbeNode::non_resource_getter_calls = 0;
    SharingScanContainerProbeNode::resource_container_getter_calls = 0;
    probe_node->SetMaterialList({mat});
    const auto shared_info = EditorPropertyResource::InspectResourceSharing(
            mat.Get(), mesh_node, "material", edited_root);
    EXPECT_TRUE(shared_info.is_shared);
    EXPECT_TRUE(shared_info.is_referenced_elsewhere_in_scene);
    EXPECT_EQ(SharingScanContainerProbeNode::non_resource_getter_calls, 0);
    EXPECT_GT(SharingScanContainerProbeNode::resource_container_getter_calls, 0);

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, p13c_editor_pause_and_resume_preserves_declared_play_backend_and_world) {
    using namespace gobot;

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_p13c_editor_pause_resume_declared_backend";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);

    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE, 1);
    setenv("PYTHONPATH", GOBOT_TEST_PYTHON_PATH, 1);
    setenv("HOME", "/tmp/gobot-test-home", 1);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;

    Node* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);
    Node* edited_parent = edited_root->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);

    const std::string source =
            "import gobot\n"
            "class Script(gobot.NodeScript):\n"
            "    play_backend = gobot.PhysicsBackendType.Null\n";
    {
        std::ofstream script_out(project_dir / "declare_null.py");
        ASSERT_TRUE(script_out.good());
        script_out << source;
    }
    auto script = MakeRef<PythonScript>();
    script->SetPath("res://declare_null.py", false);
    script->SetSourceCode(source);
    edited_root->SetScript(script);

    // 1. Fresh Editor::PlayScene() applies declared Null backend and builds a Null physics world.
    ASSERT_TRUE(editor->PlayScene()) << editor->GetScenePlaySessionLastError();
    EXPECT_TRUE(editor->IsScenePlaySessionRunning());
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_FALSE(simulation.IsPaused());
    ASSERT_TRUE(simulation.HasWorld());
    PhysicsWorld* initial_world = simulation.GetWorld().Get();
    Node* initial_runtime_root = editor->GetActiveSceneRoot();
    ASSERT_NE(initial_world, nullptr);
    ASSERT_NE(initial_runtime_root, nullptr);

    // 2. Pause -> Step -> Resume via Editor::PlayScene() must reuse the existing world and Null backend.
    ASSERT_TRUE(editor->PauseScene());
    EXPECT_TRUE(simulation.IsPaused());
    EXPECT_TRUE(editor->IsScenePlaySessionRunning());
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::Null);

    ASSERT_TRUE(editor->StepScene());
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_EQ(simulation.GetWorld().Get(), initial_world);
    EXPECT_EQ(simulation.GetFrameCount(), 1u);

    ASSERT_TRUE(editor->PlayScene()) << editor->GetScenePlaySessionLastError();
    EXPECT_TRUE(editor->IsScenePlaySessionRunning());
    EXPECT_FALSE(simulation.IsPaused());
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_EQ(simulation.GetWorld().Get(), initial_world);
    EXPECT_EQ(editor->GetActiveSceneRoot(), initial_runtime_root);
    EXPECT_EQ(simulation.GetFrameCount(), 1u);

    // 3. ResetScenePlaySession() also preserves the declared Null backend on the fresh runtime clone.
    ASSERT_TRUE(editor->ResetScenePlaySession()) << editor->GetScenePlaySessionLastError();
    EXPECT_TRUE(editor->IsScenePlaySessionRunning());
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_TRUE(simulation.HasWorld());

    // 4. StopScene() stops the session and restores the prior backend (MuJoCoCpu when available).
    ASSERT_TRUE(editor->StopScene());
    EXPECT_FALSE(editor->IsScenePlaySessionRunning());
    const PhysicsBackendInfo mujoco_info = PhysicsServer::GetBackendInfo(PhysicsBackendType::MuJoCoCpu);
    if (mujoco_info.available) {
        EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::MuJoCoCpu);
    }

    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    std::filesystem::remove_all(project_dir);
}

TEST(TestEditorInteractions, p13c_physics_panel_draw_preserves_stop_backend_restoration) {
    using namespace gobot;

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_p13c_physics_panel_draw_backend";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);

    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE, 1);
    setenv("PYTHONPATH", GOBOT_TEST_PYTHON_PATH, 1);
    setenv("HOME", "/tmp/gobot-test-home", 1);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();

    auto& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = ImVec2(800.0f, 600.0f);
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    auto* panel = Object::New<PhysicsPanel>();
    auto draw_panel = [&]() {
        ImGui::NewFrame();
        ImGui::Begin("PhysicsPanelTest");
        panel->OnImGuiContent();
        ImGui::End();
        ImGui::EndFrame();
    };

    Node* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);
    Node* edited_parent = edited_root->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);

    const std::string source =
            "import gobot\n"
            "class Script(gobot.NodeScript):\n"
            "    play_backend = gobot.PhysicsBackendType.Null\n";
    {
        std::ofstream script_out(project_dir / "declare_null.py");
        ASSERT_TRUE(script_out.good());
        script_out << source;
    }
    auto script = MakeRef<PythonScript>();
    script->SetPath("res://declare_null.py", false);
    script->SetSourceCode(source);
    edited_root->SetScript(script);

    simulation.SetBackendType(PhysicsBackendType::MuJoCoCpu);
    draw_panel();
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::MuJoCoCpu);
    EXPECT_EQ(panel->GetSelectedBackend(), PhysicsBackendType::MuJoCoCpu);
    EXPECT_EQ(panel->GetDisplayedBackend(), PhysicsBackendType::MuJoCoCpu);

    // During Play (and Pause), PhysicsPanel displays the runtime Null backend without clobbering
    // the pre-Play selection or mutating SimulationServer.
    ASSERT_TRUE(editor->PlayScene()) << editor->GetScenePlaySessionLastError();
    draw_panel();
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_EQ(panel->GetDisplayedBackend(), PhysicsBackendType::Null);
    EXPECT_EQ(panel->GetSelectedBackend(), PhysicsBackendType::MuJoCoCpu);

    ASSERT_TRUE(editor->PauseScene());
    draw_panel();
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_EQ(panel->GetDisplayedBackend(), PhysicsBackendType::Null);
    EXPECT_EQ(panel->GetSelectedBackend(), PhysicsBackendType::MuJoCoCpu);

    // After StopScene() restores MuJoCoCpu, redrawing PhysicsPanel must NOT overwrite it back to Null.
    ASSERT_TRUE(editor->StopScene());
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::MuJoCoCpu);
    draw_panel();
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::MuJoCoCpu);
    EXPECT_EQ(panel->GetSelectedBackend(), PhysicsBackendType::MuJoCoCpu);
    EXPECT_EQ(panel->GetDisplayedBackend(), PhysicsBackendType::MuJoCoCpu);

    // Passive redraws when idle also never overwrite an externally selected backend.
    simulation.SetBackendType(PhysicsBackendType::Null);
    draw_panel();
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_EQ(panel->GetSelectedBackend(), PhysicsBackendType::Null);
    EXPECT_EQ(panel->GetDisplayedBackend(), PhysicsBackendType::Null);

    Object::Delete(panel);
    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    std::filesystem::remove_all(project_dir);
}

TEST(TestEditorInteractions, physics_panel_debug_toggle_preserves_pending_build_time_settings) {
#ifdef GOBOT_HAS_MUJOCO
    using namespace gobot;

    SimulationServer simulation(PhysicsBackendType::MuJoCoCpu, false);

    auto* world = Object::New<Node3D>();
    world->SetName("panel_dbg_world");
    auto* robot = Object::New<Robot3D>();
    robot->SetName("bot");
    auto* link = Object::New<Link3D>();
    link->SetName("base");
    auto* shape = Object::New<CollisionShape3D>();
    shape->SetName("col");
    auto box = MakeRef<BoxShape3D>();
    box->SetSize(Vector3{0.1, 0.1, 0.1});
    shape->SetShape(box);
    link->AddChild(shape);
    robot->AddChild(link);
    world->AddChild(robot);

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetMemorySizeMb(8);
    ps->SetDynamicAttachmentPoolMode(DynamicAttachmentPoolMode::Explicit);
    ps->SetWeldSlotCapacity(2);
    ps->SetConnectSlotCapacity(1);
    world->AddChild(ps);

    ASSERT_TRUE(simulation.BuildWorldFromScene(world)) << simulation.GetLastError();

    // Stage build-time settings for next rebuild: 32 MiB arena and 4/2 attachment pool slots.
    MuJoCoSolverSettings mem_override = simulation.GetConfiguredPhysicsSettings().mujoco_solver;
    mem_override.memory_size_mb = 32;
    PhysicsWorldSettingsOverrideMask mem_mask;
    mem_mask.memory_size_mb = true;
    simulation.SetMuJoCoSolverSettingsMasked(mem_override, mem_mask);
    simulation.SetDynamicAttachmentPoolSettings(DynamicAttachmentPoolSettings::Explicit(4, 2));
    ASSERT_TRUE(simulation.HasPendingBuildTimePhysicsSettings());
    ASSERT_FALSE(simulation.GetEffectivePhysicsSettings().debug_draw_contacts);

    // Click the real PhysicsPanel "Contact points / normals" checkbox via ImGui pointer events.
    ImGuiContext* prev_ctx = ImGui::GetCurrentContext();
    ImGuiContext* ctx = ImGui::CreateContext();
    ImGui::SetCurrentContext(ctx);
    auto& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = ImVec2(640.0f, 480.0f);
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    ImVec2 checkbox_pos(0.0f, 0.0f);
    auto render_frame = [&]() {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(400.0f, 240.0f), ImGuiCond_Always);
        ImGui::Begin("PhysicsPanelDebugTest");
        checkbox_pos = ImGui::GetCursorScreenPos();
        PhysicsPanel::DrawDebugVisualizationControls(&simulation);
        ImGui::End();
        ImGui::EndFrame();
    };

    render_frame();
    const ImVec2 click_pos(checkbox_pos.x + 8.0f, checkbox_pos.y + 8.0f);
    io.AddMousePosEvent(click_pos.x, click_pos.y);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_frame();

    ImGui::DestroyContext(ctx);
    ImGui::SetCurrentContext(prev_ctx);

    EXPECT_TRUE(simulation.GetEffectivePhysicsSettings().debug_draw_contacts);
    EXPECT_TRUE(simulation.HasPendingBuildTimePhysicsSettings());
    EXPECT_EQ(simulation.GetConfiguredPhysicsSettings().mujoco_solver.memory_size_mb, 32);
    EXPECT_EQ(simulation.GetConfiguredPhysicsSettings().dynamic_attachment_pool.weld_slot_capacity, 4u);
    EXPECT_EQ(simulation.GetConfiguredPhysicsSettings().dynamic_attachment_pool.connect_slot_capacity, 2u);

    // Rebuild must honor the staged 32 MiB arena and 4/2 slots instead of reverting to 8 MiB / 2/1.
    ASSERT_TRUE(simulation.BuildWorldFromScene(world)) << simulation.GetLastError();
    EXPECT_FALSE(simulation.HasPendingBuildTimePhysicsSettings());
    EXPECT_EQ(simulation.GetEffectivePhysicsSettings().mujoco_solver.memory_size_mb, 32);
    EXPECT_GE(simulation.GetWorld()->GetArenaMemoryBytes(), 32ULL * 1024ULL * 1024ULL);
    EXPECT_EQ(simulation.GetWorld()->GetDynamicAttachmentPoolCapacity().weld_slots, 4u);
    EXPECT_EQ(simulation.GetWorld()->GetDynamicAttachmentPoolCapacity().connect_slots, 2u);

    simulation.ClearWorld();
    Object::Delete(world);
#else
    GTEST_SKIP() << "MuJoCo backend disabled in this build.";
#endif
}

namespace gobot {
namespace {

class P13CProxyOwnerTestNode : public Node3D {
    GOBCLASS(P13CProxyOwnerTestNode, Node3D)
public:
    Ref<Resource> resource;
    Ref<Resource> GetResource() const { return resource; }
    void SetResource(const Ref<Resource>& value) { resource = value; }
};

class P13CProxyHolderTestResource : public Resource {
    GOBCLASS(P13CProxyHolderTestResource, Resource)
public:
    Ref<Resource> GetMaterial() const { return material_; }
    void SetMaterial(const Ref<Resource>& value) { material_ = value; }

    Ref<Resource> GetTexture() const { return texture_; }
    void SetTexture(const Ref<Resource>& value) { texture_ = value; }

    float GetGain() const { return gain_; }
    void SetGain(float value) { gain_ = value; }

private:
    Ref<Resource> material_;
    Ref<Resource> texture_;
    float gain_{1.0f};
};

class P13CDelegatingProxyTestResource : public Resource {
    GOBCLASS(P13CDelegatingProxyTestResource, Resource)
public:
    [[nodiscard]] bool ShouldCloneForRuntimeScene() const override { return true; }

    Ref<Resource> GetHolder() const { return holder_; }
    void SetHolder(const Ref<Resource>& value) {
        holder_ = dynamic_pointer_cast<P13CProxyHolderTestResource>(value);
    }

    Ref<Resource> GetDirectMaterial() const { return direct_material_; }
    void SetDirectMaterial(const Ref<Resource>& value) { direct_material_ = value; }

    Ref<Resource> GetProxyMaterial() const {
        return holder_.IsValid() ? holder_->GetMaterial() : Ref<Resource>{};
    }
    void SetProxyMaterial(const Ref<Resource>& value) {
        if (holder_.IsValid()) {
            holder_->SetMaterial(value);
        }
    }

    Ref<Resource> GetProxyTexture() const {
        return holder_.IsValid() ? holder_->GetTexture() : Ref<Resource>{};
    }
    void SetProxyTexture(const Ref<Resource>& value) {
        if (holder_.IsValid()) {
            holder_->SetTexture(value);
        }
    }

    float GetProxyGain() const {
        return holder_.IsValid() ? holder_->GetGain() : 0.0f;
    }
    void SetProxyGain(float value) {
        if (holder_.IsValid()) {
            holder_->SetGain(value);
        }
    }

private:
    Ref<P13CProxyHolderTestResource> holder_;
    Ref<Resource> direct_material_;
};

class P13CReverseDelegatingProxyTestResource : public Resource {
    GOBCLASS(P13CReverseDelegatingProxyTestResource, Resource)
public:
    [[nodiscard]] bool ShouldCloneForRuntimeScene() const override { return true; }

    Ref<Resource> GetProxyMaterial() const {
        return holder_.IsValid() ? holder_->GetMaterial() : Ref<Resource>{};
    }
    void SetProxyMaterial(const Ref<Resource>& value) {
        if (holder_.IsValid()) {
            holder_->SetMaterial(value);
        }
    }

    Ref<Resource> GetProxyTexture() const {
        return holder_.IsValid() ? holder_->GetTexture() : Ref<Resource>{};
    }
    void SetProxyTexture(const Ref<Resource>& value) {
        if (holder_.IsValid()) {
            holder_->SetTexture(value);
        }
    }

    float GetProxyGain() const {
        return holder_.IsValid() ? holder_->GetGain() : 0.0f;
    }
    void SetProxyGain(float value) {
        if (holder_.IsValid()) {
            holder_->SetGain(value);
        }
    }

    Ref<Resource> GetHolder() const { return holder_; }
    void SetHolder(const Ref<Resource>& value) {
        holder_ = dynamic_pointer_cast<P13CProxyHolderTestResource>(value);
    }

private:
    Ref<P13CProxyHolderTestResource> holder_;
};

class P13CIndependentProxyTestResource : public P13CDelegatingProxyTestResource {
    GOBCLASS(P13CIndependentProxyTestResource, P13CDelegatingProxyTestResource)
public:
    Ref<Resource> Clone(bool copy_subresource = false) const override {
        if (copy_subresource) {
            return Resource::Clone(true);
        }
        auto copy = MakeRef<P13CIndependentProxyTestResource>();
        copy->SetHolder(GetHolder());
        copy->SetDirectMaterial(GetDirectMaterial());
        return copy;
    }
};

class P13CNonIsolatedProxyTestResource : public P13CDelegatingProxyTestResource {
    GOBCLASS(P13CNonIsolatedProxyTestResource, P13CDelegatingProxyTestResource)
public:
    [[nodiscard]] bool ShouldCloneForRuntimeScene() const override { return false; }
};

void RegisterP13CProxyInspectorTestTypes() {
    static bool registered = false;
    if (registered) {
        return;
    }
    registered = true;
    Class_<P13CProxyOwnerTestNode>("P13CProxyOwnerTestNode")
            .constructor()(CtorAsRawPtr)
            .property("owner", &P13CProxyOwnerTestNode::GetResource, &P13CProxyOwnerTestNode::SetResource);
    Class_<P13CProxyHolderTestResource>("P13CProxyHolderTestResource")
            .constructor()(CtorAsRawPtr)
            .property("material", &P13CProxyHolderTestResource::GetMaterial, &P13CProxyHolderTestResource::SetMaterial)
            .property("texture", &P13CProxyHolderTestResource::GetTexture, &P13CProxyHolderTestResource::SetTexture)
            .property("gain", &P13CProxyHolderTestResource::GetGain, &P13CProxyHolderTestResource::SetGain);
    Class_<P13CDelegatingProxyTestResource>("P13CDelegatingProxyTestResource")
            .constructor()(CtorAsRawPtr)
            .property("holder", &P13CDelegatingProxyTestResource::GetHolder, &P13CDelegatingProxyTestResource::SetHolder)(
                    RuntimeOwnedPropertySetters())
            .property("direct_material", &P13CDelegatingProxyTestResource::GetDirectMaterial, &P13CDelegatingProxyTestResource::SetDirectMaterial)(
                    RuntimeOwnedPropertySetters())
            .property("proxy_material", &P13CDelegatingProxyTestResource::GetProxyMaterial, &P13CDelegatingProxyTestResource::SetProxyMaterial)
            .property("proxy_texture", &P13CDelegatingProxyTestResource::GetProxyTexture, &P13CDelegatingProxyTestResource::SetProxyTexture)
            .property("proxy_gain", &P13CDelegatingProxyTestResource::GetProxyGain, &P13CDelegatingProxyTestResource::SetProxyGain);
    Class_<P13CReverseDelegatingProxyTestResource>("P13CReverseDelegatingProxyTestResource")
            .constructor()(CtorAsRawPtr)
            .property("proxy_material", &P13CReverseDelegatingProxyTestResource::GetProxyMaterial, &P13CReverseDelegatingProxyTestResource::SetProxyMaterial)
            .property("proxy_texture", &P13CReverseDelegatingProxyTestResource::GetProxyTexture, &P13CReverseDelegatingProxyTestResource::SetProxyTexture)
            .property("proxy_gain", &P13CReverseDelegatingProxyTestResource::GetProxyGain, &P13CReverseDelegatingProxyTestResource::SetProxyGain)
            .property("holder", &P13CReverseDelegatingProxyTestResource::GetHolder, &P13CReverseDelegatingProxyTestResource::SetHolder);
    Class_<P13CIndependentProxyTestResource>("P13CIndependentProxyTestResource")
            .constructor()(CtorAsRawPtr);
    Class_<P13CNonIsolatedProxyTestResource>("P13CNonIsolatedProxyTestResource")
            .constructor()(CtorAsRawPtr);
}

} // namespace
} // namespace gobot

TEST(TestEditorInteractions, p13c_runtime_inspector_blocks_shared_proxy_slot_writes) {
    using namespace gobot;

    RegisterP13CProxyInspectorTestTypes();

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_p13c_runtime_proxy_slot_guard";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);

    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE, 1);
    setenv("PYTHONPATH", GOBOT_TEST_PYTHON_PATH, 1);
    setenv("HOME", "/tmp/gobot-test-home", 1);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;

    Node* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);
    Node* edited_parent = edited_root->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);

    const std::string source =
            "import gobot\n"
            "class Script(gobot.NodeScript):\n"
            "    play_backend = gobot.PhysicsBackendType.Null\n";
    {
        std::ofstream script_out(project_dir / "declare_null.py");
        ASSERT_TRUE(script_out.good());
        script_out << source;
    }
    auto script = MakeRef<PythonScript>();
    script->SetPath("res://declare_null.py", false);
    script->SetSourceCode(source);
    edited_root->SetScript(script);

    auto material = MakeRef<PBRMaterial3D>();
    auto replacement_material = MakeRef<PBRMaterial3D>();
    auto direct_material = MakeRef<PBRMaterial3D>();
    auto texture = MakeRef<Texture2D>();
    auto replacement_texture = MakeRef<Texture2D>();

    auto holder = MakeRef<P13CProxyHolderTestResource>();
    holder->SetPathWithoutCache("res://p13c_source_external_holder.jres");
    holder->SetMaterial(material);
    holder->SetTexture(texture);
    holder->SetGain(7.5f);

    auto* delegating_node = Object::New<P13CProxyOwnerTestNode>();
    delegating_node->SetName("DelegatingProxyNode");
    auto delegating_owner = MakeRef<P13CDelegatingProxyTestResource>();
    delegating_owner->SetHolder(holder);
    delegating_owner->SetDirectMaterial(direct_material);
    delegating_node->SetResource(delegating_owner);
    edited_root->AddChild(delegating_node);

    auto* reverse_node = Object::New<P13CProxyOwnerTestNode>();
    reverse_node->SetName("ReverseProxyNode");
    auto reverse_owner = MakeRef<P13CReverseDelegatingProxyTestResource>();
    reverse_owner->SetHolder(holder);
    reverse_node->SetResource(reverse_owner);
    edited_root->AddChild(reverse_node);

    auto* independent_node = Object::New<P13CProxyOwnerTestNode>();
    independent_node->SetName("IndependentProxyNode");
    auto independent_owner = MakeRef<P13CIndependentProxyTestResource>();
    independent_owner->SetHolder(holder);
    independent_owner->SetDirectMaterial(direct_material);
    independent_node->SetResource(independent_owner);
    edited_root->AddChild(independent_node);

    auto* non_isolated_node = Object::New<P13CProxyOwnerTestNode>();
    non_isolated_node->SetName("NonIsolatedProxyNode");
    auto non_isolated_owner = MakeRef<P13CNonIsolatedProxyTestResource>();
    non_isolated_owner->SetHolder(holder);
    non_isolated_node->SetResource(non_isolated_owner);
    edited_root->AddChild(non_isolated_node);

    auto empty_holder = MakeRef<P13CProxyHolderTestResource>();
    empty_holder->SetPathWithoutCache("res://p13c_source_empty_external_holder.jres");
    empty_holder->SetGain(0.0f);

    auto* empty_proxy_node = Object::New<P13CProxyOwnerTestNode>();
    empty_proxy_node->SetName("EmptyProxyNode");
    auto empty_proxy_owner = MakeRef<P13CDelegatingProxyTestResource>();
    empty_proxy_owner->SetHolder(empty_holder);
    empty_proxy_node->SetResource(empty_proxy_owner);
    edited_root->AddChild(empty_proxy_node);

    ASSERT_TRUE(editor->PlayScene()) << editor->GetScenePlaySessionLastError();

    auto assert_proxy_slot_blocked = [&](Resource* runtime_res, const std::string& prop_name, const Variant& new_val, bool is_resource_slot) {
        SCOPED_TRACE(std::string(runtime_res->GetClassStringName()) + "." + prop_name);
        Variant target(runtime_res);
        VariantCache cache(target);
        PropertyDataModel model(cache, runtime_res->GetType().get_property(prop_name));
        EXPECT_TRUE(model.IsRuntimeTarget());
        EXPECT_TRUE(model.IsPropertyReadOnly());
        EXPECT_FALSE(model.GetProvenanceInfo().disabled_reason.empty());
        EXPECT_FALSE(model.SetValue(new_val, false));
        if (is_resource_slot) {
            EXPECT_FALSE(EditorPropertyResource::CanMakeUnique(&model));
            EXPECT_FALSE(EditorPropertyResource::MakeUnique(&model));
            EXPECT_FALSE(EditorPropertyResource::ClearResource(&model));
        }
    };

    // 1. Delegating proxy: proxy_material, proxy_texture, proxy_gain are blocked; owned direct_material stays writable.
    auto* live_delegating = Object::PointerCastTo<P13CProxyOwnerTestNode>(
            editor->GetActiveSceneRoot()->GetNodeOrNull(NodePath("DelegatingProxyNode")));
    ASSERT_NE(live_delegating, nullptr);
    auto runtime_delegating = dynamic_pointer_cast<P13CDelegatingProxyTestResource>(live_delegating->resource);
    ASSERT_TRUE(runtime_delegating.IsValid());
    ASSERT_NE(runtime_delegating.Get(), delegating_owner.Get());
    EXPECT_TRUE(editor->IsRuntimeObject(runtime_delegating.Get()));
    EXPECT_FALSE(editor->IsRuntimeObject(holder.Get()));
    EXPECT_FALSE(EditorPropertyResource::InspectRuntimeResourceSharing(runtime_delegating.Get(), editor).is_shared);

    assert_proxy_slot_blocked(runtime_delegating.Get(), "proxy_material", Variant(Ref<Resource>(replacement_material)), true);
    assert_proxy_slot_blocked(runtime_delegating.Get(), "proxy_texture", Variant(Ref<Resource>(replacement_texture)), true);
    assert_proxy_slot_blocked(runtime_delegating.Get(), "proxy_gain", Variant(99.0f), false);
    EXPECT_EQ(holder->GetMaterial().Get(), material.Get());
    EXPECT_EQ(holder->GetTexture().Get(), texture.Get());
    EXPECT_FLOAT_EQ(holder->GetGain(), 7.5f);

    {
        Variant target(runtime_delegating.Get());
        VariantCache cache(target);
        PropertyDataModel direct_model(cache, runtime_delegating->GetType().get_property("direct_material"));
        EXPECT_TRUE(direct_model.IsRuntimeTarget());
        EXPECT_FALSE(direct_model.IsPropertyReadOnly());
        EXPECT_TRUE(EditorPropertyResource::ClearResource(&direct_model));
        EXPECT_FALSE(runtime_delegating->GetDirectMaterial().IsValid());
        EXPECT_EQ(delegating_owner->GetDirectMaterial().Get(), direct_material.Get());
    }

    // 2. Reverse registration order delegating proxy: proxy_material, proxy_texture, proxy_gain all blocked.
    auto* live_reverse = Object::PointerCastTo<P13CProxyOwnerTestNode>(
            editor->GetActiveSceneRoot()->GetNodeOrNull(NodePath("ReverseProxyNode")));
    ASSERT_NE(live_reverse, nullptr);
    auto runtime_reverse = dynamic_pointer_cast<P13CReverseDelegatingProxyTestResource>(live_reverse->resource);
    ASSERT_TRUE(runtime_reverse.IsValid());
    ASSERT_NE(runtime_reverse.Get(), reverse_owner.Get());
    assert_proxy_slot_blocked(runtime_reverse.Get(), "proxy_material", Variant(Ref<Resource>(replacement_material)), true);
    assert_proxy_slot_blocked(runtime_reverse.Get(), "proxy_texture", Variant(Ref<Resource>(replacement_texture)), true);
    assert_proxy_slot_blocked(runtime_reverse.Get(), "proxy_gain", Variant(42.0f), false);
    EXPECT_EQ(holder->GetMaterial().Get(), material.Get());
    EXPECT_EQ(holder->GetTexture().Get(), texture.Get());
    EXPECT_FLOAT_EQ(holder->GetGain(), 7.5f);

    // 3. Independent shallow Clone(false) proxy: unverified reflected slots are also blocked in Play Inspector.
    auto* live_independent = Object::PointerCastTo<P13CProxyOwnerTestNode>(
            editor->GetActiveSceneRoot()->GetNodeOrNull(NodePath("IndependentProxyNode")));
    ASSERT_NE(live_independent, nullptr);
    auto runtime_independent = dynamic_pointer_cast<P13CIndependentProxyTestResource>(live_independent->resource);
    ASSERT_TRUE(runtime_independent.IsValid());
    ASSERT_NE(runtime_independent.Get(), independent_owner.Get());
    assert_proxy_slot_blocked(runtime_independent.Get(), "proxy_material", Variant(Ref<Resource>(replacement_material)), true);
    EXPECT_EQ(holder->GetMaterial().Get(), material.Get());

    // 4. Make Unique during Play Mode on a non-isolated proxy resource also marks its shared proxy slots read-only.
    auto* live_non_isolated = Object::PointerCastTo<P13CProxyOwnerTestNode>(
            editor->GetActiveSceneRoot()->GetNodeOrNull(NodePath("NonIsolatedProxyNode")));
    ASSERT_NE(live_non_isolated, nullptr);
    ASSERT_EQ(live_non_isolated->resource.Get(), non_isolated_owner.Get());
    {
        Variant node_target(live_non_isolated);
        VariantCache node_cache(node_target);
        PropertyDataModel owner_model(node_cache, live_non_isolated->GetType().get_property("owner"));
        ASSERT_TRUE(owner_model.IsRuntimeTarget());
        ASSERT_TRUE(EditorPropertyResource::MakeUnique(&owner_model));
    }
    auto unique_runtime = dynamic_pointer_cast<P13CNonIsolatedProxyTestResource>(live_non_isolated->resource);
    ASSERT_TRUE(unique_runtime.IsValid());
    ASSERT_NE(unique_runtime.Get(), non_isolated_owner.Get());
    EXPECT_TRUE(editor->IsRuntimeObject(unique_runtime.Get()));
    assert_proxy_slot_blocked(unique_runtime.Get(), "proxy_material", Variant(Ref<Resource>(replacement_material)), true);
    assert_proxy_slot_blocked(unique_runtime.Get(), "proxy_texture", Variant(Ref<Resource>(replacement_texture)), true);
    assert_proxy_slot_blocked(unique_runtime.Get(), "proxy_gain", Variant(123.0f), false);
    EXPECT_EQ(holder->GetMaterial().Get(), material.Get());
    EXPECT_EQ(holder->GetTexture().Get(), texture.Get());
    EXPECT_FLOAT_EQ(holder->GetGain(), 7.5f);

    auto* live_empty = Object::PointerCastTo<P13CProxyOwnerTestNode>(
            editor->GetActiveSceneRoot()->GetNodeOrNull(NodePath("EmptyProxyNode")));
    ASSERT_NE(live_empty, nullptr);
    auto runtime_empty = dynamic_pointer_cast<P13CDelegatingProxyTestResource>(live_empty->resource);
    ASSERT_TRUE(runtime_empty.IsValid());
    ASSERT_NE(runtime_empty.Get(), empty_proxy_owner.Get());
    {
        Variant node_target(live_empty);
        VariantCache node_cache(node_target);
        PropertyDataModel owner_model(node_cache, live_empty->GetType().get_property("owner"));
        for (bool make_unique : {false, true}) {
            SCOPED_TRACE(make_unique);
            if (make_unique) {
                ASSERT_TRUE(EditorPropertyResource::MakeUnique(&owner_model));
                auto unique = dynamic_pointer_cast<P13CDelegatingProxyTestResource>(live_empty->resource);
                ASSERT_TRUE(unique.IsValid());
                ASSERT_NE(unique.Get(), runtime_empty.Get());
                runtime_empty = std::move(unique);
            }
            EXPECT_EQ(runtime_empty->GetHolder().Get(), empty_holder.Get());
            EXPECT_FALSE(runtime_empty->IsRuntimePropertyReadOnly("proxy_material"));
            EXPECT_FALSE(runtime_empty->IsRuntimePropertyReadOnly("proxy_gain"));
            assert_proxy_slot_blocked(runtime_empty.Get(), "proxy_material", Variant(Ref<Resource>(replacement_material)), true);
            assert_proxy_slot_blocked(runtime_empty.Get(), "proxy_texture", Variant(Ref<Resource>(replacement_texture)), true);
            assert_proxy_slot_blocked(runtime_empty.Get(), "proxy_gain", Variant(123.0f), false);

            Variant target(runtime_empty.Get());
            VariantCache cache(target);
            PropertyDataModel direct_model(cache, runtime_empty->GetType().get_property("direct_material"));
            EXPECT_FALSE(direct_model.IsPropertyReadOnly());
            EXPECT_FALSE(runtime_empty->GetDirectMaterial().IsValid());
            ASSERT_TRUE(direct_model.SetValue(Variant(Ref<Resource>(replacement_material)), false));
            EXPECT_EQ(runtime_empty->GetDirectMaterial().Get(), replacement_material.Get());
            ASSERT_TRUE(EditorPropertyResource::ClearResource(&direct_model));
        }
    }

    ASSERT_TRUE(editor->StopScene());
    EXPECT_EQ(holder->GetMaterial().Get(), material.Get());
    EXPECT_EQ(holder->GetTexture().Get(), texture.Get());
    EXPECT_FLOAT_EQ(holder->GetGain(), 7.5f);
    EXPECT_EQ(delegating_owner->GetProxyMaterial().Get(), material.Get());
    EXPECT_EQ(delegating_owner->GetDirectMaterial().Get(), direct_material.Get());
    EXPECT_FALSE(empty_holder->GetMaterial().IsValid());
    EXPECT_FALSE(empty_holder->GetTexture().IsValid());
    EXPECT_FLOAT_EQ(empty_holder->GetGain(), 0.0f);
    EXPECT_FALSE(empty_proxy_owner->GetDirectMaterial().IsValid());

    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    std::filesystem::remove_all(project_dir);
}

TEST(TestEditorInteractions, p20_deleted_in_undo_node_hidden_from_editor_selection_inspector_and_viewport) {
    using namespace gobot;

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    Node* edited_root = editor->GetEditedSceneRoot();
    auto* context = editor->GetEngineContext();
    ASSERT_NE(edited_root, nullptr);
    ASSERT_NE(context, nullptr);

    auto* node_a = Object::New<Node3D>();
    node_a->SetName("NodeA");
    auto* node_b = Object::New<Node3D>();
    node_b->SetName("NodeB");
    auto* sub_b = Object::New<Node3D>();
    sub_b->SetName("SubB");
    node_b->AddChild(sub_b);
    edited_root->AddChild(node_a);
    edited_root->AddChild(node_b);

    const ObjectID b_id = node_b->GetInstanceId();
    const ObjectID sub_b_id = sub_b->GetInstanceId();

    editor->SetSelectedNodes({node_a, sub_b}, sub_b);
    ASSERT_EQ(editor->GetSelectionCount(), 2u);
    ASSERT_EQ(editor->GetSelected(), sub_b);
    ASSERT_TRUE(editor->IsSelected(sub_b));

    // Delete NodeB through EngineContext without manually clearing Editor selection first.
    ASSERT_TRUE(context->ExecuteSceneCommand(std::make_unique<RemoveChildNodeCommand>(
            edited_root->GetInstanceId(), b_id, true)));
    ASSERT_TRUE(node_b->IsDeletedInUndo());
    ASSERT_TRUE(sub_b->IsDeletedInUndo());

    // Tombstoned nodes and descendants must be excluded from selection queries and SetSelected.
    EXPECT_EQ(editor->GetSelectionCount(), 1u);
    EXPECT_EQ(editor->GetSelected(), node_a);
    EXPECT_FALSE(editor->IsSelected(node_b));
    EXPECT_FALSE(editor->IsSelected(sub_b));

    editor->SetSelected(node_b);
    EXPECT_EQ(editor->GetSelectionCount(), 0u);
    EXPECT_EQ(editor->GetSelected(), nullptr);
    editor->SetSelected(sub_b);
    EXPECT_EQ(editor->GetSelectionCount(), 0u);

    // Direct PropertyDataModel bound to a tombstoned node must refuse writes.
    Variant sub_var(sub_b);
    VariantCache sub_cache(sub_var);
    PropertyDataModel pos_model(sub_cache, sub_b->GetType().get_property("position"));
    std::string reason;
    EXPECT_TRUE(pos_model.IsTargetReadOnly(0, &reason));
    EXPECT_FALSE(reason.empty());
    EXPECT_FALSE(pos_model.SetValue(Variant(Vector3(9.0, 0.0, 0.0)), false));
    EXPECT_TRUE(sub_b->GetPosition().isApprox(Vector3::Zero(), 1.0e-5));

    // Undo restores the original ObjectIDs and re-enables selection and editing.
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_EQ(ObjectDB::GetInstance(b_id), node_b);
    EXPECT_EQ(ObjectDB::GetInstance(sub_b_id), sub_b);
    EXPECT_FALSE(node_b->IsDeletedInUndo());
    EXPECT_FALSE(sub_b->IsDeletedInUndo());

    editor->SetSelected(sub_b);
    EXPECT_EQ(editor->GetSelected(), sub_b);
    EXPECT_TRUE(editor->IsSelected(sub_b));
    EXPECT_FALSE(pos_model.IsTargetReadOnly(0));
    ASSERT_TRUE(pos_model.SetValue(Variant(Vector3(3.0, 4.0, 5.0)), false));
    EXPECT_TRUE(sub_b->GetPosition().isApprox(Vector3(3.0, 4.0, 5.0), 1.0e-5));

    // Re-deleting and switching to a new scene clears undo history and frees the deleted subtree.
    ASSERT_TRUE(context->UndoSceneCommand());
    ASSERT_TRUE(context->RedoSceneCommand());
    ASSERT_TRUE(context->ExecuteSceneCommand(std::make_unique<RemoveChildNodeCommand>(
            edited_root->GetInstanceId(), b_id, true)));
    EXPECT_EQ(editor->GetSelected(), nullptr);
    ASSERT_TRUE(editor->NewEditedScene());
    EXPECT_EQ(ObjectDB::GetInstance(b_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(sub_b_id), nullptr);

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions, p20_partial_cancel_abort_and_mutating_undo_failure_notify_scene_changed) {
    using namespace gobot;

    ProjectSettings settings;
    SimulationServer simulation(PhysicsBackendType::Null, false);
    EngineContext context(&settings, &simulation);
    auto* root = Object::New<Node3D>();
    root->SetName("World");
    auto* first = Object::New<Node3D>();
    first->SetName("A");
    auto* second = Object::New<Node3D>();
    second->SetName("B");
    root->AddChild(first);
    root->AddChild(second);
    context.SetSceneRoot(root, false);

    // 1. Partial cancel across two commands in a transaction must notify once;
    // a blocked retry with no further rollback must not spuriously notify.
    ASSERT_TRUE(context.BeginSceneTransaction("delete both"));
    ASSERT_TRUE(context.ExecuteSceneCommand(std::make_unique<RemoveChildNodeCommand>(
            root->GetInstanceId(), first->GetInstanceId(), true)));
    ASSERT_TRUE(context.ExecuteSceneCommand(std::make_unique<RemoveChildNodeCommand>(
            root->GetInstanceId(), second->GetInstanceId(), true)));

    auto* conflict = Object::New<Node3D>();
    conflict->SetName("A");
    root->AddChild(conflict);

    int notifications = 0;
    context.SetSceneChangedCallback([&]() { ++notifications; });

    ASSERT_FALSE(context.CancelSceneTransaction());
    EXPECT_EQ(second->GetParent(), root);
    EXPECT_TRUE(first->IsDeletedInUndo());
    EXPECT_EQ(notifications, 1);

    // Retrying while conflict still blocks A makes no further scene change -> 0 new notifications.
    ASSERT_FALSE(context.CancelSceneTransaction());
    EXPECT_EQ(notifications, 1);

    root->RemoveChild(conflict);
    Object::Delete(conflict);
    ASSERT_TRUE(context.CancelSceneTransaction());
    EXPECT_EQ(first->GetParent(), root);
    EXPECT_EQ(notifications, 2);

    // 2. Partial cancel inside a nested CompoundSceneCommand also notifies once.
    notifications = 0;
    std::vector<std::unique_ptr<SceneCommand>> nested;
    nested.push_back(std::make_unique<RemoveChildNodeCommand>(
            root->GetInstanceId(), first->GetInstanceId(), true));
    nested.push_back(std::make_unique<RemoveChildNodeCommand>(
            root->GetInstanceId(), second->GetInstanceId(), true));
    ASSERT_TRUE(context.BeginSceneTransaction("outer nested"));
    ASSERT_TRUE(context.ExecuteSceneCommand(std::make_unique<CompoundSceneCommand>(
            "nested delete", std::move(nested))));
    notifications = 0;

    conflict = Object::New<Node3D>();
    conflict->SetName("A");
    root->AddChild(conflict);
    ASSERT_FALSE(context.CancelSceneTransaction());
    EXPECT_EQ(second->GetParent(), root);
    EXPECT_EQ(notifications, 1);

    ASSERT_FALSE(context.CancelSceneTransaction());
    EXPECT_EQ(notifications, 1);

    root->RemoveChild(conflict);
    Object::Delete(conflict);
    ASSERT_TRUE(context.CancelSceneTransaction());
    EXPECT_EQ(first->GetParent(), root);
    EXPECT_EQ(notifications, 2);

    // 3. Committed compound Undo hitting a mid-flight conflict performs best-effort
    // compensation, conservatively marks dirty, and notifies the editor.
    ASSERT_TRUE(context.BeginSceneTransaction("delete A rename B"));
    ASSERT_TRUE(context.ExecuteSceneCommand(std::make_unique<RemoveChildNodeCommand>(
            root->GetInstanceId(), first->GetInstanceId(), true)));
    ASSERT_TRUE(context.ExecuteSceneCommand(std::make_unique<RenameNodeCommand>(
            second->GetInstanceId(), "B_after")));
    ASSERT_TRUE(context.CommitSceneTransaction());
    context.MarkSceneClean();

    conflict = Object::New<Node3D>();
    conflict->SetName("A");
    root->AddChild(conflict);

    notifications = 0;
    EXPECT_FALSE(context.UndoSceneCommand());
    EXPECT_EQ(second->GetName(), "B_after");
    EXPECT_TRUE(context.IsSceneDirty());
    EXPECT_EQ(notifications, 1);

    root->RemoveChild(conflict);
    Object::Delete(conflict);
    ASSERT_TRUE(context.UndoSceneCommand());
    EXPECT_EQ(first->GetParent(), root);
    EXPECT_EQ(second->GetName(), "B");
    EXPECT_EQ(notifications, 2);

    // 4. AbortSceneTransaction provides an escape hatch from a stuck cancel, marks dirty, and notifies.
    ASSERT_TRUE(context.BeginSceneTransaction("abortable"));
    ASSERT_TRUE(context.ExecuteSceneCommand(std::make_unique<RemoveChildNodeCommand>(
            root->GetInstanceId(), first->GetInstanceId(), true)));
    conflict = Object::New<Node3D>();
    conflict->SetName("A");
    root->AddChild(conflict);
    ASSERT_FALSE(context.CancelSceneTransaction());
    EXPECT_TRUE(context.IsInSceneTransaction());

    notifications = 0;
    ASSERT_TRUE(context.AbortSceneTransaction());
    EXPECT_FALSE(context.IsInSceneTransaction());
    EXPECT_TRUE(context.IsSceneDirty());
    EXPECT_EQ(notifications, 1);

    context.SetSceneChangedCallback({});
    context.ClearScene();
    Object::Delete(root);
}

TEST(TestEditorInteractions, drag_transaction_controller_retains_state_after_failed_cancel) {
    using namespace gobot;

    // 1. Direct SceneCommandStack overload: failed Esc cancel retains active transaction for retry.
    {
        auto* root = Object::New<Node3D>();
        auto* node = Object::New<Node3D>();
        node->SetName("target");
        root->AddChild(node);

        SceneCommandStack stack;
        SceneCommandStack external;
        EditorDragTransactionController drag;

        Affine3 moved = Affine3::Identity();
        moved.translation().x() = static_cast<RealType>(7.0);
        ASSERT_TRUE(drag.ExecuteMutation(
                &stack,
                "drag",
                std::make_unique<SetNode3DTransformCommand>(node->GetInstanceId(), moved, false)));
        ASSERT_TRUE(drag.IsTransactionActive());
        ASSERT_TRUE(stack.IsInTransaction());

        // Tombstone target externally so rollback fails.
        ASSERT_TRUE(external.Execute(std::make_unique<RemoveChildNodeCommand>(
                root->GetInstanceId(), node->GetInstanceId(), true)));
        EXPECT_FALSE(drag.CancelOnEscape(&stack));
        EXPECT_TRUE(drag.IsTransactionActive());
        EXPECT_TRUE(drag.IsGestureCancelled());
        EXPECT_TRUE(stack.IsInTransaction());

        // Further drag mutations stay blocked, and CommitAndReset while cancelled must NOT commit.
        Affine3 further = Affine3::Identity();
        further.translation().x() = static_cast<RealType>(12.0);
        EXPECT_FALSE(drag.ExecuteMutation(
                &stack,
                "drag",
                std::make_unique<SetNode3DTransformCommand>(node->GetInstanceId(), further, false)));
        EXPECT_FALSE(drag.CommitAndReset(&stack));
        EXPECT_TRUE(drag.IsTransactionActive());
        EXPECT_TRUE(drag.IsGestureCancelled());
        EXPECT_TRUE(stack.IsInTransaction());

        // Once conflict clears, retry CancelOnEscape succeeds and restores original pose.
        ASSERT_TRUE(external.Undo());
        EXPECT_TRUE(drag.CancelOnEscape(&stack));
        EXPECT_FALSE(drag.IsTransactionActive());
        EXPECT_FALSE(stack.IsInTransaction());
        EXPECT_NEAR(node->GetPosition().x(), 0.0, 1.0e-5);

        // Release clears cancel latch so a new drag transaction can begin cleanly.
        EXPECT_TRUE(drag.CommitAndReset(&stack));
        EXPECT_FALSE(drag.IsGestureCancelled());
        ASSERT_TRUE(drag.ExecuteMutation(
                &stack,
                "drag2",
                std::make_unique<SetNode3DTransformCommand>(node->GetInstanceId(), moved, false)));
        ASSERT_TRUE(drag.CommitAndReset(&stack));
        EXPECT_FALSE(stack.IsInTransaction());
        EXPECT_NEAR(node->GetPosition().x(), 7.0, 1.0e-5);

        Object::Delete(root);
    }

    // 2. EngineContext overload matches the same retry semantics.
    {
        ProjectSettings settings;
        SimulationServer simulation(PhysicsBackendType::Null, false);
        EngineContext context(&settings, &simulation);
        auto* root = Object::New<Node3D>();
        auto* node = Object::New<Node3D>();
        node->SetName("target_ctx");
        root->AddChild(node);
        context.SetSceneRoot(root, false);

        SceneCommandStack external;
        EditorDragTransactionController drag;
        Affine3 moved = Affine3::Identity();
        moved.translation().x() = static_cast<RealType>(5.0);
        ASSERT_TRUE(drag.ExecuteMutation(
                &context,
                "drag_ctx",
                std::make_unique<SetNode3DTransformCommand>(node->GetInstanceId(), moved, false)));
        ASSERT_TRUE(external.Execute(std::make_unique<RemoveChildNodeCommand>(
                root->GetInstanceId(), node->GetInstanceId(), true)));
        EXPECT_FALSE(drag.CancelOnEscape(&context));
        EXPECT_TRUE(drag.IsTransactionActive());
        EXPECT_TRUE(context.IsInSceneTransaction());

        ASSERT_TRUE(external.Undo());
        EXPECT_TRUE(drag.CommitAndReset(&context));
        EXPECT_FALSE(drag.IsTransactionActive());
        EXPECT_FALSE(drag.IsGestureCancelled());
        EXPECT_FALSE(context.IsInSceneTransaction());
        EXPECT_NEAR(node->GetPosition().x(), 0.0, 1.0e-5);

        context.ClearScene();
        Object::Delete(root);
    }
}

TEST(TestEditorInteractions, drag_controller_transaction_id_guards_unrelated_transactions) {
    using namespace gobot;

    // 1. SceneCommandStack overload.
    {
        auto* root = Object::New<Node3D>();
        auto* dragged = Object::New<Node3D>();
        dragged->SetName("dragged");
        auto* unrelated = Object::New<Node3D>();
        unrelated->SetName("unrelated");
        root->AddChild(dragged);
        root->AddChild(unrelated);

        SceneCommandStack stack;
        SceneCommandStack external;
        EditorDragTransactionController drag;

        Affine3 moved = Affine3::Identity();
        moved.translation().x() = static_cast<RealType>(7.0);
        ASSERT_TRUE(drag.ExecuteMutation(
                &stack,
                "drag",
                std::make_unique<SetNode3DTransformCommand>(dragged->GetInstanceId(), moved, false)));
        ASSERT_TRUE(external.Execute(std::make_unique<RemoveChildNodeCommand>(
                root->GetInstanceId(), dragged->GetInstanceId(), true)));
        ASSERT_FALSE(drag.CancelOnEscape(&stack));
        ASSERT_TRUE(drag.IsTransactionActive());
        ASSERT_TRUE(drag.IsGestureCancelled());

        ASSERT_TRUE(external.Undo());
        ASSERT_TRUE(stack.CancelTransaction());

        ASSERT_TRUE(stack.BeginTransaction("unrelated edit"));
        ASSERT_TRUE(stack.Execute(std::make_unique<RenameNodeCommand>(unrelated->GetInstanceId(), "keep")));

        EXPECT_TRUE(drag.CommitAndReset(&stack));
        EXPECT_FALSE(drag.IsTransactionActive());
        EXPECT_FALSE(drag.IsGestureCancelled());
        EXPECT_TRUE(stack.IsInTransaction());
        EXPECT_EQ(unrelated->GetName(), "keep");
        ASSERT_TRUE(stack.CommitTransaction());
        EXPECT_EQ(unrelated->GetName(), "keep");

        // Clear() never recycles transaction IDs.
        ASSERT_TRUE(drag.ExecuteMutation(
                &stack,
                "drag_before_clear",
                std::make_unique<SetNode3DTransformCommand>(dragged->GetInstanceId(), moved, false)));
        stack.Clear();
        ASSERT_TRUE(stack.BeginTransaction("post_clear_tx"));
        ASSERT_TRUE(stack.Execute(std::make_unique<RenameNodeCommand>(unrelated->GetInstanceId(), "post_clear")));
        EXPECT_FALSE(drag.CancelOnEscape(&stack));
        EXPECT_TRUE(stack.IsInTransaction());
        EXPECT_EQ(unrelated->GetName(), "post_clear");
        EXPECT_TRUE(drag.CommitAndReset(&stack));
        EXPECT_TRUE(stack.IsInTransaction());
        ASSERT_TRUE(stack.CommitTransaction());

        Object::Delete(root);
    }

    // 2. EngineContext overload.
    {
        ProjectSettings settings;
        SimulationServer simulation(PhysicsBackendType::Null, false);
        EngineContext context(&settings, &simulation);
        auto* root = Object::New<Node3D>();
        auto* dragged = Object::New<Node3D>();
        dragged->SetName("dragged_ctx");
        auto* unrelated = Object::New<Node3D>();
        unrelated->SetName("unrelated_ctx");
        root->AddChild(dragged);
        root->AddChild(unrelated);
        context.SetSceneRoot(root, false);

        SceneCommandStack external;
        EditorDragTransactionController drag;
        Affine3 moved = Affine3::Identity();
        moved.translation().x() = static_cast<RealType>(5.0);
        ASSERT_TRUE(drag.ExecuteMutation(
                &context,
                "drag_ctx",
                std::make_unique<SetNode3DTransformCommand>(dragged->GetInstanceId(), moved, false)));
        ASSERT_TRUE(external.Execute(std::make_unique<RemoveChildNodeCommand>(
                root->GetInstanceId(), dragged->GetInstanceId(), true)));
        ASSERT_FALSE(drag.CancelOnEscape(&context));
        ASSERT_TRUE(external.Undo());
        ASSERT_TRUE(context.CancelSceneTransaction());

        ASSERT_TRUE(context.BeginSceneTransaction("unrelated_ctx_tx"));
        ASSERT_TRUE(context.ExecuteSceneCommand(
                std::make_unique<RenameNodeCommand>(unrelated->GetInstanceId(), "keep_ctx")));

        EXPECT_TRUE(drag.CommitAndReset(&context));
        EXPECT_FALSE(drag.IsTransactionActive());
        EXPECT_FALSE(drag.IsGestureCancelled());
        EXPECT_TRUE(context.IsInSceneTransaction());
        EXPECT_EQ(unrelated->GetName(), "keep_ctx");
        ASSERT_TRUE(context.CommitSceneTransaction());

        context.ClearScene();
        Object::Delete(root);
    }
}

TEST(TestEditorInteractions, drag_controller_cannot_cancel_or_commit_different_stack) {
    using namespace gobot;

    // 1. Two independent SceneCommandStacks have distinct stack/transaction tokens.
    {
        auto* root = Object::New<Node3D>();
        auto* first = Object::New<Node3D>();
        first->SetName("drag");
        auto* second = Object::New<Node3D>();
        second->SetName("other");
        root->AddChild(first);
        root->AddChild(second);

        SceneCommandStack first_stack;
        SceneCommandStack second_stack;
        EXPECT_NE(first_stack.GetStackId(), second_stack.GetStackId());

        EditorDragTransactionController drag;
        ASSERT_TRUE(drag.ExecuteMutation(
                &first_stack,
                "drag",
                std::make_unique<RenameNodeCommand>(first->GetInstanceId(), "dragging")));
        ASSERT_TRUE(second_stack.BeginTransaction("another document"));
        EXPECT_NE(first_stack.GetActiveTransactionId(), second_stack.GetActiveTransactionId());
        ASSERT_TRUE(second_stack.Execute(
                std::make_unique<RenameNodeCommand>(second->GetInstanceId(), "keep")));

        EXPECT_FALSE(drag.CancelOnEscape(&second_stack));
        EXPECT_FALSE(drag.CommitAndReset(&second_stack));
        EXPECT_FALSE(drag.ExecuteMutation(
                &second_stack,
                "wrong",
                std::make_unique<RenameNodeCommand>(second->GetInstanceId(), "clobbered")));
        EXPECT_TRUE(second_stack.IsInTransaction());
        EXPECT_EQ(second->GetName(), "keep");
        EXPECT_TRUE(first_stack.IsInTransaction());
        EXPECT_TRUE(drag.IsTransactionActive());

        EXPECT_TRUE(drag.CancelOnEscape(&first_stack));
        EXPECT_FALSE(first_stack.IsInTransaction());
        EXPECT_EQ(first->GetName(), "drag");
        EXPECT_TRUE(second_stack.IsInTransaction());
        EXPECT_EQ(second->GetName(), "keep");

        ASSERT_TRUE(second_stack.CancelTransaction());
        Object::Delete(root);
    }

    // 2. EngineContext overload enforces the same cross-context isolation.
    {
        ProjectSettings settings_a;
        SimulationServer sim_a(PhysicsBackendType::Null, false);
        EngineContext ctx_a(&settings_a, &sim_a);

        ProjectSettings settings_b;
        SimulationServer sim_b(PhysicsBackendType::Null, false);
        EngineContext ctx_b(&settings_b, &sim_b);

        auto* root_a = Object::New<Node3D>();
        auto* node_a = Object::New<Node3D>();
        node_a->SetName("drag_a");
        root_a->AddChild(node_a);
        ctx_a.SetSceneRoot(root_a, false);

        auto* root_b = Object::New<Node3D>();
        auto* node_b = Object::New<Node3D>();
        node_b->SetName("other_b");
        root_b->AddChild(node_b);
        ctx_b.SetSceneRoot(root_b, false);

        EditorDragTransactionController drag;
        ASSERT_TRUE(drag.ExecuteMutation(
                &ctx_a,
                "drag_a",
                std::make_unique<RenameNodeCommand>(node_a->GetInstanceId(), "dragging_a")));
        ASSERT_TRUE(ctx_b.BeginSceneTransaction("doc_b"));
        ASSERT_TRUE(ctx_b.ExecuteSceneCommand(
                std::make_unique<RenameNodeCommand>(node_b->GetInstanceId(), "keep_b")));

        EXPECT_FALSE(drag.CancelOnEscape(&ctx_b));
        EXPECT_FALSE(drag.CommitAndReset(&ctx_b));
        EXPECT_TRUE(ctx_b.IsInSceneTransaction());
        EXPECT_EQ(node_b->GetName(), "keep_b");
        EXPECT_TRUE(ctx_a.IsInSceneTransaction());

        EXPECT_TRUE(drag.CommitAndReset(&ctx_a));
        EXPECT_FALSE(ctx_a.IsInSceneTransaction());
        EXPECT_EQ(node_a->GetName(), "dragging_a");
        EXPECT_TRUE(ctx_b.IsInSceneTransaction());
        EXPECT_EQ(node_b->GetName(), "keep_b");

        ASSERT_TRUE(ctx_b.CancelSceneTransaction());
        ctx_a.ClearScene();
        ctx_b.ClearScene();
        Object::Delete(root_a);
        Object::Delete(root_b);
    }
}

TEST(TestEditorInteractions, drag_controller_abandon_recovers_from_unreachable_owner_stack) {
    using namespace gobot;

    auto* root = Object::New<Node3D>();
    auto* node = Object::New<Node3D>();
    node->SetName("drag");
    root->AddChild(node);

    EditorDragTransactionController drag;
    {
        SceneCommandStack owner_stack;
        ASSERT_TRUE(drag.ExecuteMutation(
                &owner_stack,
                "drag",
                std::make_unique<RenameNodeCommand>(node->GetInstanceId(), "dragging")));
        ASSERT_TRUE(drag.IsTransactionActive());
        ASSERT_TRUE(owner_stack.CancelTransaction());
    }

    // The owner stack is gone; a different stack can neither commit nor reuse the stale gesture.
    SceneCommandStack replacement_stack;
    EXPECT_FALSE(drag.CommitAndReset(&replacement_stack));
    EXPECT_FALSE(drag.ExecuteMutation(
            &replacement_stack,
            "drag",
            std::make_unique<RenameNodeCommand>(node->GetInstanceId(), "blocked")));
    EXPECT_TRUE(drag.IsTransactionActive());
    EXPECT_FALSE(replacement_stack.IsInTransaction());

    // Abandon clears only local state, after which a new gesture works on the replacement stack.
    drag.Abandon();
    EXPECT_FALSE(drag.IsTransactionActive());
    EXPECT_FALSE(drag.IsGestureCancelled());
    EXPECT_FALSE(replacement_stack.IsInTransaction());
    ASSERT_TRUE(drag.ExecuteMutation(
            &replacement_stack,
            "drag",
            std::make_unique<RenameNodeCommand>(node->GetInstanceId(), "dragging_again")));
    EXPECT_TRUE(drag.CommitAndReset(&replacement_stack));
    EXPECT_FALSE(replacement_stack.IsInTransaction());
    EXPECT_EQ(node->GetName(), "dragging_again");
    EXPECT_TRUE(replacement_stack.CanUndo());

    Object::Delete(root);
}

TEST(TestEditorInteractions, p31a_editor_headless_construct_and_per_tree_quit_routing) {
    using namespace gobot;

    ProjectSettings settings;
    Input input;
    RenderServer render_server;
    SimulationServer simulation;

    // Editor can be constructed headlessly with no SceneTree in existence at all.
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;

    // Headless ImGuiManager must complete full multi-frame BeginFrame/EndFrame cycles
    // cleanly across consecutive SceneTree::Process ticks without manual ImGui setup.
    auto* tree_a = Object::New<SceneTree>();
    tree_a->Initialize();
    auto* tree_b = Object::New<SceneTree>();
    tree_b->Initialize();
    tree_b->GetRoot()->AddChild(editor);
    ASSERT_EQ(editor->GetTree(), tree_b);

    // Run 3 consecutive headless frames through SceneTree::Process before any quit request.
    for (int frame = 0; frame < 3; ++frame) {
        EXPECT_FALSE(tree_b->Process(1.0 / 60.0));
    }

    // Quit requests on both trees: Editor must only confirm quit on its own owning tree_b.
    tree_a->RequestQuit();
    tree_b->RequestQuit();

    EXPECT_TRUE(tree_b->Process(1.0 / 60.0));
    EXPECT_FALSE(tree_b->IsQuitRequested());

    // Sibling tree_a remains untouched.
    EXPECT_TRUE(tree_a->IsQuitRequested());
    EXPECT_FALSE(tree_a->Process(1.0 / 60.0));

    tree_b->Finalize();
    Object::Delete(tree_b);
    tree_a->Finalize();
    Object::Delete(tree_a);
}

namespace gobot {
namespace {

class P31B2PhysicsProbeNode : public Node {
    GOBCLASS(P31B2PhysicsProbeNode, Node)
public:
    int process_count{0};
    int physics_count{0};
    double last_process_dt{0.0};
    double last_physics_dt{0.0};

    void NotificationCallBack(NotificationType notification) {
        if (notification == NotificationType::Process) {
            ++process_count;
            last_process_dt = GetProcessDeltaTime();
        } else if (notification == NotificationType::PhysicsProcess) {
            ++physics_count;
            last_physics_dt = GetPhysicsProcessDeltaTime();
        }
    }
};

} // namespace
} // namespace gobot

TEST(TestEditorInteractions, p31b2_advance_play_physics_single_dispatch_pause_freeze_and_explicit_step) {
    using namespace gobot;

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_p31b2_sync_play_physics";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);

    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE, 1);
    setenv("PYTHONPATH", GOBOT_TEST_PYTHON_PATH, 1);
    setenv("HOME", "/tmp/gobot-test-home", 1);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    Input input;
    RenderServer render_server;
    SimulationServer simulation;
    simulation.SetFixedTimeStep(static_cast<RealType>(0.02));
    simulation.SetMaxSubSteps(4);

    auto* editor_tree = Object::New<SceneTree>();
    editor_tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    editor_tree->GetRoot()->AddChild(editor);

    auto* editor_probe = Object::New<P31B2PhysicsProbeNode>();
    editor_probe->SetName("EditorTreeProbe");
    editor_tree->GetRoot()->AddChild(editor_probe);

    Node3D* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);

    const std::string script_source = R"PY(
import pathlib
import gobot

class Script(gobot.NodeScript):
    play_backend = gobot.PhysicsBackendType.Null

    def _path(self):
        return pathlib.Path(self.context.project_path) / "counts.txt"

    def _read(self):
        p = self._path()
        if not p.exists():
            return [0, 0, 0, 0]
        return [int(x) for x in p.read_text().strip().split(",")]

    def _write(self, vals):
        self._path().write_text(",".join(str(x) for x in vals))

    def _ready(self):
        v = self._read()
        v[0] += 1
        self._write(v)

    def _process(self, delta):
        del delta
        v = self._read()
        v[1] += 1
        self._write(v)

    def _physics_process(self, delta):
        del delta
        v = self._read()
        v[2] += 1
        self._write(v)

    def _exit_tree(self):
        v = self._read()
        v[3] += 1
        self._write(v)
)PY";
    {
        std::ofstream out(project_dir / "counter.py");
        ASSERT_TRUE(out.good());
        out << script_source;
    }
    auto script = MakeRef<PythonScript>();
    script->SetPath("res://counter.py", false);
    script->SetSourceCode(script_source);
    edited_root->SetScript(script);

    auto read_counts = [&]() -> std::string {
        std::ifstream in(project_dir / "counts.txt");
        return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    };

    ASSERT_TRUE(editor->PlayScene()) << editor->GetScenePlaySessionLastError();
    ASSERT_TRUE(editor->IsScenePlaySessionRunning());
    ASSERT_NE(editor->GetRuntimeSceneTree(), nullptr);
    EXPECT_NE(editor->GetRuntimeSceneTree(), editor_tree);
    EXPECT_EQ(read_counts(), "1,0,0,0");

    auto* runtime_probe = Object::New<P31B2PhysicsProbeNode>();
    runtime_probe->SetName("RuntimePhysicsProbe");
    editor->GetActiveSceneRoot()->AddChild(runtime_probe);

    // 1. Editor SceneTree::PhysicsProcess must NEVER drive Play physics (single-dispatch guarantee).
    editor_tree->PhysicsProcess(0.06);
    EXPECT_EQ(simulation.GetFrameCount(), 0u);
    EXPECT_EQ(runtime_probe->physics_count, 0);
    EXPECT_EQ(read_counts(), "1,0,0,0");
    const int editor_probe_phys_after_tree_tick = editor_probe->physics_count;

    // 2. Editor::AdvancePlayPhysics drives SimulationServer::AdvanceRealtime -> exact 1x C++ & Python per fixed step.
    EXPECT_EQ(editor->AdvancePlayPhysics(0.06), 3);
    EXPECT_EQ(simulation.GetFrameCount(), 3u);
    EXPECT_EQ(runtime_probe->physics_count, 3);
    EXPECT_NEAR(runtime_probe->last_physics_dt, 0.02, 1.0e-6);
    EXPECT_EQ(runtime_probe->process_count, 0);
    EXPECT_EQ(read_counts(), "1,0,3,0");
    EXPECT_EQ(editor_probe->physics_count, editor_probe_phys_after_tree_tick);

    // 3. Editor SceneTree::Process drives runtime Process ONCE without advancing physics.
    EXPECT_FALSE(editor_tree->Process(1.0 / 60.0));
    EXPECT_EQ(runtime_probe->process_count, 1);
    EXPECT_EQ(runtime_probe->physics_count, 3);
    EXPECT_EQ(simulation.GetFrameCount(), 3u);
    EXPECT_EQ(read_counts(), "1,1,3,0");

    // 4. Pause freezes normal realtime physics AND runtime Process.
    ASSERT_TRUE(editor->PauseScene());
    EXPECT_TRUE(simulation.IsPaused());
    EXPECT_EQ(editor->AdvancePlayPhysics(0.10), 0);
    EXPECT_FALSE(editor_tree->Process(1.0 / 60.0));
    editor_tree->PhysicsProcess(0.10);
    EXPECT_EQ(simulation.GetFrameCount(), 3u);
    EXPECT_EQ(runtime_probe->physics_count, 3);
    EXPECT_EQ(runtime_probe->process_count, 1);
    EXPECT_EQ(read_counts(), "1,1,3,0");

    // 5. Explicit single-step while paused fires C++ & Python PhysicsProcess exactly once.
    ASSERT_TRUE(editor->StepScene());
    EXPECT_TRUE(simulation.IsPaused());
    EXPECT_EQ(simulation.GetFrameCount(), 4u);
    EXPECT_EQ(runtime_probe->physics_count, 4);
    EXPECT_NEAR(runtime_probe->last_physics_dt, 0.02, 1.0e-6);
    EXPECT_EQ(runtime_probe->process_count, 1);
    EXPECT_EQ(read_counts(), "1,1,4,0");
    EXPECT_EQ(editor->AdvancePlayPhysics(0.10), 0);
    EXPECT_EQ(simulation.GetFrameCount(), 4u);
    EXPECT_EQ(runtime_probe->physics_count, 4);

    // 6. Resume -> advance -> Stop cleans up runtime tree and runs _exit_tree once.
    ASSERT_TRUE(editor->PlayScene()) << editor->GetScenePlaySessionLastError();
    EXPECT_EQ(editor->AdvancePlayPhysics(0.04), 2);
    EXPECT_EQ(simulation.GetFrameCount(), 6u);
    EXPECT_EQ(runtime_probe->physics_count, 6);
    EXPECT_EQ(read_counts(), "1,1,6,0");

    ASSERT_TRUE(editor->StopScene());
    EXPECT_FALSE(editor->IsScenePlaySessionRunning());
    EXPECT_EQ(editor->GetRuntimeSceneTree(), nullptr);
    EXPECT_EQ(editor->AdvancePlayPhysics(0.10), 0);
    EXPECT_EQ(read_counts(), "1,1,6,1");

    editor_tree->Finalize();
    Object::Delete(editor_tree);
    std::filesystem::remove_all(project_dir);
}

TEST(TestEditorInteractions, p31b2_async_play_physics_decoupled_from_render_pause_and_single_step) {
    using namespace gobot;

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_p31b2_async_play_physics";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);

    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE, 1);
    setenv("PYTHONPATH", GOBOT_TEST_PYTHON_PATH, 1);
    setenv("HOME", "/tmp/gobot-test-home", 1);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    Input input;
    RenderServer render_server;
    SimulationServer simulation;
    ASSERT_TRUE(simulation.SetAsyncSteppingEnabled(true));
    simulation.SetFixedTimeStep(static_cast<RealType>(0.02));
    simulation.SetMaxSubSteps(4);

    auto* editor_tree = Object::New<SceneTree>();
    editor_tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    editor_tree->GetRoot()->AddChild(editor);

    Node3D* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);

    const std::string script_source = R"PY(
import pathlib
import gobot

class Script(gobot.NodeScript):
    play_backend = gobot.PhysicsBackendType.Null

    def _path(self):
        return pathlib.Path(self.context.project_path) / "async_counts.txt"

    def _read(self):
        p = self._path()
        if not p.exists():
            return [0, 0, 0, 0]
        return [int(x) for x in p.read_text().strip().split(",")]

    def _write(self, vals):
        self._path().write_text(",".join(str(x) for x in vals))

    def _ready(self):
        v = self._read()
        v[0] += 1
        self._write(v)

    def _process(self, delta):
        del delta
        v = self._read()
        v[1] += 1
        self._write(v)

    def _physics_process(self, delta):
        del delta
        v = self._read()
        v[2] += 1
        self._write(v)

    def _exit_tree(self):
        v = self._read()
        v[3] += 1
        self._write(v)
)PY";
    {
        std::ofstream out(project_dir / "async_counter.py");
        ASSERT_TRUE(out.good());
        out << script_source;
    }
    auto script = MakeRef<PythonScript>();
    script->SetPath("res://async_counter.py", false);
    script->SetSourceCode(script_source);
    edited_root->SetScript(script);

    auto read_counts = [&]() -> std::string {
        std::ifstream in(project_dir / "async_counts.txt");
        return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    };

    ASSERT_TRUE(editor->PlayScene()) << editor->GetScenePlaySessionLastError();
    ASSERT_TRUE(simulation.IsSessionAsynchronous());

    auto* runtime_probe = Object::New<P31B2PhysicsProbeNode>();
    runtime_probe->SetName("AsyncRuntimeProbe");
    editor->GetActiveSceneRoot()->AddChild(runtime_probe);

    auto wait_until = [&](auto&& predicate) -> bool {
        for (int attempt = 0; attempt < 500; ++attempt) {
            if (predicate()) {
                return true;
            }
            editor->AdvancePlayPhysics(0.0);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return predicate();
    };

    ASSERT_TRUE(wait_until([&]() { return simulation.IsSessionReady(); }));

    // 1. Advance 3 async physics steps completely decoupled from editor_tree->Process (0 render frames).
    for (std::uint64_t expected = 1; expected <= 3; ++expected) {
        editor->AdvancePlayPhysics(0.02);
        ASSERT_TRUE(wait_until([&]() { return simulation.GetFrameCount() >= expected; }));
    }
    EXPECT_EQ(simulation.GetFrameCount(), 3u);
    EXPECT_EQ(runtime_probe->physics_count, 3);
    EXPECT_EQ(runtime_probe->process_count, 0);
    EXPECT_EQ(read_counts(), "1,0,3,0");

    // 2. One render tick drives runtime Process once without triggering extra physics steps.
    EXPECT_FALSE(editor_tree->Process(1.0 / 60.0));
    EXPECT_EQ(runtime_probe->process_count, 1);
    EXPECT_EQ(runtime_probe->physics_count, 3);
    EXPECT_EQ(read_counts(), "1,1,3,0");

    // 3. Pause freezes normal async realtime advancement while preserving explicit single-step polling.
    ASSERT_TRUE(editor->PauseScene());
    for (int i = 0; i < 5; ++i) {
        editor->AdvancePlayPhysics(0.05);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(simulation.GetFrameCount(), 3u);
    EXPECT_EQ(runtime_probe->physics_count, 3);
    EXPECT_EQ(read_counts(), "1,1,3,0");

    ASSERT_TRUE(editor->StepScene());
    EXPECT_EQ(runtime_probe->physics_count, 4);
    EXPECT_EQ(read_counts(), "1,1,4,0");
    ASSERT_TRUE(wait_until([&]() { return simulation.GetFrameCount() >= 4u; }));
    EXPECT_EQ(simulation.GetFrameCount(), 4u);
    for (int i = 0; i < 5; ++i) {
        editor->AdvancePlayPhysics(0.05);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(simulation.GetFrameCount(), 4u);
    EXPECT_EQ(runtime_probe->physics_count, 4);
    EXPECT_EQ(read_counts(), "1,1,4,0");

    ASSERT_TRUE(editor->StopScene());
    EXPECT_EQ(read_counts(), "1,1,4,1");
    wait_until([&]() { return !simulation.IsWorkerRetiring(); });

    editor_tree->Finalize();
    Object::Delete(editor_tree);
    std::filesystem::remove_all(project_dir);
}

namespace gobot {
namespace {

class P31B3ReentrantStopProbeNode : public Node {
    GOBCLASS(P31B3ReentrantStopProbeNode, Node)
public:
    Editor* editor_to_stop{nullptr};
    bool trigger_stop{false};
    int physics_calls{0};

    void NotificationCallBack(NotificationType notification) {
        if (notification == NotificationType::PhysicsProcess) {
            ++physics_calls;
            if (trigger_stop && editor_to_stop != nullptr) {
                trigger_stop = false;
                editor_to_stop->StopScenePlaySession();
            }
        }
    }
};

} // namespace
} // namespace gobot

TEST(TestEditorInteractions, p31b3_play_lifecycle_restores_selection_inspector_viewport_and_clears_runtime_refs) {
    using namespace gobot;

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_p31b3_editor_ref_lifecycle";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);

    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE, 1);
    setenv("PYTHONPATH", GOBOT_TEST_PYTHON_PATH, 1);
    setenv("HOME", "/tmp/gobot-test-home", 1);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    Input input;
    RenderServer render_server;
    SimulationServer simulation;
    simulation.SetFixedTimeStep(static_cast<RealType>(0.02));

    auto* editor_tree = Object::New<SceneTree>();
    editor_tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    editor_tree->GetRoot()->AddChild(editor);

    Node3D* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);
    auto* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);

    auto* edited_mesh = Object::New<MeshInstance3D>();
    edited_mesh->SetName("TargetBox");
    auto box_mesh = MakeRef<BoxMesh>();
    box_mesh->SetSize({1.2, 1.2, 1.2});
    edited_mesh->SetMesh(box_mesh);
    edited_mesh->SetPosition({0.0, 0.0, 0.0});
    edited_root->AddChild(edited_mesh);

    auto* edited_robot = Object::New<Robot3D>();
    edited_robot->SetName("TestBot");
    auto* edited_link = Object::New<Link3D>();
    edited_link->SetName("base_link");
    edited_robot->AddChild(edited_link);
    edited_root->AddChild(edited_robot);

    const ObjectID edited_mesh_id = edited_mesh->GetInstanceId();
    const ObjectID edited_robot_id = edited_robot->GetInstanceId();

    const std::string script_source = R"PY(
import pathlib
import gobot

class Script(gobot.NodeScript):
    play_backend = gobot.PhysicsBackendType.Null

    def _ready(self):
        project = pathlib.Path(self.context.project_path)
        target = self.node.find("TargetBox")
        target_id = target.id if target is not None else 0
        (project / "last_runtime_ids.txt").write_text(f"{self.node.id},{target_id}")
        if (project / "fail_ready.flag").exists():
            raise RuntimeError("injected _ready failure for P3-1b-3 test")
)PY";
    {
        std::ofstream out(project_dir / "lifecycle.py");
        ASSERT_TRUE(out.good());
        out << script_source;
    }
    auto script = MakeRef<PythonScript>();
    script->SetPath("res://lifecycle.py", false);
    script->SetSourceCode(script_source);
    edited_root->SetScript(script);

    auto read_recorded_runtime_ids = [&]() -> std::pair<ObjectID, ObjectID> {
        std::ifstream in(project_dir / "last_runtime_ids.txt");
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const std::size_t comma = text.find(',');
        if (comma == std::string::npos) {
            return {ObjectID{}, ObjectID{}};
        }
        return {ObjectID(static_cast<std::uint64_t>(std::stoull(text.substr(0, comma)))),
                ObjectID(static_cast<std::uint64_t>(std::stoull(text.substr(comma + 1))))};
    };

    auto* inspector_panel = editor->GetInspectorPanel();
    auto* scene_panel = editor->GetSceneEditorPanel();
    auto* node3d_editor = editor->GetNode3dEditor();
    ASSERT_NE(inspector_panel, nullptr);
    ASSERT_NE(scene_panel, nullptr);
    ASSERT_NE(node3d_editor, nullptr);
    auto* viewport_panel = node3d_editor->GetSceneView3DPanel();
    ASSERT_NE(viewport_panel, nullptr);

    node3d_editor->ApplySceneViewState({
            .eye = Vector3(0.0, -4.0, 0.0),
            .at = Vector3(0.0, 0.0, 0.0),
            .up = Vector3::UnitZ(),
            .fov_y = 50.0,
    });
    Camera3D* camera = node3d_editor->GetCamera3D();
    ASSERT_NE(camera, nullptr);
    const ImVec2 vp_pos{0.0f, 0.0f};
    const ImVec2 vp_size{800.0f, 600.0f};
    camera->SetAspect(static_cast<RealType>(vp_size.x / vp_size.y));

    auto project_world = [&](const Vector3& world_pt) -> ImVec2 {
        const Matrix4 vp = camera->GetProjectionMatrix() * camera->GetViewMatrix();
        const Vector4 clip = vp * Vector4(world_pt.x(), world_pt.y(), world_pt.z(), 1.0);
        const double ndc_x = clip.x() / clip.w();
        const double ndc_y = clip.y() / clip.w();
        return ImVec2(
                vp_pos.x + static_cast<float>((ndc_x * 0.5 + 0.5) * vp_size.x),
                vp_pos.y + static_cast<float>((0.5 - ndc_y * 0.5) * vp_size.y));
    };

    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(900.0f, 700.0f);
    while (io.Fonts->Fonts.Size < 2) {
        io.Fonts->AddFontDefault();
    }
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

    auto touch_panels_on_active_scene = [&](const Vector3& hover_world_pt) {
        const ImVec2 screen_pt = project_world(hover_world_pt);
        io.AddMousePosEvent(screen_pt.x, screen_pt.y);
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(400.0f, 600.0f), ImGuiCond_Always);
        ImGui::Begin("P31B3SceneTree");
        scene_panel->OnImGuiContent();
        ImGui::End();

        ImGui::SetNextWindowPos(ImVec2(420.0f, 0.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(400.0f, 600.0f), ImGuiCond_Always);
        ImGui::Begin("P31B3Inspector");
        inspector_panel->OnImGuiContent();
        ImGui::End();

        viewport_panel->ProcessViewportInput(editor->GetActiveSceneRoot(), vp_pos, vp_size, true, false);
        ImGui::EndFrame();
    };

    // 1. Start failure rollback must destroy runtime tree and leave zero runtime refs in Selection/Inspector/Viewport.
    editor->SetSelected(edited_mesh);
    touch_panels_on_active_scene(edited_mesh->GetGlobalTransform().translation());
    ASSERT_EQ(inspector_panel->GetInspectedNodeIds(), std::vector<ObjectID>({edited_mesh_id}));
    {
        std::ofstream flag(project_dir / "fail_ready.flag");
        flag << "fail";
    }
    EXPECT_FALSE(editor->PlayScene());
    EXPECT_FALSE(editor->IsScenePlaySessionRunning());
    EXPECT_EQ(editor->GetRuntimeSceneTree(), nullptr);
    EXPECT_FALSE(context->IsScenePlayActive());
    EXPECT_TRUE(simulation.IsPaused());
    EXPECT_FALSE(simulation.HasWorld());
    {
        const auto [failed_root_id, failed_target_id] = read_recorded_runtime_ids();
        ASSERT_TRUE(failed_root_id.IsValid());
        ASSERT_TRUE(failed_target_id.IsValid());
        EXPECT_EQ(ObjectDB::GetInstance(failed_root_id), nullptr);
        EXPECT_EQ(ObjectDB::GetInstance(failed_target_id), nullptr);
    }
    EXPECT_EQ(editor->GetSelected(), edited_mesh);
    EXPECT_EQ(editor->GetSelectedIds(), std::vector<ObjectID>({edited_mesh_id}));
    EXPECT_EQ(inspector_panel->GetEditorInspector(), nullptr);
    EXPECT_TRUE(inspector_panel->GetInspectedNodeIds().empty());
    EXPECT_FALSE(viewport_panel->HasActiveInteractionNodeReference());
    EXPECT_FALSE(scene_panel->HasTransientNodeReferences());
    std::filesystem::remove(project_dir / "fail_ready.flag");

    // 2. Start Play -> populate Selection, Inspector, SceneTree, Viewport hover, and MotionPlanning pin with runtime IDs.
    ASSERT_TRUE(editor->PlayScene()) << editor->GetScenePlaySessionLastError();
    ASSERT_TRUE(editor->IsScenePlaySessionRunning());
    SceneTree* rt_tree_1 = editor->GetRuntimeSceneTree();
    Node* rt_root_1 = editor->GetActiveSceneRoot();
    Node* rt_mesh_1 = editor->GetSelected();
    auto* rt_robot_1 = Object::PointerCastTo<Robot3D>(rt_root_1->GetNodeOrNull(NodePath("TestBot")));
    ASSERT_NE(rt_tree_1, nullptr);
    ASSERT_NE(rt_root_1, nullptr);
    ASSERT_NE(rt_mesh_1, nullptr);
    ASSERT_NE(rt_robot_1, nullptr);
    ASSERT_TRUE(editor->IsRuntimeNode(rt_mesh_1));
    const ObjectID rt_tree_1_id = rt_tree_1->GetInstanceId();
    const ObjectID rt_root_1_id = rt_root_1->GetInstanceId();
    const ObjectID rt_mesh_1_id = rt_mesh_1->GetInstanceId();
    const ObjectID rt_robot_1_id = rt_robot_1->GetInstanceId();

    // Pause briefly so viewport PickNode populates hover on runtime TargetBox cleanly.
    ASSERT_TRUE(editor->PauseScene());
    touch_panels_on_active_scene(Object::PointerCastTo<Node3D>(rt_mesh_1)->GetGlobalTransform().translation());
    editor->GetMotionPlanningSession()->SetPinnedRobotId(rt_robot_1_id);
    ASSERT_EQ(inspector_panel->GetInspectedNodeIds(), std::vector<ObjectID>({rt_mesh_1_id}));
    ASSERT_NE(inspector_panel->GetEditorInspector(), nullptr);
    ASSERT_EQ(viewport_panel->GetHoveredNodeId(), rt_mesh_1_id);
    ASSERT_TRUE(viewport_panel->HasActiveInteractionNodeReference());
    ASSERT_TRUE(scene_panel->HasTransientNodeReferences());
    ASSERT_EQ(editor->GetMotionPlanningSession()->GetPinnedRobotId(), rt_robot_1_id);

    // 3. ResetScenePlaySession must immediately purge ALL old runtime references (even without drawing another frame).
    ASSERT_TRUE(editor->ResetScenePlaySession()) << editor->GetScenePlaySessionLastError();
    EXPECT_EQ(ObjectDB::GetInstance(rt_tree_1_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_root_1_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_mesh_1_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_robot_1_id), nullptr);

    SceneTree* rt_tree_2 = editor->GetRuntimeSceneTree();
    Node* rt_root_2 = editor->GetActiveSceneRoot();
    Node* rt_mesh_2 = editor->GetSelected();
    ASSERT_NE(rt_tree_2, nullptr);
    ASSERT_NE(rt_root_2, nullptr);
    ASSERT_NE(rt_mesh_2, nullptr);
    EXPECT_NE(rt_tree_2->GetInstanceId(), rt_tree_1_id);
    EXPECT_NE(rt_mesh_2->GetInstanceId(), rt_mesh_1_id);
    EXPECT_EQ(editor->GetSelectedIds(), std::vector<ObjectID>({rt_mesh_2->GetInstanceId()}));
    EXPECT_EQ(inspector_panel->GetEditorInspector(), nullptr);
    EXPECT_TRUE(inspector_panel->GetInspectedNodeIds().empty());
    EXPECT_FALSE(viewport_panel->HasActiveInteractionNodeReference());
    EXPECT_FALSE(scene_panel->HasTransientNodeReferences());
    EXPECT_TRUE(editor->GetMotionPlanningSession()->GetPinnedRobotId().IsNull());

    // 4. Touch panels on runtime tree #2, then fail Reset -> must restore edited selection and purge all runtime refs.
    const ObjectID rt_tree_2_id = rt_tree_2->GetInstanceId();
    const ObjectID rt_root_2_id = rt_root_2->GetInstanceId();
    const ObjectID rt_mesh_2_id = rt_mesh_2->GetInstanceId();
    ASSERT_TRUE(editor->PauseScene());
    touch_panels_on_active_scene(Object::PointerCastTo<Node3D>(rt_mesh_2)->GetGlobalTransform().translation());
    ASSERT_EQ(inspector_panel->GetInspectedNodeIds(), std::vector<ObjectID>({rt_mesh_2_id}));
    ASSERT_EQ(viewport_panel->GetHoveredNodeId(), rt_mesh_2_id);
    {
        std::ofstream flag(project_dir / "fail_ready.flag");
        flag << "fail";
    }
    EXPECT_FALSE(editor->ResetScenePlaySession());
    EXPECT_FALSE(editor->IsScenePlaySessionRunning());
    EXPECT_EQ(editor->GetRuntimeSceneTree(), nullptr);
    EXPECT_TRUE(simulation.IsPaused());
    EXPECT_EQ(ObjectDB::GetInstance(rt_tree_2_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_root_2_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_mesh_2_id), nullptr);
    EXPECT_EQ(editor->GetSelected(), edited_mesh);
    EXPECT_EQ(editor->GetSelectedIds(), std::vector<ObjectID>({edited_mesh_id}));
    EXPECT_EQ(inspector_panel->GetEditorInspector(), nullptr);
    EXPECT_TRUE(inspector_panel->GetInspectedNodeIds().empty());
    EXPECT_FALSE(viewport_panel->HasActiveInteractionNodeReference());
    EXPECT_FALSE(scene_panel->HasTransientNodeReferences());
    std::filesystem::remove(project_dir / "fail_ready.flag");

    // 5. Next frame after failure cleanly binds Inspector, SceneTree, and Viewport back to the edited node.
    touch_panels_on_active_scene(edited_mesh->GetGlobalTransform().translation());
    EXPECT_EQ(inspector_panel->GetInspectedNodeIds(), std::vector<ObjectID>({edited_mesh_id}));
    EXPECT_NE(inspector_panel->GetEditorInspector(), nullptr);
    EXPECT_EQ(viewport_panel->GetHoveredNodeId(), edited_mesh_id);

    // 6. Edited robot pin is preserved across Play -> Stop, while runtime stop inside PhysicsProcess callback cleans all refs.
    editor->GetMotionPlanningSession()->SetPinnedRobotId(edited_robot_id);
    ASSERT_TRUE(editor->PlayScene()) << editor->GetScenePlaySessionLastError();
    SceneTree* rt_tree_3 = editor->GetRuntimeSceneTree();
    Node* rt_root_3 = editor->GetActiveSceneRoot();
    Node* rt_mesh_3 = editor->GetSelected();
    ASSERT_NE(rt_tree_3, nullptr);
    ASSERT_NE(rt_root_3, nullptr);
    ASSERT_NE(rt_mesh_3, nullptr);
    const ObjectID rt_tree_3_id = rt_tree_3->GetInstanceId();
    const ObjectID rt_root_3_id = rt_root_3->GetInstanceId();
    const ObjectID rt_mesh_3_id = rt_mesh_3->GetInstanceId();

    auto* stop_probe = Object::New<P31B3ReentrantStopProbeNode>();
    stop_probe->SetName("ReentrantStopProbe");
    stop_probe->editor_to_stop = editor;
    stop_probe->trigger_stop = true;
    rt_root_3->AddChild(stop_probe);

    ASSERT_TRUE(editor->PauseScene());
    touch_panels_on_active_scene(Object::PointerCastTo<Node3D>(rt_mesh_3)->GetGlobalTransform().translation());
    ASSERT_EQ(inspector_panel->GetInspectedNodeIds(), std::vector<ObjectID>({rt_mesh_3_id}));
    ASSERT_EQ(viewport_panel->GetHoveredNodeId(), rt_mesh_3_id);

    // Trigger reentrant StopScenePlaySession during fixed-step PhysicsProcess callback.
    // StepScene returns false because the callback stops Play and clears the physics world mid-step.
    EXPECT_FALSE(editor->StepScene());
    EXPECT_FALSE(editor->IsScenePlaySessionRunning());
    EXPECT_EQ(editor->GetRuntimeSceneTree(), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_tree_3_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_root_3_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_mesh_3_id), nullptr);
    EXPECT_EQ(editor->GetSelected(), edited_mesh);
    EXPECT_EQ(editor->GetSelectedIds(), std::vector<ObjectID>({edited_mesh_id}));
    EXPECT_EQ(inspector_panel->GetEditorInspector(), nullptr);
    EXPECT_TRUE(inspector_panel->GetInspectedNodeIds().empty());
    EXPECT_FALSE(viewport_panel->HasActiveInteractionNodeReference());
    EXPECT_FALSE(scene_panel->HasTransientNodeReferences());
    EXPECT_EQ(editor->GetMotionPlanningSession()->GetPinnedRobotId(), edited_robot_id);

    editor_tree->Finalize();
    Object::Delete(editor_tree);
    std::filesystem::remove_all(project_dir);
}

TEST(TestEditorInteractions, p31b3_play_runtime_mutations_never_pollute_edited_scene_dirty_or_undo_redo) {
    using namespace gobot;

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_p31b3_authoring_isolation";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);

    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE, 1);
    setenv("PYTHONPATH", GOBOT_TEST_PYTHON_PATH, 1);
    setenv("HOME", "/tmp/gobot-test-home", 1);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    Input input;
    RenderServer render_server;
    SimulationServer simulation;
    simulation.SetFixedTimeStep(static_cast<RealType>(0.02));

    auto* editor_tree = Object::New<SceneTree>();
    editor_tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    editor_tree->GetRoot()->AddChild(editor);

    Node3D* edited_root = editor->GetEditedSceneRoot();
    auto* context = editor->GetEngineContext();
    ASSERT_NE(edited_root, nullptr);
    ASSERT_NE(context, nullptr);

    auto mat = MakeRef<PBRMaterial3D>();
    mat->SetAlbedo(Color(0.2f, 0.4f, 0.6f, 1.0f));
    auto* edited_mesh = Object::New<MeshInstance3D>();
    edited_mesh->SetName("HeroMesh");
    edited_mesh->SetMesh(MakeRef<BoxMesh>());
    edited_mesh->SetMaterial(mat);
    edited_mesh->SetPosition({1.0, 2.0, 3.0});
    edited_root->AddChild(edited_mesh);

    const std::string script_source = R"PY(
import gobot

class Script(gobot.NodeScript):
    play_backend = gobot.PhysicsBackendType.Null

    def _ready(self):
        hero = self.node.find("HeroMesh")
        assert hero is not None
        hero.position = [9.0, 8.0, 7.0]
        extra = gobot.create_node("Node3D", "RuntimeSpawned")
        self.node.add_child(extra)

    def _physics_process(self, delta):
        hero = self.node.find("HeroMesh")
        if hero is not None:
            pos = hero.position
            hero.position = [pos[0] + delta, pos[1] - delta, pos[2] + 0.5]

    def _process(self, delta):
        del delta
        extra = self.node.find("RuntimeSpawned")
        if extra is not None:
            extra.name = "RuntimeRenamed"
)PY";
    {
        std::ofstream out(project_dir / "mutate_runtime.py");
        ASSERT_TRUE(out.good());
        out << script_source;
    }
    auto script = MakeRef<PythonScript>();
    script->SetPath("res://mutate_runtime.py", false);
    script->SetSourceCode(script_source);
    edited_root->SetScript(script);

    // Establish clean baseline, then execute 2 authoring commands and undo the 2nd so both Undo and Redo are active.
    editor->ClearSceneDirty();
    ASSERT_FALSE(editor->IsSceneDirty());

    ASSERT_TRUE(context->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            edited_mesh->GetInstanceId(), "position", Variant(Vector3(4.0, 5.0, 6.0)))));
    auto* authored_child = Object::New<Node3D>();
    authored_child->SetName("AuthoredChild");
    const ObjectID authored_child_id = authored_child->GetInstanceId();
    ASSERT_TRUE(context->ExecuteSceneCommand(std::make_unique<AddChildNodeCommand>(
            edited_root->GetInstanceId(), authored_child_id, true)));
    ASSERT_TRUE(context->UndoSceneCommand());

    ASSERT_TRUE(editor->IsSceneDirty());
    ASSERT_TRUE(context->CanUndoSceneCommand());
    ASSERT_TRUE(context->CanRedoSceneCommand());
    const std::uint64_t version_before = editor->GetSceneChangeVersion();
    const std::string undo_name_before = context->GetUndoSceneCommandName();
    const std::string redo_name_before = context->GetRedoSceneCommandName();
    const std::size_t edited_child_count_before = edited_root->GetChildCount();
    const ObjectID edited_mesh_id = edited_mesh->GetInstanceId();

    // Start Play and aggressively mutate runtime nodes + runtime Inspector property + attempt blocked authoring commands.
    editor->SetSelected(edited_mesh);
    ASSERT_TRUE(editor->PlayScene()) << editor->GetScenePlaySessionLastError();
    Node* runtime_mesh_node = editor->GetSelected();
    ASSERT_NE(runtime_mesh_node, nullptr);
    ASSERT_TRUE(editor->IsRuntimeNode(runtime_mesh_node));
    auto* runtime_mesh = Object::PointerCastTo<MeshInstance3D>(runtime_mesh_node);
    ASSERT_NE(runtime_mesh, nullptr);

    // Runtime Inspector write modifies only the runtime clone and never touches command stack / dirty flag.
    editor->GetInspectorPanel()->SyncSelection({runtime_mesh});
    EditorInspector* rt_inspector = editor->GetInspectorPanel()->GetEditorInspector();
    ASSERT_NE(rt_inspector, nullptr);
    EXPECT_NE(FindInspectorPropertyEditor(rt_inspector, "position"), nullptr);
    {
        Variant rt_var(runtime_mesh);
        VariantCache rt_cache(rt_var);
        PropertyDataModel rt_pos_model(rt_cache, runtime_mesh->GetType().get_property("position"));
        EXPECT_TRUE(rt_pos_model.IsRuntimeTarget());
        EXPECT_TRUE(rt_pos_model.SetValue(Variant(Vector3(12.0, 13.0, 14.0)), false));
    }
    if (auto rt_mat = dynamic_pointer_cast<PBRMaterial3D>(runtime_mesh->GetMaterial()); rt_mat.IsValid()) {
        rt_mat->SetAlbedo(Color(0.9f, 0.1f, 0.1f, 1.0f));
    }

    // Authoring mutations, Undo, Redo, and scene transactions must all be rejected while Play is active.
    EXPECT_FALSE(context->CanUndoSceneCommand());
    EXPECT_FALSE(context->CanRedoSceneCommand());
    EXPECT_FALSE(context->UndoSceneCommand());
    EXPECT_FALSE(context->RedoSceneCommand());
    EXPECT_FALSE(context->BeginSceneTransaction("BlockedPlayTx"));
    EXPECT_FALSE(context->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            edited_mesh_id, "position", Variant(Vector3(-99.0, -99.0, -99.0)))));
    EXPECT_FALSE(editor->AddGroundToEditedScene());

    EXPECT_EQ(editor->AdvancePlayPhysics(0.06), 3);
    EXPECT_FALSE(editor_tree->Process(1.0 / 60.0));
    ASSERT_TRUE(editor->PauseScene());
    ASSERT_TRUE(editor->StepScene());
    ASSERT_TRUE(editor->ResetScenePlaySession()) << editor->GetScenePlaySessionLastError();
    ASSERT_TRUE(editor->PlayScene()) << editor->GetScenePlaySessionLastError();
    EXPECT_EQ(editor->AdvancePlayPhysics(0.04), 2);
    ASSERT_TRUE(editor->StopScene());

    // After Stop: edited scene, material, Dirty flag, change version, and Undo/Redo stack are bit-for-bit preserved.
    EXPECT_TRUE(editor->IsSceneDirty());
    EXPECT_EQ(editor->GetSceneChangeVersion(), version_before);
    EXPECT_TRUE(context->CanUndoSceneCommand());
    EXPECT_TRUE(context->CanRedoSceneCommand());
    EXPECT_EQ(context->GetUndoSceneCommandName(), undo_name_before);
    EXPECT_EQ(context->GetRedoSceneCommandName(), redo_name_before);
    EXPECT_EQ(edited_root->GetChildCount(), edited_child_count_before);
    EXPECT_EQ(edited_root->GetNodeOrNull(NodePath("RuntimeSpawned")), nullptr);
    EXPECT_EQ(edited_root->GetNodeOrNull(NodePath("RuntimeRenamed")), nullptr);
    EXPECT_TRUE(edited_mesh->GetPosition().isApprox(Vector3(4.0, 5.0, 6.0), 1.0e-5));
    EXPECT_NEAR(mat->GetAlbedo().red(), 0.2f, 1.0e-5f);
    EXPECT_NEAR(mat->GetAlbedo().green(), 0.4f, 1.0e-5f);
    EXPECT_NEAR(mat->GetAlbedo().blue(), 0.6f, 1.0e-5f);

    // Authoring Redo and Undo still function cleanly after Stop.
    ASSERT_TRUE(context->RedoSceneCommand());
    EXPECT_EQ(edited_root->GetNodeOrNull(NodePath("AuthoredChild")), ObjectDB::GetInstance(authored_child_id));
    ASSERT_TRUE(context->UndoSceneCommand());
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_TRUE(edited_mesh->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), 1.0e-5));
    EXPECT_FALSE(editor->IsSceneDirty());

    // Clean scene round-trip: Play -> mutations -> Stop must keep IsSceneDirty() == false.
    const std::uint64_t clean_version = editor->GetSceneChangeVersion();
    ASSERT_TRUE(editor->PlayScene()) << editor->GetScenePlaySessionLastError();
    EXPECT_EQ(editor->AdvancePlayPhysics(0.04), 2);
    ASSERT_TRUE(editor->StopScene());
    EXPECT_FALSE(editor->IsSceneDirty());
    EXPECT_EQ(editor->GetSceneChangeVersion(), clean_version);

    editor_tree->Finalize();
    Object::Delete(editor_tree);
    std::filesystem::remove_all(project_dir);
}

TEST(TestEditorInteractions, p31b3_multi_round_play_pause_step_reset_stop_stress_cleans_objectdb_scripts_and_physics) {
    using namespace gobot;

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_p31b3_lifecycle_stress";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);

    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE, 1);
    setenv("PYTHONPATH", GOBOT_TEST_PYTHON_PATH, 1);
    setenv("HOME", "/tmp/gobot-test-home", 1);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    Input input;
    RenderServer render_server;
    SimulationServer simulation;
    simulation.SetFixedTimeStep(static_cast<RealType>(0.02));
    simulation.SetMaxSubSteps(4);

    auto* editor_tree = Object::New<SceneTree>();
    editor_tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    editor_tree->GetRoot()->AddChild(editor);

    Node3D* edited_root = editor->GetEditedSceneRoot();
    auto* context = editor->GetEngineContext();
    ASSERT_NE(edited_root, nullptr);
    ASSERT_NE(context, nullptr);

    auto* child = Object::New<Node3D>();
    child->SetName("StressChild");
    edited_root->AddChild(child);

    const std::string script_source = R"PY(
import pathlib
import gobot

class Script(gobot.NodeScript):
    play_backend = gobot.PhysicsBackendType.Null

    def _stats_path(self):
        return pathlib.Path(self.context.project_path) / "stress_stats.txt"

    def _read(self):
        p = self._stats_path()
        if not p.exists():
            return [0, 0, 0, 0]
        return [int(x) for x in p.read_text().strip().split(",")]

    def _write(self, vals):
        self._stats_path().write_text(",".join(str(x) for x in vals))

    def _ready(self):
        extra = gobot.create_node("Node3D", "DynamicStressNode")
        self.node.add_child(extra)
        (pathlib.Path(self.context.project_path) / "last_dynamic_id.txt").write_text(str(extra.id))
        v = self._read()
        v[0] += 1
        self._write(v)

    def _process(self, delta):
        del delta
        v = self._read()
        v[1] += 1
        self._write(v)

    def _physics_process(self, delta):
        del delta
        v = self._read()
        v[2] += 1
        self._write(v)

    def _exit_tree(self):
        v = self._read()
        v[3] += 1
        self._write(v)
)PY";
    {
        std::ofstream out(project_dir / "stress.py");
        ASSERT_TRUE(out.good());
        out << script_source;
    }
    auto script = MakeRef<PythonScript>();
    script->SetPath("res://stress.py", false);
    script->SetSourceCode(script_source);
    edited_root->SetScript(script);

    editor->ClearSceneDirty();
    const std::uint64_t baseline_version = editor->GetSceneChangeVersion();
    editor->SetSelected(child);

    auto read_dynamic_id = [&]() -> ObjectID {
        std::ifstream in(project_dir / "last_dynamic_id.txt");
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        return text.empty() ? ObjectID{} : ObjectID(static_cast<std::uint64_t>(std::stoull(text)));
    };
    auto read_stats = [&]() -> std::vector<int> {
        std::ifstream in(project_dir / "stress_stats.txt");
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::vector<int> out;
        std::size_t pos = 0;
        while (pos < text.size()) {
            const std::size_t comma = text.find(',', pos);
            const std::string part = text.substr(pos, comma == std::string::npos ? comma : comma - pos);
            out.push_back(std::stoi(part));
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        return out;
    };

    constexpr int kRounds = 5;
    std::vector<ObjectID> all_destroyed_runtime_ids;

    for (int round = 0; round < kRounds; ++round) {
        ASSERT_TRUE(editor->PlayScene()) << "round " << round << ": " << editor->GetScenePlaySessionLastError();
        ASSERT_EQ(editor->GetActiveSceneScriptCount(), 1u);
        SceneTree* tree_a = editor->GetRuntimeSceneTree();
        Node* root_a = editor->GetActiveSceneRoot();
        Node* child_a = editor->GetSelected();
        ASSERT_NE(tree_a, nullptr);
        ASSERT_NE(root_a, nullptr);
        ASSERT_NE(child_a, nullptr);
        EXPECT_NE(tree_a, editor_tree);
        const ObjectID tree_a_id = tree_a->GetInstanceId();
        const ObjectID root_a_id = root_a->GetInstanceId();
        const ObjectID child_a_id = child_a->GetInstanceId();
        const ObjectID dyn_a_id = read_dynamic_id();
        ASSERT_TRUE(dyn_a_id.IsValid());
        ASSERT_NE(ObjectDB::GetInstance(dyn_a_id), nullptr);

        // Sync Inspector on runtime node to verify cleanup every round.
        editor->GetInspectorPanel()->SyncSelection({child_a});
        ASSERT_EQ(editor->GetInspectorPanel()->GetInspectedNodeIds(), std::vector<ObjectID>({child_a_id}));

        // Play (2 steps) -> Process (1 frame) -> Pause (frozen) -> Step (+1).
        EXPECT_EQ(editor->AdvancePlayPhysics(0.04), 2);
        EXPECT_FALSE(editor_tree->Process(1.0 / 60.0));
        ASSERT_TRUE(editor->PauseScene());
        EXPECT_EQ(editor->AdvancePlayPhysics(0.06), 0);
        ASSERT_TRUE(editor->StepScene());

        // Reset -> old runtime tree & dynamic node destroyed immediately.
        ASSERT_TRUE(editor->ResetScenePlaySession()) << "round " << round << ": " << editor->GetScenePlaySessionLastError();
        EXPECT_EQ(ObjectDB::GetInstance(tree_a_id), nullptr);
        EXPECT_EQ(ObjectDB::GetInstance(root_a_id), nullptr);
        EXPECT_EQ(ObjectDB::GetInstance(child_a_id), nullptr);
        EXPECT_EQ(ObjectDB::GetInstance(dyn_a_id), nullptr);
        EXPECT_EQ(editor->GetInspectorPanel()->GetEditorInspector(), nullptr);
        all_destroyed_runtime_ids.insert(
                all_destroyed_runtime_ids.end(), {tree_a_id, root_a_id, child_a_id, dyn_a_id});

        SceneTree* tree_b = editor->GetRuntimeSceneTree();
        Node* root_b = editor->GetActiveSceneRoot();
        Node* child_b = editor->GetSelected();
        ASSERT_NE(tree_b, nullptr);
        ASSERT_NE(root_b, nullptr);
        ASSERT_NE(child_b, nullptr);
        const ObjectID tree_b_id = tree_b->GetInstanceId();
        const ObjectID root_b_id = root_b->GetInstanceId();
        const ObjectID child_b_id = child_b->GetInstanceId();
        const ObjectID dyn_b_id = read_dynamic_id();
        ASSERT_TRUE(dyn_b_id.IsValid());
        editor->GetInspectorPanel()->SyncSelection({child_b});

        // Play (resume after pause) -> 2 steps -> Pause -> Step (+1) -> Stop.
        ASSERT_TRUE(editor->PlayScene()) << "round " << round;
        EXPECT_EQ(editor->AdvancePlayPhysics(0.04), 2);
        ASSERT_TRUE(editor->PauseScene());
        ASSERT_TRUE(editor->StepScene());

        ASSERT_TRUE(editor->StopScene());
        EXPECT_FALSE(editor->IsScenePlaySessionRunning());
        EXPECT_EQ(editor->GetRuntimeSceneTree(), nullptr);
        EXPECT_EQ(editor->GetActiveSceneScriptCount(), 0u);
        EXPECT_FALSE(context->IsScenePlayActive());
        EXPECT_FALSE(simulation.HasActiveSession());
        EXPECT_FALSE(simulation.HasWorld());
        EXPECT_TRUE(simulation.IsPaused());
        EXPECT_FALSE(simulation.CaptureStateFrame());
        EXPECT_EQ(ObjectDB::GetInstance(tree_b_id), nullptr);
        EXPECT_EQ(ObjectDB::GetInstance(root_b_id), nullptr);
        EXPECT_EQ(ObjectDB::GetInstance(child_b_id), nullptr);
        EXPECT_EQ(ObjectDB::GetInstance(dyn_b_id), nullptr);
        EXPECT_EQ(editor->GetSelected(), child);
        EXPECT_EQ(editor->GetSelectedIds(), std::vector<ObjectID>({child->GetInstanceId()}));
        EXPECT_EQ(editor->GetInspectorPanel()->GetEditorInspector(), nullptr);
        EXPECT_TRUE(editor->GetInspectorPanel()->GetInspectedNodeIds().empty());
        EXPECT_FALSE(editor->GetNode3dEditor()->GetSceneView3DPanel()->HasActiveInteractionNodeReference());
        EXPECT_FALSE(editor->GetSceneEditorPanel()->HasTransientNodeReferences());
        EXPECT_FALSE(editor->IsSceneDirty());
        EXPECT_EQ(editor->GetSceneChangeVersion(), baseline_version);
        all_destroyed_runtime_ids.insert(
                all_destroyed_runtime_ids.end(), {tree_b_id, root_b_id, child_b_id, dyn_b_id});
    }

    // Verify all 10 runtime lifecycles (5 rounds x 2 trees) ran exact script counts and leaked zero ObjectDB entries.
    const std::vector<int> stats = read_stats();
    ASSERT_EQ(stats.size(), 4u);
    EXPECT_EQ(stats[0], kRounds * 2);  // _ready
    EXPECT_EQ(stats[1], kRounds * 1);  // _process
    EXPECT_EQ(stats[2], kRounds * 6);  // _physics_process (2+1 pre-reset, 2+1 post-reset)
    EXPECT_EQ(stats[3], kRounds * 2);  // _exit_tree
    for (const ObjectID id : all_destroyed_runtime_ids) {
        EXPECT_EQ(ObjectDB::GetInstance(id), nullptr);
    }

    editor_tree->Finalize();
    Object::Delete(editor_tree);
    std::filesystem::remove_all(project_dir);
}

namespace gobot {
namespace {

class P31B3ReentrantResetProbeNode : public Node {
    GOBCLASS(P31B3ReentrantResetProbeNode, Node)
public:
    struct ObservedState {
        int physics_calls{0};
        int process_calls{0};
        ScenePlayResetResult first_reset_status{ScenePlayResetResult::Failed};
        ScenePlayResetResult second_reset_status{ScenePlayResetResult::Failed};
        const Node* sim_root_before_reset{nullptr};
        const Node* sim_root_immediately_after_reset{nullptr};
        bool pending_flag_immediately_after_reset{false};
    };

    Editor* editor{nullptr};
    SimulationServer* simulation{nullptr};
    ObservedState* observed{nullptr};
    bool trigger_reset_on_physics{false};
    bool trigger_reset_on_process{false};
    bool duplicate_reset_call{false};
    bool override_with_stop{false};

    void TriggerReset() {
        if (editor == nullptr) {
            return;
        }
        if (observed != nullptr && simulation != nullptr) {
            observed->sim_root_before_reset = simulation->GetSceneRoot();
        }
        const ScenePlayResetResult first = editor->ResetScenePlaySessionWithStatus();
        if (observed != nullptr) {
            observed->first_reset_status = first;
            observed->pending_flag_immediately_after_reset = editor->HasPendingDeferredPlayReset();
            if (simulation != nullptr) {
                observed->sim_root_immediately_after_reset = simulation->GetSceneRoot();
            }
        }
        if (duplicate_reset_call) {
            const ScenePlayResetResult second = editor->ResetScenePlaySessionWithStatus();
            if (observed != nullptr) {
                observed->second_reset_status = second;
            }
        }
        if (override_with_stop) {
            editor->StopScenePlaySession();
        }
    }

    void NotificationCallBack(NotificationType notification) {
        if (notification == NotificationType::PhysicsProcess) {
            if (observed != nullptr) {
                ++observed->physics_calls;
            }
            if (trigger_reset_on_physics) {
                trigger_reset_on_physics = false;
                TriggerReset();
            }
        } else if (notification == NotificationType::Process) {
            if (observed != nullptr) {
                ++observed->process_calls;
            }
            if (trigger_reset_on_process) {
                trigger_reset_on_process = false;
                TriggerReset();
            }
        }
    }
};

} // namespace
} // namespace gobot

TEST(TestEditorInteractions, p31b3_reentrant_reset_in_callbacks_rebuilds_physics_world_and_restores_state) {
    using namespace gobot;

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_p31b3_reentrant_reset";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);

    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE, 1);
    setenv("PYTHONPATH", GOBOT_TEST_PYTHON_PATH, 1);
    setenv("HOME", "/tmp/gobot-test-home", 1);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    Input input;
    RenderServer render_server;
    SimulationServer simulation;
    simulation.SetFixedTimeStep(static_cast<RealType>(0.02));
    simulation.SetMaxSubSteps(4);

    auto* editor_tree = Object::New<SceneTree>();
    editor_tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    editor_tree->GetRoot()->AddChild(editor);

    Node3D* edited_root = editor->GetEditedSceneRoot();
    auto* context = editor->GetEngineContext();
    ASSERT_NE(edited_root, nullptr);
    ASSERT_NE(context, nullptr);

    auto* edited_child = Object::New<Node3D>();
    edited_child->SetName("ResetTargetChild");
    edited_root->AddChild(edited_child);
    const ObjectID edited_child_id = edited_child->GetInstanceId();

    const std::string script_source = R"PY(
import pathlib
import gobot

class Script(gobot.NodeScript):
    play_backend = gobot.PhysicsBackendType.Null

    def _stats_path(self):
        return pathlib.Path(self.context.project_path) / "reset_stats.txt"

    def _read(self):
        p = self._stats_path()
        if not p.exists():
            return [0, 0, 0, 0]
        return [int(x) for x in p.read_text().strip().split(",")]

    def _write(self, vals):
        self._stats_path().write_text(",".join(str(x) for x in vals))

    def _ready(self):
        project = pathlib.Path(self.context.project_path)
        (project / "last_ready_root_id.txt").write_text(str(self.node.id))
        v = self._read()
        v[0] += 1
        self._write(v)
        if (project / "fail_ready.flag").exists():
            raise RuntimeError("injected deferred reset failure")

    def _process(self, delta):
        del delta
        v = self._read()
        v[1] += 1
        self._write(v)

    def _physics_process(self, delta):
        del delta
        v = self._read()
        v[2] += 1
        self._write(v)

    def _exit_tree(self):
        v = self._read()
        v[3] += 1
        self._write(v)
)PY";
    {
        std::ofstream out(project_dir / "reentrant_reset.py");
        ASSERT_TRUE(out.good());
        out << script_source;
    }
    auto script = MakeRef<PythonScript>();
    script->SetPath("res://reentrant_reset.py", false);
    script->SetSourceCode(script_source);
    edited_root->SetScript(script);

    auto read_stats = [&]() -> std::vector<int> {
        std::ifstream in(project_dir / "reset_stats.txt");
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::vector<int> out;
        std::size_t pos = 0;
        while (pos < text.size()) {
            const std::size_t comma = text.find(',', pos);
            const std::string part = text.substr(pos, comma == std::string::npos ? comma : comma - pos);
            out.push_back(std::stoi(part));
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        return out;
    };
    auto read_last_ready_root_id = [&]() -> ObjectID {
        std::ifstream in(project_dir / "last_ready_root_id.txt");
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        return text.empty() ? ObjectID{} : ObjectID(static_cast<std::uint64_t>(std::stoull(text)));
    };

    auto* inspector_panel = editor->GetInspectorPanel();
    auto* viewport_panel = editor->GetNode3dEditor()->GetSceneView3DPanel();
    auto* scene_panel = editor->GetSceneEditorPanel();
    ASSERT_NE(inspector_panel, nullptr);
    ASSERT_NE(viewport_panel, nullptr);
    ASSERT_NE(scene_panel, nullptr);

    // 1. Reentrant Reset inside PhysicsProcess during AdvancePlayPhysics (running, non-external session).
    editor->SetSelected(edited_child);
    ASSERT_TRUE(editor->PlayScene()) << editor->GetScenePlaySessionLastError();
    ASSERT_FALSE(simulation.HasExternalSession());
    ASSERT_TRUE(simulation.HasActiveSession());
    ASSERT_FALSE(simulation.IsPaused());

    SceneTree* rt_tree_1 = editor->GetRuntimeSceneTree();
    Node* rt_root_1 = editor->GetActiveSceneRoot();
    Node* rt_child_1 = editor->GetSelected();
    ASSERT_NE(rt_tree_1, nullptr);
    ASSERT_NE(rt_root_1, nullptr);
    ASSERT_NE(rt_child_1, nullptr);
    ASSERT_EQ(simulation.GetSceneRoot(), rt_root_1);
    const ObjectID rt_tree_1_id = rt_tree_1->GetInstanceId();
    const ObjectID rt_root_1_id = rt_root_1->GetInstanceId();
    const ObjectID rt_child_1_id = rt_child_1->GetInstanceId();

    inspector_panel->SyncSelection({rt_child_1});
    ASSERT_EQ(inspector_panel->GetInspectedNodeIds(), std::vector<ObjectID>({rt_child_1_id}));

    P31B3ReentrantResetProbeNode::ObservedState obs_phys;
    auto* probe_1 = Object::New<P31B3ReentrantResetProbeNode>();
    probe_1->SetName("ReentrantResetProbe1");
    probe_1->editor = editor;
    probe_1->simulation = &simulation;
    probe_1->observed = &obs_phys;
    probe_1->trigger_reset_on_physics = true;
    probe_1->duplicate_reset_call = true;
    rt_root_1->AddChild(probe_1);
    const ObjectID probe_1_id = probe_1->GetInstanceId();

    EXPECT_EQ(editor->AdvancePlayPhysics(0.06), 0);
    // Reset was deferred inside PhysicsProcess (world NOT rebuilt mid-callback), then completed once callback exited.
    EXPECT_EQ(obs_phys.physics_calls, 1);
    EXPECT_EQ(obs_phys.first_reset_status, ScenePlayResetResult::Deferred);
    EXPECT_EQ(obs_phys.second_reset_status, ScenePlayResetResult::Deferred);
    EXPECT_TRUE(obs_phys.pending_flag_immediately_after_reset);
    EXPECT_EQ(obs_phys.sim_root_before_reset, rt_root_1);
    EXPECT_EQ(obs_phys.sim_root_immediately_after_reset, rt_root_1);
    EXPECT_FALSE(editor->HasPendingDeferredPlayReset());

    // Old runtime tree and all its nodes are completely destroyed in ObjectDB.
    EXPECT_EQ(ObjectDB::GetInstance(rt_tree_1_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_root_1_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_child_1_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(probe_1_id), nullptr);

    // New runtime tree & freshly rebuilt physics world are live and aligned.
    ASSERT_TRUE(editor->IsScenePlaySessionRunning());
    SceneTree* rt_tree_2 = editor->GetRuntimeSceneTree();
    Node* rt_root_2 = editor->GetActiveSceneRoot();
    Node* rt_child_2 = editor->GetSelected();
    ASSERT_NE(rt_tree_2, nullptr);
    ASSERT_NE(rt_root_2, nullptr);
    ASSERT_NE(rt_child_2, nullptr);
    EXPECT_NE(rt_tree_2, editor_tree);
    EXPECT_NE(rt_tree_2->GetInstanceId(), rt_tree_1_id);
    EXPECT_NE(rt_root_2->GetInstanceId(), rt_root_1_id);
    EXPECT_NE(rt_child_2->GetInstanceId(), rt_child_1_id);
    EXPECT_TRUE(simulation.HasActiveSession());
    EXPECT_TRUE(simulation.HasWorld());
    EXPECT_EQ(simulation.GetSceneRoot(), rt_root_2);
    EXPECT_TRUE(simulation.GetLastError().empty()) << simulation.GetLastError();
    EXPECT_FALSE(simulation.IsPaused());
    EXPECT_EQ(simulation.GetFrameCount(), 0u);
    EXPECT_EQ(editor->GetSelectedIds(), std::vector<ObjectID>({rt_child_2->GetInstanceId()}));
    EXPECT_EQ(inspector_panel->GetEditorInspector(), nullptr);
    EXPECT_TRUE(inspector_panel->GetInspectedNodeIds().empty());
    EXPECT_FALSE(viewport_panel->HasActiveInteractionNodeReference());
    EXPECT_FALSE(scene_panel->HasTransientNodeReferences());

    // Verify subsequent single step executes exact 1x C++ and 1x Python callback on the new runtime tree & world.
    P31B3ReentrantResetProbeNode::ObservedState obs_after_1;
    auto* probe_2 = Object::New<P31B3ReentrantResetProbeNode>();
    probe_2->SetName("PostResetProbe2");
    probe_2->observed = &obs_after_1;
    rt_root_2->AddChild(probe_2);
    const int py_phys_before_step2 = read_stats()[2];
    EXPECT_EQ(editor->AdvancePlayPhysics(0.02), 1);
    EXPECT_EQ(simulation.GetFrameCount(), 1u);
    EXPECT_EQ(obs_after_1.physics_calls, 1);
    EXPECT_EQ(read_stats()[2], py_phys_before_step2 + 1);
    inspector_panel->SyncSelection(editor->GetSelectedNodes());
    EXPECT_EQ(inspector_panel->GetInspectedNodeIds(), std::vector<ObjectID>({rt_child_2->GetInstanceId()}));
    EXPECT_NE(inspector_panel->GetEditorInspector(), nullptr);

    // 2. Reentrant Reset inside PhysicsProcess during paused StepScene() preserves paused state & rebuilds world.
    const ObjectID rt_tree_2_id = rt_tree_2->GetInstanceId();
    const ObjectID rt_root_2_id = rt_root_2->GetInstanceId();
    const ObjectID rt_child_2_id = rt_child_2->GetInstanceId();
    P31B3ReentrantResetProbeNode::ObservedState obs_step;
    probe_2->editor = editor;
    probe_2->simulation = &simulation;
    probe_2->observed = &obs_step;
    probe_2->trigger_reset_on_physics = true;

    ASSERT_TRUE(editor->PauseScene());
    ASSERT_TRUE(editor->StepScene());
    EXPECT_EQ(obs_step.first_reset_status, ScenePlayResetResult::Deferred);
    EXPECT_FALSE(editor->HasPendingDeferredPlayReset());
    EXPECT_EQ(ObjectDB::GetInstance(rt_tree_2_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_root_2_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_child_2_id), nullptr);

    SceneTree* rt_tree_3 = editor->GetRuntimeSceneTree();
    Node* rt_root_3 = editor->GetActiveSceneRoot();
    Node* rt_child_3 = editor->GetSelected();
    ASSERT_NE(rt_tree_3, nullptr);
    ASSERT_NE(rt_root_3, nullptr);
    ASSERT_NE(rt_child_3, nullptr);
    EXPECT_NE(rt_tree_3->GetInstanceId(), rt_tree_2_id);
    EXPECT_TRUE(simulation.HasActiveSession());
    EXPECT_EQ(simulation.GetSceneRoot(), rt_root_3);
    EXPECT_TRUE(simulation.IsPaused());
    EXPECT_EQ(simulation.GetFrameCount(), 0u);
    EXPECT_EQ(editor->AdvancePlayPhysics(0.10), 0);  // Remains frozen while paused.

    P31B3ReentrantResetProbeNode::ObservedState obs_after_2;
    auto* probe_3 = Object::New<P31B3ReentrantResetProbeNode>();
    probe_3->SetName("PostResetProbe3");
    probe_3->observed = &obs_after_2;
    rt_root_3->AddChild(probe_3);
    const int py_phys_before_step3 = read_stats()[2];
    ASSERT_TRUE(editor->StepScene());
    EXPECT_EQ(simulation.GetFrameCount(), 1u);
    EXPECT_EQ(obs_after_2.physics_calls, 1);
    EXPECT_EQ(read_stats()[2], py_phys_before_step3 + 1);

    // 3. Reentrant Reset inside Process callback (editor_tree->Process) rebuilds world & restores state.
    ASSERT_TRUE(editor->PlayScene()) << editor->GetScenePlaySessionLastError();
    const ObjectID rt_tree_3_id = rt_tree_3->GetInstanceId();
    const ObjectID rt_root_3_id = rt_root_3->GetInstanceId();
    P31B3ReentrantResetProbeNode::ObservedState obs_proc;
    probe_3->editor = editor;
    probe_3->simulation = &simulation;
    probe_3->observed = &obs_proc;
    probe_3->trigger_reset_on_process = true;

    EXPECT_FALSE(editor_tree->Process(1.0 / 60.0));
    EXPECT_EQ(obs_proc.process_calls, 1);
    EXPECT_EQ(obs_proc.first_reset_status, ScenePlayResetResult::Deferred);
    EXPECT_EQ(ObjectDB::GetInstance(rt_tree_3_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_root_3_id), nullptr);
    ASSERT_TRUE(editor->IsScenePlaySessionRunning());
    Node* rt_root_4 = editor->GetActiveSceneRoot();
    ASSERT_NE(rt_root_4, nullptr);
    EXPECT_NE(rt_root_4->GetInstanceId(), rt_root_3_id);
    EXPECT_TRUE(simulation.HasActiveSession());
    EXPECT_EQ(simulation.GetSceneRoot(), rt_root_4);
    EXPECT_FALSE(simulation.IsPaused());

    // 4. Non-reentrant ResetScenePlaySessionWithStatus() returns Completed.
    EXPECT_EQ(editor->ResetScenePlaySessionWithStatus(), ScenePlayResetResult::Completed);
    Node* rt_root_5 = editor->GetActiveSceneRoot();
    ASSERT_NE(rt_root_5, nullptr);
    EXPECT_EQ(simulation.GetSceneRoot(), rt_root_5);

    // 5. Deferred Reset failure rollback (injected _ready failure) restores edited selection & cleans all runtime IDs.
    const ObjectID rt_tree_5_id = editor->GetRuntimeSceneTree()->GetInstanceId();
    const ObjectID rt_root_5_id = rt_root_5->GetInstanceId();
    P31B3ReentrantResetProbeNode::ObservedState obs_fail;
    auto* probe_5 = Object::New<P31B3ReentrantResetProbeNode>();
    probe_5->SetName("FailResetProbe5");
    probe_5->editor = editor;
    probe_5->simulation = &simulation;
    probe_5->observed = &obs_fail;
    probe_5->trigger_reset_on_physics = true;
    rt_root_5->AddChild(probe_5);
    {
        std::ofstream flag(project_dir / "fail_ready.flag");
        flag << "fail";
    }
    EXPECT_FALSE(editor->StepScene());
    EXPECT_EQ(obs_fail.first_reset_status, ScenePlayResetResult::Deferred);
    EXPECT_FALSE(editor->IsScenePlaySessionRunning());
    EXPECT_FALSE(editor->HasPendingDeferredPlayReset());
    EXPECT_EQ(editor->GetRuntimeSceneTree(), nullptr);
    EXPECT_FALSE(simulation.HasActiveSession());
    EXPECT_TRUE(simulation.IsPaused());
    EXPECT_EQ(ObjectDB::GetInstance(rt_tree_5_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_root_5_id), nullptr);
    const ObjectID failed_new_root_id = read_last_ready_root_id();
    ASSERT_TRUE(failed_new_root_id.IsValid());
    EXPECT_EQ(ObjectDB::GetInstance(failed_new_root_id), nullptr);
    EXPECT_EQ(editor->GetSelected(), edited_child);
    EXPECT_EQ(editor->GetSelectedIds(), std::vector<ObjectID>({edited_child_id}));
    EXPECT_EQ(inspector_panel->GetEditorInspector(), nullptr);
    EXPECT_TRUE(inspector_panel->GetInspectedNodeIds().empty());
    std::filesystem::remove(project_dir / "fail_ready.flag");

    // 6. Reentrant Reset followed by Stop in the SAME callback: Stop wins and cancels the pending reset.
    ASSERT_TRUE(editor->PlayScene()) << editor->GetScenePlaySessionLastError();
    Node* rt_root_6 = editor->GetActiveSceneRoot();
    ASSERT_NE(rt_root_6, nullptr);
    const ObjectID rt_tree_6_id = editor->GetRuntimeSceneTree()->GetInstanceId();
    const ObjectID rt_root_6_id = rt_root_6->GetInstanceId();
    P31B3ReentrantResetProbeNode::ObservedState obs_override;
    auto* probe_6 = Object::New<P31B3ReentrantResetProbeNode>();
    probe_6->SetName("ResetThenStopProbe6");
    probe_6->editor = editor;
    probe_6->simulation = &simulation;
    probe_6->observed = &obs_override;
    probe_6->trigger_reset_on_physics = true;
    probe_6->override_with_stop = true;
    rt_root_6->AddChild(probe_6);

    EXPECT_EQ(editor->AdvancePlayPhysics(0.02), 0);
    EXPECT_EQ(obs_override.first_reset_status, ScenePlayResetResult::Deferred);
    EXPECT_FALSE(editor->HasPendingDeferredPlayReset());
    EXPECT_FALSE(editor->IsScenePlaySessionRunning());
    EXPECT_EQ(editor->GetRuntimeSceneTree(), nullptr);
    EXPECT_FALSE(simulation.HasActiveSession());
    EXPECT_EQ(ObjectDB::GetInstance(rt_tree_6_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_root_6_id), nullptr);
    EXPECT_EQ(editor->GetSelected(), edited_child);
    EXPECT_EQ(editor->GetSelectedIds(), std::vector<ObjectID>({edited_child_id}));

    editor_tree->Finalize();
    Object::Delete(editor_tree);
    std::filesystem::remove_all(project_dir);
}

TEST(TestEditorInteractions, b3a_editor_play_start_options_and_reentrant_completed_callback_reset_and_stop) {
    using namespace gobot;

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_b3a_editor_options_reentrant";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);
    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE, 1);
    setenv("PYTHONPATH", GOBOT_TEST_PYTHON_PATH, 1);
    setenv("HOME", "/tmp/gobot-test-home", 1);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    Input input;
    RenderServer render_server;
    SimulationServer simulation(PhysicsBackendType::Null, true);
    simulation.SetFixedTimeStep(0.002);
    simulation.SetMaxSubSteps(8);

    auto* editor_tree = Object::New<SceneTree>();
    editor_tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    editor_tree->GetRoot()->AddChild(editor);

    Node* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);
    auto* robot = Object::New<Robot3D>();
    robot->SetName("TestBot");
    auto* base_link = Object::New<Link3D>();
    base_link->SetName("base");
    robot->AddChild(base_link);
    auto* joint = Object::New<Joint3D>();
    joint->SetName("hinge");
    joint->SetJointType(JointType::Revolute);
    joint->SetParentLink("base");
    joint->SetChildLink("arm");
    joint->SetAxis({0.0, 1.0, 0.0});
    base_link->AddChild(joint);
    auto* arm_link = Object::New<Link3D>();
    arm_link->SetName("arm");
    arm_link->SetHasInertial(true);
    arm_link->SetMass(1.0);
    arm_link->SetInertiaDiagonal({0.05, 0.05, 0.05});
    joint->AddChild(arm_link);
    edited_root->AddChild(robot);

    auto* edited_child = Object::New<Node3D>();
    edited_child->SetName("TrackedTarget");
    edited_root->AddChild(edited_child);
    const ObjectID edited_child_id = edited_child->GetInstanceId();

    const std::filesystem::path marker_file = project_dir / "b3a_script_ran.txt";
    const std::string script_source = R"PY(
import pathlib
import gobot

class Script(gobot.NodeScript):
    def _ready(self):
        p = pathlib.Path(self.context.project_path) / "b3a_script_ran.txt"
        p.write_text("ran")
)PY";
    {
        std::ofstream out(project_dir / "blocked_script.py");
        ASSERT_TRUE(out.good());
        out << script_source;
    }
    auto script = MakeRef<PythonScript>();
    script->SetPath("res://blocked_script.py", false);
    script->SetSourceCode(script_source);
    edited_root->SetScript(script);

    const bool has_mujoco = PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu);
    ScenePlayStartOptions opts;
    opts.run_node_scripts = false;
    if (has_mujoco) {
        opts.override_backend = PhysicsBackendType::MuJoCoCpu;
    }

    editor->SetSelected(edited_child);
    ASSERT_EQ(simulation.GetBackendType(), PhysicsBackendType::Null);
    ASSERT_TRUE(editor->PlayScene(opts)) << editor->GetScenePlaySessionLastError();
    EXPECT_EQ(editor->GetActiveSceneScriptCount(), 0u);
    EXPECT_FALSE(editor->GetActivePlayStartOptions().run_node_scripts);
    EXPECT_EQ(editor->GetActivePlayStartOptions().override_backend, opts.override_backend);
    if (has_mujoco) {
        EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::MuJoCoCpu);
    }
    EXPECT_FALSE(std::filesystem::exists(marker_file));

    // 1. Ordinary Reset preserves ScenePlayStartOptions and keeps script isolated.
    const ObjectID rt_tree_1_id = editor->GetRuntimeSceneTree()->GetInstanceId();
    const ObjectID rt_root_1_id = editor->GetActiveSceneRoot()->GetInstanceId();
    EXPECT_EQ(editor->ResetScenePlaySessionWithStatus(), ScenePlayResetResult::Completed);
    EXPECT_EQ(ObjectDB::GetInstance(rt_tree_1_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_root_1_id), nullptr);
    EXPECT_TRUE(editor->IsScenePlaySessionRunning());
    EXPECT_EQ(editor->GetActiveSceneScriptCount(), 0u);
    EXPECT_FALSE(editor->GetActivePlayStartOptions().run_node_scripts);
    EXPECT_EQ(editor->GetActivePlayStartOptions().override_backend, opts.override_backend);
    if (has_mujoco) {
        EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::MuJoCoCpu);
    }
    EXPECT_FALSE(std::filesystem::exists(marker_file));

    // 2. Reentrant Editor::ResetScenePlaySessionWithStatus() from FixedStepCompleted on substep 2
    //    must halt remaining substeps, flush cleanly, rebuild runtime tree & world, and preserve options.
    const ObjectID rt_tree_2_id = editor->GetRuntimeSceneTree()->GetInstanceId();
    const ObjectID rt_root_2_id = editor->GetActiveSceneRoot()->GetInstanceId();
    int cb_calls = 0;
    ScenePlayResetResult reentrant_status = ScenePlayResetResult::Failed;
    simulation.SetFixedStepCompletedCallback(
            [&](const std::shared_ptr<const SimulationStateFrame>& frame) {
                ++cb_calls;
                if (frame->tick == 2) {
                    reentrant_status = editor->ResetScenePlaySessionWithStatus();
                }
            },
            true);

    EXPECT_EQ(editor->AdvancePlayPhysics(0.016), 2);
    EXPECT_EQ(cb_calls, 2);
    EXPECT_EQ(reentrant_status, ScenePlayResetResult::Deferred);
    EXPECT_FALSE(editor->HasPendingDeferredPlayReset());
    EXPECT_EQ(ObjectDB::GetInstance(rt_tree_2_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_root_2_id), nullptr);
    ASSERT_TRUE(editor->IsScenePlaySessionRunning());
    ASSERT_NE(editor->GetActiveSceneRoot(), nullptr);
    EXPECT_EQ(simulation.GetSceneRoot(), editor->GetActiveSceneRoot());
    EXPECT_EQ(simulation.GetFrameCount(), 0u);
    EXPECT_EQ(editor->GetActiveSceneScriptCount(), 0u);
    EXPECT_FALSE(editor->GetActivePlayStartOptions().run_node_scripts);
    EXPECT_EQ(editor->GetActivePlayStartOptions().override_backend, opts.override_backend);
    if (has_mujoco) {
        EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::MuJoCoCpu);
    }
    ASSERT_NE(editor->GetSelected(), nullptr);
    EXPECT_EQ(editor->GetSelected()->GetName(), "TrackedTarget");
    EXPECT_FALSE(std::filesystem::exists(marker_file));

    // 3. Reentrant Editor::StopScene() from FixedStepCompleted exits cleanly and restores original backend.
    const ObjectID rt_tree_3_id = editor->GetRuntimeSceneTree()->GetInstanceId();
    const ObjectID rt_root_3_id = editor->GetActiveSceneRoot()->GetInstanceId();
    int stop_cb_calls = 0;
    simulation.SetFixedStepCompletedCallback(
            [&](const std::shared_ptr<const SimulationStateFrame>&) {
                ++stop_cb_calls;
                editor->StopScene();
            },
            true);

    EXPECT_EQ(editor->AdvancePlayPhysics(0.016), 1);
    EXPECT_EQ(stop_cb_calls, 1);
    EXPECT_FALSE(editor->IsScenePlaySessionRunning());
    EXPECT_FALSE(editor->HasPendingDeferredPlayReset());
    EXPECT_FALSE(simulation.HasActiveSession());
    EXPECT_EQ(ObjectDB::GetInstance(rt_tree_3_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_root_3_id), nullptr);
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_TRUE(editor->GetActivePlayStartOptions().run_node_scripts);
    EXPECT_FALSE(editor->GetActivePlayStartOptions().override_backend.has_value());
    EXPECT_EQ(editor->GetSelected(), edited_child);
    EXPECT_EQ(editor->GetSelectedIds(), std::vector<ObjectID>({edited_child_id}));
    EXPECT_FALSE(editor->IsSceneDirty());
    EXPECT_FALSE(std::filesystem::exists(marker_file));

    editor_tree->Finalize();
    Object::Delete(editor_tree);
    std::filesystem::remove_all(project_dir);
}

TEST(TestEditorInteractions, b3a_async_reset_waits_for_controlled_worker_retire_stop_cancel_and_10x_stress) {
    using namespace gobot;

    struct RetireGate {
        std::mutex mutex;
        std::condition_variable cv;
        bool hold_retire{false};
        int entered_retire_count{0};
        int exited_retire_count{0};
    };

    class ControlledRetireWorld final : public NullPhysicsWorld {
    public:
        explicit ControlledRetireWorld(std::shared_ptr<RetireGate> gate) : gate_(std::move(gate)) {}
        ~ControlledRetireWorld() override {
            if (!gate_) return;
            std::unique_lock<std::mutex> lock(gate_->mutex);
            if (!gate_->hold_retire) return;
            ++gate_->entered_retire_count;
            gate_->cv.notify_all();
            gate_->cv.wait(lock, [&]() { return !gate_->hold_retire; });
            ++gate_->exited_retire_count;
            gate_->cv.notify_all();
        }
    private:
        std::shared_ptr<RetireGate> gate_;
    };

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_b3a_async_retire_stress";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);
    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE, 1);
    setenv("PYTHONPATH", GOBOT_TEST_PYTHON_PATH, 1);
    setenv("HOME", "/tmp/gobot-test-home", 1);

    auto gate = std::make_shared<RetireGate>();
    const PhysicsBackendInfo original_null_info = PhysicsServer::GetBackendInfo(PhysicsBackendType::Null);
    struct BackendRestoreGuard {
        PhysicsBackendInfo info;
        std::shared_ptr<RetireGate> gate;
        ~BackendRestoreGuard() {
            if (gate) {
                std::lock_guard<std::mutex> lock(gate->mutex);
                gate->hold_retire = false;
                gate->cv.notify_all();
            }
            PhysicsServer::RegisterBackend(info, []() -> Ref<PhysicsWorld> {
                return MakeRef<NullPhysicsWorld>();
            });
        }
    } backend_guard{original_null_info, gate};

    PhysicsServer::RegisterBackend(original_null_info, [gate]() -> Ref<PhysicsWorld> {
        return MakeRef<ControlledRetireWorld>(gate);
    });

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    Input input;
    RenderServer render_server;
    SimulationServer simulation(PhysicsBackendType::Null, true);
    simulation.SetFixedTimeStep(0.002);
    simulation.SetMaxSubSteps(8);
    ASSERT_TRUE(simulation.SetAsyncSteppingEnabled(true));

    auto* editor_tree = Object::New<SceneTree>();
    editor_tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    editor_tree->GetRoot()->AddChild(editor);

    Node* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);
    auto* robot = Object::New<Robot3D>();
    robot->SetName("AsyncBot");
    auto* base_link = Object::New<Link3D>();
    base_link->SetName("base");
    robot->AddChild(base_link);
    auto* joint = Object::New<Joint3D>();
    joint->SetName("hinge");
    joint->SetJointType(JointType::Revolute);
    joint->SetParentLink("base");
    joint->SetChildLink("arm");
    joint->SetAxis({0.0, 1.0, 0.0});
    base_link->AddChild(joint);
    auto* arm_link = Object::New<Link3D>();
    arm_link->SetName("arm");
    arm_link->SetHasInertial(true);
    arm_link->SetMass(1.0);
    arm_link->SetInertiaDiagonal({0.05, 0.05, 0.05});
    joint->AddChild(arm_link);
    edited_root->AddChild(robot);

    auto* edited_child = Object::New<Node3D>();
    edited_child->SetName("AsyncTarget");
    edited_root->AddChild(edited_child);
    const ObjectID edited_child_id = edited_child->GetInstanceId();

    const std::filesystem::path marker_file = project_dir / "async_script_ran.txt";
    const std::string script_source = R"PY(
import pathlib
import gobot

class Script(gobot.NodeScript):
    def _ready(self):
        (pathlib.Path(self.context.project_path) / "async_script_ran.txt").write_text("ran")
)PY";
    {
        std::ofstream out(project_dir / "async_blocked.py");
        ASSERT_TRUE(out.good());
        out << script_source;
    }
    auto script = MakeRef<PythonScript>();
    script->SetPath("res://async_blocked.py", false);
    script->SetSourceCode(script_source);
    edited_root->SetScript(script);

    auto pump_until = [&](auto predicate) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < deadline) {
            editor->AdvancePlayPhysics(0.0);
            if (predicate()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return false;
    };

    // Part A: Controlled delayed worker retirement during deferred Reset triggered from FixedStepCompleted.
    ScenePlayStartOptions null_opts;
    null_opts.run_node_scripts = false;
    null_opts.override_backend = PhysicsBackendType::Null;
    editor->SetSelected(edited_child);
    ASSERT_TRUE(editor->PlayScene(null_opts)) << editor->GetScenePlaySessionLastError();
    ASSERT_TRUE(pump_until([&]() { return simulation.IsWorldReady() && !simulation.IsAsyncOperationPending(); }));

    const ObjectID rt_tree_a1 = editor->GetRuntimeSceneTree()->GetInstanceId();
    const ObjectID rt_root_a1 = editor->GetActiveSceneRoot()->GetInstanceId();

    bool reset_called = false;
    ScenePlayResetResult cb_reset_result = ScenePlayResetResult::Failed;
    simulation.SetFixedStepCompletedCallback(
            [&](const std::shared_ptr<const SimulationStateFrame>&) {
                if (!reset_called) {
                    reset_called = true;
                    {
                        std::lock_guard<std::mutex> lock(gate->mutex);
                        gate->hold_retire = true;
                    }
                    cb_reset_result = editor->ResetScenePlaySessionWithStatus();
                }
            },
            true);

    // Trigger one async step and poll until callback triggers deferred Reset.
    const auto step_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!reset_called && std::chrono::steady_clock::now() < step_deadline) {
        editor->AdvancePlayPhysics(0.002);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(reset_called);
    EXPECT_EQ(cb_reset_result, ScenePlayResetResult::Deferred);

    // Deterministically wait until the worker thread is paused inside ~ControlledRetireWorld().
    {
        std::unique_lock<std::mutex> lock(gate->mutex);
        ASSERT_TRUE(gate->cv.wait_for(lock, std::chrono::seconds(5), [&]() {
            return gate->entered_retire_count >= 1;
        }));
    }

    // While worker is retiring: pending reset stays intact, no UI blocking, zero physics steps
    // submitted, AND edit locks / planning suspension / toolbar Stop availability stay active.
    EXPECT_TRUE(simulation.IsWorkerRetiring());
    EXPECT_TRUE(editor->HasPendingDeferredPlayReset());
    EXPECT_FALSE(editor->IsScenePlaySessionRunning());
    EXPECT_TRUE(editor->IsPlayActiveOrResetPending());
    EXPECT_TRUE(editor->IsSceneTreeReadOnly());
    ASSERT_NE(editor->GetEngineContext(), nullptr);
    EXPECT_TRUE(editor->GetEngineContext()->IsScenePlayActive());
    {
        const Editor::PlayToolbarState tb = editor->GetPlayToolbarState();
        EXPECT_FALSE(tb.can_play);
        EXPECT_FALSE(tb.can_pause);
        EXPECT_TRUE(tb.can_stop);
        EXPECT_FALSE(tb.can_step);
        EXPECT_FALSE(tb.can_reset);
    }
    EXPECT_FALSE(editor->AddGroundToEditedScene());
    EXPECT_FALSE(editor->GetEngineContext()->ExecuteSceneCommand(
            std::make_unique<RenameNodeCommand>(edited_child_id, "MutatedDuringRetire")));
    EXPECT_EQ(edited_child->GetName(), "AsyncTarget");
    {
        Variant edited_var(edited_child);
        VariantCache edited_cache(edited_var);
        PropertyDataModel pos_model(edited_cache, edited_child->GetType().get_property("position"));
        std::string ro_reason;
        EXPECT_TRUE(pos_model.IsTargetReadOnly(0, &ro_reason));
        EXPECT_FALSE(ro_reason.empty());
    }
    editor->UpdatePlanningSessions(1.0 / 60.0);
    ASSERT_NE(editor->GetMotionPlanningSession(), nullptr);
    EXPECT_TRUE(editor->GetMotionPlanningSession()->GetDiagnostics().suspended_for_play_mode);
    EXPECT_EQ(editor->AdvancePlayPhysics(0.016), 0);
    EXPECT_FALSE(editor_tree->Process(1.0 / 60.0));
    EXPECT_FALSE(editor->StepScene());
    EXPECT_TRUE(editor->HasPendingDeferredPlayReset());
    EXPECT_TRUE(simulation.IsWorkerRetiring());
    EXPECT_FALSE(simulation.HasActiveSession());

    // Release retirement gate -> next tick completes deferred Reset cleanly with preserved options & selection!
    {
        std::lock_guard<std::mutex> lock(gate->mutex);
        gate->hold_retire = false;
        gate->cv.notify_all();
    }
    ASSERT_TRUE(pump_until([&]() {
        return !editor->HasPendingDeferredPlayReset() &&
               editor->IsScenePlaySessionRunning() &&
               simulation.IsWorldReady() &&
               !simulation.IsAsyncOperationPending();
    }));
    EXPECT_EQ(ObjectDB::GetInstance(rt_tree_a1), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_root_a1), nullptr);
    EXPECT_EQ(editor->GetActiveSceneScriptCount(), 0u);
    EXPECT_FALSE(editor->GetActivePlayStartOptions().run_node_scripts);
    EXPECT_EQ(editor->GetActivePlayStartOptions().override_backend, PhysicsBackendType::Null);
    EXPECT_EQ(simulation.GetSceneRoot(), editor->GetActiveSceneRoot());
    ASSERT_NE(editor->GetSelected(), nullptr);
    EXPECT_EQ(editor->GetSelected()->GetName(), "AsyncTarget");
    EXPECT_FALSE(std::filesystem::exists(marker_file));

    // Part B: StopScene() while worker is retiring cancels pending Reset and never auto-restarts.
    {
        std::lock_guard<std::mutex> lock(gate->mutex);
        gate->hold_retire = true;
    }
    EXPECT_EQ(editor->ResetScenePlaySessionWithStatus(), ScenePlayResetResult::Deferred);
    {
        std::unique_lock<std::mutex> lock(gate->mutex);
        ASSERT_TRUE(gate->cv.wait_for(lock, std::chrono::seconds(5), [&]() {
            return gate->entered_retire_count >= 2;
        }));
    }
    EXPECT_TRUE(editor->HasPendingDeferredPlayReset());
    EXPECT_TRUE(simulation.IsWorkerRetiring());

    ASSERT_TRUE(editor->StopScene());
    EXPECT_FALSE(editor->HasPendingDeferredPlayReset());
    EXPECT_FALSE(editor->IsScenePlaySessionRunning());
    EXPECT_FALSE(editor->IsPlayActiveOrResetPending());
    EXPECT_FALSE(editor->IsSceneTreeReadOnly());
    EXPECT_FALSE(editor->GetEngineContext()->IsScenePlayActive());
    EXPECT_EQ(editor->GetSelected(), edited_child);
    EXPECT_EQ(editor->GetSelectedIds(), std::vector<ObjectID>({edited_child_id}));
    {
        // While stopped but worker still retiring, Stop is off and Play/Step/Reset stay disabled.
        const Editor::PlayToolbarState tb = editor->GetPlayToolbarState();
        EXPECT_FALSE(tb.can_play);
        EXPECT_FALSE(tb.can_pause);
        EXPECT_FALSE(tb.can_stop);
        EXPECT_FALSE(tb.can_step);
        EXPECT_FALSE(tb.can_reset);
    }

    // Release gate and tick several frames: must stay stopped and NOT auto-restart.
    {
        std::lock_guard<std::mutex> lock(gate->mutex);
        gate->hold_retire = false;
        gate->cv.notify_all();
    }
    ASSERT_TRUE(pump_until([&]() { return !simulation.IsWorkerRetiring(); }));
    for (int i = 0; i < 5; ++i) {
        EXPECT_EQ(editor->AdvancePlayPhysics(0.016), 0);
        EXPECT_FALSE(editor_tree->Process(1.0 / 60.0));
    }
    EXPECT_FALSE(editor->IsScenePlaySessionRunning());
    EXPECT_FALSE(editor->HasPendingDeferredPlayReset());
    EXPECT_FALSE(editor->IsPlayActiveOrResetPending());
    EXPECT_FALSE(editor->IsSceneTreeReadOnly());
    EXPECT_FALSE(editor->GetEngineContext()->IsScenePlayActive());
    EXPECT_FALSE(simulation.HasActiveSession());
    {
        const Editor::PlayToolbarState tb = editor->GetPlayToolbarState();
        EXPECT_TRUE(tb.can_play);
        EXPECT_FALSE(tb.can_pause);
        EXPECT_FALSE(tb.can_stop);
        EXPECT_TRUE(tb.can_step);
        EXPECT_FALSE(tb.can_reset);
    }
    {
        Variant edited_var(edited_child);
        VariantCache edited_cache(edited_var);
        PropertyDataModel pos_model(edited_cache, edited_child->GetType().get_property("position"));
        EXPECT_FALSE(pos_model.IsTargetReadOnly(0));
    }
    editor->UpdatePlanningSessions(1.0 / 60.0);
    EXPECT_FALSE(editor->GetMotionPlanningSession()->GetDiagnostics().suspended_for_play_mode);

    // Part C: 10 consecutive async Resets preserve ScenePlayStartOptions, backend, selection, and ObjectDB cleanliness.
    const bool has_mujoco = PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu);
    ScenePlayStartOptions stress_opts;
    stress_opts.run_node_scripts = false;
    stress_opts.override_backend = has_mujoco ? PhysicsBackendType::MuJoCoCpu : PhysicsBackendType::Null;

    editor->SetSelected(edited_child);
    ASSERT_TRUE(editor->PlayScene(stress_opts)) << editor->GetScenePlaySessionLastError();
    ASSERT_TRUE(pump_until([&]() { return simulation.IsWorldReady() && !simulation.IsAsyncOperationPending(); }));

    for (int round = 0; round < 10; ++round) {
        const ObjectID prev_tree = editor->GetRuntimeSceneTree()->GetInstanceId();
        const ObjectID prev_root = editor->GetActiveSceneRoot()->GetInstanceId();
        const ScenePlayResetResult res = editor->ResetScenePlaySessionWithStatus();
        ASSERT_NE(res, ScenePlayResetResult::Failed) << "Failed on async reset round " << round;
        ASSERT_TRUE(pump_until([&]() {
            return !editor->HasPendingDeferredPlayReset() &&
                   editor->IsScenePlaySessionRunning() &&
                   simulation.IsWorldReady() &&
                   !simulation.IsAsyncOperationPending();
        })) << "Timed out waiting for async reset round " << round;
        EXPECT_EQ(ObjectDB::GetInstance(prev_tree), nullptr);
        EXPECT_EQ(ObjectDB::GetInstance(prev_root), nullptr);
        EXPECT_EQ(editor->GetActiveSceneScriptCount(), 0u);
        EXPECT_FALSE(editor->GetActivePlayStartOptions().run_node_scripts);
        EXPECT_EQ(editor->GetActivePlayStartOptions().override_backend, stress_opts.override_backend);
        EXPECT_EQ(simulation.GetBackendType(), *stress_opts.override_backend);
        EXPECT_EQ(simulation.GetSceneRoot(), editor->GetActiveSceneRoot());
        ASSERT_NE(editor->GetSelected(), nullptr);
        EXPECT_EQ(editor->GetSelected()->GetName(), "AsyncTarget");
        EXPECT_FALSE(std::filesystem::exists(marker_file));
    }

    ASSERT_TRUE(editor->StopScene());
    ASSERT_TRUE(pump_until([&]() { return !simulation.IsWorkerRetiring(); }));
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_EQ(editor->GetSelected(), edited_child);
    EXPECT_FALSE(editor->IsSceneDirty());

    editor_tree->Finalize();
    Object::Delete(editor_tree);
    std::filesystem::remove_all(project_dir);
}

TEST(TestEditorInteractions,
     s46b_reset_enables_runtime_motion_pause_syncs_and_stop_preserves_authoring_state) {
    using namespace gobot;

    ProjectSettings settings;
    Input input;
    RenderServer render_server;
    SimulationServer simulation;
    simulation.SetFixedTimeStep(static_cast<RealType>(0.002));
    simulation.SetMaxSubSteps(64);

    auto* editor_tree = Object::New<SceneTree>();
    editor_tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    editor_tree->GetRoot()->AddChild(editor);

    Node3D* edited_root = editor->GetEditedSceneRoot();
    auto* context = editor->GetEngineContext();
    ASSERT_NE(edited_root, nullptr);
    ASSERT_NE(context, nullptr);

    // Build an articulated robot authored in RobotMode::Assembly with an off-axis pendulum arm
    // so gravity visibly moves it when MuJoCoCpu is available.
    auto* edited_robot = Object::New<Robot3D>();
    edited_robot->SetName("PendulumBot");
    edited_robot->SetMode(RobotMode::Assembly);

    auto* base_link = Object::New<Link3D>();
    base_link->SetName("base_link");
    edited_robot->AddChild(base_link);

    auto* shoulder = Object::New<Joint3D>();
    shoulder->SetName("shoulder_joint");
    shoulder->SetJointType(JointType::Revolute);
    shoulder->SetParentLink("base_link");
    shoulder->SetChildLink("arm_link");
    shoulder->SetAxis(Vector3(0.0, 1.0, 0.0));
    shoulder->SetPosition(Vector3(0.0, 0.0, 1.0));
    shoulder->SetInitialPosition(static_cast<RealType>(0.25));
    base_link->AddChild(shoulder);

    auto* arm_link = Object::New<Link3D>();
    arm_link->SetName("arm_link");
    arm_link->SetPosition(Vector3(0.5, 0.0, 0.0));
    arm_link->SetHasInertial(true);
    arm_link->SetMass(static_cast<RealType>(2.0));
    arm_link->SetInertiaDiagonal(Vector3(0.05, 0.05, 0.05));
    shoulder->AddChild(arm_link);
    edited_root->AddChild(edited_robot);

    // Establish an edited scene state with active Undo AND Redo entries, explicit selection,
    // and custom editor camera orbit so Stop preservation can be verified strictly.
    editor->ClearSceneDirty();
    ASSERT_TRUE(context->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            edited_robot->GetInstanceId(), "position", Variant(Vector3(0.25, 0.0, 0.0)))));
    auto* marker = Object::New<Node3D>();
    marker->SetName("UndoRedoMarker");
    ASSERT_TRUE(context->ExecuteSceneCommand(std::make_unique<AddChildNodeCommand>(
            edited_root->GetInstanceId(), marker->GetInstanceId(), true)));
    ASSERT_TRUE(context->UndoSceneCommand());

    editor->SetSelected(arm_link);
    ASSERT_NE(editor->GetNode3dEditor(), nullptr);
    editor->GetNode3dEditor()->ApplySceneViewState({
            .eye = Vector3(2.4, -1.8, 1.6),
            .at = Vector3(0.25, 0.0, 0.9),
            .up = Vector3::UnitZ(),
            .fov_y = 50.0,
    });
    ASSERT_NE(editor->GetNode3dEditor()->GetCamera3D(), nullptr);
    const Matrix4 camera_view_before = editor->GetNode3dEditor()->GetCamera3D()->GetViewMatrix();
    const bool dirty_before = editor->IsSceneDirty();
    const std::uint64_t version_before = editor->GetSceneChangeVersion();
    const std::string undo_name_before = context->GetUndoSceneCommandName();
    const std::string redo_name_before = context->GetRedoSceneCommandName();
    ASSERT_TRUE(dirty_before);
    ASSERT_TRUE(context->CanUndoSceneCommand());
    ASSERT_TRUE(context->CanRedoSceneCommand());

    const bool has_mujoco = PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu);
    ScenePlayStartOptions opts;
    opts.run_node_scripts = false;
    opts.override_backend = has_mujoco ? PhysicsBackendType::MuJoCoCpu : PhysicsBackendType::Null;

    auto verify_runtime_visual_matches_physics = [&](const char* stage, double* out_q = nullptr) {
        Node* rt_root = editor->GetActiveSceneRoot();
        ASSERT_NE(rt_root, nullptr) << stage;
        auto* rt_robot = Object::PointerCastTo<Robot3D>(rt_root->GetNodeOrNull(NodePath("PendulumBot")));
        auto* rt_arm = Object::PointerCastTo<Link3D>(
                rt_root->GetNodeOrNull(NodePath("PendulumBot/base_link/shoulder_joint/arm_link")));
        ASSERT_NE(rt_robot, nullptr) << stage;
        ASSERT_NE(rt_arm, nullptr) << stage;
        EXPECT_EQ(rt_robot->GetMode(), RobotMode::Motion) << stage;
        EXPECT_EQ(edited_robot->GetMode(), RobotMode::Assembly) << stage;

        const auto frame = simulation.CaptureStateFrame();
        ASSERT_NE(frame, nullptr) << stage;
        double q_phys = 0.0;
        bool found_joint = false;
        for (const auto& rs : frame->state.robots) {
            for (const auto& js : rs.joints) {
                if (js.joint_name == "shoulder_joint") {
                    q_phys = static_cast<double>(js.position);
                    found_joint = true;
                    break;
                }
            }
        }
        if (has_mujoco) {
            ASSERT_TRUE(found_joint) << stage;
        }
        if (out_q != nullptr) {
            *out_q = q_phys;
        }

        if (has_mujoco) {
            bool found_link = false;
            Vector3 phys_pos = Vector3::Zero();
            for (const auto& rs : frame->state.robots) {
                for (const auto& ls : rs.links) {
                    if (ls.link_name == "arm_link") {
                        phys_pos = ls.global_transform.translation();
                        found_link = true;
                        break;
                    }
                }
            }
            ASSERT_TRUE(found_link) << stage;
            const Vector3 vis_pos = rt_arm->GetGlobalTransform().translation();
            const double err = static_cast<double>((vis_pos - phys_pos).norm());
            EXPECT_NEAR(err, 0.0, 1.0e-5) << stage;
        }
    };

    // 1. Play #1: advance 24 ticks with deferred per-step sync, then Pause immediately (NO Process() first).
    //    PauseScene() MUST flush final effective physics state to visuals with zero lag.
    ASSERT_TRUE(editor->PlayScene(opts)) << editor->GetScenePlaySessionLastError();
    EXPECT_FALSE(simulation.ShouldSyncSceneOnFixedStep());
    double q_t0 = 0.0;
    verify_runtime_visual_matches_physics("play1_t0", &q_t0);

    ASSERT_EQ(editor->AdvancePlayPhysics(24 * 0.002), 24);
    ASSERT_TRUE(editor->PauseScene());
    EXPECT_TRUE(simulation.IsPaused());
    EXPECT_TRUE(simulation.ShouldSyncSceneOnFixedStep());
    double q_play1_24 = 0.0;
    verify_runtime_visual_matches_physics("play1_after_pause_24", &q_play1_24);
    if (has_mujoco) {
        EXPECT_GT(std::abs(q_play1_24 - q_t0), 1.0e-3);
    }

    // Process while paused must not drift or regress visual sync.
    EXPECT_FALSE(editor_tree->Process(1.0 / 60.0));
    verify_runtime_visual_matches_physics("play1_paused_after_process");

    // 2. StepScene 3x while paused, then Resume via PlayScene, advance, and Pause again.
    for (int s = 0; s < 3; ++s) {
        const std::uint64_t f_before = simulation.GetFrameCount();
        ASSERT_TRUE(editor->StepScene());
        EXPECT_EQ(simulation.GetFrameCount(), f_before + 1u);
        EXPECT_TRUE(simulation.IsPaused());
        verify_runtime_visual_matches_physics("play1_step_while_paused");
    }
    ASSERT_TRUE(editor->PlayScene(opts)) << editor->GetScenePlaySessionLastError();
    EXPECT_FALSE(simulation.IsPaused());
    ASSERT_EQ(editor->AdvancePlayPhysics(6 * 0.002), 6);
    ASSERT_TRUE(editor->PauseScene());
    verify_runtime_visual_matches_physics("play1_after_resume_pause");

    // 3. Reset while paused -> runtime robot MUST enter Motion mode immediately, stay paused,
    //    and match Play #1 identically when resumed and advanced 24 ticks.
    const ObjectID prev_rt_root = editor->GetActiveSceneRoot()->GetInstanceId();
    ASSERT_EQ(editor->ResetScenePlaySessionWithStatus(), ScenePlayResetResult::Completed);
    EXPECT_EQ(ObjectDB::GetInstance(prev_rt_root), nullptr);
    EXPECT_TRUE(simulation.IsPaused());
    EXPECT_EQ(simulation.GetFrameCount(), 0u);
    verify_runtime_visual_matches_physics("after_paused_reset_t0");

    ASSERT_TRUE(editor->PlayScene(opts)) << editor->GetScenePlaySessionLastError();
    ASSERT_EQ(editor->AdvancePlayPhysics(24 * 0.002), 24);
    ASSERT_TRUE(editor->PauseScene());
    double q_after_reset_24 = 0.0;
    verify_runtime_visual_matches_physics("after_paused_reset_24", &q_after_reset_24);
    if (has_mujoco) {
        EXPECT_NEAR(q_after_reset_24, q_play1_24, 1.0e-6);
    }

    // 4. 10 consecutive Resets (alternating unpaused and paused) keep runtime Motion mode,
    //    deterministic physics-to-visual lockstep, and zero leaked runtime clones.
    for (int round = 0; round < 10; ++round) {
        const bool start_paused = (round % 2 == 1);
        if (!start_paused) {
            ASSERT_TRUE(editor->PlayScene(opts)) << "round " << round;
            ASSERT_EQ(editor->AdvancePlayPhysics(10 * 0.002), 10);
        } else {
            ASSERT_TRUE(editor->PauseScene());
        }
        const ObjectID old_tree_id = editor->GetRuntimeSceneTree()->GetInstanceId();
        const ObjectID old_root_id = editor->GetActiveSceneRoot()->GetInstanceId();
        ASSERT_EQ(editor->ResetScenePlaySessionWithStatus(), ScenePlayResetResult::Completed)
                << "round " << round;
        EXPECT_EQ(ObjectDB::GetInstance(old_tree_id), nullptr);
        EXPECT_EQ(ObjectDB::GetInstance(old_root_id), nullptr);
        EXPECT_EQ(simulation.IsPaused(), start_paused);
        EXPECT_EQ(simulation.GetFrameCount(), 0u);
        verify_runtime_visual_matches_physics("consecutive_reset_t0");

        if (start_paused) {
            ASSERT_TRUE(editor->PlayScene(opts)) << "round " << round;
        }
        ASSERT_EQ(editor->AdvancePlayPhysics(12 * 0.002), 12);
        ASSERT_TRUE(editor->PauseScene());
        verify_runtime_visual_matches_physics("consecutive_reset_after_step_pause");
    }

    // 5. Stop preserves edited scene, robot Assembly mode, selection, camera, dirty flag, version,
    //    and Undo/Redo stack intact.
    ASSERT_TRUE(editor->StopScene());
    EXPECT_FALSE(editor->IsScenePlaySessionRunning());
    EXPECT_EQ(edited_robot->GetMode(), RobotMode::Assembly);
    EXPECT_EQ(editor->GetSelected(), arm_link);
    EXPECT_TRUE(editor->GetNode3dEditor()->GetCamera3D()->GetViewMatrix().isApprox(camera_view_before, 1.0e-5));
    EXPECT_EQ(editor->IsSceneDirty(), dirty_before);
    EXPECT_EQ(editor->GetSceneChangeVersion(), version_before);
    EXPECT_TRUE(context->CanUndoSceneCommand());
    EXPECT_TRUE(context->CanRedoSceneCommand());
    EXPECT_EQ(context->GetUndoSceneCommandName(), undo_name_before);
    EXPECT_EQ(context->GetRedoSceneCommandName(), redo_name_before);

    editor_tree->Finalize();
    Object::Delete(editor_tree);
}

TEST(TestEditorInteractions,
     s46b_pause_and_reset_preserve_async_external_session_sync_ownership) {
    using namespace gobot;

    class MockExternalDriver final : public ExternalSimulationDriver {
        GOBCLASS(MockExternalDriver, ExternalSimulationDriver)
    public:
        explicit MockExternalDriver(bool async_mode) : async_mode_(async_mode) {}

        bool Step(RealType fixed_delta) override {
            ++step_calls;
            sim_time += fixed_delta;
            return true;
        }
        bool Reset() override {
            ++reset_calls;
            sim_time = 0.0;
            return true;
        }
        bool IsAsynchronous() const override { return async_mode_; }
        bool CanRequestStep() override { return true; }
        std::optional<ExternalSimulationCompletion> PollCompletion() override {
            return std::nullopt;
        }
        bool SyncScene() override {
            ++sync_calls;
            return true;
        }
        void Close() override { ++close_calls; }
        const std::string& GetLastError() const override { return last_error; }

        int step_calls{0};
        int reset_calls{0};
        int sync_calls{0};
        int close_calls{0};
        RealType sim_time{0.0};
        std::string last_error;

    private:
        bool async_mode_{false};
    };

    ProjectSettings settings;
    Input input;
    RenderServer render_server;
    SimulationServer simulation;

    auto* editor_tree = Object::New<SceneTree>();
    editor_tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    editor_tree->GetRoot()->AddChild(editor);

    ScenePlayStartOptions opts;
    opts.run_node_scripts = false;

    // 1. Asynchronous external session: PlayScene and PauseScene MUST NOT invoke SyncScene()
    //    synchronously on the transition thread, preserving async provider ownership.
    ASSERT_TRUE(editor->StartScenePlaySession(opts)) << editor->GetScenePlaySessionLastError();
    Node* async_rt_root = editor->GetActiveSceneRoot();
    ASSERT_NE(async_rt_root, nullptr);
    auto async_driver = MakeRef<MockExternalDriver>(true);
    ASSERT_NE(simulation.BeginExternalSession(async_driver, async_rt_root, 0.02, 4), 0u);
    ASSERT_TRUE(simulation.HasExternalSession());
    ASSERT_TRUE(simulation.IsSessionAsynchronous());

    ASSERT_TRUE(editor->PlayScene(opts));
    EXPECT_FALSE(simulation.IsPaused());
    EXPECT_FALSE(simulation.ShouldSyncSceneOnFixedStep());
    EXPECT_EQ(async_driver->sync_calls, 0);

    ASSERT_TRUE(editor->PauseScene());
    EXPECT_TRUE(simulation.IsPaused());
    EXPECT_TRUE(simulation.ShouldSyncSceneOnFixedStep());
    EXPECT_EQ(async_driver->sync_calls, 0);

    // Reset during an active async external session closes the old async provider cleanly
    // without invoking SyncScene() synchronously on it, and completes fresh session setup.
    const ScenePlayResetResult async_reset_res = editor->ResetScenePlaySessionWithStatus();
    EXPECT_NE(async_reset_res, ScenePlayResetResult::Failed);
    EXPECT_EQ(async_driver->sync_calls, 0);
    EXPECT_EQ(async_driver->close_calls, 1);

    ASSERT_TRUE(editor->StopScene());
    EXPECT_EQ(async_driver->close_calls, 1);

    // 2. Synchronous external session: PlayScene syncs initially, AdvancePlayPhysics steps with
    //    deferred sync, and PauseScene flushes the final effective state via SyncScene().
    ASSERT_TRUE(editor->StartScenePlaySession(opts)) << editor->GetScenePlaySessionLastError();
    Node* sync_rt_root = editor->GetActiveSceneRoot();
    ASSERT_NE(sync_rt_root, nullptr);
    auto sync_driver = MakeRef<MockExternalDriver>(false);
    ASSERT_NE(simulation.BeginExternalSession(sync_driver, sync_rt_root, 0.02, 4), 0u);
    ASSERT_TRUE(simulation.HasExternalSession());
    ASSERT_FALSE(simulation.IsSessionAsynchronous());

    ASSERT_TRUE(editor->PlayScene(opts));
    EXPECT_EQ(sync_driver->sync_calls, 1);
    EXPECT_EQ(editor->AdvancePlayPhysics(0.04), 2);
    EXPECT_EQ(sync_driver->step_calls, 2);
    EXPECT_EQ(sync_driver->sync_calls, 1);

    ASSERT_TRUE(editor->PauseScene());
    EXPECT_TRUE(simulation.IsPaused());
    EXPECT_TRUE(simulation.ShouldSyncSceneOnFixedStep());
    EXPECT_EQ(sync_driver->sync_calls, 2);

    ASSERT_TRUE(editor->StopScene());
    EXPECT_EQ(sync_driver->close_calls, 1);

    // 3. Asynchronous internal physics session: Reset preserves runtime RobotMode::Motion and
    //    PauseScene() safely syncs the latest published frame on the main thread.
    auto* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);
    auto* async_robot = Object::New<Robot3D>();
    async_robot->SetName("AsyncMotionBot");
    async_robot->SetMode(RobotMode::Assembly);
    auto* base = Object::New<Link3D>();
    base->SetName("base");
    async_robot->AddChild(base);
    auto* hinge = Object::New<Joint3D>();
    hinge->SetName("hinge");
    hinge->SetJointType(JointType::Revolute);
    hinge->SetParentLink("base");
    hinge->SetChildLink("arm");
    hinge->SetAxis(Vector3(0.0, 1.0, 0.0));
    base->AddChild(hinge);
    auto* arm = Object::New<Link3D>();
    arm->SetName("arm");
    arm->SetHasInertial(true);
    arm->SetMass(static_cast<RealType>(1.0));
    arm->SetInertiaDiagonal(Vector3(0.05, 0.05, 0.05));
    hinge->AddChild(arm);
    edited_root->AddChild(async_robot);

    ASSERT_TRUE(simulation.SetAsyncSteppingEnabled(true));
    ScenePlayStartOptions async_internal_opts;
    async_internal_opts.run_node_scripts = false;
    async_internal_opts.override_backend = PhysicsBackendType::Null;
    ASSERT_TRUE(editor->PlayScene(async_internal_opts)) << editor->GetScenePlaySessionLastError();
    auto pump_until = [&](auto predicate) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < deadline) {
            editor->AdvancePlayPhysics(0.0);
            if (predicate()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return false;
    };
    ASSERT_TRUE(pump_until([&]() { return simulation.IsWorldReady() && !simulation.IsAsyncOperationPending(); }));
    ASSERT_TRUE(editor->PauseScene());
    EXPECT_TRUE(simulation.IsPaused());

    const ScenePlayResetResult internal_async_reset = editor->ResetScenePlaySessionWithStatus();
    ASSERT_NE(internal_async_reset, ScenePlayResetResult::Failed);
    ASSERT_TRUE(pump_until([&]() {
        return !editor->HasPendingDeferredPlayReset() &&
               editor->IsScenePlaySessionRunning() &&
               simulation.IsWorldReady() &&
               !simulation.IsAsyncOperationPending();
    }));
    auto* rt_async_robot = Object::PointerCastTo<Robot3D>(
            editor->GetActiveSceneRoot()->GetNodeOrNull(NodePath("AsyncMotionBot")));
    ASSERT_NE(rt_async_robot, nullptr);
    EXPECT_EQ(rt_async_robot->GetMode(), RobotMode::Motion);
    EXPECT_EQ(async_robot->GetMode(), RobotMode::Assembly);

    ASSERT_TRUE(editor->StopScene());
    ASSERT_TRUE(pump_until([&]() { return !simulation.IsWorkerRetiring(); }));

    editor_tree->Finalize();
    Object::Delete(editor_tree);
}

TEST(editor_play_and_proxy, s47a3_topbar_reset_shares_state_machine_and_resets_play_or_standalone_world) {
    using namespace gobot;
    ProjectSettings project_settings;
    Input input;
    RenderServer render_server;
    SimulationServer simulation;

    auto* editor_tree = Object::New<SceneTree>();
    editor_tree->Initialize();
    auto* editor = Object::New<Editor>();
    editor_tree->GetRoot()->AddChild(editor);
    ImGui::GetIO().DisplaySize = ImVec2(1600.0f, 1000.0f);
    for (int i = 0; i < 3; ++i) {
        editor_tree->Process(1.0 / 60.0);
    }

    auto* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);
    auto* bot = Object::New<Robot3D>();
    bot->SetName("TopbarResetBot");
    bot->SetMode(RobotMode::Assembly);
    auto* base = Object::New<Link3D>();
    base->SetName("base");
    bot->AddChild(base);
    auto* hinge = Object::New<Joint3D>();
    hinge->SetName("hinge");
    hinge->SetJointType(JointType::Revolute);
    hinge->SetParentLink("base");
    hinge->SetChildLink("arm");
    hinge->SetAxis(Vector3(0.0, 1.0, 0.0));
    base->AddChild(hinge);
    auto* arm = Object::New<Link3D>();
    arm->SetName("arm");
    arm->SetHasInertial(true);
    arm->SetMass(static_cast<RealType>(1.0));
    arm->SetInertiaDiagonal(Vector3(0.05, 0.05, 0.05));
    hinge->AddChild(arm);
    edited_root->AddChild(bot);

    // 1. Idle state: Reset disabled and ResetScene() fails closed.
    {
        const Editor::PlayToolbarState tb = editor->GetPlayToolbarState();
        EXPECT_TRUE(tb.can_play);
        EXPECT_FALSE(tb.can_pause);
        EXPECT_FALSE(tb.can_stop);
        EXPECT_TRUE(tb.can_step);
        EXPECT_FALSE(tb.can_reset);
        EXPECT_FALSE(editor->ResetScene());
    }

    // 2. Active running Play session: Reset enabled, resets clock to 0, keeps running and RobotMode::Motion.
    ScenePlayStartOptions opts;
    opts.run_node_scripts = false;
    opts.override_backend = PhysicsBackendType::Null;
    ASSERT_TRUE(editor->PlayScene(opts)) << editor->GetScenePlaySessionLastError();
    EXPECT_GT(editor->AdvancePlayPhysics(0.05), 0);
    ASSERT_GT(simulation.GetFrameCount(), 0u);
    ASSERT_GT(simulation.GetSimulationTime(), static_cast<RealType>(0.0));
    {
        const Editor::PlayToolbarState tb = editor->GetPlayToolbarState();
        EXPECT_FALSE(tb.can_play);
        EXPECT_TRUE(tb.can_pause);
        EXPECT_TRUE(tb.can_stop);
        EXPECT_TRUE(tb.can_step);
        EXPECT_TRUE(tb.can_reset);
    }

    ASSERT_TRUE(editor->ResetScene());
    EXPECT_TRUE(editor->IsScenePlaySessionRunning());
    EXPECT_FALSE(simulation.IsPaused());
    EXPECT_EQ(simulation.GetFrameCount(), 0u);
    EXPECT_DOUBLE_EQ(static_cast<double>(simulation.GetSimulationTime()), 0.0);
    {
        auto* rt_bot = Object::PointerCastTo<Robot3D>(
                editor->GetActiveSceneRoot()->GetNodeOrNull(NodePath("TopbarResetBot")));
        ASSERT_NE(rt_bot, nullptr);
        EXPECT_EQ(rt_bot->GetMode(), RobotMode::Motion);
        EXPECT_EQ(bot->GetMode(), RobotMode::Assembly);
    }

    // 3. Paused Play session + StepScene: Reset enabled, resets clock to 0, preserves paused state and Motion mode.
    ASSERT_TRUE(editor->PauseScene());
    ASSERT_TRUE(editor->StepScene());
    ASSERT_TRUE(editor->StepScene());
    EXPECT_EQ(simulation.GetFrameCount(), 2u);
    EXPECT_TRUE(editor->GetPlayToolbarState().can_reset);

    ASSERT_TRUE(editor->ResetScene());
    EXPECT_TRUE(editor->IsScenePlaySessionRunning());
    EXPECT_TRUE(simulation.IsPaused());
    EXPECT_EQ(simulation.GetFrameCount(), 0u);
    EXPECT_DOUBLE_EQ(static_cast<double>(simulation.GetSimulationTime()), 0.0);
    {
        auto* rt_bot = Object::PointerCastTo<Robot3D>(
                editor->GetActiveSceneRoot()->GetNodeOrNull(NodePath("TopbarResetBot")));
        ASSERT_NE(rt_bot, nullptr);
        EXPECT_EQ(rt_bot->GetMode(), RobotMode::Motion);
    }

    // 4. Stopped: Reset disabled again.
    ASSERT_TRUE(editor->StopScene());
    EXPECT_FALSE(editor->GetPlayToolbarState().can_reset);
    EXPECT_FALSE(editor->ResetScene());

    // 5. Standalone built world (matching PhysicsPanel -> Build World without Play Mode):
    //    top-bar Reset shares the exact same eligibility and resets the standalone physics world!
    simulation.SetBackendType(PhysicsBackendType::Null);
    ASSERT_TRUE(simulation.BuildWorldFromScene(edited_root));
    ASSERT_TRUE(simulation.StepOnce());
    ASSERT_EQ(simulation.GetFrameCount(), 1u);
    EXPECT_TRUE(editor->GetPlayToolbarState().can_reset);
    ASSERT_TRUE(editor->ResetScene());
    EXPECT_EQ(simulation.GetFrameCount(), 0u);
    EXPECT_DOUBLE_EQ(static_cast<double>(simulation.GetSimulationTime()), 0.0);
    simulation.ClearWorld();
    EXPECT_FALSE(editor->GetPlayToolbarState().can_reset);

    editor_tree->Finalize();
    Object::Delete(editor_tree);
}
