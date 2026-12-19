/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "editor_test_helpers.hpp"

#include <chrono>
#include <thread>

#include "gobot/core/os/input.hpp"
#include "gobot/editor/drag_transaction_controller.hpp"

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
