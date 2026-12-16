#include <gtest/gtest.h>

#include <filesystem>
#include <thread>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/io/resource_format_scene.hpp"
#include "gobot/core/io/resource_saver.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/python/python_app_context.hpp"
#include "gobot/scene/scene_initializer.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/collision_shape_3d.hpp"
#include "gobot/scene/rigid_body_3d.hpp"
#include "gobot/scene/resources/box_shape_3d.hpp"
#include "gobot/scene/resources/array_mesh.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/simulation/simulation_server.hpp"

namespace gobot {
namespace {
class EngineContextIsolation : public testing::Test {
protected:
    void SetUp() override {
        loader = MakeRef<ResourceFormatLoaderScene>();
        saver = MakeRef<ResourceFormatSaverScene>();
        ResourceLoader::AddResourceFormatLoader(loader, true);
        ResourceSaver::AddResourceFormatSaver(saver, true);
        directory = std::filesystem::temp_directory_path() /
            ("gobot-context-" + Resource::GenerateResourceUniqueId());
        std::filesystem::create_directories(directory / "a");
        std::filesystem::create_directories(directory / "b");
        ASSERT_TRUE(first.SetProjectPath((directory / "a").string()));
        ASSERT_TRUE(second.SetProjectPath((directory / "b").string()));
    }
    void TearDown() override {
        ResourceLoader::RemoveResourceFormatLoader(loader);
        ResourceSaver::RemoveResourceFormatSaver(saver);
        std::filesystem::remove_all(directory);
    }
    Ref<ResourceFormatLoaderScene> loader;
    Ref<ResourceFormatSaverScene> saver;
    std::filesystem::path directory;
    ProjectSettings first{false};
    ProjectSettings second{false};
};
} // namespace

TEST(EngineContextArtifacts, CompilesOneSnapshotAndPublishesAtomically) {
    SimulationServer simulation;
    EngineContext context(nullptr, &simulation);
    auto* root = Object::New<Node3D>();
    root->SetName("artifact_world");
    auto* shape = Object::New<CollisionShape3D>();
    shape->SetName("floor");
    shape->SetShape(MakeRef<BoxShape3D>());
    auto* body = Object::New<RigidBody3D>();
    body->SetName("body");
    body->SetMass(1.0);
    body->SetInertiaDiagonal({0.1, 0.1, 0.1});
    root->AddChild(body);
    body->AddChild(shape);
    PhysicsSceneSnapshot snapshot;
    ASSERT_TRUE(context.CompilePhysicsSceneSnapshot(root, &snapshot));
    ASSERT_EQ(snapshot.robots.size(), 1);
    EXPECT_DOUBLE_EQ(snapshot.robots[0].links[0].mass, 1.0);
    EXPECT_FALSE(context.HasWorld());
    EXPECT_FALSE(context.CompilePhysicsSceneSnapshot(nullptr, &snapshot));
    EXPECT_EQ(snapshot.scene_name, "artifact_world");
    EXPECT_FALSE(context.CompilePhysicsSceneSnapshot(root, nullptr));
    PhysicsSceneArtifact physics;
    IpcSceneArtifact ipc;
    physics.content = "unchanged physics";
    ipc.manifest = "unchanged ipc";
    EXPECT_FALSE(context.CompileSceneArtifacts(root, PhysicsBackendType::Null, &physics, &ipc));
    EXPECT_EQ(physics.content, "unchanged physics");
    EXPECT_EQ(ipc.manifest, "unchanged ipc");
#ifdef GOBOT_HAS_MUJOCO
    const auto backend = context.GetBackendType();
    ASSERT_TRUE(context.CompileSceneArtifacts(root, PhysicsBackendType::MuJoCoCpu, &physics, &ipc))
            << context.GetLastError();
    EXPECT_FALSE(context.HasWorld());
    EXPECT_EQ(context.GetBackendType(), backend);
    PhysicsSceneArtifact single_physics;
    IpcSceneArtifact single_ipc;
    ASSERT_TRUE(context.CompileSceneArtifact(root, PhysicsBackendType::MuJoCoCpu, &single_physics));
    ASSERT_TRUE(context.CompileIpcSceneArtifact(root, &single_ipc));
    EXPECT_EQ(single_physics.content, physics.content);
    EXPECT_EQ(single_ipc.manifest, ipc.manifest);
    const auto content = physics.content;
    const auto manifest = ipc.manifest;
    shape->SetShape({});
    EXPECT_FALSE(context.CompileSceneArtifacts(root, PhysicsBackendType::MuJoCoCpu, &physics, &ipc));
    EXPECT_EQ(physics.content, content);
    EXPECT_EQ(ipc.manifest, manifest);
#endif
    Object::Delete(root);
}

TEST_F(EngineContextIsolation, NestedAndThreadLocalResolutionDoesNotChangeDefault) {
    auto* original = ProjectSettings::GetInstance();
    {
        ProjectSettings::Scope outer(&first);
        EXPECT_EQ(ProjectSettings::GetInstance(), &first);
        {
            ProjectSettings::Scope inner(&second);
            EXPECT_EQ(ProjectSettings::GetInstance(), &second);
        }
        EXPECT_EQ(ProjectSettings::GetInstance(), &first);
        std::thread other([&] {
            ProjectSettings::Scope scope(&second);
            EXPECT_EQ(ProjectSettings::GetInstance(), &second);
        });
        other.join();
        EXPECT_EQ(ProjectSettings::GetInstance(), &first);
    }
    EXPECT_EQ(ProjectSettings::GetInstance(), original);
}

TEST_F(EngineContextIsolation, SameAuthoredResourcePathHasIndependentCacheIdentity) {
    auto a = MakeRef<ArrayMesh>();
    auto b = MakeRef<ArrayMesh>();
    {
        ProjectSettings::Scope scope(&first);
        a->SetPath("res://shared.jres");
        EXPECT_EQ(ResourceCache::GetRef("res://shared.jres").Get(), a.Get());
    }
    {
        ProjectSettings::Scope scope(&second);
        EXPECT_FALSE(ResourceCache::Has("res://shared.jres"));
        b->SetPath("res://shared.jres");
        EXPECT_EQ(ResourceCache::GetRef("res://shared.jres").Get(), b.Get());
        a.Reset();
        EXPECT_EQ(ResourceCache::GetRef("res://shared.jres").Get(), b.Get());
        EXPECT_EQ(b->GetPath(), "res://shared.jres");
    }
    ProjectSettings::Scope scope(&first);
    EXPECT_FALSE(ResourceCache::Has("res://shared.jres"));
}

TEST_F(EngineContextIsolation, RepeatedLoadsUseOwningProject) {
    auto write_scene = [](ProjectSettings* settings, const char* name) {
        ProjectSettings::Scope scope(settings);
        auto* root = Node::New<Node3D>();
        root->SetName(name);
        auto scene = MakeRef<PackedScene>();
        EXPECT_TRUE(scene->Pack(root));
        EXPECT_TRUE(ResourceSaver::Save(scene, "res://world.jscn"));
        Node::Delete(root);
    };
    write_scene(&first, "First");
    write_scene(&second, "Second");
    SimulationServer first_sim(PhysicsBackendType::Null, false);
    SimulationServer second_sim(PhysicsBackendType::Null, false);
    EngineContext a(&first, &first_sim);
    EngineContext b(&second, &second_sim);
    for (int i = 0; i < 5; ++i) {
        ASSERT_TRUE(a.LoadScene("res://world.jscn")) << a.GetLastError();
        ASSERT_TRUE(b.LoadScene("res://world.jscn")) << b.GetLastError();
        EXPECT_EQ(a.GetSceneRoot()->GetName(), "First");
        EXPECT_EQ(b.GetSceneRoot()->GetName(), "Second");
        EXPECT_NE(a.GetProjectPath(), b.GetProjectPath());
    }
}

TEST_F(EngineContextIsolation, SceneBindingLifecycleStaysWithinItsContext) {
    SimulationServer first_sim(PhysicsBackendType::Null, false);
    SimulationServer second_sim(PhysicsBackendType::Null, false);
    std::vector<std::pair<ObjectID, std::uint64_t>> first_events;
    std::vector<ObjectID> second_events;
    {
        EngineContext a(&first, &first_sim);
        EngineContext b(&second, &second_sim);
        a.SetSceneBindingCallback([&](Node* root, std::uint64_t epoch) {
            first_events.emplace_back(root ? root->GetInstanceId() : ObjectID{}, epoch);
        });
        b.SetSceneBindingCallback([&](Node* root, std::uint64_t) {
            second_events.push_back(root ? root->GetInstanceId() : ObjectID{});
        });
        auto* first_root = Node::New<Node3D>();
        auto* second_root = Node::New<Node3D>();
        a.SetSceneRoot(first_root, true);
        b.SetSceneRoot(second_root, true);
        ASSERT_EQ(first_events.size(), 1);
        ASSERT_EQ(second_events.size(), 1);
        EXPECT_EQ(first_events[0].first, first_root->GetInstanceId());
        EXPECT_EQ(second_events[0], second_root->GetInstanceId());
        a.ClearScene();
        ASSERT_EQ(first_events.size(), 2);
        EXPECT_EQ(first_events[1].first, ObjectID{});
        EXPECT_GT(first_events[1].second, first_events[0].second);
        EXPECT_EQ(second_events.size(), 1);
        EXPECT_EQ(b.GetSceneRoot(), second_root);
    }
    ASSERT_EQ(first_events.size(), 3);
    ASSERT_EQ(second_events.size(), 2);
    EXPECT_EQ(first_events.back().first, ObjectID{});
    EXPECT_EQ(second_events.back(), ObjectID{});
}

TEST_F(EngineContextIsolation, SceneSourcePathStaysPinnedAcrossProjectSwitch) {
    auto save_named_scene = [](ProjectSettings& settings, const std::string& name, const std::string& path) {
        ProjectSettings::Scope scope(&settings);
        auto* root = Object::New<Node3D>();
        root->SetName(name);
        Ref<PackedScene> packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(root));
        ASSERT_TRUE(ResourceSaver::Save(packed, path));
        Object::Delete(root);
    };

    save_named_scene(first, "FirstA", "res://sub/A.jscn");
    save_named_scene(second, "SecondA", "res://sub/A.jscn");

    const std::string first_disk =
            std::filesystem::weakly_canonical(directory / "a" / "sub" / "A.jscn").lexically_normal().generic_string();
    const std::string second_disk =
            std::filesystem::weakly_canonical(directory / "b" / "sub" / "A.jscn").lexically_normal().generic_string();

    // Keep Project A's PackedScene cached with GetPath() == "res://sub/A.jscn" across project switch.
    Ref<PackedScene> cached_first_scene;
    {
        ProjectSettings::Scope scope(&first);
        cached_first_scene = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://sub/A.jscn", "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(cached_first_scene.IsValid());
        EXPECT_EQ(cached_first_scene->GetPath(), "res://sub/A.jscn");
    }

    ProjectSettings switching_project(false);
    ASSERT_TRUE(switching_project.SetProjectPath((directory / "a").string()));
    SimulationServer sim(PhysicsBackendType::Null, false);
    EngineContext context(&switching_project, &sim);

    ASSERT_TRUE(context.LoadScene("sub/A.jscn")) << context.GetLastError();
    EXPECT_EQ(context.GetScenePath(), "res://sub/A.jscn");
    EXPECT_EQ(context.GetSceneSourcePath(), first_disk);

    // Switch project while keeping Project A's scene open.
    ASSERT_TRUE(context.SetProjectPath((directory / "b").string())) << context.GetLastError();
    EXPECT_EQ(context.GetScenePath(), "res://sub/A.jscn");
    EXPECT_EQ(context.GetSceneSourcePath(), first_disk);

    // Moving a same-named file in Project B must not rewrite Project A's scene path identity.
    EXPECT_FALSE(context.SyncMovedScenePath("res://sub/A.jscn", "res://archive/A.jscn", false));
    EXPECT_EQ(context.GetScenePath(), "res://sub/A.jscn");
    EXPECT_EQ(context.GetSceneSourcePath(), first_disk);

    {
        ProjectSettings::Scope scope(&switching_project);
        Ref<PackedScene> loaded_first_again = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(first_disk, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(loaded_first_again.IsValid());
        EXPECT_EQ(loaded_first_again.Get(), cached_first_scene.Get());

        Ref<PackedScene> loaded_second = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://sub/A.jscn", "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(loaded_second.IsValid());

        // Self-mount of Project A's scene must still be rejected even when cached with "res://sub/A.jscn".
        std::string cycle_chain;
        EXPECT_TRUE(PackedScene::WouldCreateSceneDependencyCycle(
                context.GetSceneSourcePath(), loaded_first_again, &cycle_chain));
        // Mounting Project B's same-named scene into Project A's scene must be allowed.
        EXPECT_FALSE(PackedScene::WouldCreateSceneDependencyCycle(
                context.GetSceneSourcePath(), loaded_second, &cycle_chain));
    }

    // Reloading "sub/A.jscn" under Project B updates the pinned identity to Project B.
    ASSERT_TRUE(context.LoadScene("sub/A.jscn")) << context.GetLastError();
    EXPECT_EQ(context.GetScenePath(), "res://sub/A.jscn");
    EXPECT_EQ(context.GetSceneSourcePath(), second_disk);

    {
        ProjectSettings::Scope scope(&switching_project);
        Ref<PackedScene> loaded_second = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(second_disk, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(loaded_second.IsValid());
        std::string cycle_chain;
        EXPECT_TRUE(PackedScene::WouldCreateSceneDependencyCycle(
                context.GetSceneSourcePath(), loaded_second, &cycle_chain));
        EXPECT_FALSE(PackedScene::WouldCreateSceneDependencyCycle(
                context.GetSceneSourcePath(), cached_first_scene, &cycle_chain));
    }

    // Same-project move updates both user-visible scene_path and pinned scene_source_path.
    EXPECT_TRUE(context.SyncMovedScenePath("res://sub/A.jscn", "res://archive/A.jscn", false));
    EXPECT_EQ(context.GetScenePath(), "res://archive/A.jscn");
    EXPECT_EQ(context.GetSceneSourcePath(),
              std::filesystem::weakly_canonical(directory / "b" / "archive" / "A.jscn")
                      .lexically_normal()
                      .generic_string());

    context.ClearScene();
    EXPECT_TRUE(context.GetScenePath().empty());
    EXPECT_TRUE(context.GetSceneSourcePath().empty());
}

} // namespace gobot

TEST(EngineContextRuntimeTargets, ClampControlTargetsWithoutMutatingSceneOrUndoHistory) {
    gobot::SimulationServer simulation;
    gobot::EngineContext context(nullptr,&simulation);
    auto* root=gobot::Object::New<gobot::Node3D>();
    auto* body=gobot::Object::New<gobot::Node3D>();root->AddChild(body);
    context.SetSceneRoot(root,true);
    const auto id=body->GetInstanceId();
    const auto version=context.GetSceneCommandVersion();
    ASSERT_TRUE(context.RegisterRuntimePoseTarget(body,{-1,-2,.004},{1,2,.03}));
    EXPECT_FALSE(context.GetRuntimePoseTarget(id));
    auto target=gobot::Affine3::Identity();target.translation()=gobot::Vector3{4,-4,-1};
    ASSERT_TRUE(context.SetRuntimePoseTarget(id,target));
    ASSERT_TRUE(context.GetRuntimePoseTarget(id));
    EXPECT_TRUE(context.GetRuntimePoseTarget(id)->translation().isApprox(gobot::Vector3{1,-2,.004}));
    EXPECT_TRUE(body->GetTransform().matrix().isIdentity());
    EXPECT_EQ(context.GetSceneCommandVersion(),version);EXPECT_FALSE(context.IsSceneDirty());
    EXPECT_FALSE(context.CanUndoSceneCommand());
    target.linear()*=2;EXPECT_FALSE(context.SetRuntimePoseTarget(id,target));
    context.ClearRuntimePoseTarget(id);EXPECT_FALSE(context.GetRuntimePoseTarget(id));
    EXPECT_TRUE(context.HasRuntimePoseTarget(id));
    context.ClearScene();EXPECT_FALSE(context.HasRuntimePoseTarget(id));
}


TEST(EngineContextRuntime, ReleasesBorrowedServicesBeforeEngineShutdown) {
    using namespace gobot;
    auto* project = Object::New<ProjectSettings>();
    auto* simulation = Object::New<SimulationServer>();
    SceneInitializer::Init();
    auto* runtime = &python::GetActiveAppContext();
    EXPECT_TRUE(python::IsAppContextLive(runtime));
    python::ShutdownAppRuntime();
    EXPECT_FALSE(python::IsAppContextLive(runtime));
    EXPECT_EQ(ProjectSettings::GetInstance(), project);
    EXPECT_EQ(SimulationServer::GetInstance(), simulation);

    // Releasing Python's reference must leave the engine's registry intact.
    const auto path = std::filesystem::temp_directory_path() / "gobot-runtime-shutdown.jres";
    const auto shape = MakeRef<BoxShape3D>();
    EXPECT_TRUE(ResourceSaver::Save(shape, path.string()));
    EXPECT_TRUE(ResourceLoader::Load(path.string()).IsValid());
    std::filesystem::remove(path);
    SceneInitializer::Destroy();
    Object::Delete(simulation);
    Object::Delete(project);
}
