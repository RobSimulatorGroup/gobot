/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <gobot/core/events/event.hpp>
#include <gobot/core/events/window_event.hpp>
#include <gobot/main/runtime_scene_owner.hpp>
#include <gobot/scene/node.hpp>
#include <gobot/scene/scene_tree.hpp>

#include <memory>
#include <type_traits>
#include <vector>

namespace gobot {
namespace {

class TreeNotificationProbe : public Node {
    GOBCLASS(TreeNotificationProbe, Node)

public:
    void NotificationCallBack(NotificationType notification) {
        switch (notification) {
            case NotificationType::EnterTree:
                ++enter_tree_count;
                break;
            case NotificationType::ExitTree:
                ++exit_tree_count;
                break;
            case NotificationType::Process:
                ++process_count;
                break;
            case NotificationType::PhysicsProcess:
                ++physics_process_count;
                break;
            default:
                break;
        }
    }

    int enter_tree_count{0};
    int exit_tree_count{0};
    int process_count{0};
    int physics_process_count{0};
};

} // namespace

TEST(TestSceneTree, RootIsPlainNodeWithoutWindowDependency) {
    static_assert(std::is_same_v<decltype(std::declval<const SceneTree&>().GetRoot()), Node*>);

    auto* tree = Object::New<SceneTree>();
    ASSERT_NE(tree->GetRoot(), nullptr);
    EXPECT_EQ(tree->GetRoot()->GetName(), "root");
    EXPECT_EQ(tree->GetNodeCount(), 0);
    EXPECT_FALSE(tree->GetRoot()->IsInsideTree());

    tree->Initialize();
    EXPECT_TRUE(tree->GetRoot()->IsInsideTree());
    EXPECT_EQ(tree->GetRoot()->GetTree(), tree);
    EXPECT_EQ(tree->GetNodeCount(), 1);

    // Repeated Initialize() on an already-initialized tree is idempotent.
    auto* probe = Object::New<TreeNotificationProbe>();
    probe->SetName("Probe");
    tree->GetRoot()->AddChild(probe);
    EXPECT_EQ(probe->enter_tree_count, 1);
    EXPECT_EQ(tree->GetNodeCount(), 2);

    int driver_calls = 0;
    auto captured = std::make_shared<int>(42);
    std::weak_ptr<int> weak_captured = captured;
    tree->SetPhysicsProcessDriver([&driver_calls, captured = std::move(captured)](
                                          double dt, const SceneTree::PhysicsNotification& notify) {
        (void)captured;
        ++driver_calls;
        notify(dt);
    });
    EXPECT_FALSE(weak_captured.expired());
    EXPECT_FALSE(tree->PhysicsProcess(0.016));
    EXPECT_EQ(driver_calls, 1);
    EXPECT_EQ(probe->physics_process_count, 1);

    tree->Initialize();
    EXPECT_EQ(probe->enter_tree_count, 1);
    EXPECT_EQ(probe->exit_tree_count, 0);
    EXPECT_EQ(tree->GetNodeCount(), 2);

    tree->Finalize();
    EXPECT_EQ(tree->GetRoot(), nullptr);
    EXPECT_EQ(tree->GetNodeCount(), 0);
    EXPECT_TRUE(weak_captured.expired());

    // Repeated Finalize() and post-Finalize ticks are safe no-ops (even if a new driver is set after Finalize).
    tree->Finalize();
    int post_finalize_driver_calls = 0;
    tree->SetPhysicsProcessDriver([&post_finalize_driver_calls](double dt, const SceneTree::PhysicsNotification& notify) {
        ++post_finalize_driver_calls;
        notify(dt);
    });
    EXPECT_FALSE(tree->Process(0.016));
    EXPECT_FALSE(tree->PhysicsProcess(0.016));
    EXPECT_EQ(driver_calls, 1);
    EXPECT_EQ(post_finalize_driver_calls, 0);

    Object::Delete(tree);
}

TEST(TestSceneTree, IndependentMultiTreeLifecyclesAndOutOfOrderDestruction) {
    auto* tree_a = Object::New<SceneTree>();
    auto* tree_b = Object::New<SceneTree>();
    auto* tree_c = Object::New<SceneTree>();
    tree_a->Initialize();
    tree_b->Initialize();
    tree_c->Initialize();

    auto* node_a = Object::New<TreeNotificationProbe>();
    node_a->SetName("Robot");
    tree_a->GetRoot()->AddChild(node_a);

    auto* node_b = Object::New<TreeNotificationProbe>();
    node_b->SetName("Robot");
    tree_b->GetRoot()->AddChild(node_b);

    auto* node_c = Object::New<TreeNotificationProbe>();
    node_c->SetName("Robot");
    tree_c->GetRoot()->AddChild(node_c);

    EXPECT_EQ(node_a->GetTree(), tree_a);
    EXPECT_EQ(node_b->GetTree(), tree_b);
    EXPECT_EQ(node_c->GetTree(), tree_c);
    EXPECT_EQ(tree_a->GetNodeCount(), 2);
    EXPECT_EQ(tree_b->GetNodeCount(), 2);
    EXPECT_EQ(tree_c->GetNodeCount(), 2);

    // Absolute paths resolve strictly inside each node's own tree.
    EXPECT_EQ(node_a->GetNodeOrNull(NodePath("/root/Robot")), node_a);
    EXPECT_EQ(node_b->GetNodeOrNull(NodePath("/root/Robot")), node_b);
    EXPECT_EQ(node_c->GetNodeOrNull(NodePath("/root/Robot")), node_c);

    // Destroying the first-created tree must not affect surviving sibling trees.
    tree_a->Finalize();
    Object::Delete(tree_a);
    tree_a = nullptr;

    EXPECT_TRUE(node_b->IsInsideTree());
    EXPECT_EQ(node_b->GetTree(), tree_b);
    EXPECT_EQ(tree_b->GetNodeCount(), 2);
    EXPECT_EQ(node_b->GetNodeOrNull(NodePath("/root/Robot")), node_b);

    auto* child_b = Object::New<TreeNotificationProbe>();
    child_b->SetName("Arm");
    node_b->AddChild(child_b);
    EXPECT_EQ(child_b->GetTree(), tree_b);
    EXPECT_EQ(tree_b->GetNodeCount(), 3);
    EXPECT_EQ(tree_c->GetNodeCount(), 2);

    // Stepping tree_b only notifies tree_b, leaving tree_c untouched.
    EXPECT_FALSE(tree_b->Process(0.016));
    EXPECT_FALSE(tree_b->PhysicsProcess(0.008));
    EXPECT_EQ(node_b->process_count, 1);
    EXPECT_EQ(child_b->process_count, 1);
    EXPECT_EQ(node_b->physics_process_count, 1);
    EXPECT_EQ(child_b->physics_process_count, 1);
    EXPECT_EQ(node_c->process_count, 0);
    EXPECT_EQ(node_c->physics_process_count, 0);

    // Destroy tree_c out-of-order before tree_b.
    Object::Delete(tree_c);
    tree_c = nullptr;

    EXPECT_TRUE(child_b->IsInsideTree());
    EXPECT_EQ(child_b->GetTree(), tree_b);
    EXPECT_EQ(tree_b->GetNodeCount(), 3);
    EXPECT_FALSE(tree_b->Process(0.016));
    EXPECT_EQ(node_b->process_count, 2);

    tree_b->Finalize();
    Object::Delete(tree_b);
}

TEST(TestSceneTree, PerTreeQuitStateAndDriversAreIsolated) {
    auto* tree_a = Object::New<SceneTree>();
    auto* tree_b = Object::New<SceneTree>();
    tree_a->Initialize();
    tree_b->Initialize();

    auto* probe_a = Object::New<TreeNotificationProbe>();
    auto* probe_b = Object::New<TreeNotificationProbe>();
    tree_a->GetRoot()->AddChild(probe_a);
    tree_b->GetRoot()->AddChild(probe_b);

    int driver_a_calls = 0;
    tree_a->SetPhysicsProcessDriver([&](double dt, const SceneTree::PhysicsNotification& notify) {
        ++driver_a_calls;
        notify(dt * 0.5);
        notify(dt * 0.5);
    });

    EXPECT_FALSE(tree_a->PhysicsProcess(0.02));
    EXPECT_FALSE(tree_b->PhysicsProcess(0.02));
    EXPECT_EQ(driver_a_calls, 1);
    EXPECT_EQ(probe_a->physics_process_count, 2);
    EXPECT_EQ(probe_b->physics_process_count, 1);
    EXPECT_DOUBLE_EQ(tree_a->GetPhysicsProcessTime(), 0.01);
    EXPECT_DOUBLE_EQ(tree_b->GetPhysicsProcessTime(), 0.02);

    // WindowCloseEvent does not couple into headless SceneTree instances.
    Event::Fire(WindowCloseEvent{});
    EXPECT_FALSE(tree_a->IsQuitRequested());
    EXPECT_FALSE(tree_b->IsQuitRequested());

    // Quit handshake is strictly per-tree.
    tree_a->RequestQuit();
    EXPECT_TRUE(tree_a->IsQuitRequested());
    EXPECT_FALSE(tree_b->IsQuitRequested());
    EXPECT_FALSE(tree_a->Process(0.016));

    tree_a->CancelQuit();
    EXPECT_FALSE(tree_a->IsQuitRequested());

    tree_a->RequestQuit();
    tree_a->ConfirmQuit();
    EXPECT_FALSE(tree_a->IsQuitRequested());
    EXPECT_TRUE(tree_a->Process(0.016));
    EXPECT_TRUE(tree_a->PhysicsProcess(0.016));
    EXPECT_FALSE(tree_b->Process(0.016));
    EXPECT_FALSE(tree_b->PhysicsProcess(0.016));

    tree_a->Finalize();
    tree_b->Finalize();
    Object::Delete(tree_a);
    Object::Delete(tree_b);
}

TEST(TestSceneTree, RuntimeSceneOwnerCoexistsWithIndependentSceneTrees) {
    auto* primary_tree = Object::New<SceneTree>();
    primary_tree->Initialize();
    auto* primary_node = Object::New<Node>();
    primary_node->SetName("Primary");
    primary_tree->GetRoot()->AddChild(primary_node);

    auto* runtime_root = Object::New<Node>();
    runtime_root->SetName("RuntimeRoot");
    RuntimeSceneOwner owner;
    owner.Attach(runtime_root);

    ASSERT_TRUE(runtime_root->IsInsideTree());
    EXPECT_NE(runtime_root->GetTree(), nullptr);
    EXPECT_NE(runtime_root->GetTree(), primary_tree);
    EXPECT_EQ(primary_node->GetTree(), primary_tree);

    // Destroying primary_tree first must leave RuntimeSceneOwner's tree intact.
    primary_tree->Finalize();
    Object::Delete(primary_tree);
    primary_tree = nullptr;

    EXPECT_TRUE(runtime_root->IsInsideTree());
    EXPECT_NE(runtime_root->GetTree(), nullptr);
    EXPECT_EQ(runtime_root->GetNodeOrNull(NodePath("/root/RuntimeRoot")), runtime_root);

    owner.Clear();
    EXPECT_FALSE(runtime_root->IsInsideTree());
    EXPECT_EQ(runtime_root->GetTreeOrNull(), nullptr);
    Object::Delete(runtime_root);
}

} // namespace gobot
