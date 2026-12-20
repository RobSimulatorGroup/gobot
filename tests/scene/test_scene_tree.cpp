/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <gobot/core/events/event.hpp>
#include <gobot/core/events/window_event.hpp>
#include <gobot/core/types.hpp>
#include <gobot/main/runtime_scene_owner.hpp>
#include <gobot/scene/joint_3d.hpp>
#include <gobot/scene/light_3d.hpp>
#include <gobot/scene/link_3d.hpp>
#include <gobot/scene/node.hpp>
#include <gobot/scene/node_3d.hpp>
#include <gobot/scene/resources/material.hpp>
#include <gobot/scene/robot_3d.hpp>
#include <gobot/scene/scene_tree.hpp>
#include <gobot/scene/sensor_3d.hpp>

#include <chrono>
#include <iostream>
#include <memory>
#include <string>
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

namespace {

class MockEditorUiNode : public Node {
    GOBCLASS(MockEditorUiNode, Node)
};

class MoveOrderProbe : public Node {
    GOBCLASS(MoveOrderProbe, Node)

public:
    void NotificationCallBack(NotificationType notification) {
        if (notification == NotificationType::MovedInParent && GetTreeOrNull() != nullptr) {
            observed_group_orders.push_back(GetTree()->GetNodesInGroup("ordered"));
            observed_type_orders.push_back(GetTree()->GetNodesByType<MoveOrderProbe>());
        }
    }

    std::vector<std::vector<Node*>> observed_group_orders;
    std::vector<std::vector<MoveOrderProbe*>> observed_type_orders;
};

class LifecycleQueryProbe : public Node {
    GOBCLASS(LifecycleQueryProbe, Node)

public:
    void NotificationCallBack(NotificationType notification) {
        if (notification == NotificationType::EnterTree && GetTreeOrNull() != nullptr) {
            nodes_during_enter = GetTree()->GetNodesInGroup("lc");
            typed_during_enter = GetTree()->GetNodesByType<LifecycleQueryProbe>();
            if (add_group_in_enter) {
                AddToGroup("added_in_enter", false);
            }
        } else if (notification == NotificationType::ExitTree && GetTreeOrNull() != nullptr) {
            nodes_during_exit = GetTree()->GetNodesInGroup("lc");
            typed_during_exit = GetTree()->GetNodesByType<LifecycleQueryProbe>();
            if (add_group_in_exit) {
                AddToGroup("added_in_exit", false);
            }
        }
    }

    bool add_group_in_enter{false};
    bool add_group_in_exit{false};
    std::vector<Node*> nodes_during_enter;
    std::vector<LifecycleQueryProbe*> typed_during_enter;
    std::vector<Node*> nodes_during_exit;
    std::vector<LifecycleQueryProbe*> typed_during_exit;
};

class ReentrantFinalizeProbe : public Node {
    GOBCLASS(ReentrantFinalizeProbe, Node)

public:
    void NotificationCallBack(NotificationType notification) {
        if (notification == NotificationType::ExitTree && GetTreeOrNull() != nullptr) {
            if (exit_tree_calls != nullptr) {
                ++(*exit_tree_calls);
            }
            if (!observed_group.empty() && count_before_finalize != nullptr) {
                *count_before_finalize = GetTree()->GetGroupNodeCount(observed_group);
            }
            GetTreeOrNull()->Finalize();
            if (!observed_group.empty() && count_after_finalize != nullptr) {
                *count_after_finalize = GetTree()->GetGroupNodeCount(observed_group);
            }
        }
    }

    int* exit_tree_calls{nullptr};
    std::string observed_group;
    std::size_t* count_before_finalize{nullptr};
    std::size_t* count_after_finalize{nullptr};
};

template <typename TreeT>
constexpr bool kStringOverloadAcceptsBool = requires(const TreeT& tree) {
    tree.GetNodesByType(std::string_view("Node"), true);
};

template <typename TreeT>
constexpr bool kTypeOverloadAcceptsBool = requires(const TreeT& tree, const Type& t) {
    tree.GetNodesByType(t, true);
};

template <typename TreeT>
constexpr bool kTemplateOverloadAcceptsBool = requires(const TreeT& tree) {
    tree.template GetNodesByType<Node>(true);
};

template <typename TreeT>
constexpr bool kStringOverloadAcceptsScope = requires(const TreeT& tree, const Node* scope) {
    tree.GetNodesByType(std::string_view("Joint3D"), scope);
    tree.GetNodesByType(std::string_view("Joint3D"), scope, NodeTypeMatchMode::ExactOnly);
};

template <typename TreeT>
constexpr bool kTemplateOverloadAcceptsScope = requires(const TreeT& tree, const Node* scope) {
    tree.template GetNodesByType<Joint3D>(scope);
    tree.template GetNodesByType<Joint3D>(scope, NodeTypeMatchMode::ExactOnly);
};

} // namespace

TEST(TestSceneTree, CompileTimeTypeQueryRejectsBoolAsScopeArgument) {
    // P1 guard: passing a bool as the 2nd argument to GetNodesByType must fail to compile,
    // eliminating implicit Node* -> bool conversion hazards.
    static_assert(!kStringOverloadAcceptsBool<SceneTree>);
    static_assert(!kTypeOverloadAcceptsBool<SceneTree>);
    static_assert(!kTemplateOverloadAcceptsBool<SceneTree>);
    static_assert(kStringOverloadAcceptsScope<SceneTree>);
    static_assert(kTemplateOverloadAcceptsScope<SceneTree>);

    SUCCEED();
}

TEST(TestSceneTree, NodeGroupValidationAndOrthogonalPersistentRuntimeMembership) {
    EXPECT_TRUE(Node::IsValidGroupName("robots"));
    EXPECT_TRUE(Node::IsValidGroupName("foot sensors"));
    EXPECT_TRUE(Node::IsValidGroupName("arm:left/0"));
    EXPECT_TRUE(Node::IsValidGroupName(std::string(Node::kMaxGroupNameLength, 'a')));

    EXPECT_FALSE(Node::IsValidGroupName(""));
    EXPECT_FALSE(Node::IsValidGroupName(" leading"));
    EXPECT_FALSE(Node::IsValidGroupName("trailing "));
    EXPECT_FALSE(Node::IsValidGroupName("\t"));
    EXPECT_FALSE(Node::IsValidGroupName("bad\nname"));
    EXPECT_FALSE(Node::IsValidGroupName("bad\x01name"));
    EXPECT_FALSE(Node::IsValidGroupName("bad\x7fname"));
    EXPECT_FALSE(Node::IsValidGroupName(std::string(Node::kMaxGroupNameLength + 1, 'a')));

    std::vector<std::string> canonical = {"sentinel"};
    std::string error;
    EXPECT_FALSE(Node::CanonicalizeGroupNames({"ok", " bad"}, &canonical, &error));
    EXPECT_EQ(canonical, (std::vector<std::string>{"sentinel"}));
    EXPECT_FALSE(error.empty());

    ASSERT_TRUE(Node::CanonicalizeGroupNames({"zeta", "alpha", "zeta", "mid"}, &canonical, &error));
    EXPECT_EQ(canonical, (std::vector<std::string>{"alpha", "mid", "zeta"}));

    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* node = Object::New<Node>();
    node->SetName("Unit");
    tree->GetRoot()->AddChild(node);

    // Invalid group name does not mutate state.
    LOG_OFF;
    EXPECT_FALSE(node->AddToGroup("", false));
    EXPECT_FALSE(node->AddToGroup(" bad ", true));
    EXPECT_FALSE(node->SetPersistentGroups({"valid", "bad\tname"}));
    LOG_ON;
    EXPECT_TRUE(node->GetGroups().empty());
    EXPECT_TRUE(tree->GetGroupNames().empty());

    // P2-1 orthogonal semantics: runtime -> upgrade to persistent -> SetPersistentGroups({})
    // must restore runtime membership without losing it or disturbing unrelated runtime groups.
    ASSERT_TRUE(node->AddToGroup("robots", false));
    ASSERT_TRUE(node->AddToGroup("temp_focus", false));
    EXPECT_TRUE(node->IsInGroup("robots"));
    EXPECT_FALSE(node->IsInPersistentGroup("robots"));
    EXPECT_TRUE(node->IsInRuntimeGroup("robots"));
    EXPECT_EQ(tree->GetGroupNodeCount("robots"), 1u);

    // Promote "robots" to persistent and add a purely persistent group "authored_only".
    ASSERT_TRUE(node->AddToGroup("robots", true));
    ASSERT_TRUE(node->AddToGroup("authored_only", true));
    EXPECT_TRUE(node->IsInPersistentGroup("robots"));
    EXPECT_TRUE(node->IsInRuntimeGroup("robots"));
    EXPECT_TRUE(node->IsInPersistentGroup("authored_only"));
    EXPECT_FALSE(node->IsInRuntimeGroup("authored_only"));
    EXPECT_EQ(tree->GetGroupNodeCount("robots"), 1u); // No duplicate registration.
    EXPECT_EQ(node->GetPersistentGroups(), (std::vector<std::string>{"authored_only", "robots"}));
    EXPECT_EQ(node->GetGroups(), (std::vector<std::string>{"authored_only", "robots", "temp_focus"}));

    // Calling AddToGroup(g, false) on an already-persistent group never demotes persistent.
    ASSERT_TRUE(node->AddToGroup("authored_only", false));
    EXPECT_TRUE(node->IsInPersistentGroup("authored_only"));
    EXPECT_TRUE(node->IsInRuntimeGroup("authored_only"));

    // Add another purely persistent group "pure_p", then simulate Undo of persistent edits:
    ASSERT_TRUE(node->AddToGroup("pure_p", true));
    ASSERT_TRUE(node->SetPersistentGroups({}));
    EXPECT_TRUE(node->GetPersistentGroups().empty());
    EXPECT_TRUE(node->IsInGroup("robots"));
    EXPECT_FALSE(node->IsInPersistentGroup("robots"));
    EXPECT_TRUE(node->IsInRuntimeGroup("robots"));
    EXPECT_TRUE(node->IsInGroup("temp_focus"));
    EXPECT_TRUE(node->IsInGroup("authored_only"));
    EXPECT_FALSE(node->IsInGroup("pure_p"));
    EXPECT_FALSE(tree->HasGroup("pure_p"));
    EXPECT_TRUE(tree->HasGroup("robots"));
    EXPECT_EQ(tree->GetGroupNodeCount("robots"), 1u);

    // Simulate Redo of persistent promotion:
    ASSERT_TRUE(node->SetPersistentGroups({"robots"}));
    EXPECT_TRUE(node->IsInPersistentGroup("robots"));
    EXPECT_TRUE(node->IsInRuntimeGroup("robots"));
    EXPECT_EQ(node->GetPersistentGroups(), (std::vector<std::string>{"robots"}));

    // RemoveFromGroup clears BOTH persistent and runtime flags and unregisters from tree.
    EXPECT_TRUE(node->RemoveFromGroup("robots"));
    EXPECT_FALSE(node->RemoveFromGroup("robots"));
    EXPECT_FALSE(node->IsInGroup("robots"));
    EXPECT_FALSE(node->IsInPersistentGroup("robots"));
    EXPECT_FALSE(node->IsInRuntimeGroup("robots"));
    EXPECT_FALSE(tree->HasGroup("robots"));

    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestSceneTree, StrictUtf8GroupNameValidationAndJsonCompatibility) {
    // Valid multi-byte UTF-8 including exact RFC 3629 code-point boundaries.
    const std::vector<std::string> valid_names = {
            "正常",
            "机器人_01",
            "\xC2\x80",                 // U+0080 (2-byte min)
            "\xC3\xA9",                 // U+00E9 ('é')
            "\xDF\xBF",                 // U+07FF (2-byte max)
            "\xE0\xA0\x80",             // U+0800 (3-byte min)
            "\xED\x9F\xBF",             // U+D7FF (last scalar before surrogates)
            "\xEE\x80\x80",             // U+E000 (first scalar after surrogates)
            "\xEF\xBF\xBF",             // U+FFFF (3-byte max)
            "\xF0\x90\x80\x80",         // U+10000 (4-byte min)
            "\xF0\x9F\xA4\x96",         // U+1F916 ('🤖')
            "\xF4\x8F\xBF\xBF",         // U+10FFFF (max Unicode scalar)
    };
    for (const std::string& name : valid_names) {
        EXPECT_TRUE(Node::IsValidGroupName(name));
    }

    // Invalid UTF-8 byte sequences (lone continuations, overlongs, truncations, surrogates, > U+10FFFF).
    const std::vector<std::string> invalid_names = {
            std::string("\x00", 1),
            "\x80",                     // lone continuation
            "\xBF",                     // lone continuation
            "\xC0\x80",                 // overlong NUL
            "\xC1\xBF",                 // overlong DEL
            "\xC2",                     // truncated 2-byte
            "\xC2\x7F",                 // invalid 2-byte continuation
            "\xC2\xC0",                 // invalid 2-byte continuation
            "\xE0\x9F\xBF",             // overlong 3-byte (U+07FF)
            "\xE4\xB8",                 // truncated 3-byte
            "\xED\xA0\x80",             // UTF-16 surrogate U+D800
            "\xED\xBF\xBF",             // UTF-16 surrogate U+DFFF
            "\xF0\x8F\xBF\xBF",         // overlong 4-byte (U+FFFF)
            "\xF0\x9F\xA4",             // truncated 4-byte
            "\xF4\x90\x80\x80",         // > U+10FFFF (U+110000)
            "\xF5\x80\x80\x80",         // invalid 4-byte lead
            "\xFE",                     // invalid byte
            "\xFF",                     // invalid byte
            "ok_\xFF_tail",             // invalid byte embedded in ASCII
            "正常\xE4\xB8",              // valid UTF-8 followed by truncated sequence
    };
    for (const std::string& bad : invalid_names) {
        EXPECT_FALSE(Node::IsValidGroupName(bad));
    }

    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* node = Object::New<Node>();
    node->SetName("Utf8Unit");
    tree->GetRoot()->AddChild(node);

    // Seed both persistent and runtime groups before probing invalid inputs.
    ASSERT_TRUE(node->SetPersistentGroups(valid_names));
    ASSERT_TRUE(node->AddToGroup("runtime_tag", false));

    const std::vector<std::string> expected_persistent = node->GetPersistentGroups();
    const std::vector<std::string> expected_all = node->GetGroups();
    const std::vector<std::string> expected_tree_groups = tree->GetGroupNames();
    EXPECT_EQ(expected_persistent.size(), valid_names.size());
    EXPECT_EQ(expected_all.size(), valid_names.size() + 1u);

    // All accepted persistent groups must serialize cleanly with nlohmann::json.
    EXPECT_NO_THROW({
        const std::string dumped = Json(expected_persistent).dump(4);
        EXPECT_FALSE(dumped.empty());
    });

    // Rejecting invalid UTF-8 must leave membership, persistent set, and SceneTree index untouched.
    LOG_OFF;
    for (const std::string& bad : invalid_names) {
        EXPECT_FALSE(node->AddToGroup(bad, false));
        EXPECT_FALSE(node->AddToGroup(bad, true));
        EXPECT_FALSE(node->SetPersistentGroups({"正常", bad}));
        std::vector<std::string> canonical = {"sentinel"};
        std::string error;
        EXPECT_FALSE(Node::CanonicalizeGroupNames({"正常", bad}, &canonical, &error));
        EXPECT_EQ(canonical, (std::vector<std::string>{"sentinel"}));
        EXPECT_FALSE(error.empty());
        EXPECT_FALSE(node->IsInGroup(bad));
        EXPECT_FALSE(tree->HasGroup(bad));
    }
    LOG_ON;

    EXPECT_EQ(node->GetPersistentGroups(), expected_persistent);
    EXPECT_EQ(node->GetGroups(), expected_all);
    EXPECT_EQ(tree->GetGroupNames(), expected_tree_groups);
    EXPECT_TRUE(node->IsInRuntimeGroup("runtime_tag"));
    EXPECT_EQ(tree->GetNodesInGroup("正常"), (std::vector<Node*>{node}));

    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestSceneTree, PerTreeGroupAndTypeIndicesAreIsolatedAcrossTrees) {
    auto* tree_a = Object::New<SceneTree>();
    auto* tree_b = Object::New<SceneTree>();
    auto* tree_c = Object::New<SceneTree>();
    tree_a->Initialize();
    tree_b->Initialize();
    tree_c->Initialize();

    auto* a_robot = Object::New<Robot3D>();
    a_robot->SetName("G1_A");
    a_robot->AddToGroup("agents", true);
    tree_a->GetRoot()->AddChild(a_robot);

    auto* b_robot = Object::New<Robot3D>();
    b_robot->SetName("G1_B");
    b_robot->AddToGroup("agents", true);
    b_robot->AddToGroup("team_b", false);
    tree_b->GetRoot()->AddChild(b_robot);

    auto* c_robot = Object::New<Robot3D>();
    c_robot->SetName("G1_C");
    c_robot->AddToGroup("agents", true);
    tree_c->GetRoot()->AddChild(c_robot);

    EXPECT_EQ(tree_a->GetNodesInGroup("agents"), (std::vector<Node*>{a_robot}));
    EXPECT_EQ(tree_b->GetNodesInGroup("agents"), (std::vector<Node*>{b_robot}));
    EXPECT_EQ(tree_c->GetNodesInGroup("agents"), (std::vector<Node*>{c_robot}));
    EXPECT_EQ(tree_a->GetNodesByType<Robot3D>(), (std::vector<Robot3D*>{a_robot}));
    EXPECT_EQ(tree_b->GetNodesByType<Robot3D>(), (std::vector<Robot3D*>{b_robot}));
    EXPECT_FALSE(tree_a->HasGroup("team_b"));
    EXPECT_TRUE(tree_b->HasGroup("team_b"));

    // Cross-tree scope_root must be rejected and return empty.
    EXPECT_TRUE(tree_a->GetNodesInGroup("agents", b_robot).empty());
    EXPECT_FALSE(tree_a->HasGroup("agents", b_robot));
    EXPECT_EQ(tree_a->GetGroupNodeCount("agents", b_robot), 0u);
    EXPECT_EQ(tree_a->GetFirstNodeInGroup("agents", b_robot), nullptr);
    EXPECT_TRUE(tree_a->GetGroupNames(b_robot).empty());
    EXPECT_TRUE(tree_a->GetNodesByType<Robot3D>(b_robot).empty());

    // Finalize tree_a and tree_c out-of-order; tree_b must remain completely intact.
    tree_a->Finalize();
    EXPECT_TRUE(tree_a->GetNodesInGroup("agents").empty());
    EXPECT_TRUE(tree_a->GetNodesByType<Node>().empty());
    EXPECT_TRUE(tree_a->GetGroupNames().empty());
    Object::Delete(tree_a);

    Object::Delete(tree_c);

    EXPECT_EQ(tree_b->GetNodesInGroup("agents"), (std::vector<Node*>{b_robot}));
    EXPECT_EQ(tree_b->GetNodesByType<Robot3D>(), (std::vector<Robot3D*>{b_robot}));
    EXPECT_EQ(tree_b->GetGroupNames(), (std::vector<std::string>{"agents", "team_b"}));

    tree_b->Finalize();
    Object::Delete(tree_b);
}

TEST(TestSceneTree, PreInitializeAttachmentAndDetachedSubtreeFallbackParity) {
    // 1. Pre-attached nodes before Initialize() register upon Initialize().
    auto* tree = Object::New<SceneTree>();
    auto* parent = Object::New<Node3D>();
    parent->SetName("Parent");
    parent->AddToGroup("grp", true);
    auto* child = Object::New<Joint3D>();
    child->SetName("ChildJoint");
    child->AddToGroup("grp", false);
    parent->AddChild(child);
    tree->GetRoot()->AddChild(parent);

    // Not initialized yet: SceneTree reports 0 indexed nodes, while Node::FindNodes* uses DFS fallback.
    EXPECT_EQ(tree->GetNodeCount(), 0);
    EXPECT_TRUE(tree->GetNodesInGroup("grp").empty());
    EXPECT_TRUE(tree->GetNodesByType<Joint3D>().empty());
    EXPECT_TRUE(tree->GetNodesInGroup("grp", tree->GetRoot()).empty());
    EXPECT_EQ(parent->FindNodesInGroup("grp"), (std::vector<Node*>{parent, child}));
    EXPECT_EQ(parent->FindNodesByType<Node3D>(), (std::vector<Node3D*>{parent, child}));
    EXPECT_EQ(parent->FindNodesByType<Node3D>(NodeTypeMatchMode::ExactOnly), (std::vector<Node3D*>{parent}));
    EXPECT_EQ(parent->FindNodesByType("Joint3D"), (std::vector<Node*>{child}));

    tree->Initialize();
    EXPECT_EQ(tree->GetNodeCount(), 3);
    EXPECT_EQ(tree->GetNodesInGroup("grp"), (std::vector<Node*>{parent, child}));
    EXPECT_EQ(parent->FindNodesInGroup("grp"), (std::vector<Node*>{parent, child}));
    EXPECT_EQ(parent->FindNodesByType<Node3D>(), (std::vector<Node3D*>{parent, child}));
    EXPECT_EQ(parent->FindNodesByType<Node3D>(NodeTypeMatchMode::ExactOnly), (std::vector<Node3D*>{parent}));
    EXPECT_EQ(tree->GetNodesByType("Joint3D"), (std::vector<Node*>{child}));

    tree->Finalize();
    Object::Delete(tree);

    // 2. Destroying an uninitialized SceneTree with pre-attached grouped nodes is clean.
    auto* uninit_tree = Object::New<SceneTree>();
    auto* orphan = Object::New<Node>();
    orphan->SetName("Orphan");
    orphan->AddToGroup("never_initialized", true);
    uninit_tree->GetRoot()->AddChild(orphan);
    Object::Delete(uninit_tree);
}

TEST(TestSceneTree, ScopedQueriesIsolateDualRobotsSiblingSubtreesAndEditorUiMix) {
    // P1 acceptance: dual robots, same-type sibling subtrees, Editor UI + user scene mix,
    // derived vs exact matching, unregistered GOBCLASS probe, and invalid/non-Node types.
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();

    auto* editor_ui = Object::New<MockEditorUiNode>();
    editor_ui->SetName("EditorUI");
    auto* ui_helper = Object::New<Node>();
    ui_helper->SetName("DockHelper");
    ui_helper->AddToGroup("sensors", false); // Deliberately collides with user group name
    editor_ui->AddChild(ui_helper);
    tree->GetRoot()->AddChild(editor_ui);

    auto* edited_container = Object::New<Node>();
    edited_container->SetName("EditedScene");
    editor_ui->AddChild(edited_container);

    auto* world = Object::New<Node3D>();
    world->SetName("World");
    edited_container->AddChild(world);

    auto* robot_a = Object::New<Robot3D>();
    robot_a->SetName("RobotA");
    robot_a->AddToGroup("robots", true);
    auto* joint_a1 = Object::New<Joint3D>();
    joint_a1->SetName("JointA1");
    auto* link_a1 = Object::New<Link3D>();
    link_a1->SetName("LinkA1");
    auto* sensor_a = Object::New<Sensor3D>();
    sensor_a->SetName("FootSensorA");
    sensor_a->AddToGroup("sensors", true);
    auto* spot_a = Object::New<SpotLight3D>();
    spot_a->SetName("SpotA");
    robot_a->AddChild(joint_a1);
    joint_a1->AddChild(link_a1);
    link_a1->AddChild(sensor_a);
    robot_a->AddChild(spot_a);
    world->AddChild(robot_a);

    auto* robot_b = Object::New<Robot3D>();
    robot_b->SetName("RobotB");
    robot_b->AddToGroup("robots", true);
    auto* joint_b1 = Object::New<Joint3D>();
    joint_b1->SetName("JointB1");
    auto* link_b1 = Object::New<Link3D>();
    link_b1->SetName("LinkB1");
    auto* sensor_b = Object::New<Sensor3D>();
    sensor_b->SetName("FootSensorB");
    sensor_b->AddToGroup("sensors", true);
    sensor_b->AddToGroup("robot_b_only", true);
    auto* point_b = Object::New<PointLight3D>();
    point_b->SetName("PointB");
    robot_b->AddChild(joint_b1);
    joint_b1->AddChild(link_b1);
    link_b1->AddChild(sensor_b);
    robot_b->AddChild(point_b);
    world->AddChild(robot_b);

    auto* probe = Object::New<TreeNotificationProbe>();
    probe->SetName("CustomProbe");
    world->AddChild(probe);

    // 1. User scene root isolates completely from Editor UI nodes (ImGuiWindow, DockHelper, EditedScene).
    const std::vector<Node*> world_nodes = tree->GetNodesByType("Node", world);
    EXPECT_EQ(world_nodes,
              (std::vector<Node*>{
                      world,
                      robot_a, joint_a1, link_a1, sensor_a, spot_a,
                      robot_b, joint_b1, link_b1, sensor_b, point_b,
                      probe}));
    EXPECT_EQ(tree->GetNodesInGroup("sensors", world), (std::vector<Node*>{sensor_a, sensor_b}));
    EXPECT_EQ(tree->GetGroupNodeCount("sensors", world), 2u);
    EXPECT_EQ(tree->GetFirstNodeInGroup("sensors", world), sensor_a);
    EXPECT_EQ(tree->GetGroupNames(world), (std::vector<std::string>{"robot_b_only", "robots", "sensors"}));

    // Whole tree still includes UI nodes when scope_root == nullptr.
    EXPECT_EQ(tree->GetNodesInGroup("sensors"), (std::vector<Node*>{ui_helper, sensor_a, sensor_b}));
    EXPECT_EQ(tree->GetNodesByType<MockEditorUiNode>(world).size(), 0u);
    EXPECT_EQ(tree->GetNodesByType<MockEditorUiNode>().size(), 1u);

    // 2. Dual robots & sibling subtrees strictly isolated.
    EXPECT_EQ(tree->GetNodesByType("Joint3D", robot_a), (std::vector<Node*>{joint_a1}));
    EXPECT_EQ(tree->GetNodesByType("Joint3D", robot_b), (std::vector<Node*>{joint_b1}));
    EXPECT_EQ(tree->GetNodesByType<Joint3D>(world), (std::vector<Joint3D*>{joint_a1, joint_b1}));
    EXPECT_EQ(tree->GetNodesInGroup("sensors", robot_a), (std::vector<Node*>{sensor_a}));
    EXPECT_EQ(tree->GetNodesInGroup("sensors", robot_b), (std::vector<Node*>{sensor_b}));
    EXPECT_FALSE(tree->HasGroup("robot_b_only", robot_a));
    EXPECT_TRUE(tree->HasGroup("robot_b_only", robot_b));
    EXPECT_EQ(tree->GetGroupNames(robot_a), (std::vector<std::string>{"robots", "sensors"}));
    EXPECT_EQ(tree->GetGroupNames(robot_b), (std::vector<std::string>{"robot_b_only", "robots", "sensors"}));

    // 3. Derived vs ExactOnly matching across Light3D subclasses & unregistered GOBCLASS probe.
    EXPECT_EQ(tree->GetNodesByType("Light3D", world), (std::vector<Node*>{spot_a, point_b}));
    EXPECT_TRUE(tree->GetNodesByType("Light3D", world, NodeTypeMatchMode::ExactOnly).empty());
    EXPECT_EQ(tree->GetNodesByType<Light3D>(robot_a), (std::vector<Light3D*>{spot_a}));
    EXPECT_EQ(tree->GetNodesByType<TreeNotificationProbe>(world), (std::vector<TreeNotificationProbe*>{probe}));
    EXPECT_TRUE(tree->GetNodesByType<Node>(world, NodeTypeMatchMode::ExactOnly).empty());

    // 4. Unknown and non-Node RTTR types return empty safely.
    EXPECT_TRUE(tree->GetNodesByType("NoSuchNodeType", world).empty());
    EXPECT_TRUE(tree->GetNodesByType("PBRMaterial3D", world).empty());
    EXPECT_TRUE(tree->GetNodesByType(Type::get<PBRMaterial3D>(), world).empty());
    EXPECT_TRUE(tree->GetNodesByType("", world).empty());

    // 5. Detached scope root simulates missing active scene root (must return empty, never fall back to whole tree).
    auto* detached_scope = Object::New<Node>();
    EXPECT_TRUE(tree->GetNodesByType("Joint3D", detached_scope).empty());
    EXPECT_TRUE(tree->GetNodesInGroup("sensors", detached_scope).empty());
    EXPECT_FALSE(tree->HasGroup("sensors", detached_scope));
    Object::Delete(detached_scope);

    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestSceneTree, MoveChildUpdatesOrderBeforeNotificationAndRebuildsBucketReverseIndex) {
    // P2-2 regression:
    // 1. MoveChild bumps tree_structure_epoch_ after std::rotate and BEFORE MovedInParent.
    // 2. Out-of-order group add -> query sorts & rebuilds positions -> remove middle ->
    //    query again -> exit tree -> re-enter tree.
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();

    auto* container = Object::New<Node>();
    container->SetName("Container");
    tree->GetRoot()->AddChild(container);

    std::vector<MoveOrderProbe*> probes;
    for (int i = 0; i < 5; ++i) {
        auto* p = Object::New<MoveOrderProbe>();
        p->SetName("N" + std::to_string(i));
        container->AddChild(p);
        probes.push_back(p);
    }

    // Out-of-order group insertion: N4, N1, N3, N0, N2.
    probes[4]->AddToGroup("ordered", true);
    probes[1]->AddToGroup("ordered", true);
    probes[3]->AddToGroup("ordered", true);
    probes[0]->AddToGroup("ordered", true);
    probes[2]->AddToGroup("ordered", true);

    // First query triggers sort and must rebuild bucket.positions.
    EXPECT_EQ(tree->GetNodesInGroup("ordered"),
              (std::vector<Node*>{probes[0], probes[1], probes[2], probes[3], probes[4]}));

    // MoveChild right-to-left (index 4 -> 1): N4 moves before N1.
    // Inside the very first MovedInParent callback, queries must already reflect [N0, N4, N1, N2, N3].
    container->MoveChild(probes[4], 1);
    const std::vector<Node*> expected_after_move_left = {probes[0], probes[4], probes[1], probes[2], probes[3]};
    const std::vector<MoveOrderProbe*> expected_typed_left = {probes[0], probes[4], probes[1], probes[2], probes[3]};
    ASSERT_FALSE(probes[4]->observed_group_orders.empty());
    EXPECT_EQ(probes[4]->observed_group_orders.front(), expected_after_move_left);
    EXPECT_EQ(probes[4]->observed_type_orders.front(), expected_typed_left);
    ASSERT_FALSE(probes[1]->observed_group_orders.empty());
    EXPECT_EQ(probes[1]->observed_group_orders.front(), expected_after_move_left);

    // MoveChild left-to-right (index 0 -> 3): N0 moves after N2 -> [N4, N1, N2, N0, N3].
    probes[0]->observed_group_orders.clear();
    container->MoveChild(probes[0], 3);
    const std::vector<Node*> expected_after_move_right = {probes[4], probes[1], probes[2], probes[0], probes[3]};
    ASSERT_FALSE(probes[0]->observed_group_orders.empty());
    EXPECT_EQ(probes[0]->observed_group_orders.front(), expected_after_move_right);

    // Remove middle member (probes[2]) after sort to verify positions map was rebuilt accurately.
    ASSERT_TRUE(probes[2]->RemoveFromGroup("ordered"));
    EXPECT_EQ(tree->GetNodesInGroup("ordered"),
              (std::vector<Node*>{probes[4], probes[1], probes[0], probes[3]}));

    // Remove another member via RemoveChild (ExitTree), verify, then re-enter at index 0.
    container->RemoveChild(probes[0]);
    EXPECT_EQ(tree->GetNodesInGroup("ordered"),
              (std::vector<Node*>{probes[4], probes[1], probes[3]}));
    EXPECT_TRUE(probes[0]->IsInGroup("ordered"));

    container->AddChild(probes[0]);
    container->MoveChild(probes[0], 0);
    EXPECT_EQ(tree->GetNodesInGroup("ordered"),
              (std::vector<Node*>{probes[0], probes[4], probes[1], probes[3]}));
    EXPECT_EQ(tree->GetFirstNodeInGroup("ordered"), probes[0]);

    // Remove all remaining members and verify group key is cleaned up completely.
    EXPECT_TRUE(probes[0]->RemoveFromGroup("ordered"));
    EXPECT_TRUE(probes[4]->RemoveFromGroup("ordered"));
    EXPECT_TRUE(probes[1]->RemoveFromGroup("ordered"));
    EXPECT_TRUE(probes[3]->RemoveFromGroup("ordered"));
    EXPECT_FALSE(tree->HasGroup("ordered"));
    EXPECT_EQ(tree->GetGroupNodeCount("ordered"), 0u);
    EXPECT_TRUE(tree->GetGroupNames().empty());

    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestSceneTree, EnterExitTreeCallbacksOnlySeeRegisteredNodesAndNeverLeakLateGroups) {
    // P2-2: In-callback queries see only currently registered nodes, and a group added inside
    // derived ExitTree is still cleaned up by base Node::ExitTree.
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();

    auto* parent = Object::New<LifecycleQueryProbe>();
    parent->SetName("Parent");
    parent->add_group_in_enter = true;
    parent->add_group_in_exit = true;
    parent->AddToGroup("lc", true);

    auto* child = Object::New<LifecycleQueryProbe>();
    child->SetName("Child");
    child->AddToGroup("lc", true);
    parent->AddChild(child);

    tree->GetRoot()->AddChild(parent);

    // During parent's EnterTree, parent is registered while child has not entered yet.
    EXPECT_EQ(parent->nodes_during_enter, (std::vector<Node*>{parent}));
    EXPECT_EQ(parent->typed_during_enter, (std::vector<LifecycleQueryProbe*>{parent}));
    // During child's EnterTree, both parent and child are registered.
    EXPECT_EQ(child->nodes_during_enter, (std::vector<Node*>{parent, child}));
    EXPECT_EQ(child->typed_during_enter, (std::vector<LifecycleQueryProbe*>{parent, child}));
    // Group added inside parent's EnterTree is visible in tree.
    EXPECT_EQ(tree->GetNodesInGroup("added_in_enter"), (std::vector<Node*>{parent}));

    // Remove parent subtree from tree.
    tree->GetRoot()->RemoveChild(parent);

    // During child's ExitTree (runs first), both are still registered.
    EXPECT_EQ(child->nodes_during_exit, (std::vector<Node*>{parent, child}));
    // During parent's ExitTree (runs after child exited), child is already unregistered!
    EXPECT_EQ(parent->nodes_during_exit, (std::vector<Node*>{parent}));
    EXPECT_EQ(parent->typed_during_exit, (std::vector<LifecycleQueryProbe*>{parent}));

    // After ExitTree finishes, NOTHING (not even "added_in_exit") leaks into tree!
    EXPECT_FALSE(tree->HasGroup("lc"));
    EXPECT_FALSE(tree->HasGroup("added_in_enter"));
    EXPECT_FALSE(tree->HasGroup("added_in_exit"));
    EXPECT_TRUE(tree->GetGroupNames().empty());
    EXPECT_TRUE(tree->GetNodesByType<LifecycleQueryProbe>().empty());
    EXPECT_EQ(tree->GetNodeCount(), 1);
    EXPECT_TRUE(parent->IsInGroup("added_in_exit"));

    Object::Delete(parent);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestSceneTree, CrossTreeReparentAndMutationDuringQueryIterationAreSafe) {
    auto* tree_a = Object::New<SceneTree>();
    auto* tree_b = Object::New<SceneTree>();
    tree_a->Initialize();
    tree_b->Initialize();

    auto* sub_root = Object::New<Node3D>();
    sub_root->SetName("SubRoot");
    sub_root->AddToGroup("movable", true);
    sub_root->AddToGroup("transient", false);
    auto* sub_child = Object::New<Joint3D>();
    sub_child->SetName("SubJoint");
    sub_child->AddToGroup("movable", true);
    sub_root->AddChild(sub_child);
    tree_a->GetRoot()->AddChild(sub_root);

    EXPECT_EQ(tree_a->GetNodesInGroup("movable"), (std::vector<Node*>{sub_root, sub_child}));
    EXPECT_TRUE(tree_b->GetNodesInGroup("movable").empty());

    // Cross-tree Reparent migrates entire subtree out of tree_a and into tree_b.
    sub_root->Reparent(tree_b->GetRoot());
    EXPECT_TRUE(tree_a->GetNodesInGroup("movable").empty());
    EXPECT_TRUE(tree_a->GetNodesInGroup("transient").empty());
    EXPECT_TRUE(tree_a->GetNodesByType<Joint3D>().empty());
    EXPECT_EQ(tree_b->GetNodesInGroup("movable"), (std::vector<Node*>{sub_root, sub_child}));
    EXPECT_EQ(tree_b->GetNodesInGroup("transient"), (std::vector<Node*>{sub_root}));
    EXPECT_EQ(tree_b->GetNodesByType<Joint3D>(), (std::vector<Joint3D*>{sub_child}));

    // Snapshot iteration safety: mutating groups and cascade-deleting parent+child while iterating.
    std::vector<ObjectID> snapshot_ids;
    for (Node* n : tree_b->GetNodesInGroup("movable")) {
        snapshot_ids.push_back(n->GetInstanceId());
    }
    ASSERT_EQ(snapshot_ids.size(), 2u);

    const std::vector<Node*> snapshot = tree_b->GetNodesInGroup("movable");
    for (std::size_t i = 0; i < snapshot.size(); ++i) {
        auto* live = Object::PointerCastTo<Node>(ObjectDB::GetInstance(snapshot_ids[i]));
        if (live == nullptr) {
            continue;
        }
        live->AddToGroup("visited", false);
        live->RemoveFromGroup("movable");
        Object::Delete(live); // Deleting sub_root also cascade-deletes sub_child cleanly.
    }

    EXPECT_FALSE(tree_b->HasGroup("movable"));
    EXPECT_FALSE(tree_b->HasGroup("transient"));
    EXPECT_FALSE(tree_b->HasGroup("visited"));
    EXPECT_TRUE(tree_b->GetNodesByType<Joint3D>().empty());
    EXPECT_EQ(tree_b->GetNodeCount(), 1);

    tree_a->Finalize();
    tree_b->Finalize();
    Object::Delete(tree_a);
    Object::Delete(tree_b);
}

TEST(TestSceneTree, DirectRootDeletionBeforeAndAfterInitializeIsSafe) {
    // Sibling tree must remain completely unaffected throughout root-deletion edge cases.
    auto* sibling_tree = Object::New<SceneTree>();
    sibling_tree->Initialize();
    auto* sibling_child = Object::New<Node3D>();
    sibling_child->SetName("SiblingSurvivor");
    sibling_child->AddToGroup("root", true);
    sibling_tree->GetRoot()->AddChild(sibling_child);

    // 1. Direct Object::Delete(root) AFTER Initialize().
    {
        auto* tree = Object::New<SceneTree>();
        tree->Initialize();

        int driver_calls = 0;
        tree->SetPhysicsProcessDriver([&driver_calls](double dt, const SceneTree::PhysicsNotification& notify) {
            ++driver_calls;
            notify(dt);
        });

        auto* root = tree->GetRoot();
        ASSERT_NE(root, nullptr);
        const ObjectID root_id = root->GetInstanceId();
        root->AddToGroup("root", true);

        auto* child = Object::New<Node3D>();
        child->SetName("Child");
        child->AddToGroup("agents", false);
        const ObjectID child_id = child->GetInstanceId();
        root->AddChild(child);

        EXPECT_EQ(tree->GetNodeCount(), 2);
        EXPECT_TRUE(tree->HasGroup("root"));
        EXPECT_TRUE(tree->HasGroup("agents"));

        Object::Delete(root);

        EXPECT_EQ(ObjectDB::GetInstance(root_id), nullptr);
        EXPECT_EQ(ObjectDB::GetInstance(child_id), nullptr);
        EXPECT_EQ(tree->GetRoot(), nullptr);
        EXPECT_EQ(tree->GetNodeCount(), 0);
        EXPECT_FALSE(tree->HasGroup("root"));
        EXPECT_FALSE(tree->HasGroup("agents"));
        EXPECT_TRUE(tree->GetGroupNames().empty());
        EXPECT_TRUE(tree->GetNodesInGroup("root").empty());
        EXPECT_TRUE(tree->GetNodesByType<Node>().empty());
        EXPECT_TRUE(tree->GetNodesByType<Node3D>().empty());

        // Subsequent ticks, repeated Finalize(), Initialize(), and destructor must all be safe.
        EXPECT_FALSE(tree->Process(0.016));
        EXPECT_FALSE(tree->PhysicsProcess(0.016));
        EXPECT_EQ(driver_calls, 0);

        tree->Finalize();
        tree->Finalize();

        LOG_OFF;
        tree->Initialize();
        LOG_ON;
        EXPECT_EQ(tree->GetRoot(), nullptr);
        EXPECT_EQ(tree->GetNodeCount(), 0);

        Object::Delete(tree);
    }

    // 2. Direct Object::Delete(root) BEFORE Initialize() (root->tree_ is still nullptr).
    {
        auto* uninit_tree = Object::New<SceneTree>();
        auto* root = uninit_tree->GetRoot();
        ASSERT_NE(root, nullptr);
        EXPECT_FALSE(root->IsInsideTree());
        const ObjectID root_id = root->GetInstanceId();
        root->AddToGroup("pre_init_root", true);

        auto* child = Object::New<Node>();
        child->SetName("PreInitChild");
        child->AddToGroup("pre_init_child", false);
        const ObjectID child_id = child->GetInstanceId();
        root->AddChild(child);

        Object::Delete(root);

        EXPECT_EQ(ObjectDB::GetInstance(root_id), nullptr);
        EXPECT_EQ(ObjectDB::GetInstance(child_id), nullptr);
        EXPECT_EQ(uninit_tree->GetRoot(), nullptr);
        EXPECT_EQ(uninit_tree->GetNodeCount(), 0);
        EXPECT_FALSE(uninit_tree->HasGroup("pre_init_root"));
        EXPECT_TRUE(uninit_tree->GetGroupNames().empty());
        EXPECT_TRUE(uninit_tree->GetNodesByType<Node>().empty());

        LOG_OFF;
        uninit_tree->Initialize();
        LOG_ON;
        EXPECT_EQ(uninit_tree->GetRoot(), nullptr);
        EXPECT_FALSE(uninit_tree->Process(0.016));
        EXPECT_FALSE(uninit_tree->PhysicsProcess(0.016));

        uninit_tree->Finalize();
        uninit_tree->Finalize();
        Object::Delete(uninit_tree);
    }

    // 3. Attaching a SceneTree's root as a child of another node is rejected.
    {
        auto* third_tree = Object::New<SceneTree>();
        LOG_OFF;
        sibling_tree->GetRoot()->AddChild(third_tree->GetRoot());
        LOG_ON;
        EXPECT_EQ(third_tree->GetRoot()->GetParent(), nullptr);
        third_tree->Initialize();
        EXPECT_EQ(third_tree->GetNodeCount(), 1);
        third_tree->Finalize();
        Object::Delete(third_tree);
    }

    // 4. Reentrant Finalize() triggered from an ExitTree callback is idempotent.
    {
        auto* reentrant_tree = Object::New<SceneTree>();
        reentrant_tree->Initialize();
        int exit_tree_calls = 0;
        std::size_t count_before = 0;
        std::size_t count_after = 0;
        auto* probe = Object::New<ReentrantFinalizeProbe>();
        probe->SetName("ReentrantProbe");
        probe->exit_tree_calls = &exit_tree_calls;
        probe->observed_group = "reentrant";
        probe->count_before_finalize = &count_before;
        probe->count_after_finalize = &count_after;
        probe->AddToGroup("reentrant", true);
        reentrant_tree->GetRoot()->AddChild(probe);

        reentrant_tree->Finalize();
        EXPECT_EQ(exit_tree_calls, 1);
        EXPECT_EQ(count_before, 1u);
        EXPECT_EQ(count_after, 1u);
        EXPECT_EQ(reentrant_tree->GetRoot(), nullptr);
        EXPECT_EQ(reentrant_tree->GetNodeCount(), 0);
        EXPECT_FALSE(reentrant_tree->HasGroup("reentrant"));
        reentrant_tree->Finalize();
        Object::Delete(reentrant_tree);
    }

    // 5. Direct Object::Delete(root) combined with reentrant Finalize() inside ExitTree.
    {
        auto* direct_reentrant_tree = Object::New<SceneTree>();
        direct_reentrant_tree->Initialize();
        auto* root = direct_reentrant_tree->GetRoot();
        ASSERT_NE(root, nullptr);
        const ObjectID root_id = root->GetInstanceId();
        root->AddToGroup("root", true);

        int exit_tree_calls = 0;
        std::size_t count_before = 0;
        std::size_t count_after = 0;
        auto* probe = Object::New<ReentrantFinalizeProbe>();
        probe->SetName("DirectReentrantProbe");
        probe->exit_tree_calls = &exit_tree_calls;
        probe->observed_group = "reentrant_direct";
        probe->count_before_finalize = &count_before;
        probe->count_after_finalize = &count_after;
        probe->AddToGroup("reentrant_direct", true);
        const ObjectID probe_id = probe->GetInstanceId();
        root->AddChild(probe);

        Object::Delete(root);

        EXPECT_EQ(exit_tree_calls, 1);
        EXPECT_EQ(count_before, 1u);
        EXPECT_EQ(count_after, 1u);
        EXPECT_EQ(ObjectDB::GetInstance(root_id), nullptr);
        EXPECT_EQ(ObjectDB::GetInstance(probe_id), nullptr);
        EXPECT_EQ(direct_reentrant_tree->GetRoot(), nullptr);
        EXPECT_EQ(direct_reentrant_tree->GetNodeCount(), 0);
        EXPECT_FALSE(direct_reentrant_tree->HasGroup("root"));
        EXPECT_FALSE(direct_reentrant_tree->HasGroup("reentrant_direct"));
        EXPECT_TRUE(direct_reentrant_tree->GetGroupNames().empty());
        EXPECT_TRUE(direct_reentrant_tree->GetNodesByType<Node>().empty());

        direct_reentrant_tree->Finalize();
        direct_reentrant_tree->Finalize();
        Object::Delete(direct_reentrant_tree);
    }

    // Sibling tree remained intact throughout all scenarios.
    ASSERT_NE(sibling_tree->GetRoot(), nullptr);
    EXPECT_EQ(sibling_tree->GetNodeCount(), 2);
    EXPECT_EQ(sibling_tree->GetNodesInGroup("root"), (std::vector<Node*>{sibling_child}));
    EXPECT_EQ(sibling_tree->GetNodesByType<Node3D>(), (std::vector<Node3D*>{sibling_child}));

    sibling_tree->Finalize();
    Object::Delete(sibling_tree);
}

TEST(TestSceneTree, ThreeTopologyPerformanceMicrobenchmark) {
    // P2-3: Measure wide, balanced, and realistic multi-robot trees without brittle wall-clock gates.
    using Clock = std::chrono::steady_clock;
    auto to_us = [](Clock::duration d) {
        return std::chrono::duration<double, std::micro>(d).count();
    };

    // 1. Wide tree: 1 parent + 2,000 siblings (20% grouped).
    {
        auto* tree = Object::New<SceneTree>();
        tree->Initialize();
        auto* container = Object::New<Node>();
        container->SetName("Wide");
        tree->GetRoot()->AddChild(container);

        std::vector<Node*> children;
        children.reserve(2000);
        const auto t_build_start = Clock::now();
        for (int i = 0; i < 2000; ++i) {
            auto* n = Object::New<Node3D>();
            n->SetName("W" + std::to_string(i));
            if (i % 5 == 0) {
                n->AddToGroup("wide_grp", true);
            }
            container->AddChild(n);
            children.push_back(n);
        }
        const auto t_build_end = Clock::now();

        const auto t_cold_start = Clock::now();
        const auto first_query = tree->GetNodesInGroup("wide_grp", container);
        const auto t_cold_end = Clock::now();
        ASSERT_EQ(first_query.size(), 400u);
        EXPECT_EQ(first_query.front(), children[0]);
        EXPECT_EQ(first_query.back(), children[1995]);

        const auto t_warm_start = Clock::now();
        std::size_t sink = 0;
        for (int iter = 0; iter < 100; ++iter) {
            sink += tree->GetNodesInGroup("wide_grp", container).size();
        }
        const auto t_warm_end = Clock::now();
        EXPECT_EQ(sink, 40000u);

        container->MoveChild(children[1995], 0);
        const auto after_move = tree->GetNodesInGroup("wide_grp", container);
        ASSERT_EQ(after_move.size(), 400u);
        EXPECT_EQ(after_move.front(), children[1995]);

        tree->Finalize();
        Object::Delete(tree);

        std::cout << "[P3-2a Bench][Wide 2000] build=" << to_us(t_build_end - t_build_start) / 1000.0
                  << " ms, cold_query=" << to_us(t_cold_end - t_cold_start)
                  << " us, warm_query=" << to_us(t_warm_end - t_warm_start) / 100.0 << " us\n";
    }

    // 2. Balanced tree: compare groupless baseline vs 20% grouped (depth 4, branching 6 -> 1,555 nodes).
    auto run_balanced = [&](bool with_groups) {
        auto* tree = Object::New<SceneTree>();
        tree->Initialize();
        auto* bench_root = Object::New<Node3D>();
        bench_root->SetName("BalancedRoot");
        tree->GetRoot()->AddChild(bench_root);

        int id = 0;
        auto build_level = [&](Node* parent, int depth, auto&& self) -> void {
            if (depth == 0) {
                return;
            }
            for (int c = 0; c < 6; ++c) {
                auto* n = Object::New<Node3D>();
                n->SetName("B" + std::to_string(id));
                if (with_groups && (id % 5 == 0)) {
                    n->AddToGroup("bal_a", true);
                    n->AddToGroup("bal_b", false);
                }
                ++id;
                parent->AddChild(n);
                self(n, depth - 1, self);
            }
        };

        const auto t0 = Clock::now();
        build_level(bench_root, 4, build_level);
        const auto t1 = Clock::now();

        const auto t_q0 = Clock::now();
        const auto res = with_groups ? tree->GetNodesInGroup("bal_a", bench_root)
                                     : tree->GetNodesByType("Node3D", bench_root);
        const auto t_q1 = Clock::now();
        EXPECT_FALSE(res.empty());

        const auto t_w0 = Clock::now();
        std::size_t sink = 0;
        for (int iter = 0; iter < 100; ++iter) {
            sink += (with_groups ? tree->GetNodesInGroup("bal_a", bench_root).size()
                                 : tree->GetNodesByType("Node3D", bench_root).size());
        }
        const auto t_w1 = Clock::now();
        EXPECT_GT(sink, 0u);

        const auto t_d0 = Clock::now();
        tree->Finalize();
        Object::Delete(tree);
        const auto t_d1 = Clock::now();

        std::cout << "[P3-2a Bench][Balanced 1555, groups=" << (with_groups ? "on" : "off")
                  << "] build=" << to_us(t1 - t0) / 1000.0
                  << " ms, cold_q=" << to_us(t_q1 - t_q0)
                  << " us, warm_q=" << to_us(t_w1 - t_w0) / 100.0
                  << " us, finalize=" << to_us(t_d1 - t_d0) / 1000.0 << " ms\n";
    };
    run_balanced(false);
    run_balanced(true);

    // 3. Realistic multi-robot tree: 4 robots x (29 joints + 30 links + 4 foot sensors + 30 meshes = ~372 nodes + env).
    {
        auto* tree = Object::New<SceneTree>();
        tree->Initialize();
        auto* world = Object::New<Node3D>();
        world->SetName("MultiRobotWorld");
        tree->GetRoot()->AddChild(world);

        std::vector<Robot3D*> robots;
        const auto t_build0 = Clock::now();
        for (int r = 0; r < 4; ++r) {
            auto* robot = Object::New<Robot3D>();
            robot->SetName("G1_" + std::to_string(r));
            robot->AddToGroup("robots", true);
            world->AddChild(robot);
            robots.push_back(robot);

            Node* chain_parent = robot;
            for (int j = 0; j < 29; ++j) {
                auto* joint = Object::New<Joint3D>();
                joint->SetName("j_" + std::to_string(j));
                chain_parent->AddChild(joint);

                auto* link = Object::New<Link3D>();
                link->SetName("l_" + std::to_string(j));
                joint->AddChild(link);

                auto* visual = Object::New<Node3D>();
                visual->SetName("v_" + std::to_string(j));
                link->AddChild(visual);

                if (j >= 25) {
                    auto* sensor = Object::New<Sensor3D>();
                    sensor->SetName("foot_sensor_" + std::to_string(j));
                    sensor->AddToGroup("foot_sensors", true);
                    link->AddChild(sensor);
                }
                if (j % 7 == 6) {
                    chain_parent = robot; // Branch into 4 limbs
                } else {
                    chain_parent = link;
                }
            }
        }
        const auto t_build1 = Clock::now();

        const auto t_cold0 = Clock::now();
        const auto r2_joints = tree->GetNodesByType("Joint3D", robots[2]);
        const auto t_cold1 = Clock::now();
        ASSERT_EQ(r2_joints.size(), 29u);

        const auto t_warm_type0 = Clock::now();
        std::size_t type_sink = 0;
        for (int iter = 0; iter < 500; ++iter) {
            type_sink += tree->GetNodesByType<Joint3D>(robots[2]).size();
        }
        const auto t_warm_type1 = Clock::now();
        EXPECT_EQ(type_sink, 29u * 500u);

        const auto t_warm_grp0 = Clock::now();
        std::size_t grp_sink = 0;
        for (int iter = 0; iter < 500; ++iter) {
            grp_sink += tree->GetNodesInGroup("foot_sensors", robots[2]).size();
        }
        const auto t_warm_grp1 = Clock::now();
        EXPECT_EQ(grp_sink, 4u * 500u);

        // MoveChild invalidates order; verify post-MoveChild cold query latency.
        world->MoveChild(robots[3], 0);
        const auto t_post_move0 = Clock::now();
        const auto all_robots = tree->GetNodesByType<Robot3D>(world);
        const auto t_post_move1 = Clock::now();
        ASSERT_EQ(all_robots.size(), 4u);
        EXPECT_EQ(all_robots.front(), robots[3]);

        tree->Finalize();
        Object::Delete(tree);

        std::cout << "[P3-2a Bench][4xG1 Robot] build=" << to_us(t_build1 - t_build0) / 1000.0
                  << " ms, cold_scoped_joint=" << to_us(t_cold1 - t_cold0)
                  << " us, warm_scoped_joint=" << to_us(t_warm_type1 - t_warm_type0) / 500.0
                  << " us, warm_scoped_group=" << to_us(t_warm_grp1 - t_warm_grp0) / 500.0
                  << " us, post_move_cold=" << to_us(t_post_move1 - t_post_move0) << " us\n";
    }
}

} // namespace gobot
