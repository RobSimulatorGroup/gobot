/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Zikun Yu, 23-1-20
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <gobot/scene/node.hpp>
#include <gobot/scene/window.hpp>
#include <gobot/rendering/render_server.hpp>

namespace gobot {

class NotificationRecorderNode : public Node {
    GOBCLASS(NotificationRecorderNode, Node)

public:
    explicit NotificationRecorderNode(std::vector<NotificationType>* notifications)
        : notifications_(notifications) {}

    void NotificationCallBack(NotificationType notification) {
        if (notification == NotificationType::PhysicsProcess ||
            notification == NotificationType::Process) {
            notifications_->push_back(notification);
        }
    }

private:
    std::vector<NotificationType>* notifications_{nullptr};
};

} // namespace gobot

class TestNode : public testing::Test {
protected:
    void SetUp() override {
        render_server = std::make_unique<gobot::RenderServer>();

        tree = gobot::SceneTree::New<gobot::SceneTree>(false);
        tree->Initialize();
        node = gobot::Node::New<gobot::Node>();
    }

    void TearDown() override {
        tree->Finalize();
        gobot::SceneTree::Delete(tree);
    }

    gobot::SceneTree *tree{};
    gobot::Node *node{};
    std::unique_ptr<gobot::RenderServer> render_server;
};

// TODO: ValidateNodeName
// TODO: ValidateChildName

TEST_F(TestNode, add_child) {
    ASSERT_EQ(gobot::SceneTree::GetInstance()->GetRoot()->GetChildCount(), 0);
    ASSERT_EQ(gobot::SceneTree::GetInstance()->GetNodeCount(), 1);

    // Check initial node setup
    ASSERT_TRUE(node->GetName().empty());
    ASSERT_FALSE(node->IsInsideTree());
    ASSERT_EQ(node->GetParent(), nullptr);
LOG_OFF;
    ASSERT_TRUE(node->GetPath().IsEmpty());
LOG_ON;
    ASSERT_EQ(node->GetChildCount(), 0);

    gobot::SceneTree::GetInstance()->GetRoot()->AddChild(node);

    ASSERT_EQ(gobot::SceneTree::GetInstance()->GetRoot()->GetChildCount(), 1);
    ASSERT_EQ(gobot::SceneTree::GetInstance()->GetNodeCount(), 2);

    ASSERT_TRUE(!node->GetName().empty());
    ASSERT_TRUE(node->IsInsideTree());
    ASSERT_EQ(gobot::SceneTree::GetInstance()->GetRoot(), node->GetParent());
    ASSERT_FALSE(node->GetPath().IsEmpty());
    ASSERT_EQ(node->GetChildCount(), 0);

    gobot::Node *child = gobot::SceneTree::GetInstance()->GetRoot()->GetChild(0);
    ASSERT_EQ(child, node);
}

TEST_F(TestNode, get_node_by_path) {
    gobot::SceneTree::GetInstance()->GetRoot()->AddChild(node);

    gobot::Node *child_by_path = gobot::SceneTree::GetInstance()->GetRoot()->GetNodeOrNull(node->GetPath());
    ASSERT_EQ(child_by_path, node);

    child_by_path = gobot::SceneTree::GetInstance()->GetRoot()->GetNodeOrNull(gobot::NodePath("Node"));
    ASSERT_EQ(child_by_path, nullptr);

    child_by_path = gobot::SceneTree::GetInstance()->GetRoot()->GetNodeOrNull(gobot::NodePath("/root/Node"));
    ASSERT_EQ(child_by_path, nullptr);

    node->SetName("Node");

    child_by_path = gobot::SceneTree::GetInstance()->GetRoot()->GetNodeOrNull(node->GetPath());
    ASSERT_EQ(child_by_path, node);

    child_by_path = gobot::SceneTree::GetInstance()->GetRoot()->GetNodeOrNull(gobot::NodePath("Node"));
    ASSERT_EQ(child_by_path, node);

    child_by_path = gobot::SceneTree::GetInstance()->GetRoot()->GetNodeOrNull(gobot::NodePath("/root/Node"));
    ASSERT_EQ(child_by_path, node);

    bool has_node = gobot::SceneTree::GetInstance()->GetRoot()->HasNode(gobot::NodePath("/root/Node"));
    ASSERT_TRUE(has_node);

    child_by_path = gobot::SceneTree::GetInstance()->GetRoot()->GetNode(gobot::NodePath("/root/Node"));
    ASSERT_EQ(child_by_path, node);

    ASSERT_EQ(gobot::SceneTree::GetInstance()->GetRoot(),
              child_by_path->FindCommonParentWith(gobot::SceneTree::GetInstance()->GetRoot()));

    gobot::NodePath path_to_root = child_by_path->GetPathTo(gobot::SceneTree::GetInstance()->GetRoot());
    ASSERT_EQ(path_to_root, gobot::NodePath("../"));
}

TEST_F(TestNode, remove_node) {
    gobot::SceneTree::GetInstance()->GetRoot()->AddChild(node);

    gobot::SceneTree::GetInstance()->GetRoot()->RemoveChild(node);
    ASSERT_EQ(gobot::SceneTree::GetInstance()->GetRoot()->GetChildCount(), 0);
    ASSERT_EQ(gobot::SceneTree::GetInstance()->GetNodeCount(), 1);

    ASSERT_FALSE(node->IsInsideTree());
    ASSERT_EQ(node->GetParent(), nullptr);
LOG_OFF;
    ASSERT_TRUE(node->GetPath().IsEmpty());
LOG_ON;
}

TEST(TestNodeLifecycle, delete_root_recursively_deletes_children) {
    auto* root = gobot::Node::New<gobot::Node>();
    auto* child = gobot::Node::New<gobot::Node>();
    auto* grandchild = gobot::Node::New<gobot::Node>();

    root->AddChild(child);
    child->AddChild(grandchild);

    const gobot::ObjectID root_id = root->GetInstanceId();
    const gobot::ObjectID child_id = child->GetInstanceId();
    const gobot::ObjectID grandchild_id = grandchild->GetInstanceId();

    gobot::Node::Delete(root);

    EXPECT_EQ(gobot::ObjectDB::GetInstance(root_id), nullptr);
    EXPECT_EQ(gobot::ObjectDB::GetInstance(child_id), nullptr);
    EXPECT_EQ(gobot::ObjectDB::GetInstance(grandchild_id), nullptr);
}

TEST_F(TestNode, reparent_node) {
    gobot::SceneTree::GetInstance()->GetRoot()->AddChild(node);
    node->Reparent(gobot::SceneTree::GetInstance()->GetRoot());

    gobot::Node *child = gobot::SceneTree::GetInstance()->GetRoot()->GetChild(0);
    ASSERT_EQ(child, node);
    ASSERT_TRUE(node->IsInsideTree());
}

TEST_F(TestNode, physics_process_notification_runs_separately_from_process_notification) {
    std::vector<gobot::NotificationType> notifications;
    auto* recorder = gobot::Node::New<gobot::NotificationRecorderNode>(&notifications);
    gobot::SceneTree::GetInstance()->GetRoot()->AddChild(recorder);

    tree->PhysicsProcess(0.01);
    ASSERT_EQ(notifications.size(), 1);
    EXPECT_EQ(notifications[0], gobot::NotificationType::PhysicsProcess);

    tree->Process(0.02);
    ASSERT_EQ(notifications.size(), 2);
    EXPECT_EQ(notifications[1], gobot::NotificationType::Process);
}

TEST_F(TestNode, get_node_resolves_dot_and_dotdot_and_rejects_missing_intermediate_and_wrong_root) {
    auto* parent = gobot::Node::New<gobot::Node>();
    parent->SetName("Parent");
    auto* first = gobot::Node::New<gobot::Node>();
    first->SetName("First");
    auto* sibling = gobot::Node::New<gobot::Node>();
    sibling->SetName("Sibling");

    gobot::SceneTree::GetInstance()->GetRoot()->AddChild(parent);
    parent->AddChild(first);
    parent->AddChild(sibling);

    EXPECT_EQ(first->GetNodeOrNull(gobot::NodePath(".")), first);
    EXPECT_EQ(first->GetNodeOrNull(gobot::NodePath("..")), parent);
    EXPECT_EQ(first->GetNodeOrNull(gobot::NodePath("../Sibling")), sibling);
    EXPECT_EQ(first->GetNodeOrNull(first->GetPathTo(sibling)), sibling);
    EXPECT_EQ(first->GetNodeOrNull(gobot::NodePath("Missing/../Sibling")), nullptr);
    EXPECT_EQ(first->GetNodeOrNull(gobot::NodePath("../Missing/../Sibling")), nullptr);
    EXPECT_EQ(first->GetNodeOrNull(gobot::NodePath("/WrongRoot/Parent/First")), nullptr);
    EXPECT_EQ(first->GetNodeOrNull(gobot::NodePath("/root/Parent/First")), first);
}

TEST_F(TestNode, add_child_and_reparent_reject_already_parented_and_cycles) {
    auto* parent_a = gobot::Node::New<gobot::Node>();
    parent_a->SetName("ParentA");
    auto* parent_b = gobot::Node::New<gobot::Node>();
    parent_b->SetName("ParentB");
    auto* child = gobot::Node::New<gobot::Node>();
    child->SetName("Child");
    auto* grandchild = gobot::Node::New<gobot::Node>();
    grandchild->SetName("Grandchild");

    gobot::SceneTree::GetInstance()->GetRoot()->AddChild(parent_a);
    gobot::SceneTree::GetInstance()->GetRoot()->AddChild(parent_b);
    parent_a->AddChild(child);
    child->AddChild(grandchild);

    LOG_OFF;
    // Already-parented node must not be stolen by AddChild.
    parent_b->AddChild(child);
    EXPECT_EQ(child->GetParent(), parent_a);
    EXPECT_EQ(parent_b->GetChildCount(), 0);

    // Ancestor cycle via AddChild or Reparent must be rejected.
    grandchild->AddChild(parent_a);
    EXPECT_EQ(parent_a->GetParent(), gobot::SceneTree::GetInstance()->GetRoot());

    parent_a->Reparent(parent_a);
    EXPECT_EQ(parent_a->GetParent(), gobot::SceneTree::GetInstance()->GetRoot());

    parent_a->Reparent(grandchild);
    EXPECT_EQ(parent_a->GetParent(), gobot::SceneTree::GetInstance()->GetRoot());
    EXPECT_EQ(grandchild->GetChildCount(), 0);
    LOG_ON;
}
