/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Zikun Yu, 23-2-13
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <gobot/scene/node_3d.hpp>
#include <gobot/scene/window.hpp>
#include <gobot/rendering/render_server.hpp>

class TestNode3D : public testing::Test {
protected:
    void SetUp() override {
        render_server = std::make_unique<gobot::RenderServer>();

        tree = gobot::SceneTree::New<gobot::SceneTree>(false);
        tree->Initialize();
        node1 = gobot::Node3D::New<gobot::Node3D>();
        node1_1 = gobot::Node3D::New<gobot::Node3D>();
    }

    void TearDown() override {
        tree->Finalize();
        gobot::SceneTree::Delete(tree);
    }

    gobot::SceneTree *tree{};
    gobot::Node3D *node1{};
    gobot::Node3D *node1_1{};
    std::unique_ptr<gobot::RenderServer> render_server;
};

TEST_F(TestNode3D, simple_operations) {
    using namespace gobot;

    SceneTree::GetInstance()->GetRoot()->AddChild(node1);

    Vector3 p = {1.0, 1.0, 1.0};
    node1->SetPosition(p);
    ASSERT_EQ(node1->GetPosition(), p);

    node1->SetRotationEditMode(Node3D::RotationEditMode::Euler);
    ASSERT_EQ(node1->GetRotationEditMode(), Node3D::RotationEditMode::Euler);

    node1->SetEulerOrder(EulerOrder::SZYX);
    ASSERT_EQ(node1->GetEulerOrder(), EulerOrder::SZYX);

    auto euler_radian = EulerAngle{Math_PI * 0.25, -Math_PI * 0.15, Math_PI * 0.1};
    node1->SetEuler(euler_radian);
    ASSERT_FLOAT_EQ(node1->GetEuler().x(), Math_PI * 0.25);
    ASSERT_FLOAT_EQ(node1->GetEuler().y(), -Math_PI * 0.15);
    ASSERT_FLOAT_EQ(node1->GetEuler().z(), Math_PI * 0.1);

    auto euler_degree = EulerAngle{30.0, 60.0, 90.0};
    node1->SetEulerDegree(euler_degree);
    ASSERT_FLOAT_EQ(node1->GetEulerDegree().x(), 30.0);
    ASSERT_FLOAT_EQ(node1->GetEulerDegree().y(), 60.0);
    ASSERT_FLOAT_EQ(node1->GetEulerDegree().z(), 90.0);

    auto scale = Vector3{1.0, 2.0, 3.0};
    node1->SetScale(scale);
    ASSERT_FLOAT_EQ(node1->GetScale().x(), 1.0);
    ASSERT_FLOAT_EQ(node1->GetScale().y(), 2.0);
    ASSERT_FLOAT_EQ(node1->GetScale().z(), 3.0);

    node1->SetTransform(Affine3::Identity());
    ASSERT_TRUE(node1->GetTransform().isApprox(Affine3::Identity(), CMP_EPSILON));

    node1->SetQuaternion(Quaternion::Identity());
    ASSERT_TRUE(node1->GetQuaternion().isApprox(Quaternion::Identity(), CMP_EPSILON));

    node1->SetGlobalTransform(Affine3::Identity());
    node1->GetGlobalTransform();
    ASSERT_TRUE(node1->GetGlobalTransform().isApprox(Affine3::Identity(), CMP_EPSILON));

    ASSERT_EQ(SceneTree::GetInstance()->GetRoot()->GetChild(0), node1);

    node1->SetGlobalPosition(p * 2);
    ASSERT_TRUE(node1->GetGlobalPosition().isApprox(p * 2, CMP_EPSILON));
}

TEST_F(TestNode3D, complex_operations) {
    using namespace gobot;

    SceneTree::GetInstance()->GetRoot()->AddChild(node1);
    node1->SetName("base");

    node1->SetTransform(Affine3::Identity());

    ASSERT_TRUE(node1->GetTransform().isApprox(Affine3::Identity(), CMP_EPSILON));
    ASSERT_TRUE(node1->GetGlobalTransform().isApprox(Affine3::Identity(), CMP_EPSILON));

    auto euler1 = EulerAngle{0.0, 0.0, Math_PI * 0.25};
    node1->SetEuler(euler1);
    auto position1 = Vector3{1.0, 1.0, 1.0};
    node1->SetPosition(position1);

    Affine3 test{Affine3::Identity()};
    test.SetEulerAngle(euler1, node1->GetEulerOrder());
    test.translation() = position1;
    ASSERT_TRUE(node1->GetTransform().isApprox(test, CMP_EPSILON));
    ASSERT_TRUE(node1->GetGlobalTransform().isApprox(test, CMP_EPSILON));

    node1->AddChild(node1_1);
    node1_1->SetName("link");

    node1->RotateZ(Math_PI * 0.25);

    // link should rotate with base transform
    Affine3 m{Affine3::Identity()};
    m.linear() = AngleAxis(Math_PI * 0.5, Vector3::UnitZ()).toRotationMatrix();
    m.translation() = position1;
    ASSERT_TRUE(node1_1->GetTransform().isApprox(Affine3::Identity(), CMP_EPSILON));
    ASSERT_TRUE(node1_1->GetGlobalTransform().isApprox(m, CMP_EPSILON));
}

TEST_F(TestNode3D, child_global_transform_follows_parent_local_transform) {
    using namespace gobot;

    SceneTree::GetInstance()->GetRoot()->AddChild(node1);
    node1->SetName("parent");

    node1_1->SetName("child");
    node1->AddChild(node1_1);

    node1->SetPosition({10.0f, 0.0f, 0.0f});
    node1_1->SetPosition({1.0f, 2.0f, 3.0f});
    ASSERT_TRUE(node1_1->GetGlobalPosition().isApprox(Vector3(11.0f, 2.0f, 3.0f), CMP_EPSILON));

    node1->SetPosition({20.0f, 5.0f, -1.0f});
    ASSERT_TRUE(node1_1->GetPosition().isApprox(Vector3(1.0f, 2.0f, 3.0f), CMP_EPSILON));
    ASSERT_TRUE(node1_1->GetGlobalPosition().isApprox(Vector3(21.0f, 7.0f, 2.0f), CMP_EPSILON));
}

TEST_F(TestNode3D, child_visibility_in_tree_follows_parent_without_changing_local_visibility) {
    using namespace gobot;

    SceneTree::GetInstance()->GetRoot()->AddChild(node1);
    node1->SetName("parent");
    node1_1->SetName("child");
    node1->AddChild(node1_1);

    EXPECT_TRUE(node1->IsVisible());
    EXPECT_TRUE(node1_1->IsVisible());
    EXPECT_TRUE(node1->IsVisibleInTree());
    EXPECT_TRUE(node1_1->IsVisibleInTree());

    node1->SetVisible(false);
    EXPECT_FALSE(node1->IsVisible());
    EXPECT_TRUE(node1_1->IsVisible());
    EXPECT_FALSE(node1->IsVisibleInTree());
    EXPECT_FALSE(node1_1->IsVisibleInTree());

    node1->SetVisible(true);
    EXPECT_TRUE(node1_1->IsVisible());
    EXPECT_TRUE(node1_1->IsVisibleInTree());

    node1_1->SetVisible(false);
    EXPECT_TRUE(node1->IsVisibleInTree());
    EXPECT_FALSE(node1_1->IsVisible());
    EXPECT_FALSE(node1_1->IsVisibleInTree());
}

TEST_F(TestNode3D, to_global_to_local_and_translate_respect_parent_transform) {
    using namespace gobot;

    SceneTree::GetInstance()->GetRoot()->AddChild(node1);
    node1->SetName("Parent");
    node1_1->SetName("Child");
    node1->AddChild(node1_1);

    node1->SetPosition({10.0f, 0.0f, 0.0f});
    node1_1->SetPosition({1.0f, 0.0f, 0.0f});

    EXPECT_TRUE(node1_1->ToGlobal(Vector3::Zero()).isApprox(Vector3(11.0f, 0.0f, 0.0f), CMP_EPSILON));
    EXPECT_TRUE(node1_1->ToLocal(Vector3(11.0f, 0.0f, 0.0f)).isApprox(Vector3::Zero(), CMP_EPSILON));
    EXPECT_TRUE(node1_1->ToGlobal(Vector3(2.0f, 3.0f, 4.0f)).isApprox(Vector3(13.0f, 3.0f, 4.0f), CMP_EPSILON));
    EXPECT_TRUE(node1_1->ToLocal(Vector3(13.0f, 3.0f, 4.0f)).isApprox(Vector3(2.0f, 3.0f, 4.0f), CMP_EPSILON));

    node1_1->Translate({1.0f, 0.0f, 0.0f});
    EXPECT_TRUE(node1_1->GetPosition().isApprox(Vector3(2.0f, 0.0f, 0.0f), CMP_EPSILON));
    EXPECT_TRUE(node1_1->GetGlobalPosition().isApprox(Vector3(12.0f, 0.0f, 0.0f), CMP_EPSILON));
}

TEST_F(TestNode3D, incremental_translate_and_scale_on_rotated_scaled_child_keep_axes_and_origin) {
    using namespace gobot;

    SceneTree::GetInstance()->GetRoot()->AddChild(node1);
    node1->SetName("Parent");
    node1_1->SetName("Child");
    node1->AddChild(node1_1);

    node1->SetPosition({10.0f, 20.0f, 0.0f});
    node1_1->SetPosition({1.0f, 0.0f, 0.0f});
    // Rotate child +90 deg around Z so child's local +X maps to parent +Y, and apply non-uniform scale (2, 3, 1).
    node1_1->SetEuler(EulerAngle{0.0f, 0.0f, static_cast<RealType>(Math_PI * 0.5)});
    node1_1->SetScale({2.0f, 3.0f, 1.0f});

    // Translate moves along child's own local +X (rotated to parent +Y, scaled by 2): delta = (0, 2, 0).
    node1_1->Translate({1.0f, 0.0f, 0.0f});
    EXPECT_TRUE(node1_1->GetPosition().isApprox(Vector3(1.0f, 2.0f, 0.0f), CMP_EPSILON));
    EXPECT_TRUE(node1_1->GetGlobalPosition().isApprox(Vector3(11.0f, 22.0f, 0.0f), CMP_EPSILON));

    // TranslateLocal moves in parent-local axes directly: delta = (1, 0, 0).
    node1_1->TranslateLocal({1.0f, 0.0f, 0.0f});
    EXPECT_TRUE(node1_1->GetPosition().isApprox(Vector3(2.0f, 2.0f, 0.0f), CMP_EPSILON));
    EXPECT_TRUE(node1_1->GetGlobalPosition().isApprox(Vector3(12.0f, 22.0f, 0.0f), CMP_EPSILON));

    // Scale and ScaleLocal must not shift the child's local origin.
    const Vector3 origin_before_scale = node1_1->GetPosition();
    node1_1->Scale({2.0f, 1.0f, 1.0f});
    EXPECT_TRUE(node1_1->GetPosition().isApprox(origin_before_scale, CMP_EPSILON));
    EXPECT_TRUE(node1_1->GetGlobalPosition().isApprox(Vector3(12.0f, 22.0f, 0.0f), CMP_EPSILON));

    node1_1->ScaleLocal({1.0f, 2.0f, 1.0f});
    EXPECT_TRUE(node1_1->GetPosition().isApprox(origin_before_scale, CMP_EPSILON));
    EXPECT_TRUE(node1_1->GetGlobalPosition().isApprox(Vector3(12.0f, 22.0f, 0.0f), CMP_EPSILON));
}

TEST_F(TestNode3D, get_relative_transform_returns_identity_for_self_and_non_ancestor_from_grandchild) {
    using namespace gobot;

    auto* grandchild = Node3D::New<Node3D>();
    auto* unrelated = Node3D::New<Node3D>();
    SceneTree::GetInstance()->GetRoot()->AddChild(node1);
    SceneTree::GetInstance()->GetRoot()->AddChild(unrelated);
    node1->SetName("Parent");
    node1_1->SetName("Child");
    grandchild->SetName("Grandchild");
    unrelated->SetName("Unrelated");
    node1->AddChild(node1_1);
    node1_1->AddChild(grandchild);

    node1->SetPosition({10.0f, 0.0f, 0.0f});
    node1_1->SetPosition({0.0f, 5.0f, 0.0f});
    grandchild->SetPosition({0.0f, 0.0f, 2.0f});
    unrelated->SetPosition({99.0f, 0.0f, 0.0f});

    EXPECT_TRUE(grandchild->GetRelativeTransform(grandchild).isApprox(Affine3::Identity(), CMP_EPSILON));
    EXPECT_TRUE(grandchild->GetRelativeTransform(node1_1).translation().isApprox(Vector3(0.0f, 0.0f, 2.0f), CMP_EPSILON));
    EXPECT_TRUE(grandchild->GetRelativeTransform(node1).translation().isApprox(Vector3(0.0f, 5.0f, 2.0f), CMP_EPSILON));
    EXPECT_TRUE(grandchild->GetRelativeTransform(SceneTree::GetInstance()->GetRoot()).translation().isApprox(
            Vector3(10.0f, 5.0f, 2.0f), CMP_EPSILON));

    LOG_OFF;
    EXPECT_TRUE(grandchild->GetRelativeTransform(unrelated).isApprox(Affine3::Identity(), CMP_EPSILON));
    LOG_ON;
}

TEST_F(TestNode3D, relative_transform_matches_world_frames_across_plain_node) {
    using namespace gobot;
    auto* group = Object::New<Node>();
    node1->AddChild(group);
    group->AddChild(node1_1);
    node1->SetPosition({10, 0, 0});
    node1_1->SetPosition({1, 0, 0});
    // The plain parent starts a new transform chain, including before scene entry.
    EXPECT_TRUE(node1_1->GetRelativeTransform(node1).translation().isApprox(Vector3(-9, 0, 0)));
    tree->GetRoot()->AddChild(node1);
    EXPECT_TRUE(node1_1->GetGlobalPosition().isApprox(Vector3(1, 0, 0)));
    EXPECT_TRUE(node1_1->GetRelativeTransform(node1).isApprox(
            node1->GetGlobalTransform().inverse() * node1_1->GetGlobalTransform(), CMP_EPSILON));
    EXPECT_TRUE(node1_1->GetRelativeTransform(group).isApprox(node1_1->GetGlobalTransform(), CMP_EPSILON));
}
