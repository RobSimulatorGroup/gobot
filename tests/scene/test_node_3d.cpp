/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Zikun Yu, 23-2-13
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>
#include <magic_enum.hpp>

#include <cmath>
#include <functional>
#include <limits>
#include <type_traits>
#include <vector>

#include <gobot/scene/node_3d.hpp>
#include <gobot/scene/resources/packed_scene.hpp>
#include <gobot/scene/scene_tree.hpp>
#include <gobot/rendering/render_server.hpp>

namespace gobot {

class LocalTransformObserverNode3D : public Node3D {
    GOBCLASS(LocalTransformObserverNode3D, Node3D)

public:
    struct Snapshot {
        EulerAngle euler_deg;
        EulerAngle euler_rad;
        Vector3 position;
        Vector3 scale;
        Affine3 local_transform;
        Affine3 global_transform;
        bool inside_tree{false};
    };

    void NotificationCallBack(NotificationType notification) {
        if (notification != NotificationType::LocalTransformChanged) {
            return;
        }
        Snapshot snap;
        snap.euler_deg = GetEulerDegree();
        snap.euler_rad = GetEuler();
        snap.position = GetPosition();
        snap.scale = GetScale();
        snap.local_transform = GetTransform();
        snap.inside_tree = IsInsideTree();
        if (snap.inside_tree) {
            snap.global_transform = GetGlobalTransform();
        }
        snapshots.push_back(snap);

        if (reentrant_action && !in_reentrant_action_) {
            in_reentrant_action_ = true;
            auto action = std::move(reentrant_action);
            action(*this);
            in_reentrant_action_ = false;
        }
    }

    std::vector<Snapshot> snapshots;
    std::function<void(LocalTransformObserverNode3D&)> reentrant_action;

private:
    bool in_reentrant_action_{false};
};

} // namespace gobot

class TestNode3D : public testing::Test {
protected:
    void SetUp() override {
        render_server = std::make_unique<gobot::RenderServer>();

        tree = gobot::SceneTree::New<gobot::SceneTree>();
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

    tree->GetRoot()->AddChild(node1);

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

    ASSERT_EQ(tree->GetRoot()->GetChild(0), node1);

    node1->SetGlobalPosition(p * 2);
    ASSERT_TRUE(node1->GetGlobalPosition().isApprox(p * 2, CMP_EPSILON));
}

TEST_F(TestNode3D, complex_operations) {
    using namespace gobot;

    tree->GetRoot()->AddChild(node1);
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

    tree->GetRoot()->AddChild(node1);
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

    tree->GetRoot()->AddChild(node1);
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

    tree->GetRoot()->AddChild(node1);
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

    tree->GetRoot()->AddChild(node1);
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
    tree->GetRoot()->AddChild(node1);
    tree->GetRoot()->AddChild(unrelated);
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
    EXPECT_TRUE(grandchild->GetRelativeTransform(tree->GetRoot()).translation().isApprox(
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

TEST_F(TestNode3D, set_quaternion_keeps_euler_paired_with_signed_and_nonuniform_scale) {
    using namespace gobot;

    Affine3 rotated = Affine3::Identity();
    rotated.SetEulerAngle(
            EulerAngle{DEG_TO_RAD(30.0), DEG_TO_RAD(20.0), DEG_TO_RAD(10.0)},
            EulerOrder::SXYZ);
    const std::vector<Quaternion> rotations{
            Quaternion::Identity(),
            rotated.GetQuaternion()};
    const std::vector<Vector3> scales{
            {1.0f, 2.0f, -3.0f},
            {-2.0f, 3.0f, -4.0f},
            {-1.0f, -2.0f, -3.0f},
            {0.0f, 2.0f, 3.0f}};

    for (const Quaternion& quat : rotations) {
        for (const Vector3& scale : scales) {
            node1->SetPosition({1.5f, -2.5f, 0.75f});
            node1->SetScale(scale);
            node1->SetQuaternion(quat);

            const Affine3 live = node1->GetTransform();
            Affine3 expected = Affine3::Identity();
            expected.translation() = Vector3{1.5f, -2.5f, 0.75f};
            expected.SetQuaternionScaled(quat, scale);
            EXPECT_TRUE(live.matrix().isApprox(expected.matrix(), 1.0e-5));
            EXPECT_TRUE(node1->GetScale().isApprox(scale, 1.0e-5));

            Affine3 rebuilt = Affine3::Identity();
            rebuilt.translation() = node1->GetPosition();
            rebuilt.SetEulerAngleScaled(node1->GetEuler(), node1->GetScale(), node1->GetEulerOrder());
            EXPECT_TRUE(rebuilt.matrix().isApprox(live.matrix(), 1.0e-5));

            // Re-applying cached scale forces UpdateLocalTransform() and must not flip any axis.
            node1->SetScale(node1->GetScale());
            EXPECT_TRUE(node1->GetTransform().matrix().isApprox(live.matrix(), 1.0e-5));

            // Reading back the quaternion and writing it back must preserve the full local matrix and signed scale.
            const Quaternion read_quat = node1->GetQuaternion();
            EXPECT_TRUE(read_quat.toRotationMatrix().isApprox(quat.normalized().toRotationMatrix(), 1.0e-5));
            node1->SetQuaternion(read_quat);
            EXPECT_TRUE(node1->GetTransform().matrix().isApprox(live.matrix(), 1.0e-5));
            EXPECT_TRUE(node1->GetScale().isApprox(scale, 1.0e-5));
        }
    }

    // Dirty euler/scale from a mirrored SetTransform followed by SetQuaternion must stay self-consistent too.
    Affine3 mirrored = Affine3::Identity();
    mirrored.linear() = Vector3{1.0f, 2.0f, -3.0f}.asDiagonal();
    node1->SetTransform(mirrored);
    node1->SetQuaternion(Quaternion::Identity());
    const Affine3 after_dirty_quat = node1->GetTransform();
    Affine3 rebuilt_after_dirty = Affine3::Identity();
    rebuilt_after_dirty.SetEulerAngleScaled(node1->GetEuler(), node1->GetScale(), node1->GetEulerOrder());
    EXPECT_TRUE(rebuilt_after_dirty.matrix().isApprox(after_dirty_quat.matrix(), 1.0e-5));
}

TEST_F(TestNode3D, get_quaternion_read_then_write_preserves_full_matrix_for_mirrored_and_scaled_nodes) {
    using namespace gobot;

    const std::vector<Vector3> scales{
            {1.0f, 1.0f, -1.0f},
            {1.0f, 2.0f, -3.0f},
            {-2.0f, 3.0f, -4.0f},
            {-1.0f, -2.0f, -3.0f},
            {0.0f, 2.0f, 3.0f},
            {0.0f, 0.0f, 0.0f}};
    const std::vector<EulerAngle> euler_degrees_cases{
            {0.0f, 0.0f, 0.0f},
            {30.0f, 20.0f, 10.0f},
            {15.0f, 90.0f, -25.0f},
            {-135.0f, 45.0f, 160.0f}};
    const std::vector<EulerOrder> euler_orders{
            EulerOrder::SXYZ,
            EulerOrder::RXYZ,
            EulerOrder::SZYX};

    for (const EulerOrder order : euler_orders) {
        node1->SetEulerOrder(order);
        for (const EulerAngle& euler_deg : euler_degrees_cases) {
            Affine3 pure_rotation = Affine3::Identity();
            pure_rotation.SetEulerAngle(
                    EulerAngle{DEG_TO_RAD(euler_deg.x()), DEG_TO_RAD(euler_deg.y()), DEG_TO_RAD(euler_deg.z())},
                    order);
            const Quaternion expected_quat = pure_rotation.GetQuaternion();

            for (const Vector3& scale : scales) {
                // Path 1: SetScale + SetQuaternion -> GetQuaternion -> SetQuaternion
                node1->SetPosition({-0.5f, 1.25f, 3.0f});
                node1->SetScale(scale);
                node1->SetQuaternion(expected_quat);
                const Affine3 before_quat_path = node1->GetTransform();
                const Quaternion read_quat = node1->GetQuaternion();
                EXPECT_TRUE(read_quat.toRotationMatrix().isApprox(pure_rotation.linear(), 1.0e-5));
                node1->SetQuaternion(read_quat);
                EXPECT_TRUE(node1->GetTransform().matrix().isApprox(before_quat_path.matrix(), 1.0e-5));
                EXPECT_TRUE(node1->GetScale().isApprox(scale, 1.0e-5));

                // Path 2: SetScale + SetEulerDegree (dirty local transform) -> GetQuaternion -> SetQuaternion
                node1->SetScale(scale);
                node1->SetEulerDegree(euler_deg);
                const Quaternion read_from_euler = node1->GetQuaternion();
                const Affine3 before_euler_path = node1->GetTransform();
                EXPECT_TRUE(read_from_euler.toRotationMatrix().isApprox(pure_rotation.linear(), 1.0e-5));
                node1->SetQuaternion(read_from_euler);
                EXPECT_TRUE(node1->GetTransform().matrix().isApprox(before_euler_path.matrix(), 1.0e-5));
                EXPECT_TRUE(node1->GetScale().isApprox(scale, 1.0e-5));
            }
        }
    }

    // Path 3: Dirty euler/scale from SetTransform(mirrored) -> GetQuaternion -> SetQuaternion
    node1->SetEulerOrder(EulerOrder::SXYZ);
    Affine3 mirrored = Affine3::Identity();
    mirrored.translation() = Vector3{2.0f, -1.0f, 0.5f};
    mirrored.SetEulerAngleScaled(
            EulerAngle{DEG_TO_RAD(30.0), DEG_TO_RAD(20.0), DEG_TO_RAD(10.0)},
            Vector3{1.0f, 2.0f, -3.0f},
            EulerOrder::SXYZ);
    node1->SetTransform(mirrored);
    const Quaternion mirrored_read = node1->GetQuaternion();
    node1->SetQuaternion(mirrored_read);
    EXPECT_TRUE(node1->GetTransform().matrix().isApprox(mirrored.matrix(), 1.0e-5));
}

TEST_F(TestNode3D, set_transform_then_set_euler_order_keeps_euler_and_quaternion_consistent) {
    using namespace gobot;

    const EulerAngle authored_angles{DEG_TO_RAD(30.0), DEG_TO_RAD(20.0), DEG_TO_RAD(10.0)};
    const std::vector<Vector3> scales{
            {1.0f, 1.0f, 1.0f},
            {1.0f, 2.0f, 3.0f},
            {1.0f, 2.0f, -3.0f}};
    for (const Vector3& scale : scales) {
        for (const EulerOrder target_order : magic_enum::enum_values<EulerOrder>()) {
            SCOPED_TRACE(magic_enum::enum_name(target_order));
            node1->SetEulerOrder(EulerOrder::SXYZ);
            Affine3 authored = Affine3::Identity();
            authored.translation() = Vector3{0.25f, -0.5f, 1.5f};
            authored.SetEulerAngleScaled(authored_angles, scale, EulerOrder::SXYZ);

            node1->SetTransform(authored);
            node1->SetEulerOrder(target_order);

            const Affine3 before = node1->GetTransform();
            EXPECT_TRUE(before.matrix().isApprox(authored.matrix(), 1.0e-5));
            EXPECT_EQ(node1->GetEulerOrder(), target_order);

            Affine3 rebuilt = Affine3::Identity();
            rebuilt.translation() = node1->GetPosition();
            rebuilt.SetEulerAngleScaled(node1->GetEuler(), node1->GetScale(), node1->GetEulerOrder());
            EXPECT_TRUE(rebuilt.matrix().isApprox(before.matrix(), 1.0e-5));

            const Quaternion read_quat = node1->GetQuaternion();
            if (scale.isApprox(Vector3::Ones(), 1.0e-5)) {
                EXPECT_TRUE(read_quat.toRotationMatrix().isApprox(before.linear(), 1.0e-5));
            }
            node1->SetQuaternion(read_quat);
            EXPECT_TRUE(node1->GetTransform().matrix().isApprox(before.matrix(), 1.0e-5));
        }
    }

    // Dirty local transform path: SetScale + SetEulerDegree -> SetEulerOrder -> GetQuaternion -> SetQuaternion
    node1->SetEulerOrder(EulerOrder::SXYZ);
    node1->SetPosition({1.0f, 2.0f, 3.0f});
    node1->SetScale({1.0f, 2.0f, -3.0f});
    node1->SetEulerDegree({30.0f, 20.0f, 10.0f});
    node1->SetEulerOrder(EulerOrder::RXYZ);
    const Affine3 before_dirty_local = node1->GetTransform();
    const Quaternion read_dirty_local = node1->GetQuaternion();
    node1->SetQuaternion(read_dirty_local);
    EXPECT_TRUE(node1->GetTransform().matrix().isApprox(before_dirty_local.matrix(), 1.0e-5));
    EXPECT_TRUE(node1->GetScale().isApprox(Vector3{1.0f, 2.0f, -3.0f}, 1.0e-5));
}

TEST_F(TestNode3D, set_euler_order_is_unaffected_by_prior_reads_and_preserves_signed_scale) {
    using namespace gobot;

    const std::vector<EulerAngle> authored_angles_cases{
            {DEG_TO_RAD(30.0), DEG_TO_RAD(20.0), DEG_TO_RAD(10.0)},
            {DEG_TO_RAD(15.0), DEG_TO_RAD(90.0), DEG_TO_RAD(-25.0)}};
    const std::vector<Vector3> scales{
            {1.0f, 1.0f, 1.0f},
            {1.0f, 2.0f, 3.0f},
            {1.0f, 2.0f, -3.0f}};
    const std::vector<EulerOrder> target_orders{
            EulerOrder::RXYZ,
            EulerOrder::SZYX,
            EulerOrder::RZYX};

    enum class PriorRead {
        Quaternion,
        Euler,
        Scale,
    };
    const std::vector<PriorRead> prior_reads{
            PriorRead::Quaternion,
            PriorRead::Euler,
            PriorRead::Scale};

    for (const EulerAngle& authored_angles : authored_angles_cases) {
        for (const Vector3& scale : scales) {
            Affine3 authored = Affine3::Identity();
            authored.translation() = Vector3{0.25f, -0.5f, 1.5f};
            authored.SetEulerAngleScaled(authored_angles, scale, EulerOrder::SXYZ);

            for (const EulerOrder target_order : target_orders) {
                for (const PriorRead prior_read : prior_reads) {
                    node1->SetEulerOrder(EulerOrder::SXYZ);
                    node1_1->SetEulerOrder(EulerOrder::SXYZ);
                    node1->SetTransform(authored);
                    node1_1->SetTransform(authored);

                    switch (prior_read) {
                        case PriorRead::Quaternion: {
                            const Quaternion q = node1_1->GetQuaternion();
                            if (scale.isApprox(Vector3::Ones(), 1.0e-5)) {
                                EXPECT_TRUE(q.toRotationMatrix().isApprox(authored.linear(), 1.0e-5));
                            }
                            break;
                        }
                        case PriorRead::Euler:
                            (void)node1_1->GetEuler();
                            break;
                        case PriorRead::Scale:
                            (void)node1_1->GetScale();
                            break;
                    }

                    node1->SetEulerOrder(target_order);
                    node1_1->SetEulerOrder(target_order);

                    const Affine3 control_tf = node1->GetTransform();
                    const Affine3 observed_tf = node1_1->GetTransform();
                    EXPECT_TRUE(control_tf.matrix().isApprox(authored.matrix(), 1.0e-5));
                    EXPECT_TRUE(observed_tf.matrix().isApprox(control_tf.matrix(), 1.0e-5));
                    EXPECT_TRUE(node1_1->GetScale().isApprox(node1->GetScale(), 1.0e-5));
                    EXPECT_TRUE(node1_1->GetQuaternion().toRotationMatrix().isApprox(
                            node1->GetQuaternion().toRotationMatrix(), 1.0e-5));

                    Affine3 rebuilt_observed = Affine3::Identity();
                    rebuilt_observed.translation() = node1_1->GetPosition();
                    rebuilt_observed.SetEulerAngleScaled(
                            node1_1->GetEuler(), node1_1->GetScale(), node1_1->GetEulerOrder());
                    EXPECT_TRUE(rebuilt_observed.matrix().isApprox(authored.matrix(), 1.0e-5));

                    node1_1->SetQuaternion(node1_1->GetQuaternion());
                    EXPECT_TRUE(node1_1->GetTransform().matrix().isApprox(authored.matrix(), 1.0e-5));
                }
            }
        }
    }

    // Reading GetTransform() before SetEulerOrder() must match leaving DIRTY_LOCAL_TRANSFORM set,
    // including signed and degenerate zero scales.
    const std::vector<Vector3> authored_scales{
            {1.0f, 1.0f, 1.0f},
            {1.0f, 2.0f, -3.0f},
            {0.0f, 2.0f, 3.0f}};
    for (const Vector3& scale : authored_scales) {
        node1->SetEulerOrder(EulerOrder::SXYZ);
        node1_1->SetEulerOrder(EulerOrder::SXYZ);
        node1->SetPosition({1.0f, -2.0f, 3.0f});
        node1_1->SetPosition({1.0f, -2.0f, 3.0f});
        node1->SetScale(scale);
        node1_1->SetScale(scale);
        node1->SetEulerDegree({30.0f, 20.0f, 10.0f});
        node1_1->SetEulerDegree({30.0f, 20.0f, 10.0f});

        // Clear DIRTY_LOCAL_TRANSFORM on observed node only.
        const Affine3 synced_before = node1_1->GetTransform();

        node1->SetEulerOrder(EulerOrder::RXYZ);
        node1_1->SetEulerOrder(EulerOrder::RXYZ);

        EXPECT_TRUE(node1->GetTransform().matrix().isApprox(synced_before.matrix(), 1.0e-5));
        EXPECT_TRUE(node1_1->GetTransform().matrix().isApprox(synced_before.matrix(), 1.0e-5));
        EXPECT_TRUE(node1->GetScale().isApprox(scale, 1.0e-5));
        EXPECT_TRUE(node1_1->GetScale().isApprox(scale, 1.0e-5));
        EXPECT_TRUE(node1_1->GetQuaternion().toRotationMatrix().isApprox(
                node1->GetQuaternion().toRotationMatrix(), 1.0e-5));

        node1_1->SetQuaternion(node1_1->GetQuaternion());
        EXPECT_TRUE(node1_1->GetTransform().matrix().isApprox(synced_before.matrix(), 1.0e-5));
        EXPECT_TRUE(node1_1->GetScale().isApprox(scale, 1.0e-5));
    }

    // Clean state produced by SetScale + SetQuaternion must keep local_transform_ and signed scale_
    // when switching Euler order.
    Affine3 pure_rot = Affine3::Identity();
    pure_rot.SetEulerAngle(
            EulerAngle{DEG_TO_RAD(30.0), DEG_TO_RAD(20.0), DEG_TO_RAD(10.0)}, EulerOrder::SXYZ);
    const Quaternion authored_quat = pure_rot.GetQuaternion();
    const Vector3 mirrored_scale{1.0f, 2.0f, -3.0f};
    node1->SetEulerOrder(EulerOrder::SXYZ);
    node1->SetPosition({-1.0f, 0.5f, 2.0f});
    node1->SetScale(mirrored_scale);
    node1->SetQuaternion(authored_quat);
    const Affine3 before_order_change = node1->GetTransform();

    node1->SetEulerOrder(EulerOrder::RXYZ);
    EXPECT_TRUE(node1->GetTransform().matrix().isApprox(before_order_change.matrix(), 1.0e-5));
    EXPECT_TRUE(node1->GetScale().isApprox(mirrored_scale, 1.0e-5));
    EXPECT_TRUE(node1->GetQuaternion().toRotationMatrix().isApprox(pure_rot.linear(), 1.0e-5));

    // Re-applying scale forces UpdateLocalTransform() and must still reproduce before_order_change.
    node1->SetScale(node1->GetScale());
    EXPECT_TRUE(node1->GetTransform().matrix().isApprox(before_order_change.matrix(), 1.0e-5));
    EXPECT_TRUE(node1->GetScale().isApprox(mirrored_scale, 1.0e-5));
}

TEST_F(TestNode3D, set_euler_degree_preserves_non_bijective_angles_across_reads_position_and_scale) {
    using namespace gobot;

    // Concrete round-trip drift counterexamples for both f32 (-127.99079895019531 -> -127.99080657958984)
    // and f64 (-10.886198107485644 -> -10.886198107485646), plus an angle outside [-180, 180].
    const EulerAngle authored_deg{
            static_cast<RealType>(-127.99079895019531),
            static_cast<RealType>(-10.886198107485644),
            static_cast<RealType>(405.125)};

    // Confirm the test vector genuinely exercises a non-bijective degree->rad->deg conversion
    // under the active RealType precision so this regression cannot pass vacuously.
    const bool has_native_roundtrip_drift =
            (RAD_TO_DEG(DEG_TO_RAD(authored_deg[0])) != authored_deg[0]) ||
            (RAD_TO_DEG(DEG_TO_RAD(authored_deg[1])) != authored_deg[1]) ||
            (RAD_TO_DEG(DEG_TO_RAD(authored_deg[2])) != authored_deg[2]);
    ASSERT_TRUE(has_native_roundtrip_drift);

    tree->GetRoot()->AddChild(node1);
    node1->AddChild(node1_1);
    node1->SetPosition({3.0f, -2.0f, 1.5f});
    node1->SetEulerDegree({15.0f, -25.0f, 40.0f});
    node1->SetScale({2.0f, 1.5f, 0.5f});

    node1_1->SetEulerDegree(authored_deg);
    EXPECT_EQ(node1_1->GetEulerDegree(), authored_deg);

    // Passive reads must never drop the cached authored degrees.
    (void)node1_1->GetEuler();
    (void)node1_1->GetTransform();
    (void)node1_1->GetGlobalTransform();
    (void)node1_1->GetQuaternion();
    (void)node1_1->GetRotationMatrix();
    (void)node1_1->GetScale();
    EXPECT_EQ(node1_1->GetEulerDegree(), authored_deg);

    // No-op EulerOrder and non-orthogonalizing edit mode switches must preserve cached degrees.
    node1_1->SetEulerOrder(node1_1->GetEulerOrder());
    EXPECT_EQ(node1_1->GetEulerDegree(), authored_deg);
    node1_1->SetRotationEditMode(Node3D::RotationEditMode::Quaternion);
    node1_1->SetRotationEditMode(Node3D::RotationEditMode::Euler);
    EXPECT_EQ(node1_1->GetEulerDegree(), authored_deg);

    // Pure translation updates (local, global, incremental) must preserve exact authored degrees.
    node1_1->SetPosition({1.25f, -0.5f, 2.75f});
    EXPECT_EQ(node1_1->GetEulerDegree(), authored_deg);

    const Vector3 target_global_pos{5.5f, -3.25f, 4.0f};
    node1_1->SetGlobalPosition(target_global_pos);
    EXPECT_EQ(node1_1->GetEulerDegree(), authored_deg);
    EXPECT_TRUE(node1_1->GetGlobalPosition().isApprox(target_global_pos, static_cast<RealType>(1e-4)));

    node1_1->Translate({0.5f, -0.25f, 1.0f});
    EXPECT_EQ(node1_1->GetEulerDegree(), authored_deg);

    node1_1->TranslateLocal({-0.5f, 0.75f, -0.25f});
    EXPECT_EQ(node1_1->GetEulerDegree(), authored_deg);

    // Pure scale updates—including negative, mixed-sign, and zero scales—must preserve exact authored degrees.
    const std::vector<Vector3> scales{
            {1.0f, 1.0f, 1.0f},
            {2.0f, 3.0f, 0.5f},
            {1.0f, 2.0f, -3.0f},
            {-2.0f, 3.0f, -4.0f},
            {-1.0f, -2.0f, -3.0f},
            {0.0f, 2.0f, 3.0f}};
    for (const Vector3& s : scales) {
        node1_1->SetScale(s);
        EXPECT_EQ(node1_1->GetEulerDegree(), authored_deg);
        EXPECT_EQ(node1_1->GetScale(), s);

        Affine3 expected = Affine3::Identity();
        expected.translation() = node1_1->GetPosition();
        expected.SetEulerAngleScaled(
                EulerAngle{DEG_TO_RAD(authored_deg[0]), DEG_TO_RAD(authored_deg[1]), DEG_TO_RAD(authored_deg[2])},
                s,
                node1_1->GetEulerOrder());
        EXPECT_TRUE(node1_1->GetTransform().matrix().isApprox(expected.matrix(), static_cast<RealType>(1e-5)));
        // GetTransform() syncs local_transform_ and must keep the cached degrees intact.
        EXPECT_EQ(node1_1->GetEulerDegree(), authored_deg);
    }

    // Object-local scaling must preserve cached degrees and signed scale components.
    node1_1->SetScale({2.0f, -3.0f, 4.0f});
    node1_1->ScaleLocal({0.5f, -1.0f, -0.25f});
    EXPECT_EQ(node1_1->GetEulerDegree(), authored_deg);
    EXPECT_TRUE(node1_1->GetScale().isApprox(Vector3{1.0f, 3.0f, -1.0f}, static_cast<RealType>(1e-6)));
    Affine3 expected_after_scale_local = Affine3::Identity();
    expected_after_scale_local.translation() = node1_1->GetPosition();
    expected_after_scale_local.SetEulerAngleScaled(
            EulerAngle{DEG_TO_RAD(authored_deg[0]), DEG_TO_RAD(authored_deg[1]), DEG_TO_RAD(authored_deg[2])},
            Vector3{1.0f, 3.0f, -1.0f},
            node1_1->GetEulerOrder());
    EXPECT_TRUE(node1_1->GetTransform().matrix().isApprox(
            expected_after_scale_local.matrix(), static_cast<RealType>(1e-5)));
}

TEST_F(TestNode3D, euler_degree_cache_invalidates_on_all_rotation_and_order_mutations) {
    using namespace gobot;

    const EulerAngle drift_deg{
            static_cast<RealType>(-127.99079895019531),
            static_cast<RealType>(-10.886198107485644),
            static_cast<RealType>(25.0)};
    const EulerAngle drift_rad{
            DEG_TO_RAD(drift_deg[0]),
            DEG_TO_RAD(drift_deg[1]),
            DEG_TO_RAD(drift_deg[2])};
    const EulerAngle recomputed_from_rad{
            RAD_TO_DEG(drift_rad[0]),
            RAD_TO_DEG(drift_rad[1]),
            RAD_TO_DEG(drift_rad[2])};
    ASSERT_NE(recomputed_from_rad, drift_deg);

    tree->GetRoot()->AddChild(node1);

    // 1. SetEuler() must invalidate cached degrees even when passing the same radians.
    node1->SetEulerDegree(drift_deg);
    ASSERT_EQ(node1->GetEulerDegree(), drift_deg);
    node1->SetEuler(drift_rad);
    EXPECT_EQ(node1->GetEulerDegree(), recomputed_from_rad);
    EXPECT_NE(node1->GetEulerDegree(), drift_deg);

    // 2. SetQuaternion() must invalidate cached degrees and stay paired with signed scale.
    node1->SetScale({1.0f, 2.0f, -3.0f});
    node1->SetEulerDegree(drift_deg);
    ASSERT_EQ(node1->GetEulerDegree(), drift_deg);
    Affine3 other_rot = Affine3::Identity();
    other_rot.SetEulerAngle(
            EulerAngle{DEG_TO_RAD(12.0), DEG_TO_RAD(-34.0), DEG_TO_RAD(56.0)}, EulerOrder::SXYZ);
    node1->SetQuaternion(other_rot.GetQuaternion());
    EXPECT_NE(node1->GetEulerDegree(), drift_deg);
    EXPECT_TRUE(node1->GetEulerDegree().isApprox(
            EulerAngle{12.0f, -34.0f, 56.0f}, static_cast<RealType>(1e-4)));
    EXPECT_EQ(node1->GetScale(), (Vector3{1.0f, 2.0f, -3.0f}));

    // 3. SetTransform() (including mirrored negative-scale affine) must invalidate cached degrees.
    node1->SetEulerDegree(drift_deg);
    ASSERT_EQ(node1->GetEulerDegree(), drift_deg);
    Affine3 mirrored_tf = Affine3::Identity();
    mirrored_tf.translation() = Vector3{0.5f, -1.0f, 2.0f};
    mirrored_tf.SetEulerAngleScaled(
            EulerAngle{DEG_TO_RAD(20.0), DEG_TO_RAD(15.0), DEG_TO_RAD(-10.0)},
            Vector3{1.0f, 2.0f, -3.0f},
            EulerOrder::SXYZ);
    node1->SetTransform(mirrored_tf);
    EXPECT_NE(node1->GetEulerDegree(), drift_deg);
    Affine3 rebuilt_mirrored = Affine3::Identity();
    rebuilt_mirrored.translation() = node1->GetPosition();
    const EulerAngle deg_from_tf = node1->GetEulerDegree();
    rebuilt_mirrored.SetEulerAngleScaled(
            EulerAngle{DEG_TO_RAD(deg_from_tf[0]), DEG_TO_RAD(deg_from_tf[1]), DEG_TO_RAD(deg_from_tf[2])},
            node1->GetScale(),
            node1->GetEulerOrder());
    EXPECT_TRUE(rebuilt_mirrored.matrix().isApprox(mirrored_tf.matrix(), static_cast<RealType>(1e-4)));

    // 4. SetGlobalTransform(), SetGlobalRotation(), SetGlobalRotationDegree() must invalidate cached degrees.
    node1->SetEulerDegree(drift_deg);
    Affine3 global_tf = Affine3::Identity();
    global_tf.SetEulerAngle(
            EulerAngle{DEG_TO_RAD(-15.0), DEG_TO_RAD(25.0), DEG_TO_RAD(-35.0)}, EulerOrder::SXYZ);
    node1->SetGlobalTransform(global_tf);
    const EulerAngle global_tf_rad = global_tf.GetEulerAngle(EulerOrder::SXYZ);
    const EulerAngle expected_global_tf_deg{
            RAD_TO_DEG(global_tf_rad[0]), RAD_TO_DEG(global_tf_rad[1]), RAD_TO_DEG(global_tf_rad[2])};
    EXPECT_NE(node1->GetEulerDegree(), drift_deg);
    EXPECT_TRUE(node1->GetEulerDegree().isApprox(expected_global_tf_deg, static_cast<RealType>(1e-4)));
    Affine3 rebuilt_global_tf = Affine3::Identity();
    rebuilt_global_tf.SetEulerAngle(
            EulerAngle{DEG_TO_RAD(node1->GetEulerDegree()[0]),
                       DEG_TO_RAD(node1->GetEulerDegree()[1]),
                       DEG_TO_RAD(node1->GetEulerDegree()[2])},
            EulerOrder::SXYZ);
    EXPECT_TRUE(rebuilt_global_tf.linear().isApprox(global_tf.linear(), static_cast<RealType>(1e-4)));

    node1->SetEulerDegree(drift_deg);
    node1->SetGlobalRotation(EulerAngle{DEG_TO_RAD(10.0), DEG_TO_RAD(20.0), DEG_TO_RAD(30.0)});
    EXPECT_TRUE(node1->GetEulerDegree().isApprox(
            EulerAngle{10.0f, 20.0f, 30.0f}, static_cast<RealType>(1e-4)));

    node1->SetEulerDegree(drift_deg);
    node1->SetGlobalRotationDegree(Vector3{40.0f, -15.0f, 5.0f});
    EXPECT_TRUE(node1->GetEulerDegree().isApprox(
            EulerAngle{40.0f, -15.0f, 5.0f}, static_cast<RealType>(1e-4)));

    // 5. SetEulerOrder() to a different order must invalidate cached degrees while keeping transform and signed scale.
    const std::vector<Vector3> order_scales{
            {1.0f, 1.0f, 1.0f},
            {1.0f, 2.0f, -3.0f}};
    for (const Vector3& scale : order_scales) {
        for (const bool sync_before_order_change : {false, true}) {
            for (const EulerOrder target_order : magic_enum::enum_values<EulerOrder>()) {
                if (target_order == EulerOrder::SXYZ) {
                    continue;
                }
                SCOPED_TRACE(magic_enum::enum_name(target_order));
                node1->SetEulerOrder(EulerOrder::SXYZ);
                node1->SetScale(scale);
                node1->SetEulerDegree(drift_deg);
                Affine3 expected_before = Affine3::Identity();
                expected_before.translation() = node1->GetPosition();
                expected_before.SetEulerAngleScaled(drift_rad, scale, EulerOrder::SXYZ);
                if (sync_before_order_change) {
                    ASSERT_TRUE(node1->GetTransform().matrix().isApprox(
                            expected_before.matrix(), static_cast<RealType>(1e-4)));
                }
                // When sync_before_order_change == false, DIRTY_LOCAL_TRANSFORM remains set here.
                node1->SetEulerOrder(target_order);

                const EulerAngle after_rad = node1->GetEuler();
                const EulerAngle after_deg = node1->GetEulerDegree();
                EXPECT_EQ(after_deg, (EulerAngle{
                        RAD_TO_DEG(after_rad[0]), RAD_TO_DEG(after_rad[1]), RAD_TO_DEG(after_rad[2])}));
                EXPECT_NE(after_deg, drift_deg);
                EXPECT_EQ(node1->GetScale(), scale);
                EXPECT_TRUE(node1->GetTransform().matrix().isApprox(
                        expected_before.matrix(), static_cast<RealType>(1e-4)));

                Affine3 rebuilt = Affine3::Identity();
                rebuilt.translation() = node1->GetPosition();
                rebuilt.SetEulerAngleScaled(
                        EulerAngle{DEG_TO_RAD(after_deg[0]), DEG_TO_RAD(after_deg[1]), DEG_TO_RAD(after_deg[2])},
                        node1->GetScale(),
                        target_order);
                EXPECT_TRUE(rebuilt.matrix().isApprox(expected_before.matrix(), static_cast<RealType>(1e-4)));
            }
        }
    }

    // 6. Incremental rotations, parent-local Scale(), and SetIdentity() must invalidate cached degrees.
    node1->SetEulerOrder(EulerOrder::SXYZ);
    node1->SetScale(Vector3::Ones());

    node1->SetEulerDegree(drift_deg);
    node1->Rotate(Vector3::UnitZ(), static_cast<RealType>(DEG_TO_RAD(15.0)));
    EXPECT_NE(node1->GetEulerDegree(), drift_deg);

    node1->SetEulerDegree(drift_deg);
    node1->RotateLocal(Vector3::UnitX(), static_cast<RealType>(DEG_TO_RAD(15.0)));
    EXPECT_NE(node1->GetEulerDegree(), drift_deg);

    node1->SetEulerDegree(drift_deg);
    node1->RotateX(static_cast<RealType>(DEG_TO_RAD(15.0)));
    EXPECT_NE(node1->GetEulerDegree(), drift_deg);

    node1->SetEulerDegree(drift_deg);
    node1->RotateY(static_cast<RealType>(DEG_TO_RAD(15.0)));
    EXPECT_NE(node1->GetEulerDegree(), drift_deg);

    node1->SetEulerDegree(drift_deg);
    node1->RotateZ(static_cast<RealType>(DEG_TO_RAD(15.0)));
    EXPECT_NE(node1->GetEulerDegree(), drift_deg);

    node1->SetEulerDegree(drift_deg);
    node1->Scale({2.0f, 1.0f, 1.0f});
    EXPECT_NE(node1->GetEulerDegree(), drift_deg);

    node1->SetEulerDegree(drift_deg);
    node1->SetIdentity();
    EXPECT_EQ(node1->GetEulerDegree(), EulerAngle::Zero());

    // 7. Leaving RotationMatrix edit mode with a genuinely sheared mirrored matrix orthogonalizes
    //    while preserving reflection (negative determinant) and consistent Euler/scale decomposition.
    node1->SetRotationEditMode(Node3D::RotationEditMode::RotationMatrix);
    Affine3 sheared_mirrored = Affine3::Identity();
    sheared_mirrored.SetEulerAngle(
            EulerAngle{DEG_TO_RAD(15.0), DEG_TO_RAD(-25.0), DEG_TO_RAD(35.0)}, EulerOrder::SXYZ);
    Matrix3 shear_and_scale = Matrix3::Identity();
    shear_and_scale(0, 0) = static_cast<RealType>(1.0);
    shear_and_scale(0, 1) = static_cast<RealType>(0.6);
    shear_and_scale(1, 1) = static_cast<RealType>(2.0);
    shear_and_scale(2, 2) = static_cast<RealType>(-3.0);
    sheared_mirrored.linear() = sheared_mirrored.linear() * shear_and_scale;
    const RealType sheared_det = sheared_mirrored.linear().determinant();
    ASSERT_NEAR(sheared_det, -6.0, 1e-4);

    node1->SetTransform(sheared_mirrored);
    node1->SetRotationEditMode(Node3D::RotationEditMode::Euler);
    const Matrix3 post_ortho_linear = node1->GetTransform().linear();
    EXPECT_NEAR(post_ortho_linear.determinant(), sheared_det, 1e-4);
    EXPECT_NEAR(post_ortho_linear.col(0).dot(post_ortho_linear.col(1)), 0.0, 1e-4);
    EXPECT_NEAR(post_ortho_linear.col(0).dot(post_ortho_linear.col(2)), 0.0, 1e-4);
    EXPECT_NEAR(post_ortho_linear.col(1).dot(post_ortho_linear.col(2)), 0.0, 1e-4);
    EXPECT_NEAR(post_ortho_linear.col(0).norm(), 1.0, 1e-4);
    EXPECT_NEAR(post_ortho_linear.col(1).norm(), 2.0, 1e-4);
    EXPECT_NEAR(post_ortho_linear.col(2).norm(), 3.0, 1e-4);
    const EulerAngle post_ortho_rad = node1->GetEuler();
    EXPECT_EQ(node1->GetEulerDegree(), (EulerAngle{
            RAD_TO_DEG(post_ortho_rad[0]),
            RAD_TO_DEG(post_ortho_rad[1]),
            RAD_TO_DEG(post_ortho_rad[2])}));
    Affine3 rebuilt_post_ortho = Affine3::Identity();
    rebuilt_post_ortho.translation() = node1->GetPosition();
    rebuilt_post_ortho.SetEulerAngleScaled(post_ortho_rad, node1->GetScale(), node1->GetEulerOrder());
    EXPECT_TRUE(rebuilt_post_ortho.matrix().isApprox(node1->GetTransform().matrix(), static_cast<RealType>(1e-4)));
}

TEST_F(TestNode3D, local_transform_notification_sees_consistent_euler_degrees_and_allows_reentrant_writes) {
    using namespace gobot;

    auto* observer = LocalTransformObserverNode3D::New<LocalTransformObserverNode3D>();
    tree->GetRoot()->AddChild(node1);
    node1->SetPosition({2.0f, -1.0f, 0.5f});
    node1->SetEulerDegree({0.0f, 0.0f, 90.0f});
    node1->AddChild(observer);
    observer->SetNotifyLocalTransform(true);

    const EulerAngle drift_deg{
            static_cast<RealType>(-127.99079895019531),
            static_cast<RealType>(-10.886198107485644),
            static_cast<RealType>(30.0)};
    const EulerAngle drift_rad{
            DEG_TO_RAD(drift_deg[0]),
            DEG_TO_RAD(drift_deg[1]),
            DEG_TO_RAD(drift_deg[2])};

    auto expect_last_snapshot_consistent = [&](const EulerAngle& expected_deg, const Vector3& expected_scale) {
        ASSERT_FALSE(observer->snapshots.empty());
        const auto& snap = observer->snapshots.back();
        EXPECT_EQ(snap.euler_deg, expected_deg);
        EXPECT_EQ(snap.scale, expected_scale);
        Affine3 expected_local = Affine3::Identity();
        expected_local.translation() = snap.position;
        expected_local.SetEulerAngleScaled(snap.euler_rad, snap.scale, observer->GetEulerOrder());
        EXPECT_TRUE(snap.local_transform.matrix().isApprox(expected_local.matrix(), static_cast<RealType>(1e-5)));
        ASSERT_TRUE(snap.inside_tree);
        EXPECT_TRUE(snap.global_transform.matrix().isApprox(
                (node1->GetGlobalTransform() * snap.local_transform).matrix(), static_cast<RealType>(1e-4)));
    };

    // SetEulerDegree notification must observe exact cached degrees immediately.
    observer->SetEulerDegree(drift_deg);
    expect_last_snapshot_consistent(drift_deg, Vector3::Ones());

    // Position and scale notifications must preserve cached degrees and expose updated transforms.
    observer->SetPosition({1.0f, 2.0f, 3.0f});
    expect_last_snapshot_consistent(drift_deg, Vector3::Ones());
    EXPECT_EQ(observer->snapshots.back().position, (Vector3{1.0f, 2.0f, 3.0f}));

    observer->SetGlobalPosition({4.0f, 5.0f, 6.0f});
    expect_last_snapshot_consistent(drift_deg, Vector3::Ones());
    EXPECT_TRUE(observer->snapshots.back().global_transform.translation().isApprox(
            Vector3{4.0f, 5.0f, 6.0f}, static_cast<RealType>(1e-4)));

    observer->Translate({0.5f, 0.0f, -0.5f});
    expect_last_snapshot_consistent(drift_deg, Vector3::Ones());

    observer->TranslateLocal({-0.25f, 0.75f, 0.0f});
    expect_last_snapshot_consistent(drift_deg, Vector3::Ones());

    observer->SetScale({1.0f, 2.0f, -3.0f});
    expect_last_snapshot_consistent(drift_deg, Vector3{1.0f, 2.0f, -3.0f});

    observer->ScaleLocal({-1.0f, 0.5f, 2.0f});
    expect_last_snapshot_consistent(drift_deg, Vector3{-1.0f, 1.0f, -6.0f});

    // SetEuler notification must observe invalidated cache (recomputed radians->degrees).
    observer->SetEuler(drift_rad);
    const EulerAngle expected_from_rad{
            RAD_TO_DEG(drift_rad[0]), RAD_TO_DEG(drift_rad[1]), RAD_TO_DEG(drift_rad[2])};
    ASSERT_NE(expected_from_rad, drift_deg);
    expect_last_snapshot_consistent(expected_from_rad, Vector3{-1.0f, 1.0f, -6.0f});

    // SetQuaternion notification must observe updated rotation degrees, not stale cache.
    observer->SetScale(Vector3::Ones());
    observer->SetEulerDegree(drift_deg);
    Affine3 quat_rot = Affine3::Identity();
    quat_rot.SetEulerAngle(
            EulerAngle{DEG_TO_RAD(18.0), DEG_TO_RAD(-22.0), DEG_TO_RAD(44.0)}, EulerOrder::SXYZ);
    observer->SetQuaternion(quat_rot.GetQuaternion());
    EXPECT_NE(observer->snapshots.back().euler_deg, drift_deg);
    EXPECT_TRUE(observer->snapshots.back().euler_deg.isApprox(
            EulerAngle{18.0f, -22.0f, 44.0f}, static_cast<RealType>(1e-4)));

    // SetTransform notification must observe updated rotation degrees matching the new matrix.
    observer->SetEulerDegree(drift_deg);
    Affine3 tf = Affine3::Identity();
    tf.translation() = Vector3{-1.0f, 0.5f, 2.0f};
    tf.SetEulerAngle(
            EulerAngle{DEG_TO_RAD(-12.0), DEG_TO_RAD(24.0), DEG_TO_RAD(-36.0)}, EulerOrder::SXYZ);
    observer->SetTransform(tf);
    const EulerAngle tf_rad = tf.GetEulerAngle(EulerOrder::SXYZ);
    const EulerAngle expected_tf_deg{
            RAD_TO_DEG(tf_rad[0]), RAD_TO_DEG(tf_rad[1]), RAD_TO_DEG(tf_rad[2])};
    EXPECT_NE(observer->snapshots.back().euler_deg, drift_deg);
    EXPECT_TRUE(observer->snapshots.back().euler_deg.isApprox(expected_tf_deg, static_cast<RealType>(1e-4)));
    Affine3 rebuilt_tf = Affine3::Identity();
    rebuilt_tf.translation() = observer->snapshots.back().position;
    rebuilt_tf.SetEulerAngle(
            EulerAngle{DEG_TO_RAD(observer->snapshots.back().euler_deg[0]),
                       DEG_TO_RAD(observer->snapshots.back().euler_deg[1]),
                       DEG_TO_RAD(observer->snapshots.back().euler_deg[2])},
            EulerOrder::SXYZ);
    EXPECT_TRUE(rebuilt_tf.matrix().isApprox(tf.matrix(), static_cast<RealType>(1e-4)));

    // Leaving RotationMatrix mode on a non-sheared mirrored Euler/Scale node must NOT orthogonalize
    // or fire spurious LocalTransformChanged notifications, even after a passive GetTransform().
    observer->SetScale({1.0f, 2.0f, -3.0f});
    observer->SetEulerDegree(drift_deg);
    const Affine3 unsheared_mirrored_before = observer->GetTransform();
    observer->SetRotationEditMode(Node3D::RotationEditMode::RotationMatrix);
    const std::size_t before_unsheared_switch = observer->snapshots.size();
    observer->SetRotationEditMode(Node3D::RotationEditMode::Euler);
    EXPECT_EQ(observer->snapshots.size(), before_unsheared_switch);
    EXPECT_EQ(observer->GetEulerDegree(), drift_deg);
    EXPECT_EQ(observer->GetScale(), (Vector3{1.0f, 2.0f, -3.0f}));
    EXPECT_TRUE(observer->GetTransform().matrix().isApprox(
            unsheared_mirrored_before.matrix(), static_cast<RealType>(1e-5)));
    EXPECT_LT(observer->GetTransform().linear().determinant(), static_cast<RealType>(0.0));

    // Leaving RotationMatrix mode on a genuinely sheared mirrored matrix MUST orthogonalize while
    // preserving negative determinant and exposing consistent post-orthogonalization degrees/scale in notification.
    Affine3 sheared_mirrored = Affine3::Identity();
    sheared_mirrored.translation() = Vector3{0.25f, -0.75f, 1.5f};
    sheared_mirrored.SetEulerAngle(
            EulerAngle{DEG_TO_RAD(20.0), DEG_TO_RAD(15.0), DEG_TO_RAD(40.0)}, EulerOrder::SXYZ);
    Matrix3 shear_mat = Matrix3::Identity();
    shear_mat(0, 1) = static_cast<RealType>(0.5);
    shear_mat(1, 1) = static_cast<RealType>(2.0);
    shear_mat(2, 2) = static_cast<RealType>(-3.0);
    sheared_mirrored.linear() = sheared_mirrored.linear() * shear_mat;
    observer->SetRotationEditMode(Node3D::RotationEditMode::RotationMatrix);
    observer->SetTransform(sheared_mirrored);
    // Passive reads before switching edit mode must not suppress orthogonalization.
    (void)observer->GetEuler();
    (void)observer->GetScale();
    const std::size_t before_ortho_count = observer->snapshots.size();
    observer->SetRotationEditMode(Node3D::RotationEditMode::Euler);
    ASSERT_EQ(observer->snapshots.size(), before_ortho_count + 1);
    const auto& ortho_snap = observer->snapshots.back();
    EXPECT_LT(ortho_snap.local_transform.linear().determinant(), static_cast<RealType>(0.0));
    EXPECT_NEAR(ortho_snap.local_transform.linear().col(0).dot(ortho_snap.local_transform.linear().col(1)), 0.0, 1e-4);
    EXPECT_NEAR(ortho_snap.local_transform.linear().col(0).dot(ortho_snap.local_transform.linear().col(2)), 0.0, 1e-4);
    EXPECT_NEAR(ortho_snap.local_transform.linear().col(1).dot(ortho_snap.local_transform.linear().col(2)), 0.0, 1e-4);
    Affine3 rebuilt_ortho = Affine3::Identity();
    rebuilt_ortho.translation() = ortho_snap.position;
    rebuilt_ortho.SetEulerAngleScaled(
            EulerAngle{DEG_TO_RAD(ortho_snap.euler_deg[0]),
                       DEG_TO_RAD(ortho_snap.euler_deg[1]),
                       DEG_TO_RAD(ortho_snap.euler_deg[2])},
            ortho_snap.scale,
            observer->GetEulerOrder());
    EXPECT_TRUE(rebuilt_ortho.matrix().isApprox(ortho_snap.local_transform.matrix(), static_cast<RealType>(1e-4)));

    // Re-entrant writes inside LocalTransformChanged must not be clobbered by outer SetEulerDegree().
    observer->SetScale(Vector3::Ones());
    const EulerAngle override_deg{
            static_cast<RealType>(5.0),
            static_cast<RealType>(-127.99079895019531),
            static_cast<RealType>(-10.886198107485644)};
    observer->reentrant_action = [&](LocalTransformObserverNode3D& self) {
        self.SetEulerDegree(override_deg);
    };
    observer->SetEulerDegree(drift_deg);
    EXPECT_EQ(observer->GetEulerDegree(), override_deg);

    const EulerAngle override_rad{DEG_TO_RAD(11.0), DEG_TO_RAD(-22.0), DEG_TO_RAD(33.0)};
    observer->reentrant_action = [&](LocalTransformObserverNode3D& self) {
        self.SetEuler(override_rad);
    };
    observer->SetEulerDegree(drift_deg);
    EXPECT_EQ(observer->GetEulerDegree(), (EulerAngle{
            RAD_TO_DEG(override_rad[0]), RAD_TO_DEG(override_rad[1]), RAD_TO_DEG(override_rad[2])}));
    EXPECT_NE(observer->GetEulerDegree(), drift_deg);

    observer->reentrant_action = [&](LocalTransformObserverNode3D& self) {
        self.SetQuaternion(quat_rot.GetQuaternion());
    };
    observer->SetEulerDegree(drift_deg);
    EXPECT_NE(observer->GetEulerDegree(), drift_deg);
    EXPECT_TRUE(observer->GetEulerDegree().isApprox(
            EulerAngle{18.0f, -22.0f, 44.0f}, static_cast<RealType>(1e-4)));
}

TEST_F(TestNode3D, rotation_edit_mode_preserves_mirrored_and_scaled_transforms_across_passive_reads_and_pack) {
    using namespace gobot;

    auto pack_and_reinstantiate = [](Node3D* src, PackedScene::PackMode mode) -> Node3D* {
        Ref<PackedScene> packed = MakeRef<PackedScene>();
        EXPECT_TRUE(packed->Pack(src, mode));
        Node* inst = packed->Instantiate();
        EXPECT_NE(inst, nullptr);
        return Object::PointerCastTo<Node3D>(inst);
    };

    const std::vector<EulerAngle> angle_cases{
            {static_cast<RealType>(20.0), static_cast<RealType>(30.0), static_cast<RealType>(405.0)},
            {static_cast<RealType>(-127.99079895019531),
             static_cast<RealType>(-10.886198107485644),
             static_cast<RealType>(30.0)}};
    const std::vector<Vector3> scale_cases{
            {1.0f, 1.0f, 1.0f},
            {2.0f, 3.0f, 0.5f},
            {1.0f, 2.0f, -3.0f},
            {-2.0f, 3.0f, -4.0f},
            {-1.0f, -2.0f, -3.0f},
            {0.0f, 2.0f, 3.0f},
            {0.0f, 2.0f, -3.0f},
            {0.0f, 0.0f, 0.0f}};

    // 1. Unsheared Euler + Scale nodes: switching RotationMatrix -> Euler (and -> Quaternion -> Euler)
    //    must give identical results with and without passive reads, preserving exact degrees, scale,
    //    determinant (including negative mirroring), and PackedScene persistence in both pack modes.
    for (const EulerAngle& authored_deg : angle_cases) {
        for (const Vector3& authored_scale : scale_cases) {
            Affine3 expected_tf = Affine3::Identity();
            expected_tf.translation() = Vector3{0.5f, -1.25f, 2.0f};
            expected_tf.SetEulerAngleScaled(
                    EulerAngle{DEG_TO_RAD(authored_deg[0]),
                               DEG_TO_RAD(authored_deg[1]),
                               DEG_TO_RAD(authored_deg[2])},
                    authored_scale,
                    EulerOrder::SXYZ);
            const RealType expected_det = expected_tf.linear().determinant();

            for (const bool call_passive_reads : {false, true}) {
                auto* n = Node3D::New<Node3D>();
                n->SetName("MirroredNode");
                n->SetPosition({0.5f, -1.25f, 2.0f});
                n->SetScale(authored_scale);
                n->SetEulerDegree(authored_deg);

                n->SetRotationEditMode(Node3D::RotationEditMode::RotationMatrix);
                if (call_passive_reads) {
                    (void)n->GetTransform();
                    (void)n->GetEuler();
                    (void)n->GetScale();
                }
                n->SetRotationEditMode(Node3D::RotationEditMode::Euler);

                EXPECT_EQ(n->GetEulerDegree(), authored_deg);
                EXPECT_EQ(n->GetScale(), authored_scale);
                EXPECT_TRUE(n->GetTransform().matrix().isApprox(
                        expected_tf.matrix(), static_cast<RealType>(1e-4)));
                EXPECT_NEAR(n->GetTransform().linear().determinant(), expected_det, 1e-4);

                for (const PackedScene::PackMode mode :
                     {PackedScene::PackMode::Authoring, PackedScene::PackMode::ExpandInstances}) {
                    Node3D* reloaded = pack_and_reinstantiate(n, mode);
                    ASSERT_NE(reloaded, nullptr);
                    EXPECT_EQ(reloaded->GetEulerDegree(), authored_deg);
                    EXPECT_EQ(reloaded->GetScale(), authored_scale);
                    EXPECT_TRUE(reloaded->GetTransform().matrix().isApprox(
                            expected_tf.matrix(), static_cast<RealType>(1e-4)));
                    EXPECT_NEAR(reloaded->GetTransform().linear().determinant(), expected_det, 1e-4);
                    Node::Delete(reloaded);
                }

                Node::Delete(n);
            }
        }
    }

    // 2. Non-sheared mirrored matrix authored via SetTransform(): leaving RotationMatrix mode
    //    must preserve exact matrix and negative determinant regardless of passive reads.
    {
        Affine3 mirrored_tf = Affine3::Identity();
        mirrored_tf.translation() = Vector3{-1.0f, 0.5f, 0.25f};
        mirrored_tf.SetEulerAngleScaled(
                EulerAngle{DEG_TO_RAD(20.0), DEG_TO_RAD(30.0), DEG_TO_RAD(45.0)},
                Vector3{1.0f, 2.0f, -3.0f},
                EulerOrder::SXYZ);
        for (const bool call_passive_reads : {false, true}) {
            auto* n = Node3D::New<Node3D>();
            n->SetName("RawUnshearedMirrored");
            n->SetRotationEditMode(Node3D::RotationEditMode::RotationMatrix);
            n->SetTransform(mirrored_tf);
            if (call_passive_reads) {
                (void)n->GetTransform();
                (void)n->GetEuler();
                (void)n->GetScale();
            }
            n->SetRotationEditMode(Node3D::RotationEditMode::Euler);

            EXPECT_TRUE(n->GetTransform().matrix().isApprox(
                    mirrored_tf.matrix(), static_cast<RealType>(1e-4)));
            EXPECT_NEAR(n->GetTransform().linear().determinant(), -6.0, 1e-4);
            Node3D* reloaded = pack_and_reinstantiate(n, PackedScene::PackMode::Authoring);
            ASSERT_NE(reloaded, nullptr);
            EXPECT_TRUE(reloaded->GetTransform().matrix().isApprox(
                    mirrored_tf.matrix(), static_cast<RealType>(1e-4)));
            EXPECT_NEAR(reloaded->GetTransform().linear().determinant(), -6.0, 1e-4);
            Node::Delete(reloaded);
            Node::Delete(n);
        }
    }

    // 3. Genuinely sheared matrices (positive det, negative mirrored det, and zero-column rank-2):
    //    leaving RotationMatrix mode must produce identical orthogonalized results regardless of
    //    passive reads, preserve determinant (including reflection sign) without NaN or inflating
    //    collapsed axes, and survive Pack/Instantiate in both pack modes.
    struct ShearedCase {
        Matrix3 shear_and_scale;
        Vector3 expected_residual_norms;
        RealType expected_det;
    };
    Matrix3 pos_shear = Matrix3::Identity();
    pos_shear(0, 0) = static_cast<RealType>(1.5);
    pos_shear(0, 1) = static_cast<RealType>(0.75);
    pos_shear(1, 1) = static_cast<RealType>(2.0);
    pos_shear(2, 2) = static_cast<RealType>(3.0);

    Matrix3 neg_shear = pos_shear;
    neg_shear(2, 2) = static_cast<RealType>(-3.0);

    Matrix3 zero_col_shear = Matrix3::Zero();
    zero_col_shear(0, 0) = static_cast<RealType>(1.0);
    zero_col_shear(0, 2) = static_cast<RealType>(0.5);
    zero_col_shear(2, 2) = static_cast<RealType>(-2.0);

    const std::vector<ShearedCase> sheared_cases{
            {pos_shear, Vector3{1.5f, 2.0f, 3.0f}, static_cast<RealType>(9.0)},
            {neg_shear, Vector3{1.5f, 2.0f, 3.0f}, static_cast<RealType>(-9.0)},
            {zero_col_shear, Vector3{1.0f, 0.0f, 2.0f}, static_cast<RealType>(0.0)}};

    for (const ShearedCase& sc : sheared_cases) {
        Affine3 rot = Affine3::Identity();
        rot.SetEulerAngle(
                EulerAngle{DEG_TO_RAD(25.0), DEG_TO_RAD(-15.0), DEG_TO_RAD(40.0)}, EulerOrder::SXYZ);
        Affine3 sheared_tf = Affine3::Identity();
        sheared_tf.translation() = Vector3{1.0f, -2.0f, 3.0f};
        sheared_tf.linear() = rot.linear() * sc.shear_and_scale;

        Affine3 ref_without_reads = Affine3::Identity();
        for (const bool call_passive_reads : {false, true}) {
            auto* n = Node3D::New<Node3D>();
            n->SetName("ShearedNode");
            n->SetRotationEditMode(Node3D::RotationEditMode::RotationMatrix);
            n->SetTransform(sheared_tf);
            if (call_passive_reads) {
                (void)n->GetTransform();
                (void)n->GetEuler();
                (void)n->GetScale();
            }
            n->SetRotationEditMode(Node3D::RotationEditMode::Euler);

            const Affine3 ortho_tf = n->GetTransform();
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    ASSERT_TRUE(std::isfinite(ortho_tf.matrix()(r, c)));
                }
            }
            EXPECT_NEAR(ortho_tf.linear().col(0).dot(ortho_tf.linear().col(1)), 0.0, 1e-4);
            EXPECT_NEAR(ortho_tf.linear().col(0).dot(ortho_tf.linear().col(2)), 0.0, 1e-4);
            EXPECT_NEAR(ortho_tf.linear().col(1).dot(ortho_tf.linear().col(2)), 0.0, 1e-4);
            for (int c = 0; c < 3; ++c) {
                EXPECT_NEAR(ortho_tf.linear().col(c).norm(), sc.expected_residual_norms[c], 1e-4);
            }
            EXPECT_NEAR(ortho_tf.linear().determinant(), sc.expected_det, 1e-4);

            if (!call_passive_reads) {
                ref_without_reads = ortho_tf;
            } else {
                EXPECT_TRUE(ortho_tf.matrix().isApprox(
                        ref_without_reads.matrix(), static_cast<RealType>(1e-5)));
            }

            for (const PackedScene::PackMode mode :
                 {PackedScene::PackMode::Authoring, PackedScene::PackMode::ExpandInstances}) {
                Node3D* reloaded = pack_and_reinstantiate(n, mode);
                ASSERT_NE(reloaded, nullptr);
                EXPECT_TRUE(reloaded->GetTransform().matrix().isApprox(
                        ortho_tf.matrix(), static_cast<RealType>(1e-4)));
                EXPECT_NEAR(reloaded->GetTransform().linear().determinant(), sc.expected_det, 1e-4);
                Node::Delete(reloaded);
            }
            Node::Delete(n);
        }
    }

    // 4. Parent-axis zero scaling on rotated nodes (rank-2 and rank-1 collapse with non-zero
    //    linearly dependent columns): leaving RotationMatrix mode must never fabricate a new
    //    non-zero scale dimension or flip a zero determinant into a non-zero mirrored volume.
    struct ParentZeroScaleCase {
        EulerAngle euler_deg;
        Vector3 parent_scale;
        int expected_rank;
    };
    const std::vector<ParentZeroScaleCase> zero_scale_cases{
            {{0.0f, 0.0f, 45.0f}, {1.0f, 0.0f, 1.0f}, 2},
            {{0.0f, 0.0f, 45.0f}, {1.0f, 0.0f, -1.0f}, 2},
            {{20.0f, 35.0f, 50.0f}, {1.0f, 0.0f, 1.0f}, 2},
            {{20.0f, 35.0f, 50.0f}, {1.0f, 0.0f, 0.0f}, 1}};

    auto count_nonzero_orthogonal_columns = [](const Matrix3& linear) -> int {
        constexpr RealType kColEps = std::is_same_v<RealType, double>
                ? static_cast<RealType>(1e-9)
                : static_cast<RealType>(1e-4);
        int rank = 0;
        for (int c = 0; c < 3; ++c) {
            if (linear.col(c).norm() > kColEps) {
                ++rank;
            }
        }
        return rank;
    };

    for (const ParentZeroScaleCase& zc : zero_scale_cases) {
        for (const bool call_passive_reads : {false, true}) {
            auto* obs = LocalTransformObserverNode3D::New<LocalTransformObserverNode3D>();
            obs->SetName("FlattenedNode");
            tree->GetRoot()->AddChild(obs);
            obs->SetNotifyLocalTransform(true);

            obs->SetRotationEditMode(Node3D::RotationEditMode::RotationMatrix);
            obs->SetEulerDegree(zc.euler_deg);
            obs->Scale(zc.parent_scale);

            const Affine3 before_switch = obs->GetTransform();
            ASSERT_NEAR(before_switch.linear().determinant(), 0.0, 1e-5);
            if (call_passive_reads) {
                (void)obs->GetEuler();
                (void)obs->GetScale();
            }

            const std::size_t before_notifs = obs->snapshots.size();
            obs->SetRotationEditMode(Node3D::RotationEditMode::Euler);
            ASSERT_EQ(obs->snapshots.size(), before_notifs + 1);

            const Affine3 after_switch = obs->GetTransform();
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    ASSERT_TRUE(std::isfinite(after_switch.matrix()(r, c)));
                }
            }
            EXPECT_NEAR(after_switch.linear().determinant(), 0.0, 1e-6);
            EXPECT_EQ(count_nonzero_orthogonal_columns(after_switch.linear()), zc.expected_rank);
            EXPECT_NEAR(after_switch.linear().col(0).dot(after_switch.linear().col(1)), 0.0, 1e-5);
            EXPECT_NEAR(after_switch.linear().col(0).dot(after_switch.linear().col(2)), 0.0, 1e-5);
            EXPECT_NEAR(after_switch.linear().col(1).dot(after_switch.linear().col(2)), 0.0, 1e-5);

            // Notification snapshot must match the post-orthogonalization state and Euler/Scale pair.
            const auto& snap = obs->snapshots.back();
            EXPECT_TRUE(snap.local_transform.matrix().isApprox(after_switch.matrix(), static_cast<RealType>(1e-5)));
            EXPECT_NEAR(snap.local_transform.linear().determinant(), 0.0, 1e-6);
            Affine3 rebuilt_snap = Affine3::Identity();
            rebuilt_snap.translation() = snap.position;
            rebuilt_snap.SetEulerAngleScaled(snap.euler_rad, snap.scale, obs->GetEulerOrder());
            EXPECT_TRUE(rebuilt_snap.matrix().isApprox(after_switch.matrix(), static_cast<RealType>(1e-4)));

            // Verify real Node3D Pack/Instantiate round-trip for the identical sequence.
            auto* serializable = Node3D::New<Node3D>();
            serializable->SetName("FlattenedNode");
            serializable->SetRotationEditMode(Node3D::RotationEditMode::RotationMatrix);
            serializable->SetEulerDegree(zc.euler_deg);
            serializable->Scale(zc.parent_scale);
            if (call_passive_reads) {
                (void)serializable->GetTransform();
                (void)serializable->GetEuler();
                (void)serializable->GetScale();
            }
            serializable->SetRotationEditMode(Node3D::RotationEditMode::Euler);
            EXPECT_TRUE(serializable->GetTransform().matrix().isApprox(
                    after_switch.matrix(), static_cast<RealType>(1e-5)));

            for (const PackedScene::PackMode mode :
                 {PackedScene::PackMode::Authoring, PackedScene::PackMode::ExpandInstances}) {
                Node3D* reloaded = pack_and_reinstantiate(serializable, mode);
                ASSERT_NE(reloaded, nullptr);
                EXPECT_TRUE(reloaded->GetTransform().matrix().isApprox(
                        after_switch.matrix(), static_cast<RealType>(1e-4)));
                EXPECT_NEAR(reloaded->GetTransform().linear().determinant(), 0.0, 1e-6);
                EXPECT_EQ(count_nonzero_orthogonal_columns(reloaded->GetTransform().linear()), zc.expected_rank);
                Node::Delete(reloaded);
            }
            Node::Delete(serializable);

            tree->GetRoot()->RemoveChild(obs);
            Node::Delete(obs);
        }
    }

    // 5. Collinear and near-collinear columns [[1, 1, 0], [0, eps, 0], [0, 0, 1]] (axis-aligned
    //    and rotated): must preserve rank / reflection sign without inflating collapsed dimensions
    //    or flipping sign across f32/f64.
    struct CollinearCase {
        double eps;
        bool expect_zeroed_in_active_precision;
    };
    const bool is_f64 = std::is_same_v<RealType, double>;
    const std::vector<CollinearCase> collinear_cases{
            {0.0, true},
            {1e-13, true},
            {-1e-13, true},
            {1e-7, !is_f64},
            {-1e-7, !is_f64},
            {1e-4, false},
            {-1e-4, false}};

    Affine3 oblique_rot = Affine3::Identity();
    oblique_rot.SetEulerAngle(
            EulerAngle{DEG_TO_RAD(22.0), DEG_TO_RAD(-31.0), DEG_TO_RAD(47.0)}, EulerOrder::SXYZ);
    const std::vector<Matrix3> prefixes{Matrix3::Identity(), oblique_rot.linear()};

    for (const Matrix3& prefix : prefixes) {
        for (const CollinearCase& cc : collinear_cases) {
            Affine3 tf = Affine3::Identity();
            tf.linear() = Matrix3::Identity();
            tf.linear()(0, 1) = static_cast<RealType>(1.0);
            tf.linear()(1, 1) = static_cast<RealType>(cc.eps);
            tf.linear() = prefix * tf.linear();

            auto* n = Node3D::New<Node3D>();
            n->SetName("CollinearNode");
            n->SetRotationEditMode(Node3D::RotationEditMode::RotationMatrix);
            n->SetTransform(tf);
            n->SetRotationEditMode(Node3D::RotationEditMode::Euler);

            const Affine3 after = n->GetTransform();
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    ASSERT_TRUE(std::isfinite(after.matrix()(r, c)));
                }
            }
            const RealType after_det = after.linear().determinant();
            const RealType expected_det = cc.expect_zeroed_in_active_precision
                    ? static_cast<RealType>(0.0)
                    : static_cast<RealType>(cc.eps);

            if (cc.expect_zeroed_in_active_precision) {
                EXPECT_EQ(after_det, static_cast<RealType>(0.0));
                EXPECT_EQ(after.linear().col(1).norm(), static_cast<RealType>(0.0));
            } else {
                const double tol = std::max(std::abs(cc.eps) * (is_f64 ? 1e-6 : 2e-2), is_f64 ? 1e-14 : 1e-6);
                EXPECT_NEAR(static_cast<double>(after_det), static_cast<double>(expected_det), tol);
                EXPECT_EQ(after_det > static_cast<RealType>(0.0), cc.eps > 0.0);
                EXPECT_EQ(after_det < static_cast<RealType>(0.0), cc.eps < 0.0);
            }

            // Re-Verify exact orthogonality of all surviving columns.
            for (int i = 0; i < 3; ++i) {
                for (int j = i + 1; j < 3; ++j) {
                    const RealType ni = after.linear().col(i).norm();
                    const RealType nj = after.linear().col(j).norm();
                    if (ni > static_cast<RealType>(0.0) && nj > static_cast<RealType>(0.0)) {
                        EXPECT_NEAR(after.linear().col(i).dot(after.linear().col(j)) / (ni * nj),
                                    0.0,
                                    is_f64 ? 1e-12 : 1e-5);
                    }
                }
            }

            for (const PackedScene::PackMode mode :
                 {PackedScene::PackMode::Authoring, PackedScene::PackMode::ExpandInstances}) {
                Node3D* reloaded = pack_and_reinstantiate(n, mode);
                ASSERT_NE(reloaded, nullptr);
                const RealType reloaded_det = reloaded->GetTransform().linear().determinant();
                if (cc.expect_zeroed_in_active_precision) {
                    EXPECT_NEAR(static_cast<double>(reloaded_det), 0.0, is_f64 ? 1e-12 : 1e-6);
                } else {
                    const double tol = std::max(std::abs(cc.eps) * (is_f64 ? 1e-5 : 5e-2), is_f64 ? 1e-14 : 1e-6);
                    EXPECT_NEAR(static_cast<double>(reloaded_det), static_cast<double>(expected_det), tol);
                    EXPECT_EQ(reloaded_det > static_cast<RealType>(0.0), cc.eps > 0.0);
                    EXPECT_EQ(reloaded_det < static_cast<RealType>(0.0), cc.eps < 0.0);
                }
                Node::Delete(reloaded);
            }
            Node::Delete(n);
        }
    }

    // 6. Non-finite transform matrix must not crash or trigger spurious orthogonalization notifications.
    {
        auto* obs = LocalTransformObserverNode3D::New<LocalTransformObserverNode3D>();
        obs->SetName("NonFiniteNode");
        tree->GetRoot()->AddChild(obs);
        obs->SetNotifyLocalTransform(true);
        obs->SetRotationEditMode(Node3D::RotationEditMode::RotationMatrix);

        Affine3 nan_tf = Affine3::Identity();
        nan_tf.linear()(0, 1) = std::numeric_limits<RealType>::quiet_NaN();
        obs->SetTransform(nan_tf);
        const std::size_t before_switch_notifs = obs->snapshots.size();
        obs->SetRotationEditMode(Node3D::RotationEditMode::Euler);
        EXPECT_EQ(obs->snapshots.size(), before_switch_notifs);
        EXPECT_TRUE(std::isnan(obs->GetTransform().linear()(0, 1)));

        tree->GetRoot()->RemoveChild(obs);
        Node::Delete(obs);
    }
}
