/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <gobot/core/registration.hpp>
#include <gobot/scene/deformable_attachment_3d.hpp>
#include <gobot/scene/node.hpp>
#include <gobot/scene/node_3d.hpp>
#include <gobot/scene/physics_coupling.hpp>
#include <gobot/scene/joint_3d.hpp>
#include <gobot/scene/link_3d.hpp>
#include <gobot/scene/light_3d.hpp>
#include <gobot/scene/robot_3d.hpp>
#include <gobot/scene/rigid_body_3d.hpp>
#include <gobot/scene/resources/packed_scene.hpp>
#include <gobot/scene/velocity_command_debug_3d.hpp>

#include <algorithm>

namespace {

const gobot::SceneState::PropertyData* FindProperty(
        const gobot::SceneState::NodeData& node,
        const std::string& name) {
    const auto property = std::find_if(
            node.properties.begin(),
            node.properties.end(),
            [&name](const gobot::SceneState::PropertyData& candidate) {
                return candidate.name == name;
            });
    return property == node.properties.end() ? nullptr : &*property;
}

} // namespace

TEST(TestPackedScene, pack_records_scene_tree_structure) {
    auto* root = gobot::Node3D::New<gobot::Node3D>();
    root->SetName("RobotRoot");

    auto* arm = gobot::Node3D::New<gobot::Node3D>();
    arm->SetName("Arm");
    root->AddChild(arm);

    auto* sensor = gobot::Node::New<gobot::Node>();
    sensor->SetName("Sensor");
    arm->AddChild(sensor);

    gobot::Ref<gobot::PackedScene> packed_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed_scene->Pack(root));

    gobot::Ref<gobot::SceneState> state = packed_scene->GetState();
    ASSERT_EQ(state->GetNodeCount(), 3);

    const auto* root_data = state->GetNodeData(0);
    ASSERT_NE(root_data, nullptr);
    EXPECT_EQ(root_data->type, "Node3D");
    EXPECT_EQ(root_data->name, "RobotRoot");
    EXPECT_EQ(root_data->parent, -1);

    const auto* arm_data = state->GetNodeData(1);
    ASSERT_NE(arm_data, nullptr);
    EXPECT_EQ(arm_data->type, "Node3D");
    EXPECT_EQ(arm_data->name, "Arm");
    EXPECT_EQ(arm_data->parent, 0);

    const auto* sensor_data = state->GetNodeData(2);
    ASSERT_NE(sensor_data, nullptr);
    EXPECT_EQ(sensor_data->type, "Node");
    EXPECT_EQ(sensor_data->name, "Sensor");
    EXPECT_EQ(sensor_data->parent, 1);

    gobot::Object::Delete(root);
}

TEST(TestPackedScene, instantiate_rebuilds_scene_tree_structure) {
    auto* root = gobot::Node3D::New<gobot::Node3D>();
    root->SetName("RobotRoot");

    auto* arm = gobot::Node3D::New<gobot::Node3D>();
    arm->SetName("Arm");
    root->AddChild(arm);

    auto* sensor = gobot::Node::New<gobot::Node>();
    sensor->SetName("Sensor");
    arm->AddChild(sensor);

    gobot::Ref<gobot::PackedScene> packed_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed_scene->Pack(root));

    gobot::Node* instance = packed_scene->Instantiate();
    ASSERT_NE(instance, nullptr);

    EXPECT_EQ(instance->GetClassStringName(), "Node3D");
    EXPECT_EQ(instance->GetName(), "RobotRoot");
    ASSERT_EQ(instance->GetChildCount(), 1);

    gobot::Node* instanced_arm = instance->GetChild(0);
    ASSERT_NE(instanced_arm, nullptr);
    EXPECT_EQ(instanced_arm->GetClassStringName(), "Node3D");
    EXPECT_EQ(instanced_arm->GetName(), "Arm");
    EXPECT_EQ(instanced_arm->GetParent(), instance);
    ASSERT_EQ(instanced_arm->GetChildCount(), 1);

    gobot::Node* instanced_sensor = instanced_arm->GetChild(0);
    ASSERT_NE(instanced_sensor, nullptr);
    EXPECT_EQ(instanced_sensor->GetClassStringName(), "Node");
    EXPECT_EQ(instanced_sensor->GetName(), "Sensor");
    EXPECT_EQ(instanced_sensor->GetParent(), instanced_arm);

    gobot::Object::Delete(root);
    gobot::Object::Delete(instance);
}

TEST(TestPackedScene, semantic_label_round_trips_as_storage_property) {
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("Root");
    root->SetSemanticLabel("vehicle");

    gobot::Ref<gobot::PackedScene> packed_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed_scene->Pack(root));
    const auto* root_data = packed_scene->GetState()->GetNodeData(0);
    ASSERT_NE(root_data, nullptr);
    const auto* semantic_label = FindProperty(*root_data, "semantic_label");
    ASSERT_NE(semantic_label, nullptr);
    EXPECT_EQ(semantic_label->value.convert<std::string>(), "vehicle");

    gobot::Node* restored = packed_scene->Instantiate();
    ASSERT_NE(restored, nullptr);
    EXPECT_EQ(restored->GetSemanticLabel(), "vehicle");

    gobot::Object::Delete(root);
    gobot::Object::Delete(restored);
}

TEST(TestPackedScene, light_shadow_settings_round_trip_as_storage_properties) {
    auto* light = gobot::Object::New<gobot::DirectionalLight3D>();
    light->SetName("sun");
    light->SetShadowEnabled(true);
    light->SetShadowBias(0.004);
    light->SetShadowNormalBias(0.03);

    gobot::Ref<gobot::PackedScene> packed_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed_scene->Pack(light));
    const auto* light_data = packed_scene->GetState()->GetNodeData(0);
    ASSERT_NE(light_data, nullptr);
    EXPECT_NE(FindProperty(*light_data, "shadow_enabled"), nullptr);
    EXPECT_NE(FindProperty(*light_data, "shadow_bias"), nullptr);
    EXPECT_NE(FindProperty(*light_data, "shadow_normal_bias"), nullptr);

    gobot::Node* restored_node = packed_scene->Instantiate();
    auto* restored = gobot::Object::PointerCastTo<gobot::DirectionalLight3D>(restored_node);
    ASSERT_NE(restored, nullptr);
    EXPECT_TRUE(restored->IsShadowEnabled());
    EXPECT_NEAR(restored->GetShadowBias(), 0.004, 1.0e-9);
    EXPECT_NEAR(restored->GetShadowNormalBias(), 0.03, 1.0e-9);

    gobot::Object::Delete(light);
    gobot::Object::Delete(restored);
}

TEST(TestPackedScene, pack_motion_robot_reads_assembly_pose_without_mutating_scene) {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");

    auto* joint = gobot::Object::New<gobot::Joint3D>();
    joint->SetName("joint");
    joint->SetJointType(gobot::JointType::Revolute);
    joint->SetAxis(gobot::Vector3::UnitZ());
    joint->SetLowerLimit(-2.0);
    joint->SetUpperLimit(2.0);
    joint->SetJointPosition(0.4);

    auto* link = gobot::Object::New<gobot::Link3D>();
    link->SetName("link");
    link->SetPosition({1.0, 0.0, 0.0});

    robot->AddChild(joint);
    joint->AddChild(link);
    robot->SetMode(gobot::RobotMode::Motion);
    joint->SetJointPosition(0.9);

    const gobot::Affine3 joint_transform_before = joint->GetTransform();
    const gobot::Affine3 link_transform_before = link->GetTransform();
    ASSERT_FALSE(link->GetPosition().isApprox(gobot::Vector3(1.0, 0.0, 0.0), CMP_EPSILON));

    gobot::Ref<gobot::PackedScene> packed_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed_scene->Pack(robot));

    EXPECT_EQ(robot->GetMode(), gobot::RobotMode::Motion);
    EXPECT_TRUE(joint->IsMotionModeEnabled());
    EXPECT_NEAR(joint->GetJointPosition(), 0.9, CMP_EPSILON);
    EXPECT_TRUE(joint->GetTransform().isApprox(joint_transform_before, CMP_EPSILON));
    EXPECT_TRUE(link->GetTransform().isApprox(link_transform_before, CMP_EPSILON));

    const gobot::Ref<gobot::SceneState> state = packed_scene->GetState();
    ASSERT_EQ(state->GetNodeCount(), 3);

    const auto* robot_data = state->GetNodeData(0);
    ASSERT_NE(robot_data, nullptr);
    const auto* mode = FindProperty(*robot_data, "mode");
    ASSERT_NE(mode, nullptr);
    EXPECT_EQ(mode->value.convert<gobot::RobotMode>(), gobot::RobotMode::Motion);

    const auto* link_data = state->GetNodeData(2);
    ASSERT_NE(link_data, nullptr);
    const auto* position = FindProperty(*link_data, "position");
    ASSERT_NE(position, nullptr);
    EXPECT_TRUE(position->value.convert<gobot::Vector3>().isApprox(
            gobot::Vector3(1.0, 0.0, 0.0),
            CMP_EPSILON));

    gobot::Object::Delete(robot);
}

TEST(TestPackedScene, preserves_affine_joint_actuator_properties) {
    auto* joint = gobot::Object::New<gobot::Joint3D>();
    joint->SetName("joint");
    joint->SetAffineActuatorEnabled(true);
    joint->SetAffineActuatorControlGain(500.0);
    joint->SetAffineActuatorForceOffset(0.25);
    joint->SetAffineActuatorPositionGain(-500.0);
    joint->SetAffineActuatorVelocityGain(1.0);
    joint->SetAffineActuatorInheritRange(0.8);

    const gobot::Ref<gobot::PackedScene> packed = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed->Pack(joint));
    gobot::Node* restored_node = packed->Instantiate();
    auto* restored = gobot::Object::PointerCastTo<gobot::Joint3D>(restored_node);
    ASSERT_NE(restored, nullptr);
    EXPECT_TRUE(restored->IsAffineActuatorEnabled());
    EXPECT_DOUBLE_EQ(restored->GetAffineActuatorControlGain(), 500.0);
    EXPECT_DOUBLE_EQ(restored->GetAffineActuatorForceOffset(), 0.25);
    EXPECT_DOUBLE_EQ(restored->GetAffineActuatorPositionGain(), -500.0);
    EXPECT_DOUBLE_EQ(restored->GetAffineActuatorVelocityGain(), 1.0);
    EXPECT_NEAR(restored->GetAffineActuatorInheritRange(), 0.8, 1.0e-6);

    gobot::Object::Delete(joint);
    gobot::Object::Delete(restored);
}

TEST(TestPackedScene, preserves_physics_coupling_properties) {
    auto* coupling = gobot::Object::New<gobot::PhysicsCoupling>();
    coupling->SetName("press_feedback");
    coupling->SetEnabled(false);
    coupling->SetTargetBodyPath(gobot::NodePath("../press"));
    coupling->SetMode(gobot::PhysicsCouplingMode::OneWay);
    coupling->SetForceScale(0.75);
    coupling->SetTorqueScale(0.25);

    const gobot::Ref<gobot::PackedScene> packed = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed->Pack(coupling));
    const gobot::SceneState::NodeData* coupling_data =
            packed->GetState()->GetNodeData(0);
    ASSERT_NE(coupling_data, nullptr);
    EXPECT_NE(FindProperty(*coupling_data, "target_body_path"), nullptr);
    EXPECT_EQ(FindProperty(*coupling_data, "rigid_link_path"), nullptr);
    gobot::Node* restored_node = packed->Instantiate();
    auto* restored = gobot::Object::PointerCastTo<gobot::PhysicsCoupling>(restored_node);
    ASSERT_NE(restored, nullptr);
    EXPECT_FALSE(restored->IsEnabled());
    EXPECT_EQ(restored->GetTargetBodyPath(), gobot::NodePath("../press"));
    EXPECT_EQ(restored->GetRigidLinkPath(), gobot::NodePath("../press"));
    EXPECT_EQ(restored->GetMode(), gobot::PhysicsCouplingMode::OneWay);
    EXPECT_DOUBLE_EQ(restored->GetForceScale(), 0.75);
    EXPECT_DOUBLE_EQ(restored->GetTorqueScale(), 0.25);

    gobot::Object::Delete(coupling);
    gobot::Object::Delete(restored);

    const gobot::Ref<gobot::PackedScene> legacy = gobot::MakeRef<gobot::PackedScene>();
    gobot::SceneState::NodeData legacy_data;
    legacy_data.type = "PhysicsCoupling";
    legacy_data.name = "legacy_press_feedback";
    legacy_data.properties.push_back(
            {"rigid_link_path", gobot::NodePath("../legacy_press/head")});
    legacy->GetState()->AddNode(legacy_data);
    gobot::Node* legacy_node = legacy->Instantiate();
    auto* legacy_coupling =
            gobot::Object::PointerCastTo<gobot::PhysicsCoupling>(legacy_node);
    ASSERT_NE(legacy_coupling, nullptr);
    EXPECT_EQ(legacy_coupling->GetTargetBodyPath(),
              gobot::NodePath("../legacy_press/head"));
    gobot::Object::Delete(legacy_coupling);
}

TEST(TestPackedScene, preserves_standalone_rigid_body_properties) {
    auto* body = gobot::Object::New<gobot::RigidBody3D>();
    body->SetName("fixture");
    body->SetPosition({1.0, 2.0, 3.0});
    body->SetHasInertial(true);
    body->SetMass(0.5);
    body->SetCenterOfMass({0.01, 0.02, 0.03});
    body->SetInertiaDiagonal({0.1, 0.2, 0.3});

    const gobot::Ref<gobot::PackedScene> packed = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed->Pack(body));
    gobot::Node* restored_node = packed->Instantiate();
    auto* restored = gobot::Object::PointerCastTo<gobot::RigidBody3D>(restored_node);
    ASSERT_NE(restored, nullptr);
    EXPECT_TRUE(restored->HasInertial());
    EXPECT_DOUBLE_EQ(restored->GetMass(), 0.5);
    EXPECT_TRUE(restored->GetPosition().isApprox(gobot::Vector3(1.0, 2.0, 3.0)));
    EXPECT_TRUE(restored->GetCenterOfMass().isApprox(
            gobot::Vector3(0.01, 0.02, 0.03)));
    EXPECT_TRUE(restored->GetInertiaDiagonal().isApprox(
            gobot::Vector3(0.1, 0.2, 0.3)));

    gobot::Object::Delete(body);
    gobot::Object::Delete(restored);
}

TEST(TestPackedScene, preserves_deformable_attachment_properties) {
    auto* attachment = gobot::Object::New<gobot::DeformableAttachment3D>();
    attachment->SetName("rope_grip");
    attachment->SetEnabled(false);
    attachment->SetDeformableBodyPath(gobot::NodePath("../rope"));
    attachment->SetRigidLinkPath(gobot::NodePath("../robot/gripper"));
    attachment->SetVertexIndices({0, 2, 4});
    attachment->SetStrengthRate(350.0);

    const gobot::Ref<gobot::PackedScene> packed = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed->Pack(attachment));
    gobot::Node* restored_node = packed->Instantiate();
    auto* restored =
            gobot::Object::PointerCastTo<gobot::DeformableAttachment3D>(
                    restored_node);
    ASSERT_NE(restored, nullptr);
    EXPECT_FALSE(restored->IsEnabled());
    EXPECT_EQ(restored->GetDeformableBodyPath(), gobot::NodePath("../rope"));
    EXPECT_EQ(restored->GetRigidLinkPath(), gobot::NodePath("../robot/gripper"));
    EXPECT_EQ(restored->GetVertexIndices(),
              (std::vector<std::uint32_t>{0, 2, 4}));
    EXPECT_DOUBLE_EQ(restored->GetStrengthRate(), 350.0);

    gobot::Object::Delete(attachment);
    gobot::Object::Delete(restored);
}

TEST(TestPackedScene, velocity_command_debug_packs_config_without_runtime_state) {
    auto* root = gobot::Node3D::New<gobot::Node3D>();
    root->SetName("Root");

    auto* debug = gobot::Node3D::New<gobot::VelocityCommandDebug3D>();
    debug->SetName("velocity_debug");
    debug->SetArrowScale(0.75);
    debug->SetZOffset(0.35);
    debug->SetShowYawRate(false);
    debug->SetCommandLinearVelocity({1.0, 2.0, 0.0});
    debug->SetCommandYawRate(0.4);
    debug->SetMeasuredLinearVelocity({0.5, 0.25, 0.0});
    debug->SetMeasuredYawRate(0.2);
    debug->SetPolicyLoaded(true);
    debug->SetInputFocused(true);
    debug->SetActionNorm(3.0);
    root->AddChild(debug);

    gobot::Ref<gobot::PackedScene> packed_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed_scene->Pack(root));

    gobot::Ref<gobot::SceneState> state = packed_scene->GetState();
    ASSERT_EQ(state->GetNodeCount(), 2);
    const auto* debug_data = state->GetNodeData(1);
    ASSERT_NE(debug_data, nullptr);
    EXPECT_EQ(debug_data->type, "VelocityCommandDebug3D");

    auto has_property = [debug_data](const std::string& name) {
        return std::any_of(debug_data->properties.begin(),
                           debug_data->properties.end(),
                           [&name](const gobot::SceneState::PropertyData& property) {
                               return property.name == name;
                           });
    };

    EXPECT_TRUE(has_property("arrow_scale"));
    EXPECT_TRUE(has_property("z_offset"));
    EXPECT_TRUE(has_property("show_yaw_rate"));
    EXPECT_FALSE(has_property("command_linear_velocity"));
    EXPECT_FALSE(has_property("command_yaw_rate"));
    EXPECT_FALSE(has_property("measured_linear_velocity"));
    EXPECT_FALSE(has_property("measured_yaw_rate"));
    EXPECT_FALSE(has_property("velocity_error"));
    EXPECT_FALSE(has_property("policy_loaded"));
    EXPECT_FALSE(has_property("input_focused"));
    EXPECT_FALSE(has_property("action_norm"));

    gobot::Node* instance = packed_scene->Instantiate();
    ASSERT_NE(instance, nullptr);
    ASSERT_EQ(instance->GetChildCount(), 1);
    auto* instanced_debug = gobot::Object::PointerCastTo<gobot::VelocityCommandDebug3D>(instance->GetChild(0));
    ASSERT_NE(instanced_debug, nullptr);
    EXPECT_NEAR(instanced_debug->GetArrowScale(), 0.75, 1.0e-6);
    EXPECT_NEAR(instanced_debug->GetZOffset(), 0.35, 1.0e-6);
    EXPECT_FALSE(instanced_debug->ShouldShowYawRate());
    EXPECT_TRUE(instanced_debug->GetCommandLinearVelocity().isZero());
    EXPECT_DOUBLE_EQ(instanced_debug->GetCommandYawRate(), 0.0);
    EXPECT_TRUE(instanced_debug->GetMeasuredLinearVelocity().isZero());
    EXPECT_DOUBLE_EQ(instanced_debug->GetMeasuredYawRate(), 0.0);
    EXPECT_FALSE(instanced_debug->IsPolicyLoaded());
    EXPECT_FALSE(instanced_debug->IsInputFocused());
    EXPECT_DOUBLE_EQ(instanced_debug->GetActionNorm(), 0.0);

    gobot::Object::Delete(root);
    gobot::Object::Delete(instance);
}

namespace gobot {
namespace {

class CustomSerializationHookNode : public Node {
    GOBCLASS(CustomSerializationHookNode, Node)

public:
    CustomSerializationHookNode() { ++s_live_count_; }
    ~CustomSerializationHookNode() override { --s_live_count_; }

    static int LiveCount() { return s_live_count_; }

    void SetFirstValue(int value) {
        first_value_ = value;
        restore_log_.push_back("first_value");
    }
    [[nodiscard]] int GetFirstValue() const { return first_value_; }

    void SetSecondValue(int value) {
        second_value_ = value;
        restore_log_.push_back("second_value");
    }
    [[nodiscard]] int GetSecondValue() const { return second_value_; }

    void SetDeferredFlag(bool value) {
        deferred_flag_ = value;
        child_count_when_deferred_applied_ = GetChildCount();
        restore_log_.push_back("deferred_flag");
    }
    [[nodiscard]] bool GetDeferredFlag() const { return deferred_flag_; }

    void SetSkippedValue(std::string value) { skipped_value_ = std::move(value); }
    [[nodiscard]] const std::string& GetSkippedValue() const { return skipped_value_; }

    void SetOverriddenValue(std::string value) { overridden_value_ = std::move(value); }
    [[nodiscard]] const std::string& GetOverriddenValue() const { return overridden_value_; }

    void SetChildLabelOverride(std::string value) { child_label_override_ = std::move(value); }
    [[nodiscard]] const std::vector<std::string>& GetRestoreLog() const { return restore_log_; }
    [[nodiscard]] std::size_t GetChildCountWhenDeferredApplied() const {
        return child_count_when_deferred_applied_;
    }

    PropertySerializationAction ResolveSerializedProperty(
            const std::string& property_name,
            Variant* out_value) const override {
        if (property_name == "skipped_value") {
            return PropertySerializationAction::Skip;
        }
        if (property_name == "overridden_value") {
            if (out_value != nullptr) {
                *out_value = Variant(std::string("serialized_override"));
            }
            return PropertySerializationAction::Override;
        }
        return Node::ResolveSerializedProperty(property_name, out_value);
    }

    PropertySerializationAction ResolveChildSerializedProperty(
            const Node* child,
            const std::string& property_name,
            Variant* out_value) const override {
        if (child != nullptr &&
            !child_label_override_.empty() &&
            property_name == "semantic_label") {
            if (out_value != nullptr) {
                *out_value = Variant(child_label_override_);
            }
            return PropertySerializationAction::Override;
        }
        return Node::ResolveChildSerializedProperty(child, property_name, out_value);
    }

private:
    int first_value_ = 0;
    int second_value_ = 0;
    bool deferred_flag_ = false;
    std::string skipped_value_ = "omit_me";
    std::string overridden_value_ = "live_value";
    std::string child_label_override_;
    std::vector<std::string> restore_log_;
    std::size_t child_count_when_deferred_applied_ = 0;
    inline static int s_live_count_ = 0;
};

} // namespace
} // namespace gobot

GOBOT_REGISTRATION {
    Class_<CustomSerializationHookNode>("CustomSerializationHookNode")
            .constructor()(CtorAsRawPtr)
            .property("first_value",
                      &CustomSerializationHookNode::GetFirstValue,
                      &CustomSerializationHookNode::SetFirstValue)(
                    AddMetaPropertyInfo(PropertyInfo().SetRestorePriority(5)))
            .property("second_value",
                      &CustomSerializationHookNode::GetSecondValue,
                      &CustomSerializationHookNode::SetSecondValue)(
                    AddMetaPropertyInfo(PropertyInfo().SetRestorePriority(35)))
            .property("deferred_flag",
                      &CustomSerializationHookNode::GetDeferredFlag,
                      &CustomSerializationHookNode::SetDeferredFlag)(
                    AddMetaPropertyInfo(PropertyInfo().SetDeferredRestore(true)))
            .property("skipped_value",
                      &CustomSerializationHookNode::GetSkippedValue,
                      &CustomSerializationHookNode::SetSkippedValue)
            .property("overridden_value",
                      &CustomSerializationHookNode::GetOverriddenValue,
                      &CustomSerializationHookNode::SetOverriddenValue);
}

TEST(TestPackedScene, custom_node_hooks_and_restore_metadata_drive_pack_and_instantiate) {
    auto* parent = gobot::Object::New<gobot::CustomSerializationHookNode>();
    parent->SetName("HookParent");
    parent->SetFirstValue(11);
    parent->SetSecondValue(22);
    parent->SetDeferredFlag(true);
    parent->SetSkippedValue("should_not_be_packed");
    parent->SetOverriddenValue("live_runtime_value");
    parent->SetChildLabelOverride("parent_enforced_label");

    auto* child = gobot::Object::New<gobot::Node>();
    child->SetName("HookChild");
    child->SetSemanticLabel("live_child_label");
    parent->AddChild(child);

    gobot::Ref<gobot::PackedScene> packed = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed->Pack(parent));
    ASSERT_EQ(packed->GetState()->GetNodeCount(), 2);

    const auto* parent_data = packed->GetState()->GetNodeData(0);
    ASSERT_NE(parent_data, nullptr);
    EXPECT_EQ(FindProperty(*parent_data, "skipped_value"), nullptr);
    const auto* overridden_prop = FindProperty(*parent_data, "overridden_value");
    ASSERT_NE(overridden_prop, nullptr);
    EXPECT_EQ(overridden_prop->value.convert<std::string>(), "serialized_override");

    const auto* child_data = packed->GetState()->GetNodeData(1);
    ASSERT_NE(child_data, nullptr);
    const auto* child_label_prop = FindProperty(*child_data, "semantic_label");
    ASSERT_NE(child_label_prop, nullptr);
    EXPECT_EQ(child_label_prop->value.convert<std::string>(), "parent_enforced_label");

    // Deliberately build a SceneState with reverse property order to verify metadata priority & deferred restore.
    gobot::Ref<gobot::PackedScene> ordered_scene = gobot::MakeRef<gobot::PackedScene>();
    gobot::SceneState::NodeData ordered_parent;
    ordered_parent.type = "CustomSerializationHookNode";
    ordered_parent.name = "OrderedParent";
    ordered_parent.parent = -1;
    ordered_parent.properties.push_back({"deferred_flag", true});
    ordered_parent.properties.push_back({"second_value", 200});
    ordered_parent.properties.push_back({"first_value", 100});
    ordered_scene->GetState()->AddNode(ordered_parent);

    gobot::SceneState::NodeData ordered_child;
    ordered_child.type = "Node";
    ordered_child.name = "OrderedChild";
    ordered_child.parent = 0;
    ordered_scene->GetState()->AddNode(ordered_child);

    gobot::Node* restored_root = ordered_scene->Instantiate();
    auto* restored_parent = gobot::Object::PointerCastTo<gobot::CustomSerializationHookNode>(restored_root);
    ASSERT_NE(restored_parent, nullptr);
    EXPECT_EQ(restored_parent->GetFirstValue(), 100);
    EXPECT_EQ(restored_parent->GetSecondValue(), 200);
    EXPECT_TRUE(restored_parent->GetDeferredFlag());
    EXPECT_EQ(restored_parent->GetChildCountWhenDeferredApplied(), 1);
    EXPECT_EQ(restored_parent->GetRestoreLog(),
              (std::vector<std::string>{"first_value", "second_value", "deferred_flag"}));

    gobot::Object::Delete(parent);
    gobot::Object::Delete(restored_root);
}

TEST(TestPackedScene, deferred_restore_failure_cleans_up_tree_and_returns_null) {
    const int live_before = gobot::CustomSerializationHookNode::LiveCount();

    gobot::Ref<gobot::PackedScene> scene = gobot::MakeRef<gobot::PackedScene>();

    gobot::SceneState::NodeData root_data;
    root_data.type = "CustomSerializationHookNode";
    root_data.name = "Root";
    root_data.parent = -1;
    root_data.properties.push_back({"first_value", 7});
    // Non-convertible value forces deferred Node::Set("deferred_flag", ...) to fail after tree assembly.
    root_data.properties.push_back({"deferred_flag", gobot::Variant(std::vector<int>{1, 2})});
    scene->GetState()->AddNode(root_data);

    gobot::SceneState::NodeData child_data;
    child_data.type = "CustomSerializationHookNode";
    child_data.name = "Child";
    child_data.parent = 0;
    child_data.properties.push_back({"first_value", 9});
    scene->GetState()->AddNode(child_data);

    gobot::SceneState::NodeData grandchild_data;
    grandchild_data.type = "CustomSerializationHookNode";
    grandchild_data.name = "GrandChild";
    grandchild_data.parent = 1;
    scene->GetState()->AddNode(grandchild_data);

    gobot::Node* restored = scene->Instantiate();
    EXPECT_EQ(restored, nullptr);
    EXPECT_EQ(gobot::CustomSerializationHookNode::LiveCount(), live_before);
}

TEST(TestPackedScene, joint_restore_order_applies_limits_before_positions_when_reversed) {
    gobot::Ref<gobot::PackedScene> scene = gobot::MakeRef<gobot::PackedScene>();
    gobot::SceneState::NodeData joint_data;
    joint_data.type = "Joint3D";
    joint_data.name = "elbow";
    joint_data.parent = -1;
    joint_data.properties.push_back({"joint_position", 5.0});
    joint_data.properties.push_back({"initial_position", -5.0});
    joint_data.properties.push_back({"upper_limit", 1.25});
    joint_data.properties.push_back({"lower_limit", -0.75});
    joint_data.properties.push_back({"joint_type", gobot::JointType::Revolute});
    scene->GetState()->AddNode(joint_data);

    gobot::Node* restored_node = scene->Instantiate();
    auto* restored = gobot::Object::PointerCastTo<gobot::Joint3D>(restored_node);
    ASSERT_NE(restored, nullptr);
    EXPECT_EQ(restored->GetJointType(), gobot::JointType::Revolute);
    EXPECT_DOUBLE_EQ(restored->GetLowerLimit(), -0.75);
    EXPECT_DOUBLE_EQ(restored->GetUpperLimit(), 1.25);
    EXPECT_DOUBLE_EQ(restored->GetJointPosition(), 1.25);
    EXPECT_DOUBLE_EQ(restored->GetInitialPosition(), -0.75);

    gobot::Object::Delete(restored);
}

TEST(TestPackedScene, pack_mode_expand_instances_flattens_nested_instances_without_mutating_source_tree) {
    auto* hand_prefab_root = gobot::Object::New<gobot::Node3D>();
    hand_prefab_root->SetName("Hand");
    auto* finger = gobot::Object::New<gobot::Node3D>();
    finger->SetName("Finger");
    finger->SetPosition({0.1, 0.2, 0.3});
    hand_prefab_root->AddChild(finger);
    gobot::Ref<gobot::PackedScene> hand_prefab = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(hand_prefab->Pack(hand_prefab_root));
    gobot::Object::Delete(hand_prefab_root);

    auto* robot_prefab_root = gobot::Object::New<gobot::Node3D>();
    robot_prefab_root->SetName("Robot");
    gobot::Node* hand_in_robot = hand_prefab->Instantiate();
    ASSERT_NE(hand_in_robot, nullptr);
    hand_in_robot->SetSceneInstance(hand_prefab);
    robot_prefab_root->AddChild(hand_in_robot);
    gobot::Ref<gobot::PackedScene> robot_prefab = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(robot_prefab->Pack(robot_prefab_root));
    gobot::Object::Delete(robot_prefab_root);

    auto* world = gobot::Object::New<gobot::Node3D>();
    world->SetName("World");
    gobot::Node* robot_instance = robot_prefab->Instantiate();
    ASSERT_NE(robot_instance, nullptr);
    robot_instance->SetName("RobotA");
    robot_instance->SetSceneInstance(robot_prefab);
    world->AddChild(robot_instance);

    ASSERT_EQ(robot_instance->GetChildCount(), 1);
    gobot::Node* nested_hand = robot_instance->GetChild(0);
    ASSERT_NE(nested_hand, nullptr);
    ASSERT_EQ(nested_hand->GetSceneInstance().Get(), hand_prefab.Get());
    ASSERT_EQ(nested_hand->GetChildCount(), 1);
    auto* nested_finger = gobot::Object::PointerCastTo<gobot::Node3D>(nested_hand->GetChild(0));
    ASSERT_NE(nested_finger, nullptr);
    nested_finger->SetPosition({1.5, 2.5, 3.5});

    // Authoring mode keeps the black-box instance boundary at RobotA.
    gobot::Ref<gobot::PackedScene> authoring_pack = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(authoring_pack->Pack(world, gobot::PackedScene::PackMode::Authoring));
    ASSERT_EQ(authoring_pack->GetState()->GetNodeCount(), 2);
    EXPECT_EQ(authoring_pack->GetState()->GetNodeInstance(1).Get(), robot_prefab.Get());

    // ExpandInstances mode packs all live descendants without clearing scene_instance on the source tree.
    gobot::Ref<gobot::PackedScene> expanded_pack = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(expanded_pack->Pack(world, gobot::PackedScene::PackMode::ExpandInstances));
    ASSERT_EQ(expanded_pack->GetState()->GetNodeCount(), 4);
    for (std::size_t i = 0; i < expanded_pack->GetState()->GetNodeCount(); ++i) {
        EXPECT_FALSE(expanded_pack->GetState()->GetNodeInstance(i).IsValid());
    }

    // Verify source tree instance metadata remained untouched.
    EXPECT_EQ(robot_instance->GetSceneInstance().Get(), robot_prefab.Get());
    EXPECT_EQ(nested_hand->GetSceneInstance().Get(), hand_prefab.Get());

    // Verify expanded instantiation preserves live descendant edits.
    gobot::Node* runtime_world = expanded_pack->Instantiate();
    ASSERT_NE(runtime_world, nullptr);
    ASSERT_EQ(runtime_world->GetChildCount(), 1);
    gobot::Node* runtime_robot = runtime_world->GetChild(0);
    EXPECT_EQ(runtime_robot->GetName(), "RobotA");
    EXPECT_FALSE(runtime_robot->GetSceneInstance().IsValid());
    ASSERT_EQ(runtime_robot->GetChildCount(), 1);
    gobot::Node* runtime_hand = runtime_robot->GetChild(0);
    EXPECT_EQ(runtime_hand->GetName(), "Hand");
    EXPECT_FALSE(runtime_hand->GetSceneInstance().IsValid());
    ASSERT_EQ(runtime_hand->GetChildCount(), 1);
    auto* runtime_finger = gobot::Object::PointerCastTo<gobot::Node3D>(runtime_hand->GetChild(0));
    ASSERT_NE(runtime_finger, nullptr);
    EXPECT_TRUE(runtime_finger->GetPosition().isApprox(gobot::Vector3(1.5, 2.5, 3.5), CMP_EPSILON));

    gobot::Object::Delete(world);
    gobot::Object::Delete(runtime_world);
}
