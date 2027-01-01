/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <gobot/core/config/project_setting.hpp>
#include <gobot/core/registration.hpp>
#include <gobot/rendering/render_server.hpp>
#include <gobot/scene/camera_3d.hpp>
#include <gobot/scene/deformable_attachment_3d.hpp>
#include <gobot/scene/node.hpp>
#include <gobot/scene/node_3d.hpp>
#include <gobot/scene/physics_coupling.hpp>
#include <gobot/scene/joint_3d.hpp>
#include <gobot/scene/link_3d.hpp>
#include <gobot/scene/light_3d.hpp>
#include <gobot/scene/mesh_instance_3d.hpp>
#include <gobot/scene/robot_3d.hpp>
#include <gobot/scene/rigid_body_3d.hpp>
#include <gobot/scene/scene_command.hpp>
#include <gobot/scene/sensor_3d.hpp>
#include <gobot/scene/resources/array_mesh.hpp>
#include <gobot/scene/resources/material.hpp>
#include <gobot/scene/resources/packed_scene.hpp>
#include <gobot/scene/resources/primitive_mesh.hpp>
#include <gobot/scene/velocity_command_debug_3d.hpp>

#include <algorithm>
#include <filesystem>
#include <limits>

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
    CustomSerializationHookNode() {
        ++s_live_count_;
        ++s_ctor_count_;
    }
    ~CustomSerializationHookNode() override { --s_live_count_; }

    static int LiveCount() { return s_live_count_; }
    static int CtorCount() { return s_ctor_count_; }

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
    inline static int s_ctor_count_ = 0;
};

class SilentRejectSetterNode : public Node {
    GOBCLASS(SilentRejectSetterNode, Node)

public:
    void SetPositiveValue(double value) {
        if (value < 0.0) {
            return;
        }
        positive_value_ = value;
    }

    [[nodiscard]] double GetPositiveValue() const { return positive_value_; }

private:
    double positive_value_ = 10.0;
};

} // namespace
} // namespace gobot

GOBOT_REGISTRATION {
    Class_<SilentRejectSetterNode>("SilentRejectSetterNode")
            .constructor()(CtorAsRawPtr)
            .property("positive_value",
                      &SilentRejectSetterNode::GetPositiveValue,
                      &SilentRejectSetterNode::SetPositiveValue);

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

namespace {

gobot::Ref<gobot::PackedScene> BuildRobotKneePrefab(double knee_stiffness, double knee_damping) {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("G1");

    auto* pelvis = gobot::Object::New<gobot::Link3D>();
    pelvis->SetName("pelvis");
    robot->AddChild(pelvis);

    auto* knee = gobot::Object::New<gobot::Joint3D>();
    knee->SetName("left_knee_joint");
    knee->SetJointType(gobot::JointType::Revolute);
    knee->SetDriveStiffness(knee_stiffness);
    knee->SetDriveDamping(knee_damping);
    pelvis->AddChild(knee);

    auto prefab = gobot::MakeRef<gobot::PackedScene>();
    EXPECT_TRUE(prefab->Pack(robot));
    gobot::Object::Delete(robot);
    return prefab;
}

void UpdateRobotKneePrefab(
        const gobot::Ref<gobot::PackedScene>& prefab,
        double knee_stiffness,
        double knee_damping,
        const std::string& knee_name = "left_knee_joint") {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("G1");

    auto* pelvis = gobot::Object::New<gobot::Link3D>();
    pelvis->SetName("pelvis");
    robot->AddChild(pelvis);

    auto* knee = gobot::Object::New<gobot::Joint3D>();
    knee->SetName(knee_name);
    knee->SetJointType(gobot::JointType::Revolute);
    knee->SetDriveStiffness(knee_stiffness);
    knee->SetDriveDamping(knee_damping);
    pelvis->AddChild(knee);

    ASSERT_TRUE(prefab->Pack(robot));
    gobot::Object::Delete(robot);
}

} // namespace

TEST(TestPackedScene, p11_two_robot_explicit_equal_to_source_override_and_isolation) {
    gobot::Ref<gobot::PackedScene> robot_prefab = BuildRobotKneePrefab(100.0, 4.0);

    auto* world = gobot::Object::New<gobot::Node3D>();
    world->SetName("World");

    gobot::Node* robot_a = robot_prefab->Instantiate();
    ASSERT_NE(robot_a, nullptr);
    robot_a->SetName("Robot_A");
    robot_a->SetSceneInstance(robot_prefab);
    world->AddChild(robot_a);

    gobot::Node* robot_b = robot_prefab->Instantiate();
    ASSERT_NE(robot_b, nullptr);
    robot_b->SetName("Robot_B");
    robot_b->SetSceneInstance(robot_prefab);
    world->AddChild(robot_b);

    const gobot::NodePath knee_path("pelvis/left_knee_joint");
    // Robot_A explicitly authors drive_stiffness = 100.0 (identical to the source asset value).
    ASSERT_TRUE(robot_a->SetPropertyOverride(knee_path, "drive_stiffness", 100.0));
    EXPECT_TRUE(robot_a->HasPropertyOverride(knee_path, "drive_stiffness"));
    EXPECT_FALSE(robot_b->HasPropertyOverride(knee_path, "drive_stiffness"));
    EXPECT_DOUBLE_EQ(robot_a->GetInheritedProperty(knee_path, "drive_stiffness").convert<double>(), 100.0);

    gobot::Ref<gobot::PackedScene> world_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(world_scene->Pack(world, gobot::PackedScene::PackMode::Authoring));

    // Update source robot asset: drive_stiffness 100 -> 120, drive_damping 4 -> 9.
    UpdateRobotKneePrefab(robot_prefab, 120.0, 9.0);
    EXPECT_DOUBLE_EQ(robot_a->GetInheritedProperty(knee_path, "drive_stiffness").convert<double>(), 120.0);
    EXPECT_DOUBLE_EQ(robot_b->GetInheritedProperty(knee_path, "drive_stiffness").convert<double>(), 120.0);

    gobot::Node* restored_world = world_scene->Instantiate();
    ASSERT_NE(restored_world, nullptr);

    gobot::Node* restored_a = restored_world->GetNodeOrNull(gobot::NodePath("Robot_A"));
    gobot::Node* restored_b = restored_world->GetNodeOrNull(gobot::NodePath("Robot_B"));
    ASSERT_NE(restored_a, nullptr);
    ASSERT_NE(restored_b, nullptr);

    auto* knee_a = gobot::Object::PointerCastTo<gobot::Joint3D>(restored_a->GetNodeOrNull(knee_path));
    auto* knee_b = gobot::Object::PointerCastTo<gobot::Joint3D>(restored_b->GetNodeOrNull(knee_path));
    ASSERT_NE(knee_a, nullptr);
    ASSERT_NE(knee_b, nullptr);

    // Robot_A preserves explicit 100 while inheriting updated damping 9; Robot_B inherits both 120 and 9.
    EXPECT_DOUBLE_EQ(knee_a->GetDriveStiffness(), 100.0);
    EXPECT_DOUBLE_EQ(knee_a->GetDriveDamping(), 9.0);
    EXPECT_TRUE(restored_a->HasPropertyOverride(knee_path, "drive_stiffness"));
    EXPECT_FALSE(restored_a->HasPropertyOverride(knee_path, "drive_damping"));
    EXPECT_DOUBLE_EQ(restored_a->GetInheritedProperty(knee_path, "drive_stiffness").convert<double>(), 120.0);

    EXPECT_DOUBLE_EQ(knee_b->GetDriveStiffness(), 120.0);
    EXPECT_DOUBLE_EQ(knee_b->GetDriveDamping(), 9.0);
    EXPECT_FALSE(restored_b->HasPropertyOverride(knee_path, "drive_stiffness"));

    // Clearing the override on Robot_A immediately reverts it to the updated inherited value (120).
    ASSERT_TRUE(restored_a->ClearPropertyOverride(knee_path, "drive_stiffness"));
    EXPECT_FALSE(restored_a->HasPropertyOverride(knee_path, "drive_stiffness"));
    EXPECT_DOUBLE_EQ(knee_a->GetDriveStiffness(), 120.0);

    gobot::Object::Delete(world);
    gobot::Object::Delete(restored_world);
}

TEST(TestPackedScene, p11_three_instance_selective_inheritance_and_revert) {
    gobot::Ref<gobot::PackedScene> robot_prefab = BuildRobotKneePrefab(100.0, 4.0);
    const gobot::NodePath knee_path("pelvis/left_knee_joint");

    auto* world = gobot::Object::New<gobot::Node3D>();
    world->SetName("World");

    auto add_robot = [&](const std::string& name) -> gobot::Node* {
        gobot::Node* inst = robot_prefab->Instantiate();
        EXPECT_NE(inst, nullptr);
        inst->SetName(name);
        inst->SetSceneInstance(robot_prefab);
        world->AddChild(inst);
        return inst;
    };

    gobot::Node* robot_a = add_robot("Robot_A");
    gobot::Node* robot_b = add_robot("Robot_B");
    gobot::Node* robot_c = add_robot("Robot_C");
    ASSERT_TRUE(robot_a->SetPropertyOverride(knee_path, "drive_stiffness", 80.0));
    ASSERT_TRUE(robot_b->SetPropertyOverride(knee_path, "drive_stiffness", 120.0));
    ASSERT_FALSE(robot_c->HasPropertyOverride(knee_path, "drive_stiffness"));

    gobot::Ref<gobot::PackedScene> world_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(world_scene->Pack(world));

    UpdateRobotKneePrefab(robot_prefab, 150.0, 9.0);

    gobot::Node* restored = world_scene->Instantiate();
    ASSERT_NE(restored, nullptr);
    auto* knee_a = gobot::Object::PointerCastTo<gobot::Joint3D>(
            restored->GetNodeOrNull(gobot::NodePath("Robot_A/pelvis/left_knee_joint")));
    auto* knee_b = gobot::Object::PointerCastTo<gobot::Joint3D>(
            restored->GetNodeOrNull(gobot::NodePath("Robot_B/pelvis/left_knee_joint")));
    auto* knee_c = gobot::Object::PointerCastTo<gobot::Joint3D>(
            restored->GetNodeOrNull(gobot::NodePath("Robot_C/pelvis/left_knee_joint")));
    ASSERT_NE(knee_a, nullptr);
    ASSERT_NE(knee_b, nullptr);
    ASSERT_NE(knee_c, nullptr);

    EXPECT_DOUBLE_EQ(knee_a->GetDriveStiffness(), 80.0);
    EXPECT_DOUBLE_EQ(knee_a->GetDriveDamping(), 9.0);
    EXPECT_DOUBLE_EQ(knee_b->GetDriveStiffness(), 120.0);
    EXPECT_DOUBLE_EQ(knee_b->GetDriveDamping(), 9.0);
    EXPECT_DOUBLE_EQ(knee_c->GetDriveStiffness(), 150.0);
    EXPECT_DOUBLE_EQ(knee_c->GetDriveDamping(), 9.0);

    gobot::Node* restored_b = restored->GetNodeOrNull(gobot::NodePath("Robot_B"));
    ASSERT_NE(restored_b, nullptr);
    restored_b->ClearAllPropertyOverrides();
    EXPECT_TRUE(restored_b->GetPropertyOverrides().empty());
    EXPECT_DOUBLE_EQ(knee_b->GetDriveStiffness(), 150.0);

    gobot::Object::Delete(world);
    gobot::Object::Delete(restored);
}

TEST(TestPackedScene, p11_outermost_instance_ownership_and_nested_inheritance) {
    // Innermost prefab: Gripper -> finger_joint (stiffness 30, damping 2).
    auto build_hand = [](double stiffness, double damping) {
        auto* root = gobot::Object::New<gobot::Node3D>();
        root->SetName("GripperRoot");
        auto* finger = gobot::Object::New<gobot::Joint3D>();
        finger->SetName("finger_joint");
        finger->SetDriveStiffness(stiffness);
        finger->SetDriveDamping(damping);
        root->AddChild(finger);
        auto packed = gobot::MakeRef<gobot::PackedScene>();
        EXPECT_TRUE(packed->Pack(root));
        gobot::Object::Delete(root);
        return packed;
    };
    gobot::Ref<gobot::PackedScene> hand_prefab = build_hand(30.0, 2.0);

    // Middle prefab: Robot -> arm -> Hand (instance of hand_prefab with nested override stiffness = 50).
    auto* robot_edit_root = gobot::Object::New<gobot::Node3D>();
    robot_edit_root->SetName("Robot");
    auto* arm = gobot::Object::New<gobot::Node3D>();
    arm->SetName("arm");
    robot_edit_root->AddChild(arm);
    gobot::Node* hand_in_robot = hand_prefab->Instantiate();
    ASSERT_NE(hand_in_robot, nullptr);
    hand_in_robot->SetName("Hand");
    hand_in_robot->SetSceneInstance(hand_prefab);
    arm->AddChild(hand_in_robot);

    gobot::Node* edit_finger = hand_in_robot->GetNodeOrNull(gobot::NodePath("finger_joint"));
    ASSERT_NE(edit_finger, nullptr);
    const auto inner_target = gobot::Node::ResolvePropertyOverrideTarget(edit_finger, robot_edit_root);
    ASSERT_TRUE(inner_target.IsValid());
    EXPECT_EQ(inner_target.instance_root, hand_in_robot);
    EXPECT_EQ(static_cast<std::string>(inner_target.target_path), "finger_joint");
    ASSERT_TRUE(inner_target.instance_root->SetPropertyOverride(inner_target.target_path, "drive_stiffness", 50.0));

    gobot::Ref<gobot::PackedScene> robot_prefab = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(robot_prefab->Pack(robot_edit_root));
    gobot::Object::Delete(robot_edit_root);

    // Outer world: World -> Robot_A (instance of robot_prefab) -> arm -> Hand -> finger_joint.
    auto* world = gobot::Object::New<gobot::Node3D>();
    world->SetName("World");
    auto* camera = gobot::Object::New<gobot::Node3D>();
    camera->SetName("Camera");
    world->AddChild(camera);
    gobot::Node* robot_a = robot_prefab->Instantiate();
    ASSERT_NE(robot_a, nullptr);
    robot_a->SetName("Robot_A");
    robot_a->SetSceneInstance(robot_prefab);
    world->AddChild(robot_a);

    // Unrelated node outside World must not resolve when bounded by world.
    auto* outside_node = gobot::Object::New<gobot::Node3D>();
    outside_node->SetName("Outside");
    EXPECT_EQ(gobot::Node::FindOutermostSceneInstance(outside_node, world), nullptr);
    EXPECT_EQ(gobot::Node::FindOutermostSceneInstance(camera, world), nullptr);
    gobot::Object::Delete(outside_node);

    gobot::Node* world_finger = robot_a->GetNodeOrNull(gobot::NodePath("arm/Hand/finger_joint"));
    ASSERT_NE(world_finger, nullptr);
    const auto outer_target = gobot::Node::ResolvePropertyOverrideTarget(world_finger, world);
    ASSERT_TRUE(outer_target.IsValid());
    EXPECT_EQ(outer_target.instance_root, robot_a);
    EXPECT_EQ(static_cast<std::string>(outer_target.target_path), "arm/Hand/finger_joint");

    // Inherited value on Robot_A must include robot_prefab's nested override (50), not raw hand_prefab (30).
    EXPECT_DOUBLE_EQ(robot_a->GetInheritedProperty(outer_target.target_path, "drive_stiffness").convert<double>(), 50.0);
    EXPECT_DOUBLE_EQ(robot_a->GetInheritedProperty(outer_target.target_path, "drive_damping").convert<double>(), 2.0);

    // Apply outer world override on Robot_A.
    ASSERT_TRUE(outer_target.instance_root->SetPropertyOverride(outer_target.target_path, "drive_stiffness", 85.0));

    gobot::Ref<gobot::PackedScene> world_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(world_scene->Pack(world));

    // Update innermost hand_prefab damping 2 -> 7.5; nested dependency cache must invalidate automatically.
    {
        auto* updated_hand = gobot::Object::New<gobot::Node3D>();
        updated_hand->SetName("GripperRoot");
        auto* updated_finger = gobot::Object::New<gobot::Joint3D>();
        updated_finger->SetName("finger_joint");
        updated_finger->SetDriveStiffness(30.0);
        updated_finger->SetDriveDamping(7.5);
        updated_hand->AddChild(updated_finger);
        ASSERT_TRUE(hand_prefab->Pack(updated_hand));
        gobot::Object::Delete(updated_hand);
    }

    EXPECT_DOUBLE_EQ(robot_a->GetInheritedProperty(outer_target.target_path, "drive_damping").convert<double>(), 7.5);

    gobot::Node* restored_world = world_scene->Instantiate();
    ASSERT_NE(restored_world, nullptr);
    gobot::Node* restored_robot = restored_world->GetNodeOrNull(gobot::NodePath("Robot_A"));
    ASSERT_NE(restored_robot, nullptr);
    auto* restored_finger = gobot::Object::PointerCastTo<gobot::Joint3D>(
            restored_robot->GetNodeOrNull(outer_target.target_path));
    ASSERT_NE(restored_finger, nullptr);
    EXPECT_DOUBLE_EQ(restored_finger->GetDriveStiffness(), 85.0);
    EXPECT_DOUBLE_EQ(restored_finger->GetDriveDamping(), 7.5);

    // Reverting Robot_A's override restores robot_prefab's inherited 50.0 (not 30.0 from hand_prefab).
    ASSERT_TRUE(restored_robot->ClearPropertyOverride(outer_target.target_path, "drive_stiffness"));
    EXPECT_DOUBLE_EQ(restored_finger->GetDriveStiffness(), 50.0);

    // Wrapper scene whose root itself is a scene instance must not leak its internal overrides outward.
    auto* wrapper_root = hand_prefab->Instantiate();
    ASSERT_NE(wrapper_root, nullptr);
    wrapper_root->SetName("HandWrapper");
    wrapper_root->SetSceneInstance(hand_prefab);
    ASSERT_TRUE(wrapper_root->SetPropertyOverride(gobot::NodePath("finger_joint"), "drive_stiffness", 66.0));
    auto wrapper_prefab = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(wrapper_prefab->Pack(wrapper_root));
    gobot::Object::Delete(wrapper_root);

    auto* outer_host = gobot::Object::New<gobot::Node3D>();
    outer_host->SetName("OuterHost");
    gobot::Node* wrapper_inst = wrapper_prefab->Instantiate();
    ASSERT_NE(wrapper_inst, nullptr);
    wrapper_inst->SetSceneInstance(wrapper_prefab);
    outer_host->AddChild(wrapper_inst);
    auto outer_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(outer_scene->Pack(outer_host));
    gobot::Object::Delete(outer_host);

    gobot::Node* restored_outer = outer_scene->Instantiate();
    ASSERT_NE(restored_outer, nullptr);
    gobot::Node* restored_wrapper = restored_outer->GetNodeOrNull(gobot::NodePath("HandWrapper"));
    ASSERT_NE(restored_wrapper, nullptr);
    EXPECT_TRUE(restored_wrapper->GetPropertyOverrides().empty());
    auto* wrapper_finger = gobot::Object::PointerCastTo<gobot::Joint3D>(
            restored_wrapper->GetNodeOrNull(gobot::NodePath("finger_joint")));
    ASSERT_NE(wrapper_finger, nullptr);
    EXPECT_DOUBLE_EQ(wrapper_finger->GetDriveStiffness(), 66.0);
    EXPECT_DOUBLE_EQ(restored_wrapper->GetInheritedProperty(gobot::NodePath("finger_joint"), "drive_stiffness").convert<double>(), 66.0);

    gobot::Object::Delete(world);
    gobot::Object::Delete(restored_world);
    gobot::Object::Delete(restored_outer);
}

TEST(TestPackedScene, p11_cached_inherited_lookup_avoids_instantiation_and_invalidates_on_reload) {
    auto* root = gobot::Object::New<gobot::CustomSerializationHookNode>();
    root->SetName("HookRoot");
    root->SetFirstValue(42);
    root->SetSecondValue(99);
    auto* child = gobot::Object::New<gobot::CustomSerializationHookNode>();
    child->SetName("HookChild");
    child->SetFirstValue(7);
    child->SetSecondValue(13);
    root->AddChild(child);

    auto prefab = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(prefab->Pack(root));
    gobot::Object::Delete(root);

    const int ctors_before = gobot::CustomSerializationHookNode::CtorCount();
    for (int i = 0; i < 100; ++i) {
        gobot::Variant root_first;
        ASSERT_TRUE(prefab->TryGetInheritedProperty(gobot::NodePath("."), "first_value", &root_first));
        EXPECT_EQ(root_first.convert<int>(), 42);

        gobot::Variant child_second;
        ASSERT_TRUE(prefab->TryGetInheritedProperty(gobot::NodePath("./HookChild"), "second_value", &child_second));
        EXPECT_EQ(child_second.convert<int>(), 13);
    }
    EXPECT_EQ(gobot::CustomSerializationHookNode::CtorCount(), ctors_before);

    // Reloading via SetState invalidates cache immediately without instantiating nodes.
    auto updated_state = gobot::MakeRef<gobot::SceneState>();
    gobot::SceneState::NodeData updated_root;
    updated_root.type = "CustomSerializationHookNode";
    updated_root.name = "HookRoot";
    updated_root.parent = -1;
    updated_root.properties.push_back({"first_value", 555});
    updated_state->AddNode(updated_root);
    prefab->SetState(updated_state);

    EXPECT_EQ(prefab->GetInheritedProperty(gobot::NodePath("."), "first_value").convert<int>(), 555);
    EXPECT_EQ(gobot::CustomSerializationHookNode::CtorCount(), ctors_before);

    // Sparse SceneState missing second_value falls back to class default once, then serves from cache.
    gobot::Variant fallback_val;
    ASSERT_TRUE(prefab->TryGetInheritedProperty(gobot::NodePath("."), "second_value", &fallback_val));
    EXPECT_EQ(fallback_val.convert<int>(), 0);
    const int ctors_after_first_fallback = gobot::CustomSerializationHookNode::CtorCount();
    EXPECT_EQ(ctors_after_first_fallback, ctors_before + 1);

    for (int i = 0; i < 50; ++i) {
        EXPECT_EQ(prefab->GetInheritedProperty(gobot::NodePath("."), "second_value").convert<int>(), 0);
    }
    EXPECT_EQ(gobot::CustomSerializationHookNode::CtorCount(), ctors_after_first_fallback);
}

TEST(TestPackedScene, p11_override_path_normalization_validation_and_priority_restore) {
    gobot::NodePath normalized;
    EXPECT_TRUE(gobot::PackedScene::NormalizeOverrideTarget(gobot::NodePath("."), &normalized));
    EXPECT_EQ(static_cast<std::string>(normalized), ".");
    EXPECT_TRUE(gobot::PackedScene::NormalizeOverrideTarget(gobot::NodePath("./."), &normalized));
    EXPECT_EQ(static_cast<std::string>(normalized), ".");
    EXPECT_TRUE(gobot::PackedScene::NormalizeOverrideTarget(gobot::NodePath("./pelvis/hip/../knee"), &normalized));
    EXPECT_EQ(static_cast<std::string>(normalized), "pelvis/knee");
    EXPECT_TRUE(gobot::PackedScene::NormalizeOverrideTarget(gobot::NodePath("pelvis/.."), &normalized));
    EXPECT_EQ(static_cast<std::string>(normalized), ".");

    EXPECT_FALSE(gobot::PackedScene::NormalizeOverrideTarget(gobot::NodePath(), &normalized));
    EXPECT_FALSE(gobot::PackedScene::NormalizeOverrideTarget(gobot::NodePath("/World/Robot"), &normalized));
    EXPECT_FALSE(gobot::PackedScene::NormalizeOverrideTarget(gobot::NodePath("pelvis:position"), &normalized));
    EXPECT_FALSE(gobot::PackedScene::NormalizeOverrideTarget(gobot::NodePath(".."), &normalized));
    EXPECT_FALSE(gobot::PackedScene::NormalizeOverrideTarget(gobot::NodePath("../sibling"), &normalized));
    EXPECT_FALSE(gobot::PackedScene::NormalizeOverrideTarget(gobot::NodePath("pelvis/../.."), &normalized));

    // Non-instance node rejects overrides.
    auto* regular_node = gobot::Object::New<gobot::Node3D>();
    regular_node->SetName("Regular");
    EXPECT_FALSE(regular_node->SetPropertyOverride(gobot::NodePath("."), "position", gobot::Vector3(1, 2, 3)));
    EXPECT_TRUE(regular_node->GetPropertyOverrides().empty());
    gobot::Object::Delete(regular_node);

    // Instance node rejects invalid targets/properties without mutating state.
    gobot::Ref<gobot::PackedScene> robot_prefab = BuildRobotKneePrefab(100.0, 4.0);
    gobot::Node* inst = robot_prefab->Instantiate();
    ASSERT_NE(inst, nullptr);
    inst->SetSceneInstance(robot_prefab);
    EXPECT_FALSE(inst->SetPropertyOverride(gobot::NodePath("pelvis/missing"), "drive_stiffness", 50.0));
    EXPECT_FALSE(inst->SetPropertyOverride(gobot::NodePath("pelvis/left_knee_joint"), "nonexistent_prop", 50.0));
    EXPECT_FALSE(inst->SetPropertyOverride(gobot::NodePath("pelvis/left_knee_joint"), "child_count", 1));
    EXPECT_FALSE(inst->SetPropertyOverride(gobot::NodePath("."), "scene_instance", robot_prefab));
    EXPECT_FALSE(inst->SetPropertyOverride(gobot::NodePath("."), "name", std::string("Renamed")));
    EXPECT_FALSE(inst->SetPropertyOverride(gobot::NodePath("pelvis/left_knee_joint"), "drive_stiffness", gobot::Variant()));
    EXPECT_FALSE(inst->SetPropertyOverride(gobot::NodePath("pelvis/left_knee_joint"), "drive_stiffness", std::vector<int>{1, 2}));
    EXPECT_TRUE(inst->GetPropertyOverrides().empty());

    // Equivalent non-canonical path writes update the same normalized override slot.
    ASSERT_TRUE(inst->SetPropertyOverride(gobot::NodePath("./pelvis/./left_knee_joint"), "drive_stiffness", 75.0));
    ASSERT_TRUE(inst->SetPropertyOverride(gobot::NodePath("pelvis/left_knee_joint"), "drive_stiffness", 95.0));
    ASSERT_EQ(inst->GetPropertyOverrides().size(), 1u);
    EXPECT_EQ(static_cast<std::string>(inst->GetPropertyOverrides()[0].target), "pelvis/left_knee_joint");
    EXPECT_DOUBLE_EQ(inst->GetPropertyOverrides()[0].value.convert<double>(), 95.0);
    gobot::Object::Delete(inst);

    // Ordered per-target override restoration: joint_position before limits still applies limits first.
    gobot::Ref<gobot::PackedScene> world_scene = gobot::MakeRef<gobot::PackedScene>();
    gobot::SceneState::NodeData world_root;
    world_root.type = "Node3D";
    world_root.name = "World";
    world_root.parent = -1;
    world_scene->GetState()->AddNode(world_root);

    gobot::SceneState::NodeData inst_data;
    inst_data.type = "Robot3D";
    inst_data.name = "RobotOrdered";
    inst_data.parent = 0;
    inst_data.instance = robot_prefab;
    inst_data.overrides.push_back({gobot::NodePath("pelvis/left_knee_joint"), "joint_position", 5.0});
    inst_data.overrides.push_back({gobot::NodePath("pelvis/left_knee_joint"), "initial_position", -5.0});
    inst_data.overrides.push_back({gobot::NodePath("pelvis/left_knee_joint"), "upper_limit", 1.25});
    inst_data.overrides.push_back({gobot::NodePath("pelvis/left_knee_joint"), "lower_limit", -0.75});
    world_scene->GetState()->AddNode(inst_data);

    gobot::Node* restored = world_scene->Instantiate();
    ASSERT_NE(restored, nullptr);
    auto* knee = gobot::Object::PointerCastTo<gobot::Joint3D>(
            restored->GetNodeOrNull(gobot::NodePath("RobotOrdered/pelvis/left_knee_joint")));
    ASSERT_NE(knee, nullptr);
    EXPECT_DOUBLE_EQ(knee->GetLowerLimit(), -0.75);
    EXPECT_DOUBLE_EQ(knee->GetUpperLimit(), 1.25);
    EXPECT_DOUBLE_EQ(knee->GetJointPosition(), 1.25);
    EXPECT_DOUBLE_EQ(knee->GetInitialPosition(), -0.75);
    gobot::Object::Delete(restored);

    // Deferred override on an instance runs after parent scene assembly.
    auto* hook_src = gobot::Object::New<gobot::CustomSerializationHookNode>();
    hook_src->SetName("HookPrefab");
    auto* hook_child = gobot::Object::New<gobot::Node>();
    hook_child->SetName("InnerChild");
    hook_src->AddChild(hook_child);
    auto hook_prefab = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(hook_prefab->Pack(hook_src));
    gobot::Object::Delete(hook_src);

    auto deferred_world = gobot::MakeRef<gobot::PackedScene>();
    gobot::SceneState::NodeData deferred_root;
    deferred_root.type = "CustomSerializationHookNode";
    deferred_root.name = "HookInstance";
    deferred_root.parent = -1;
    deferred_root.instance = hook_prefab;
    deferred_root.overrides.push_back({gobot::NodePath("."), "deferred_flag", true});
    deferred_root.overrides.push_back({gobot::NodePath("."), "second_value", 22});
    deferred_root.overrides.push_back({gobot::NodePath("."), "first_value", 11});
    deferred_world->GetState()->AddNode(deferred_root);

    gobot::Node* restored_hook_node = deferred_world->Instantiate();
    auto* restored_hook = gobot::Object::PointerCastTo<gobot::CustomSerializationHookNode>(restored_hook_node);
    ASSERT_NE(restored_hook, nullptr);
    EXPECT_TRUE(restored_hook->GetDeferredFlag());
    EXPECT_EQ(restored_hook->GetChildCountWhenDeferredApplied(), 1u);
    const auto& log = restored_hook->GetRestoreLog();
    ASSERT_GE(log.size(), 3u);
    EXPECT_EQ(std::vector<std::string>(log.end() - 3, log.end()),
              (std::vector<std::string>{"first_value", "second_value", "deferred_flag"}));
    gobot::Object::Delete(restored_hook_node);
}

TEST(TestPackedScene, p11_dangling_overrides_are_preserved_across_pack_and_clearable) {
    gobot::Ref<gobot::PackedScene> robot_prefab = BuildRobotKneePrefab(100.0, 4.0);
    const gobot::NodePath old_knee_path("pelvis/left_knee_joint");

    auto* world = gobot::Object::New<gobot::Node3D>();
    world->SetName("World");
    gobot::Node* robot = robot_prefab->Instantiate();
    ASSERT_NE(robot, nullptr);
    robot->SetName("Robot_A");
    robot->SetSceneInstance(robot_prefab);
    world->AddChild(robot);
    ASSERT_TRUE(robot->SetPropertyOverride(old_knee_path, "drive_stiffness", 80.0));

    gobot::Ref<gobot::PackedScene> world_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(world_scene->Pack(world));
    gobot::Object::Delete(world);

    // Rename joint in source robot prefab so old_knee_path no longer resolves.
    UpdateRobotKneePrefab(robot_prefab, 140.0, 6.0, "left_knee_joint_v2");

    gobot::Node* restored_world = world_scene->Instantiate();
    ASSERT_NE(restored_world, nullptr);
    gobot::Node* restored_robot = restored_world->GetNodeOrNull(gobot::NodePath("Robot_A"));
    ASSERT_NE(restored_robot, nullptr);

    // Unresolved override is preserved on the instance root and NOT heuristically bound to v2.
    EXPECT_TRUE(restored_robot->HasPropertyOverride(old_knee_path, "drive_stiffness"));
    gobot::Variant stored;
    ASSERT_TRUE(restored_robot->TryGetPropertyOverride(old_knee_path, "drive_stiffness", &stored));
    EXPECT_DOUBLE_EQ(stored.convert<double>(), 80.0);

    auto* renamed_knee = gobot::Object::PointerCastTo<gobot::Joint3D>(
            restored_robot->GetNodeOrNull(gobot::NodePath("pelvis/left_knee_joint_v2")));
    ASSERT_NE(renamed_knee, nullptr);
    EXPECT_DOUBLE_EQ(renamed_knee->GetDriveStiffness(), 140.0);

    // Re-packing preserves the dangling override record.
    gobot::Ref<gobot::PackedScene> repacked = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(repacked->Pack(restored_world));
    const auto* repacked_robot_data = repacked->GetState()->GetNodeData(1);
    ASSERT_NE(repacked_robot_data, nullptr);
    ASSERT_EQ(repacked_robot_data->overrides.size(), 1u);
    EXPECT_EQ(static_cast<std::string>(repacked_robot_data->overrides[0].target), "pelvis/left_knee_joint");
    EXPECT_EQ(repacked_robot_data->overrides[0].property, "drive_stiffness");
    EXPECT_DOUBLE_EQ(repacked_robot_data->overrides[0].value.convert<double>(), 80.0);

    // Clearing a dangling override removes it cleanly.
    ASSERT_TRUE(restored_robot->ClearPropertyOverride(old_knee_path, "drive_stiffness"));
    EXPECT_FALSE(restored_robot->HasPropertyOverride(old_knee_path, "drive_stiffness"));
    EXPECT_TRUE(restored_robot->GetPropertyOverrides().empty());

    gobot::Object::Delete(restored_world);
}

TEST(TestPackedScene, p11_expand_instances_preserves_overrides_without_mutating_authored_state) {
    gobot::Ref<gobot::PackedScene> robot_prefab = BuildRobotKneePrefab(100.0, 4.0);
    const gobot::NodePath knee_path("pelvis/left_knee_joint");

    auto* world = gobot::Object::New<gobot::Node3D>();
    world->SetName("World");
    gobot::Node* robot = robot_prefab->Instantiate();
    ASSERT_NE(robot, nullptr);
    robot->SetName("Robot_A");
    robot->SetSceneInstance(robot_prefab);
    world->AddChild(robot);
    ASSERT_TRUE(robot->SetPropertyOverride(knee_path, "drive_stiffness", 77.0));

    gobot::Ref<gobot::PackedScene> expanded = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(expanded->Pack(world, gobot::PackedScene::PackMode::ExpandInstances));

    // Authored tree still owns its scene_instance and override record.
    EXPECT_EQ(robot->GetSceneInstance().Get(), robot_prefab.Get());
    EXPECT_TRUE(robot->HasPropertyOverride(knee_path, "drive_stiffness"));

    gobot::Node* runtime_world = expanded->Instantiate();
    ASSERT_NE(runtime_world, nullptr);
    gobot::Node* runtime_robot = runtime_world->GetNodeOrNull(gobot::NodePath("Robot_A"));
    ASSERT_NE(runtime_robot, nullptr);
    EXPECT_FALSE(runtime_robot->GetSceneInstance().IsValid());
    EXPECT_TRUE(runtime_robot->GetPropertyOverrides().empty());
    auto* runtime_knee = gobot::Object::PointerCastTo<gobot::Joint3D>(runtime_robot->GetNodeOrNull(knee_path));
    ASSERT_NE(runtime_knee, nullptr);
    EXPECT_DOUBLE_EQ(runtime_knee->GetDriveStiffness(), 77.0);

    gobot::Object::Delete(world);
    gobot::Object::Delete(runtime_world);
}

TEST(TestPackedScene, p11_shared_mesh_material_override_is_rejected_and_node_material_is_isolated) {
    gobot::RenderServer render_server;

    auto* source = gobot::Object::New<gobot::MeshInstance3D>();
    source->SetName("VIS");
    auto mesh = gobot::MakeRef<gobot::BoxMesh>();
    gobot::Ref<gobot::Material> original = gobot::MakeRef<gobot::PBRMaterial3D>();
    gobot::Ref<gobot::Material> replacement = gobot::MakeRef<gobot::PBRMaterial3D>();
    mesh->SetMaterial(original);
    source->SetMesh(mesh);

    auto asset = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(asset->Pack(source));

    auto* first = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(asset->Instantiate());
    auto* second = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(asset->Instantiate());
    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);
    first->SetSceneInstance(asset);
    second->SetSceneInstance(asset);

    // mesh_material mutates the shared Mesh resource and must be rejected as an instance override.
    EXPECT_FALSE(first->SetPropertyOverride(gobot::NodePath("."), "mesh_material", replacement));
    EXPECT_FALSE(first->HasPropertyOverride(gobot::NodePath("."), "mesh_material"));
    EXPECT_TRUE(first->GetPropertyOverrides().empty());
    EXPECT_EQ(first->GetActiveMaterial().Get(), original.Get());
    EXPECT_EQ(second->GetActiveMaterial().Get(), original.Get());
    EXPECT_EQ(source->GetActiveMaterial().Get(), original.Get());

    // Node-local material override isolates sibling instances and the source mesh.
    ASSERT_TRUE(first->SetPropertyOverride(gobot::NodePath("."), "material", replacement));
    EXPECT_TRUE(first->HasPropertyOverride(gobot::NodePath("."), "material"));
    EXPECT_EQ(first->GetActiveMaterial().Get(), replacement.Get());
    EXPECT_EQ(second->GetActiveMaterial().Get(), original.Get());
    EXPECT_EQ(source->GetActiveMaterial().Get(), original.Get());

    // Reverting restores inherited node material (nullptr -> active falls back to mesh material).
    ASSERT_TRUE(first->ClearPropertyOverride(gobot::NodePath("."), "material"));
    EXPECT_FALSE(first->HasPropertyOverride(gobot::NodePath("."), "material"));
    EXPECT_EQ(first->GetActiveMaterial().Get(), original.Get());
    EXPECT_EQ(second->GetActiveMaterial().Get(), original.Get());

    // Even a hand-crafted SceneState carrying a mesh_material override must not mutate the shared mesh.
    auto bad_world = gobot::MakeRef<gobot::PackedScene>();
    gobot::SceneState::NodeData bad_inst;
    bad_inst.type = "MeshInstance3D";
    bad_inst.name = "VIS_Bad";
    bad_inst.parent = -1;
    bad_inst.instance = asset;
    bad_inst.overrides.push_back({gobot::NodePath("."), "mesh_material", gobot::Variant(replacement)});
    bad_world->GetState()->AddNode(bad_inst);

    auto* restored_bad = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(bad_world->Instantiate());
    ASSERT_NE(restored_bad, nullptr);
    EXPECT_EQ(restored_bad->GetActiveMaterial().Get(), original.Get());
    EXPECT_EQ(second->GetActiveMaterial().Get(), original.Get());
    EXPECT_EQ(source->GetActiveMaterial().Get(), original.Get());
    EXPECT_TRUE(restored_bad->HasPropertyOverride(gobot::NodePath("."), "mesh_material"));
    ASSERT_TRUE(restored_bad->ClearPropertyOverride(gobot::NodePath("."), "mesh_material"));
    EXPECT_EQ(source->GetActiveMaterial().Get(), original.Get());

    gobot::Object::Delete(restored_bad);
    gobot::Object::Delete(first);
    gobot::Object::Delete(second);
    gobot::Object::Delete(source);
}

TEST(TestPackedScene, p11_rejected_property_writes_fail_without_creating_override) {
    // 1. Joint3D rejects negative / NaN stiffness and zero axis without creating override records.
    auto* source = gobot::Object::New<gobot::Joint3D>();
    source->SetName("Knee");
    source->SetDriveStiffness(100.0);
    source->SetAxis(gobot::Vector3(0.0, 0.0, 1.0));
    auto asset = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(asset->Pack(source));
    gobot::Object::Delete(source);

    auto* instance = gobot::Object::PointerCastTo<gobot::Joint3D>(asset->Instantiate());
    ASSERT_NE(instance, nullptr);
    instance->SetSceneInstance(asset);

    EXPECT_FALSE(instance->SetPropertyOverride(gobot::NodePath("."), "drive_stiffness", -1.0));
    EXPECT_DOUBLE_EQ(instance->GetDriveStiffness(), 100.0);
    EXPECT_FALSE(instance->HasPropertyOverride(gobot::NodePath("."), "drive_stiffness"));

    EXPECT_FALSE(instance->SetPropertyOverride(
            gobot::NodePath("."), "drive_stiffness", std::numeric_limits<double>::quiet_NaN()));
    EXPECT_DOUBLE_EQ(instance->GetDriveStiffness(), 100.0);
    EXPECT_FALSE(instance->HasPropertyOverride(gobot::NodePath("."), "drive_stiffness"));

    EXPECT_FALSE(instance->SetPropertyOverride(gobot::NodePath("."), "axis", gobot::Vector3(0.0, 0.0, 0.0)));
    EXPECT_TRUE(instance->GetAxis().isApprox(gobot::Vector3(0.0, 0.0, 1.0), CMP_EPSILON));
    EXPECT_FALSE(instance->HasPropertyOverride(gobot::NodePath("."), "axis"));

    // Explicit equal-to-source write AND normalizing write still succeed and record overrides.
    ASSERT_TRUE(instance->SetPropertyOverride(gobot::NodePath("."), "drive_stiffness", 100.0));
    EXPECT_TRUE(instance->HasPropertyOverride(gobot::NodePath("."), "drive_stiffness"));
    ASSERT_TRUE(instance->SetPropertyOverride(gobot::NodePath("."), "axis", gobot::Vector3(0.0, 0.0, 2.0)));
    EXPECT_TRUE(instance->HasPropertyOverride(gobot::NodePath("."), "axis"));
    gobot::Variant recorded_axis;
    ASSERT_TRUE(instance->TryGetPropertyOverride(gobot::NodePath("."), "axis", &recorded_axis));
    EXPECT_TRUE(recorded_axis.convert<gobot::Vector3>().isApprox(gobot::Vector3(0.0, 0.0, 1.0), CMP_EPSILON));
    gobot::Object::Delete(instance);

    // 2. Link3D and Sensor3D reject negative domain values.
    auto* link_src = gobot::Object::New<gobot::Link3D>();
    link_src->SetName("Base");
    link_src->SetMass(5.0);
    auto* sensor_src = gobot::Object::New<gobot::Sensor3D>();
    sensor_src->SetName("Imu");
    sensor_src->SetSensorPeriod(0.02);
    link_src->AddChild(sensor_src);
    auto link_asset = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(link_asset->Pack(link_src));
    gobot::Object::Delete(link_src);

    auto* link_inst = gobot::Object::PointerCastTo<gobot::Link3D>(link_asset->Instantiate());
    ASSERT_NE(link_inst, nullptr);
    link_inst->SetSceneInstance(link_asset);
    EXPECT_FALSE(link_inst->SetPropertyOverride(gobot::NodePath("."), "mass", -2.0));
    EXPECT_DOUBLE_EQ(link_inst->GetMass(), 5.0);
    EXPECT_FALSE(link_inst->HasPropertyOverride(gobot::NodePath("."), "mass"));
    EXPECT_FALSE(link_inst->SetPropertyOverride(gobot::NodePath("Imu"), "sensor_period", -0.5));
    EXPECT_FALSE(link_inst->HasPropertyOverride(gobot::NodePath("Imu"), "sensor_period"));
    gobot::Object::Delete(link_inst);

    // 3. Generic fallback catches nodes that reject values in void setters without ValidatePropertyValue.
    auto* custom_src = gobot::Object::New<gobot::SilentRejectSetterNode>();
    custom_src->SetName("Custom");
    custom_src->SetPositiveValue(12.0);
    auto custom_asset = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(custom_asset->Pack(custom_src));
    gobot::Object::Delete(custom_src);

    auto* custom_inst = gobot::Object::PointerCastTo<gobot::SilentRejectSetterNode>(custom_asset->Instantiate());
    ASSERT_NE(custom_inst, nullptr);
    custom_inst->SetSceneInstance(custom_asset);
    EXPECT_FALSE(custom_inst->SetPropertyOverride(gobot::NodePath("."), "positive_value", -3.0));
    EXPECT_DOUBLE_EQ(custom_inst->GetPositiveValue(), 12.0);
    EXPECT_FALSE(custom_inst->HasPropertyOverride(gobot::NodePath("."), "positive_value"));
    ASSERT_TRUE(custom_inst->SetPropertyOverride(gobot::NodePath("."), "positive_value", 12.0));
    EXPECT_TRUE(custom_inst->HasPropertyOverride(gobot::NodePath("."), "positive_value"));
    gobot::Object::Delete(custom_inst);
}

TEST(TestPackedScene, p11_clearing_or_relaxing_coupled_override_recomputes_dependent_state) {
    // 1. Joint3D upper_limit clamping and revert matches freshly instantiated source state.
    auto* source = gobot::Object::New<gobot::Joint3D>();
    source->SetName("Knee");
    source->SetJointType(gobot::JointType::Revolute);
    source->SetLowerLimit(0.0);
    source->SetUpperLimit(10.0);
    source->SetJointPosition(4.0);
    source->SetInitialPosition(4.0);
    auto asset = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(asset->Pack(source));
    gobot::Object::Delete(source);

    auto* instance = gobot::Object::PointerCastTo<gobot::Joint3D>(asset->Instantiate());
    ASSERT_NE(instance, nullptr);
    instance->SetSceneInstance(asset);

    ASSERT_TRUE(instance->SetPropertyOverride(gobot::NodePath("."), "upper_limit", 1.0));
    ASSERT_DOUBLE_EQ(instance->GetJointPosition(), 1.0);
    ASSERT_DOUBLE_EQ(instance->GetInitialPosition(), 1.0);

    // Relaxing upper_limit via another override recomputes dependent position to match re-instantiation.
    ASSERT_TRUE(instance->SetPropertyOverride(gobot::NodePath("."), "upper_limit", 8.0));
    EXPECT_DOUBLE_EQ(instance->GetJointPosition(), 4.0);
    EXPECT_DOUBLE_EQ(instance->GetInitialPosition(), 4.0);

    // Re-clamping then clearing the sole override restores both upper_limit and joint_position.
    ASSERT_TRUE(instance->SetPropertyOverride(gobot::NodePath("."), "upper_limit", 1.0));
    ASSERT_DOUBLE_EQ(instance->GetJointPosition(), 1.0);
    ASSERT_TRUE(instance->ClearPropertyOverride(gobot::NodePath("."), "upper_limit"));
    EXPECT_TRUE(instance->GetPropertyOverrides().empty());
    EXPECT_DOUBLE_EQ(instance->GetUpperLimit(), 10.0);
    EXPECT_DOUBLE_EQ(instance->GetJointPosition(), 4.0);
    EXPECT_DOUBLE_EQ(instance->GetInitialPosition(), 4.0);

    // When joint_position itself is overridden (7.0), clamping with upper_limit (1.0) and then
    // clearing upper_limit restores the remaining override (7.0), matching fresh instantiation.
    ASSERT_TRUE(instance->SetPropertyOverride(gobot::NodePath("."), "joint_position", 7.0));
    ASSERT_DOUBLE_EQ(instance->GetJointPosition(), 7.0);
    ASSERT_TRUE(instance->SetPropertyOverride(gobot::NodePath("."), "upper_limit", 1.0));
    ASSERT_DOUBLE_EQ(instance->GetJointPosition(), 1.0);
    ASSERT_TRUE(instance->ClearPropertyOverride(gobot::NodePath("."), "upper_limit"));
    EXPECT_DOUBLE_EQ(instance->GetUpperLimit(), 10.0);
    EXPECT_DOUBLE_EQ(instance->GetJointPosition(), 7.0);

    // Fresh instantiation with the remaining override produces the exact same state.
    auto world = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(world->Pack(instance));
    auto* fresh = gobot::Object::PointerCastTo<gobot::Joint3D>(world->Instantiate());
    ASSERT_NE(fresh, nullptr);
    EXPECT_DOUBLE_EQ(fresh->GetUpperLimit(), instance->GetUpperLimit());
    EXPECT_DOUBLE_EQ(fresh->GetJointPosition(), instance->GetJointPosition());
    gobot::Object::Delete(fresh);

    // ClearAllPropertyOverrides also restores coupled dependent state completely.
    ASSERT_TRUE(instance->SetPropertyOverride(gobot::NodePath("."), "upper_limit", 1.0));
    ASSERT_DOUBLE_EQ(instance->GetJointPosition(), 1.0);
    instance->ClearAllPropertyOverrides();
    EXPECT_TRUE(instance->GetPropertyOverrides().empty());
    EXPECT_DOUBLE_EQ(instance->GetUpperLimit(), 10.0);
    EXPECT_DOUBLE_EQ(instance->GetJointPosition(), 4.0);
    EXPECT_DOUBLE_EQ(instance->GetInitialPosition(), 4.0);
    gobot::Object::Delete(instance);

    // 2. SpotLight3D outer_angle clamping and revert restores inner_angle cleanly.
    auto* spot_src = gobot::Object::New<gobot::SpotLight3D>();
    spot_src->SetName("Spot");
    spot_src->SetOuterAngle(45.0);
    spot_src->SetInnerAngle(30.0);
    auto spot_asset = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(spot_asset->Pack(spot_src));
    gobot::Object::Delete(spot_src);

    auto* spot_inst = gobot::Object::PointerCastTo<gobot::SpotLight3D>(spot_asset->Instantiate());
    ASSERT_NE(spot_inst, nullptr);
    spot_inst->SetSceneInstance(spot_asset);
    ASSERT_TRUE(spot_inst->SetPropertyOverride(gobot::NodePath("."), "outer_angle", 10.0));
    ASSERT_DOUBLE_EQ(spot_inst->GetInnerAngle(), 10.0);
    ASSERT_TRUE(spot_inst->ClearPropertyOverride(gobot::NodePath("."), "outer_angle"));
    EXPECT_DOUBLE_EQ(spot_inst->GetOuterAngle(), 45.0);
    EXPECT_DOUBLE_EQ(spot_inst->GetInnerAngle(), 30.0);
    gobot::Object::Delete(spot_inst);
}

TEST(TestPackedScene, p12a_nested_instance_direct_write_is_rejected_and_outermost_write_survives) {
    auto* joint_src = gobot::Object::New<gobot::Joint3D>();
    joint_src->SetName("Knee");
    joint_src->SetJointType(gobot::JointType::Revolute);
    joint_src->SetLowerLimit(0.0);
    joint_src->SetUpperLimit(10.0);
    joint_src->SetJointPosition(4.0);
    joint_src->SetDriveStiffness(100.0);
    auto joint_asset = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(joint_asset->Pack(joint_src));
    gobot::Object::Delete(joint_src);

    auto* robot_src = gobot::Object::New<gobot::Node3D>();
    robot_src->SetName("Robot");
    gobot::Node* knee_in_robot = joint_asset->Instantiate();
    ASSERT_NE(knee_in_robot, nullptr);
    knee_in_robot->SetSceneInstance(joint_asset);
    robot_src->AddChild(knee_in_robot);
    ASSERT_TRUE(knee_in_robot->SetPropertyOverride(gobot::NodePath("."), "upper_limit", 5.0));
    auto robot_prefab = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(robot_prefab->Pack(robot_src));
    gobot::Object::Delete(robot_src);

    gobot::Node* instance = robot_prefab->Instantiate();
    ASSERT_NE(instance, nullptr);
    instance->SetSceneInstance(robot_prefab);
    auto* knee = gobot::Object::PointerCastTo<gobot::Joint3D>(instance->GetNodeOrNull(gobot::NodePath("Knee")));
    ASSERT_NE(knee, nullptr);
    ASSERT_DOUBLE_EQ(knee->GetDriveStiffness(), 100.0);
    ASSERT_DOUBLE_EQ(knee->GetUpperLimit(), 5.0);

    // Direct writes/clears on nested scene instance must fail loudly rather than silently dropping on Pack().
    EXPECT_FALSE(knee->SetPropertyOverride(gobot::NodePath("."), "drive_stiffness", 60.0));
    EXPECT_DOUBLE_EQ(knee->GetDriveStiffness(), 100.0);
    EXPECT_FALSE(instance->HasPropertyOverride(gobot::NodePath("Knee"), "drive_stiffness"));
    EXPECT_FALSE(knee->ClearPropertyOverride(gobot::NodePath("."), "upper_limit"));
    EXPECT_DOUBLE_EQ(knee->GetUpperLimit(), 5.0);
    knee->ClearAllPropertyOverrides();
    EXPECT_DOUBLE_EQ(knee->GetUpperLimit(), 5.0);

    // Resolving through the outermost instance succeeds and survives Pack + Instantiate.
    const auto target = gobot::Node::ResolvePropertyOverrideTarget(knee);
    ASSERT_TRUE(target.IsValid());
    EXPECT_EQ(target.instance_root, instance);
    EXPECT_EQ(static_cast<std::string>(target.target_path), "Knee");
    ASSERT_TRUE(target.instance_root->SetPropertyOverride(target.target_path, "drive_stiffness", 60.0));
    EXPECT_TRUE(instance->HasPropertyOverride(gobot::NodePath("Knee"), "drive_stiffness"));

    auto world = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(world->Pack(instance));
    gobot::Object::Delete(instance);

    gobot::Node* reload = world->Instantiate();
    ASSERT_NE(reload, nullptr);
    EXPECT_DOUBLE_EQ(reload->GetNodeOrNull(gobot::NodePath("Knee"))->Get("drive_stiffness").convert<double>(), 60.0);
    EXPECT_DOUBLE_EQ(reload->GetNodeOrNull(gobot::NodePath("Knee"))->Get("upper_limit").convert<double>(), 5.0);
    gobot::Object::Delete(reload);
}

TEST(TestPackedScene, p12a_inherited_cache_reflects_composed_effective_values_across_nesting) {
    auto* joint_src = gobot::Object::New<gobot::Joint3D>();
    joint_src->SetName("Knee");
    joint_src->SetJointType(gobot::JointType::Revolute);
    joint_src->SetLowerLimit(0.0);
    joint_src->SetUpperLimit(10.0);
    joint_src->SetJointPosition(4.0);
    joint_src->SetInitialPosition(4.0);
    joint_src->SetDriveStiffness(100.0);
    auto joint_asset = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(joint_asset->Pack(joint_src));
    gobot::Object::Delete(joint_src);

    auto* base_root = gobot::Object::New<gobot::Node3D>();
    base_root->SetName("Base");
    gobot::Node* knee = joint_asset->Instantiate();
    ASSERT_NE(knee, nullptr);
    base_root->AddChild(knee);
    auto base = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(base->Pack(base_root));

    // Variant instances base and clamps upper_limit = 1.0, which clamps live joint_position to 1.0.
    base_root->SetSceneInstance(base);
    ASSERT_TRUE(base_root->SetPropertyOverride(gobot::NodePath("Knee"), "upper_limit", 1.0));
    auto variant = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(variant->Pack(base_root));
    gobot::Object::Delete(base_root);

    // Effective inherited value matches instantiated runtime state (1.0), while raw authored value stays distinct (4.0).
    gobot::Variant authored_pos;
    ASSERT_TRUE(variant->TryGetAuthoredInheritedProperty(gobot::NodePath("Knee"), "joint_position", &authored_pos));
    EXPECT_DOUBLE_EQ(authored_pos.convert<double>(), 4.0);

    gobot::Node* instance = variant->Instantiate();
    ASSERT_NE(instance, nullptr);
    instance->SetSceneInstance(variant);
    ASSERT_DOUBLE_EQ(instance->GetNodeOrNull(gobot::NodePath("Knee"))->Get("joint_position").convert<double>(), 1.0);
    EXPECT_DOUBLE_EQ(instance->GetInheritedProperty(gobot::NodePath("Knee"), "joint_position").convert<double>(), 1.0);
    EXPECT_DOUBLE_EQ(instance->GetInheritedProperty(gobot::NodePath("Knee"), "initial_position").convert<double>(), 1.0);

    // Three-level nesting: outer instances variant and relaxes upper_limit to 10.0;
    // both Instantiate() and GetInheritedProperty() agree on variant's effective joint_position (1.0).
    ASSERT_TRUE(instance->SetPropertyOverride(gobot::NodePath("Knee"), "upper_limit", 10.0));
    auto outer = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(outer->Pack(instance));
    gobot::Object::Delete(instance);

    gobot::Node* outer_inst = outer->Instantiate();
    ASSERT_NE(outer_inst, nullptr);
    outer_inst->SetSceneInstance(outer);
    EXPECT_DOUBLE_EQ(outer_inst->GetNodeOrNull(gobot::NodePath("Knee"))->Get("upper_limit").convert<double>(), 10.0);
    EXPECT_DOUBLE_EQ(outer_inst->GetNodeOrNull(gobot::NodePath("Knee"))->Get("joint_position").convert<double>(), 1.0);
    EXPECT_DOUBLE_EQ(outer_inst->GetInheritedProperty(gobot::NodePath("Knee"), "joint_position").convert<double>(), 1.0);
    gobot::Object::Delete(outer_inst);

    // SpotLight3D effective cache also reflects outer_angle clamping inner_angle.
    auto* spot_src = gobot::Object::New<gobot::SpotLight3D>();
    spot_src->SetName("Spot");
    spot_src->SetOuterAngle(40.0);
    spot_src->SetInnerAngle(25.0);
    auto spot_base = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(spot_base->Pack(spot_src));
    spot_src->SetSceneInstance(spot_base);
    ASSERT_TRUE(spot_src->SetPropertyOverride(gobot::NodePath("."), "outer_angle", 10.0));
    auto spot_variant = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(spot_variant->Pack(spot_src));
    gobot::Object::Delete(spot_src);

    EXPECT_DOUBLE_EQ(spot_variant->GetInheritedProperty(gobot::NodePath("."), "inner_angle").convert<double>(), 10.0);
}

TEST(TestPackedScene, p12a_mesh_replacement_override_isolates_sibling_and_source_materials) {
    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_p12a_mesh_isolation";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);
    struct DirCleanup {
        std::filesystem::path dir;
        ~DirCleanup() { std::filesystem::remove_all(dir); }
    } dir_cleanup{project_dir};

    gobot::ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    gobot::RenderServer render_server;

    auto* source = gobot::Object::New<gobot::MeshInstance3D>();
    source->SetName("Visual");
    gobot::Ref<gobot::Mesh> original = gobot::MakeRef<gobot::ArrayMesh>();
    original->SetPath("res://original.stl", true);
    gobot::Ref<gobot::Mesh> other = gobot::MakeRef<gobot::ArrayMesh>();
    other->SetPath("res://other.stl", true);
    gobot::Ref<gobot::Material> red = gobot::MakeRef<gobot::PBRMaterial3D>();
    gobot::Ref<gobot::Material> blue = gobot::MakeRef<gobot::PBRMaterial3D>();
    source->SetMesh(original);
    source->SetMeshMaterial(red);
    gobot::Object::PointerCastTo<gobot::ArrayMesh>(other.Get())->SetMaterial(blue);

    auto asset = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(asset->Pack(source));

    auto* first = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(asset->Instantiate());
    auto* sibling = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(asset->Instantiate());
    ASSERT_NE(first, nullptr);
    ASSERT_NE(sibling, nullptr);
    first->SetSceneInstance(asset);
    sibling->SetSceneInstance(asset);

    ASSERT_TRUE(first->SetPropertyOverride(gobot::NodePath("."), "mesh", other));
    ASSERT_EQ(first->GetActiveMaterial().Get(), blue.Get());
    ASSERT_EQ(sibling->GetActiveMaterial().Get(), red.Get());

    auto world = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(world->Pack(first));
    ASSERT_EQ(world->GetState()->GetNodeCount(), 1u);
    EXPECT_TRUE(world->GetState()->GetNodeData(0)->properties.empty());

    auto* fresh = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(world->Instantiate());
    ASSERT_NE(fresh, nullptr);
    EXPECT_EQ(fresh->GetActiveMaterial().Get(), blue.Get());
    EXPECT_EQ(sibling->GetActiveMaterial().Get(), red.Get());
    EXPECT_EQ(source->GetActiveMaterial().Get(), red.Get());

    gobot::Object::Delete(fresh);
    gobot::Object::Delete(first);
    gobot::Object::Delete(sibling);
    gobot::Object::Delete(source);
}

TEST(TestPackedScene, p12a_unrelated_override_does_not_reset_other_properties) {
    auto* source = gobot::Object::New<gobot::Joint3D>();
    source->SetName("Knee");
    source->SetJointType(gobot::JointType::Revolute);
    source->SetLowerLimit(0.0);
    source->SetUpperLimit(10.0);
    source->SetJointPosition(4.0);
    source->SetDriveStiffness(100.0);
    auto asset = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(asset->Pack(source));
    gobot::Object::Delete(source);

    // 1. Live non-overridden property must not be clobbered by editing an unrelated low-priority property.
    auto* joint = gobot::Object::PointerCastTo<gobot::Joint3D>(asset->Instantiate());
    ASSERT_NE(joint, nullptr);
    joint->SetSceneInstance(asset);
    joint->SetDriveStiffness(75.0);
    ASSERT_TRUE(joint->SetPropertyOverride(gobot::NodePath("."), "position", gobot::Vector3(1.0, 2.0, 3.0)));
    EXPECT_DOUBLE_EQ(joint->GetDriveStiffness(), 75.0);

    // Editing upper_limit only recomputes explicit dependents (joint_position/initial_position), not drive_stiffness.
    ASSERT_TRUE(joint->SetPropertyOverride(gobot::NodePath("."), "upper_limit", 1.0));
    EXPECT_DOUBLE_EQ(joint->GetJointPosition(), 1.0);
    EXPECT_DOUBLE_EQ(joint->GetDriveStiffness(), 75.0);
    ASSERT_TRUE(joint->ClearPropertyOverride(gobot::NodePath("."), "upper_limit"));
    EXPECT_DOUBLE_EQ(joint->GetJointPosition(), 4.0);
    EXPECT_DOUBLE_EQ(joint->GetDriveStiffness(), 75.0);
    gobot::Object::Delete(joint);

    // 2. Legacy SceneState carrying instance-root properties also preserves drive_stiffness on position override.
    auto legacy_state = gobot::MakeRef<gobot::SceneState>();
    gobot::SceneState::NodeData legacy_node;
    legacy_node.type = "Joint3D";
    legacy_node.name = "Knee";
    legacy_node.parent = -1;
    legacy_node.instance = asset;
    legacy_node.properties.push_back({"drive_stiffness", 75.0});
    legacy_state->AddNode(legacy_node);
    auto legacy_scene = gobot::MakeRef<gobot::PackedScene>();
    legacy_scene->SetState(legacy_state);

    auto* legacy_joint = gobot::Object::PointerCastTo<gobot::Joint3D>(legacy_scene->Instantiate());
    ASSERT_NE(legacy_joint, nullptr);
    ASSERT_DOUBLE_EQ(legacy_joint->GetDriveStiffness(), 75.0);
    ASSERT_TRUE(legacy_joint->SetPropertyOverride(gobot::NodePath("."), "position", gobot::Vector3(1.0, 2.0, 3.0)));
    EXPECT_DOUBLE_EQ(legacy_joint->GetDriveStiffness(), 75.0);
    gobot::Object::Delete(legacy_joint);
}

TEST(TestPackedScene, p12e_override_status_distinguishes_applied_unresolved_and_rejected) {
    // 1. Joint3D source asset with Applied, Unresolved, and Rejected overrides.
    auto* source = gobot::Object::New<gobot::Joint3D>();
    source->SetName("Knee");
    source->SetJointType(gobot::JointType::Revolute);
    source->SetLowerLimit(0.0);
    source->SetUpperLimit(10.0);
    source->SetJointPosition(4.0);
    source->SetDriveStiffness(100.0);
    source->SetDriveDamping(4.0);
    auto asset = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(asset->Pack(source));
    gobot::Object::Delete(source);

    gobot::SceneState::NodeData data;
    data.parent = -1;
    data.name = "KneeInst";
    data.type = "Joint3D";
    data.instance = asset;
    data.overrides.push_back({gobot::NodePath("."), "drive_damping", gobot::Variant(9.0)});
    data.overrides.push_back({gobot::NodePath("."), "drive_stiffness", gobot::Variant(-5.0)});
    data.overrides.push_back({gobot::NodePath("missing/joint"), "drive_stiffness", gobot::Variant(42.0)});
    data.overrides.push_back({gobot::NodePath("."), "nonexistent_prop", gobot::Variant(1.0)});

    auto world = gobot::MakeRef<gobot::PackedScene>();
    world->GetState()->AddNode(data);

    // Inherited cache applies valid overrides and excludes Rejected / Unresolved overrides.
    EXPECT_DOUBLE_EQ(world->GetInheritedProperty(gobot::NodePath("."), "drive_damping").convert<double>(), 9.0);
    EXPECT_DOUBLE_EQ(world->GetInheritedProperty(gobot::NodePath("."), "drive_stiffness").convert<double>(), 100.0);

    auto* knee = gobot::Object::PointerCastTo<gobot::Joint3D>(world->Instantiate());
    ASSERT_NE(knee, nullptr);
    EXPECT_DOUBLE_EQ(knee->GetDriveDamping(), 9.0);
    EXPECT_DOUBLE_EQ(knee->GetDriveStiffness(), 100.0);

    gobot::PropertyOverride record;
    ASSERT_TRUE(knee->TryGetPropertyOverrideRecord(gobot::NodePath("."), "drive_damping", &record));
    EXPECT_EQ(record.status, gobot::PropertyOverrideStatus::Applied);
    EXPECT_DOUBLE_EQ(record.value.convert<double>(), 9.0);

    ASSERT_TRUE(knee->TryGetPropertyOverrideRecord(gobot::NodePath("."), "drive_stiffness", &record));
    EXPECT_EQ(record.status, gobot::PropertyOverrideStatus::Rejected);
    EXPECT_DOUBLE_EQ(record.value.convert<double>(), -5.0);

    ASSERT_TRUE(knee->TryGetPropertyOverrideRecord(gobot::NodePath("missing/joint"), "drive_stiffness", &record));
    EXPECT_EQ(record.status, gobot::PropertyOverrideStatus::Unresolved);

    ASSERT_TRUE(knee->TryGetPropertyOverrideRecord(gobot::NodePath("."), "nonexistent_prop", &record));
    EXPECT_EQ(record.status, gobot::PropertyOverrideStatus::Unresolved);

    // Coupled property edits must not apply the Rejected override and must preserve its record.
    ASSERT_TRUE(knee->SetPropertyOverride(gobot::NodePath("."), "upper_limit", 1.0));
    EXPECT_DOUBLE_EQ(knee->GetJointPosition(), 1.0);
    EXPECT_DOUBLE_EQ(knee->GetDriveStiffness(), 100.0);
    ASSERT_TRUE(knee->TryGetPropertyOverrideRecord(gobot::NodePath("."), "drive_stiffness", &record));
    EXPECT_EQ(record.status, gobot::PropertyOverrideStatus::Rejected);
    gobot::Object::Delete(knee);

    // 2. Setter-level silent rejection without ValidatePropertyValue also marks status Rejected.
    auto* custom_src = gobot::Object::New<gobot::SilentRejectSetterNode>();
    custom_src->SetName("Custom");
    custom_src->SetPositiveValue(12.0);
    auto custom_asset = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(custom_asset->Pack(custom_src));
    gobot::Object::Delete(custom_src);

    gobot::SceneState::NodeData custom_data;
    custom_data.parent = -1;
    custom_data.name = "CustomInst";
    custom_data.type = "SilentRejectSetterNode";
    custom_data.instance = custom_asset;
    custom_data.overrides.push_back({gobot::NodePath("."), "positive_value", gobot::Variant(-3.0)});
    auto custom_world = gobot::MakeRef<gobot::PackedScene>();
    custom_world->GetState()->AddNode(custom_data);

    // Original PackedScene inherited cache must also ignore the silent-rejected setter override.
    EXPECT_DOUBLE_EQ(
            custom_world->GetInheritedProperty(gobot::NodePath("."), "positive_value").convert<double>(),
            12.0);

    auto* custom_inst = gobot::Object::PointerCastTo<gobot::SilentRejectSetterNode>(custom_world->Instantiate());
    ASSERT_NE(custom_inst, nullptr);
    EXPECT_DOUBLE_EQ(custom_inst->GetPositiveValue(), 12.0);
    ASSERT_TRUE(custom_inst->TryGetPropertyOverrideRecord(gobot::NodePath("."), "positive_value", &record));
    EXPECT_EQ(record.status, gobot::PropertyOverrideStatus::Rejected);
    EXPECT_DOUBLE_EQ(record.value.convert<double>(), -3.0);

    // Setting and clearing a valid override against custom_world restores 12.0 cleanly.
    custom_inst->SetSceneInstance(custom_world);
    ASSERT_TRUE(custom_inst->SetPropertyOverride(gobot::NodePath("."), "positive_value", 33.0));
    EXPECT_DOUBLE_EQ(custom_inst->GetPositiveValue(), 33.0);
    ASSERT_TRUE(custom_inst->ClearPropertyOverride(gobot::NodePath("."), "positive_value"));
    EXPECT_DOUBLE_EQ(custom_inst->GetPositiveValue(), 12.0);

    // Repacking preserves the Rejected status so GetInheritedProperty also ignores it.
    auto* repacked_source = gobot::Object::PointerCastTo<gobot::SilentRejectSetterNode>(custom_world->Instantiate());
    ASSERT_NE(repacked_source, nullptr);
    auto repacked_custom = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(repacked_custom->Pack(repacked_source));
    EXPECT_DOUBLE_EQ(
            repacked_custom->GetInheritedProperty(gobot::NodePath("."), "positive_value").convert<double>(),
            12.0);
    gobot::Object::Delete(repacked_source);
    gobot::Object::Delete(custom_inst);
}

TEST(TestPackedScene, p12f_motion_mode_round_trip_preserves_kinematic_pose_for_instances_expanded_and_non_instances) {
    // 1. Scene instance of an Assembly robot overriding mode=Motion + Slider.joint_position=2.0.
    auto* source = gobot::Object::New<gobot::Robot3D>();
    source->SetName("Robot");
    auto* slider = gobot::Object::New<gobot::Joint3D>();
    slider->SetName("Slider");
    slider->SetJointType(gobot::JointType::Prismatic);
    slider->SetAxis(gobot::Vector3(1.0, 0.0, 0.0));
    slider->SetLowerLimit(0.0);
    slider->SetUpperLimit(10.0);
    source->AddChild(slider);
    auto* link = gobot::Object::New<gobot::Node3D>();
    link->SetName("Link");
    slider->AddChild(link);

    auto asset = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(asset->Pack(source));
    gobot::Object::Delete(source);

    auto* robot = asset->Instantiate();
    ASSERT_NE(robot, nullptr);
    robot->SetSceneInstance(asset);
    ASSERT_TRUE(robot->SetPropertyOverride(gobot::NodePath("."), "mode", gobot::RobotMode::Motion));
    ASSERT_TRUE(robot->SetPropertyOverride(gobot::NodePath("Slider"), "joint_position", 2.0));
    auto* live_link = gobot::Object::PointerCastTo<gobot::Node3D>(robot->GetNodeOrNull(gobot::NodePath("Slider/Link")));
    ASSERT_NE(live_link, nullptr);
    ASSERT_NEAR(live_link->GetPosition().x(), 2.0, 1.0e-5);

    // Authoring pack -> instantiate must restore both joint_position and moved Link pose.
    auto world = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(world->Pack(robot));
    auto* fresh = world->Instantiate();
    ASSERT_NE(fresh, nullptr);
    auto* fresh_slider = gobot::Object::PointerCastTo<gobot::Joint3D>(fresh->GetNodeOrNull(gobot::NodePath("Slider")));
    auto* fresh_link = gobot::Object::PointerCastTo<gobot::Node3D>(fresh->GetNodeOrNull(gobot::NodePath("Slider/Link")));
    ASSERT_NE(fresh_slider, nullptr);
    ASSERT_NE(fresh_link, nullptr);
    EXPECT_DOUBLE_EQ(fresh_slider->GetJointPosition(), 2.0);
    EXPECT_NEAR(fresh_link->GetPosition().x(), 2.0, 1.0e-5);

    // Clearing all overrides reverts mode and restores assembly pose.
    fresh->ClearAllPropertyOverrides();
    EXPECT_EQ(gobot::Object::PointerCastTo<gobot::Robot3D>(fresh)->GetMode(), gobot::RobotMode::Assembly);
    EXPECT_DOUBLE_EQ(fresh_slider->GetJointPosition(), 0.0);
    EXPECT_NEAR(fresh_link->GetPosition().x(), 0.0, 1.0e-5);
    gobot::Object::Delete(fresh);

    // ExpandInstances (Play Mode) pack -> instantiate must also preserve motion_reference_position and Link pose.
    auto expanded_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(expanded_scene->Pack(robot, gobot::PackedScene::PackMode::ExpandInstances));
    auto* expanded_inst = expanded_scene->Instantiate();
    ASSERT_NE(expanded_inst, nullptr);
    auto* expanded_slider =
            gobot::Object::PointerCastTo<gobot::Joint3D>(expanded_inst->GetNodeOrNull(gobot::NodePath("Slider")));
    auto* expanded_link =
            gobot::Object::PointerCastTo<gobot::Node3D>(expanded_inst->GetNodeOrNull(gobot::NodePath("Slider/Link")));
    ASSERT_NE(expanded_slider, nullptr);
    ASSERT_NE(expanded_link, nullptr);
    EXPECT_DOUBLE_EQ(expanded_slider->GetJointPosition(), 2.0);
    EXPECT_DOUBLE_EQ(expanded_slider->GetMotionReferencePosition(), 0.0);
    EXPECT_NEAR(expanded_link->GetPosition().x(), 2.0, 1.0e-5);
    gobot::Object::Delete(expanded_inst);
    gobot::Object::Delete(robot);

    // Reverse override order + assembly transform/axis overrides must still restore in phase/priority order.
    auto combined_world = gobot::MakeRef<gobot::PackedScene>();
    gobot::SceneState::NodeData combined_data;
    combined_data.parent = -1;
    combined_data.name = "Robot";
    combined_data.type = "Robot3D";
    combined_data.instance = asset;
    combined_data.overrides.push_back({gobot::NodePath("Slider"), "joint_position", gobot::Variant(2.0)});
    combined_data.overrides.push_back({gobot::NodePath("."), "mode", gobot::Variant(gobot::RobotMode::Motion)});
    combined_data.overrides.push_back({gobot::NodePath("Slider"), "axis", gobot::Variant(gobot::Vector3(0.0, 1.0, 0.0))});
    combined_data.overrides.push_back({gobot::NodePath("Slider/Link"), "position", gobot::Variant(gobot::Vector3(1.0, 0.0, 0.0))});
    combined_world->GetState()->AddNode(combined_data);

    auto* combined_inst = combined_world->Instantiate();
    ASSERT_NE(combined_inst, nullptr);
    auto* combined_link =
            gobot::Object::PointerCastTo<gobot::Node3D>(combined_inst->GetNodeOrNull(gobot::NodePath("Slider/Link")));
    ASSERT_NE(combined_link, nullptr);
    EXPECT_TRUE(combined_link->GetPosition().isApprox(gobot::Vector3(1.0, 2.0, 0.0), 1.0e-5));
    gobot::Object::Delete(combined_inst);

    // 2. Non-instance robot authored at non-zero reference pose (0.4) and moved in Motion mode to 0.9.
    auto* rev_robot = gobot::Object::New<gobot::Robot3D>();
    rev_robot->SetName("RevRobot");
    auto* rev_joint = gobot::Object::New<gobot::Joint3D>();
    rev_joint->SetName("Hinge");
    rev_joint->SetJointType(gobot::JointType::Revolute);
    rev_joint->SetAxis(gobot::Vector3::UnitZ());
    rev_joint->SetLowerLimit(-2.0);
    rev_joint->SetUpperLimit(2.0);
    rev_joint->SetJointPosition(0.4);
    auto* rev_link = gobot::Object::New<gobot::Link3D>();
    rev_link->SetName("Arm");
    rev_link->SetPosition({1.0, 0.0, 0.0});
    rev_robot->AddChild(rev_joint);
    rev_joint->AddChild(rev_link);

    // Also capture assembly-mode asset with q0 = 0.4 for instance test below.
    auto rev_assembly_asset = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(rev_assembly_asset->Pack(rev_robot));

    rev_robot->SetMode(gobot::RobotMode::Motion);
    rev_joint->SetJointPosition(0.9);
    const gobot::Vector3 expected_arm_pos(std::cos(0.5), std::sin(0.5), 0.0);
    ASSERT_TRUE(rev_link->GetPosition().isApprox(expected_arm_pos, 1.0e-5));

    auto rev_packed = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(rev_packed->Pack(rev_robot));
    gobot::Object::Delete(rev_robot);

    auto* rev_restored = gobot::Object::PointerCastTo<gobot::Robot3D>(rev_packed->Instantiate());
    ASSERT_NE(rev_restored, nullptr);
    auto* rev_restored_joint =
            gobot::Object::PointerCastTo<gobot::Joint3D>(rev_restored->GetNodeOrNull(gobot::NodePath("Hinge")));
    auto* rev_restored_link =
            gobot::Object::PointerCastTo<gobot::Link3D>(rev_restored->GetNodeOrNull(gobot::NodePath("Hinge/Arm")));
    ASSERT_NE(rev_restored_joint, nullptr);
    ASSERT_NE(rev_restored_link, nullptr);
    EXPECT_NEAR(rev_restored_joint->GetJointPosition(), 0.9, 1.0e-5);
    EXPECT_NEAR(rev_restored_joint->GetMotionReferencePosition(), 0.4, 1.0e-5);
    EXPECT_TRUE(rev_restored_link->GetPosition().isApprox(expected_arm_pos, 1.0e-5));

    // Toggling Assembly -> Motion without editing joint_position preserves the motion pose.
    rev_restored->SetMode(gobot::RobotMode::Assembly);
    EXPECT_TRUE(rev_restored_link->GetPosition().isApprox(gobot::Vector3(1.0, 0.0, 0.0), 1.0e-5));
    rev_restored->SetMode(gobot::RobotMode::Motion);
    EXPECT_TRUE(rev_restored_link->GetPosition().isApprox(expected_arm_pos, 1.0e-5));
    gobot::Object::Delete(rev_restored);

    // 3. Scene instance of non-zero assembly asset (q0=0.4) overriding mode=Motion and joint_position=0.9.
    auto* rev_inst = rev_assembly_asset->Instantiate();
    ASSERT_NE(rev_inst, nullptr);
    rev_inst->SetSceneInstance(rev_assembly_asset);
    ASSERT_TRUE(rev_inst->SetPropertyOverride(gobot::NodePath("."), "mode", gobot::RobotMode::Motion));
    ASSERT_TRUE(rev_inst->SetPropertyOverride(gobot::NodePath("Hinge"), "joint_position", 0.9));
    auto rev_inst_world = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(rev_inst_world->Pack(rev_inst));
    gobot::Object::Delete(rev_inst);

    auto* rev_inst_fresh = rev_inst_world->Instantiate();
    ASSERT_NE(rev_inst_fresh, nullptr);
    auto* rev_inst_link =
            gobot::Object::PointerCastTo<gobot::Link3D>(rev_inst_fresh->GetNodeOrNull(gobot::NodePath("Hinge/Arm")));
    ASSERT_NE(rev_inst_link, nullptr);
    EXPECT_TRUE(rev_inst_link->GetPosition().isApprox(expected_arm_pos, 1.0e-5));
    gobot::Object::Delete(rev_inst_fresh);
}

TEST(TestPackedScene, p12g_motion_kinematic_state_round_trip_order_limits_axis_and_assembly_toggle) {
    using namespace gobot;

    auto make_slider_robot = [](double q0, bool as_instance) -> Robot3D* {
        auto* source = Object::New<Robot3D>();
        source->SetName("Robot");
        auto* slider = Object::New<Joint3D>();
        slider->SetName("Slider");
        slider->SetJointType(JointType::Prismatic);
        slider->SetAxis(Vector3(1.0, 0.0, 0.0));
        slider->SetLowerLimit(0.0);
        slider->SetUpperLimit(10.0);
        slider->SetJointPosition(q0);
        source->AddChild(slider);
        auto* link = Object::New<Link3D>();
        link->SetName("Link");
        slider->AddChild(link);
        if (!as_instance) {
            return source;
        }
        auto asset = MakeRef<PackedScene>();
        EXPECT_TRUE(asset->Pack(source));
        Object::Delete(source);
        auto* inst = asset->Instantiate();
        EXPECT_NE(inst, nullptr);
        inst->SetSceneInstance(asset);
        return Object::PointerCastTo<Robot3D>(inst);
    };

    auto slider_of = [](Node* robot) -> Joint3D* {
        return Object::PointerCastTo<Joint3D>(robot->GetNodeOrNull(NodePath("Slider")));
    };
    auto link_of = [](Node* robot) -> Node3D* {
        return Object::PointerCastTo<Node3D>(robot->GetNodeOrNull(NodePath("Slider/Link")));
    };
    auto verify_round_trip = [&](Node* robot, double expected_q, double expected_ref, const Vector3& expected_pos) {
        ASSERT_DOUBLE_EQ(slider_of(robot)->GetJointPosition(), expected_q);
        ASSERT_DOUBLE_EQ(slider_of(robot)->GetMotionReferencePosition(), expected_ref);
        ASSERT_TRUE(link_of(robot)->GetPosition().isApprox(expected_pos, 1.0e-5));

        for (PackedScene::PackMode mode : {PackedScene::PackMode::Authoring, PackedScene::PackMode::ExpandInstances}) {
            auto packed = MakeRef<PackedScene>();
            ASSERT_TRUE(packed->Pack(robot, mode));
            Node* fresh = packed->Instantiate();
            ASSERT_NE(fresh, nullptr);
            EXPECT_DOUBLE_EQ(slider_of(fresh)->GetJointPosition(), expected_q);
            EXPECT_DOUBLE_EQ(slider_of(fresh)->GetMotionReferencePosition(), expected_ref);
            EXPECT_TRUE(link_of(fresh)->GetPosition().isApprox(expected_pos, 1.0e-5));
            Object::Delete(fresh);
        }
    };

    // 1. P0-1: Editing joint_position before mode=Motion produces the exact same pose as mode-first.
    {
        Robot3D* robot = make_slider_robot(0.0, true);
        ASSERT_TRUE(robot->SetPropertyOverride(NodePath("Slider"), "joint_position", 2.0));
        ASSERT_TRUE(robot->SetPropertyOverride(NodePath("."), "mode", RobotMode::Motion));
        verify_round_trip(robot, 2.0, 0.0, Vector3(2.0, 0.0, 0.0));
        Object::Delete(robot);
    }

    // 2. P1-1: Lowering upper_limit preserves historical q_ref=4.0 for non-instance and instance robots.
    {
        Robot3D* robot = make_slider_robot(4.0, false);
        robot->SetMode(RobotMode::Motion);
        slider_of(robot)->SetJointPosition(1.0);
        slider_of(robot)->SetUpperLimit(2.0);
        verify_round_trip(robot, 1.0, 4.0, Vector3(-3.0, 0.0, 0.0));
        Object::Delete(robot);
    }
    {
        // Even when source SceneState omits motion_reference_position (hand-crafted/legacy asset).
        auto asset = MakeRef<PackedScene>();
        SceneState::NodeData robot_data;
        robot_data.type = "Robot3D";
        robot_data.name = "Robot";
        robot_data.parent = -1;
        robot_data.properties.push_back({"mode", Variant(RobotMode::Assembly)});
        SceneState::NodeData slider_data;
        slider_data.type = "Joint3D";
        slider_data.name = "Slider";
        slider_data.parent = 0;
        slider_data.properties.push_back({"joint_type", Variant(JointType::Prismatic)});
        slider_data.properties.push_back({"axis", Variant(Vector3(1.0, 0.0, 0.0))});
        slider_data.properties.push_back({"lower_limit", Variant(0.0)});
        slider_data.properties.push_back({"upper_limit", Variant(10.0)});
        slider_data.properties.push_back({"joint_position", Variant(4.0)});
        SceneState::NodeData link_data;
        link_data.type = "Link3D";
        link_data.name = "Link";
        link_data.parent = 1;
        asset->GetState()->AddNode(robot_data);
        asset->GetState()->AddNode(slider_data);
        asset->GetState()->AddNode(link_data);

        auto* robot = Object::PointerCastTo<Robot3D>(asset->Instantiate());
        ASSERT_NE(robot, nullptr);
        robot->SetSceneInstance(asset);
        ASSERT_TRUE(robot->SetPropertyOverride(NodePath("."), "mode", RobotMode::Motion));
        ASSERT_TRUE(robot->SetPropertyOverride(NodePath("Slider"), "joint_position", 1.0));
        ASSERT_TRUE(robot->SetPropertyOverride(NodePath("Slider"), "upper_limit", 2.0));
        verify_round_trip(robot, 1.0, 4.0, Vector3(-3.0, 0.0, 0.0));
        Object::Delete(robot);

        // Overriding only mode=Motion + upper_limit=2.0 (without joint_position override) also keeps q_ref=4.0.
        auto* clamped_only = Object::PointerCastTo<Robot3D>(asset->Instantiate());
        ASSERT_NE(clamped_only, nullptr);
        clamped_only->SetSceneInstance(asset);
        ASSERT_TRUE(clamped_only->SetPropertyOverride(NodePath("."), "mode", RobotMode::Motion));
        ASSERT_TRUE(clamped_only->SetPropertyOverride(NodePath("Slider"), "upper_limit", 2.0));
        verify_round_trip(clamped_only, 2.0, 4.0, Vector3(-2.0, 0.0, 0.0));
        Object::Delete(clamped_only);
    }

    // 3. P1-1: Toggling back to Assembly and saving preserves q_ref when re-entering Motion.
    {
        Robot3D* robot = make_slider_robot(0.0, false);
        robot->SetMode(RobotMode::Motion);
        slider_of(robot)->SetJointPosition(2.0);
        robot->SetMode(RobotMode::Assembly);

        auto world = MakeRef<PackedScene>();
        ASSERT_TRUE(world->Pack(robot));
        auto* fresh = Object::PointerCastTo<Robot3D>(world->Instantiate());
        ASSERT_NE(fresh, nullptr);
        EXPECT_DOUBLE_EQ(slider_of(fresh)->GetMotionReferencePosition(), 0.0);
        EXPECT_DOUBLE_EQ(slider_of(fresh)->GetJointPosition(), 2.0);

        robot->SetMode(RobotMode::Motion);
        fresh->SetMode(RobotMode::Motion);
        EXPECT_DOUBLE_EQ(link_of(fresh)->GetPosition().x(), link_of(robot)->GetPosition().x());
        EXPECT_NEAR(link_of(fresh)->GetPosition().x(), 2.0, 1.0e-5);
        Object::Delete(fresh);
        Object::Delete(robot);
    }

    // 4. P1-2: Editing axis and joint_type in Motion mode refreshes live pose immediately and round-trips.
    {
        Robot3D* robot = make_slider_robot(0.0, true);
        ASSERT_TRUE(robot->SetPropertyOverride(NodePath("."), "mode", RobotMode::Motion));
        ASSERT_TRUE(robot->SetPropertyOverride(NodePath("Slider"), "joint_position", 2.0));
        ASSERT_TRUE(link_of(robot)->GetPosition().isApprox(Vector3(2.0, 0.0, 0.0), 1.0e-5));

        ASSERT_TRUE(robot->SetPropertyOverride(NodePath("Slider"), "axis", Vector3(0.0, 1.0, 0.0)));
        verify_round_trip(robot, 2.0, 0.0, Vector3(0.0, 2.0, 0.0));

        ASSERT_TRUE(robot->SetPropertyOverride(NodePath("Slider"), "joint_type", JointType::Fixed));
        verify_round_trip(robot, 2.0, 0.0, Vector3(0.0, 0.0, 0.0));

        ASSERT_TRUE(robot->SetPropertyOverride(NodePath("Slider"), "joint_type", JointType::Prismatic));
        verify_round_trip(robot, 2.0, 0.0, Vector3(0.0, 2.0, 0.0));
        Object::Delete(robot);
    }

    // 5. ClearAllPropertyOverrides cleanly reverts Link.position + mode=Motion together,
    //    and Motion-mode source assets support overriding mode=Assembly + Link.position.
    {
        Robot3D* robot = make_slider_robot(0.0, true);
        ASSERT_TRUE(robot->SetPropertyOverride(NodePath("Slider/Link"), "position", Vector3(5.0, 0.0, 0.0)));
        ASSERT_TRUE(robot->SetPropertyOverride(NodePath("."), "mode", RobotMode::Motion));
        ASSERT_TRUE(robot->SetPropertyOverride(NodePath("Slider"), "joint_position", 2.0));
        verify_round_trip(robot, 2.0, 0.0, Vector3(7.0, 0.0, 0.0));

        robot->ClearAllPropertyOverrides();
        EXPECT_EQ(robot->GetMode(), RobotMode::Assembly);
        EXPECT_DOUBLE_EQ(slider_of(robot)->GetJointPosition(), 0.0);
        EXPECT_TRUE(link_of(robot)->GetPosition().isApprox(Vector3(0.0, 0.0, 0.0), 1.0e-5));
        Object::Delete(robot);

        Robot3D* motion_src = make_slider_robot(0.0, false);
        motion_src->SetMode(RobotMode::Motion);
        slider_of(motion_src)->SetJointPosition(1.5);
        auto motion_asset = MakeRef<PackedScene>();
        ASSERT_TRUE(motion_asset->Pack(motion_src));
        Object::Delete(motion_src);

        auto* inst = Object::PointerCastTo<Robot3D>(motion_asset->Instantiate());
        ASSERT_NE(inst, nullptr);
        inst->SetSceneInstance(motion_asset);
        ASSERT_TRUE(link_of(inst)->GetPosition().isApprox(Vector3(1.5, 0.0, 0.0), 1.0e-5));
        ASSERT_TRUE(inst->SetPropertyOverride(NodePath("."), "mode", RobotMode::Assembly));
        ASSERT_TRUE(inst->SetPropertyOverride(NodePath("Slider/Link"), "position", Vector3(5.0, 0.0, 0.0)));

        auto world = MakeRef<PackedScene>();
        ASSERT_TRUE(world->Pack(inst));
        auto* reloaded = Object::PointerCastTo<Robot3D>(world->Instantiate());
        ASSERT_NE(reloaded, nullptr);
        EXPECT_EQ(reloaded->GetMode(), RobotMode::Assembly);
        EXPECT_TRUE(link_of(reloaded)->GetPosition().isApprox(Vector3(5.0, 0.0, 0.0), 1.0e-5));
        Object::Delete(reloaded);
        Object::Delete(inst);
    }
}

TEST(TestPackedScene, p12h_subscene_instances_inside_robot_detached_link_and_initial_position_limits) {
    using namespace gobot;

    auto make_plain_slider_robot = []() -> Robot3D* {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* slider = Object::New<Joint3D>();
        slider->SetName("Slider");
        slider->SetJointType(JointType::Prismatic);
        slider->SetAxis(Vector3(1.0, 0.0, 0.0));
        slider->SetLowerLimit(0.0);
        slider->SetUpperLimit(10.0);
        slider->SetJointPosition(0.0);
        robot->AddChild(slider);
        auto* link = Object::New<Link3D>();
        link->SetName("Link");
        slider->AddChild(link);
        return robot;
    };

    auto slider_of = [](Node* robot) -> Joint3D* {
        return Object::PointerCastTo<Joint3D>(robot->GetNodeOrNull(NodePath("Slider")));
    };
    auto link_of = [](Node* robot) -> Node3D* {
        return Object::PointerCastTo<Node3D>(robot->GetNodeOrNull(NodePath("Slider/Link")));
    };

    // 1. P0-1: Link subscene instance and Joint subscene instance inside a plain Robot3D.
    for (bool instance_joint : {false, true}) {
        Robot3D* robot = make_plain_slider_robot();
        Joint3D* joint = slider_of(robot);
        Node* parent = instance_joint ? static_cast<Node*>(robot) : static_cast<Node*>(joint);
        Node* child = parent->GetChild(0);
        auto asset = MakeRef<PackedScene>();
        ASSERT_TRUE(asset->Pack(child));
        parent->RemoveChild(child);
        Object::Delete(child);

        Node* instance = asset->Instantiate();
        ASSERT_NE(instance, nullptr);
        instance->SetSceneInstance(asset);
        parent->AddChild(instance);

        joint = slider_of(robot);
        ASSERT_TRUE(instance->SetPropertyOverride(
                NodePath(instance_joint ? "Link" : "."),
                "position",
                Variant(Vector3(5.0, 0.0, 0.0))));
        robot->SetMode(RobotMode::Motion);
        if (instance_joint) {
            ASSERT_TRUE(instance->SetPropertyOverride(NodePath("."), "joint_position", 2.0));
        } else {
            joint->SetJointPosition(2.0);
        }
        ASSERT_NEAR(link_of(robot)->GetPosition().x(), 7.0, 1.0e-5);

        for (PackedScene::PackMode mode : {PackedScene::PackMode::ExpandInstances, PackedScene::PackMode::Authoring}) {
            auto world = MakeRef<PackedScene>();
            ASSERT_TRUE(world->Pack(robot, mode));
            auto* fresh = Object::PointerCastTo<Robot3D>(world->Instantiate());
            ASSERT_NE(fresh, nullptr);
            EXPECT_EQ(fresh->GetMode(), RobotMode::Motion);
            EXPECT_DOUBLE_EQ(slider_of(fresh)->GetJointPosition(), 2.0);
            EXPECT_NEAR(link_of(fresh)->GetPosition().x(), 7.0, 1.0e-5);

            if (mode == PackedScene::PackMode::Authoring && instance_joint) {
                ASSERT_TRUE(slider_of(fresh)->SetPropertyOverride(NodePath("."), "joint_position", 3.0));
            } else {
                slider_of(fresh)->SetJointPosition(3.0);
            }
            EXPECT_NEAR(link_of(fresh)->GetPosition().x(), 8.0, 1.0e-5);

            fresh->SetMode(RobotMode::Assembly);
            EXPECT_NEAR(link_of(fresh)->GetPosition().x(), 5.0, 1.0e-5);
            Object::Delete(fresh);
        }

        // Also verify nesting RobotWithSubscene as an outer scene instance with outer overrides.
        if (instance_joint) {
            auto robot_prefab = MakeRef<PackedScene>();
            ASSERT_TRUE(robot_prefab->Pack(robot, PackedScene::PackMode::Authoring));
            auto* outer = Object::PointerCastTo<Robot3D>(robot_prefab->Instantiate());
            ASSERT_NE(outer, nullptr);
            outer->SetSceneInstance(robot_prefab);
            EXPECT_NEAR(link_of(outer)->GetPosition().x(), 7.0, 1.0e-5);
            ASSERT_TRUE(outer->SetPropertyOverride(NodePath("Slider"), "joint_position", 4.0));
            EXPECT_NEAR(link_of(outer)->GetPosition().x(), 9.0, 1.0e-5);

            auto world = MakeRef<PackedScene>();
            ASSERT_TRUE(world->Pack(outer, PackedScene::PackMode::Authoring));
            auto* outer_reloaded = Object::PointerCastTo<Robot3D>(world->Instantiate());
            ASSERT_NE(outer_reloaded, nullptr);
            EXPECT_NEAR(link_of(outer_reloaded)->GetPosition().x(), 9.0, 1.0e-5);
            outer_reloaded->SetMode(RobotMode::Assembly);
            EXPECT_NEAR(link_of(outer_reloaded)->GetPosition().x(), 5.0, 1.0e-5);
            Object::Delete(outer_reloaded);
            Object::Delete(outer);
        }

        Object::Delete(robot);
    }

    // 2. P0-2: Scene-layer child assembly cache stays valid across Reparent, Delete, and AddChild in Motion mode.
    {
        Robot3D* robot = make_plain_slider_robot();
        Joint3D* joint = slider_of(robot);
        Node3D* link = link_of(robot);

        robot->SetMode(RobotMode::Motion);
        joint->SetJointPosition(2.0);
        ASSERT_NEAR(link->GetPosition().x(), 2.0, 1.0e-5);

        // Detaching via Reparent stops the original Joint3D from driving the Link.
        link->Reparent(robot);
        ASSERT_EQ(link->GetParent(), robot);
        const Vector3 detached_pos = link->GetPosition();
        joint->SetAxis(Vector3(0.0, 1.0, 0.0));
        joint->SetJointPosition(5.0);
        EXPECT_TRUE(link->GetPosition().isApprox(detached_pos, 1.0e-5));

        // Attaching a new Link while Motion mode is active computes its assembly pose consistently.
        joint->SetAxis(Vector3(1.0, 0.0, 0.0));
        joint->SetJointPosition(2.0);
        auto* added = Object::New<Link3D>();
        added->SetName("AddedLink");
        added->SetPosition(Vector3(6.0, 0.0, 0.0));
        joint->AddChild(added);
        EXPECT_NEAR(added->GetPosition().x(), 6.0, 1.0e-5);
        joint->SetJointPosition(3.0);
        EXPECT_NEAR(added->GetPosition().x(), 7.0, 1.0e-5);

        // Deleting a child while Motion mode is active removes its cache entry without dangling access.
        Object::Delete(added);
        joint->SetAxis(Vector3(0.0, 0.0, 1.0));
        joint->SetJointPosition(1.0);
        robot->SetMode(RobotMode::Assembly);
        EXPECT_TRUE(link->GetPosition().isApprox(detached_pos, 1.0e-5));
        Object::Delete(robot);
    }

    // 3. P1-1: initial_position obeys current joint limits consistently across live edits, overrides, and reloads.
    {
        Robot3D* robot = make_plain_slider_robot();
        Joint3D* joint = slider_of(robot);
        joint->SetInitialPosition(4.0);
        EXPECT_DOUBLE_EQ(joint->GetInitialPosition(), 4.0);

        joint->SetUpperLimit(2.0);
        EXPECT_DOUBLE_EQ(joint->GetInitialPosition(), 2.0);
        for (PackedScene::PackMode mode : {PackedScene::PackMode::Authoring, PackedScene::PackMode::ExpandInstances}) {
            auto packed = MakeRef<PackedScene>();
            ASSERT_TRUE(packed->Pack(robot, mode));
            Node* copy = packed->Instantiate();
            ASSERT_NE(copy, nullptr);
            EXPECT_DOUBLE_EQ(slider_of(copy)->GetInitialPosition(), 2.0);
            Object::Delete(copy);
        }

        joint->SetLowerLimit(1.5);
        EXPECT_DOUBLE_EQ(joint->GetInitialPosition(), 2.0);
        joint->SetInitialPosition(1.0);
        EXPECT_DOUBLE_EQ(joint->GetInitialPosition(), 1.5);
        joint->SetLowerLimit(1.75);
        EXPECT_DOUBLE_EQ(joint->GetInitialPosition(), 1.75);
        joint->SetJointType(JointType::Continuous);
        joint->SetInitialPosition(5.0);
        EXPECT_DOUBLE_EQ(joint->GetInitialPosition(), 5.0);
        joint->SetJointType(JointType::Revolute);
        EXPECT_DOUBLE_EQ(joint->GetInitialPosition(), 2.0);
        Object::Delete(robot);

        // Scene instance: overriding initial_position=4.0 then upper_limit=2.0 clamps live value to 2.0
        // while preserving authored override 4.0 across save/reload and ClearPropertyOverride(upper_limit).
        Robot3D* src = make_plain_slider_robot();
        auto asset = MakeRef<PackedScene>();
        ASSERT_TRUE(asset->Pack(src));
        Object::Delete(src);

        auto* inst = Object::PointerCastTo<Robot3D>(asset->Instantiate());
        ASSERT_NE(inst, nullptr);
        inst->SetSceneInstance(asset);
        ASSERT_TRUE(inst->SetPropertyOverride(NodePath("Slider"), "initial_position", 4.0));
        ASSERT_TRUE(inst->SetPropertyOverride(NodePath("Slider"), "upper_limit", 2.0));
        EXPECT_DOUBLE_EQ(slider_of(inst)->GetInitialPosition(), 2.0);
        Variant authored_init;
        ASSERT_TRUE(inst->TryGetPropertyOverride(NodePath("Slider"), "initial_position", &authored_init));
        EXPECT_DOUBLE_EQ(authored_init.convert<double>(), 4.0);

        for (PackedScene::PackMode mode : {PackedScene::PackMode::Authoring, PackedScene::PackMode::ExpandInstances}) {
            auto world = MakeRef<PackedScene>();
            ASSERT_TRUE(world->Pack(inst, mode));
            auto* copy = Object::PointerCastTo<Robot3D>(world->Instantiate());
            ASSERT_NE(copy, nullptr);
            EXPECT_DOUBLE_EQ(slider_of(copy)->GetInitialPosition(), 2.0);
            if (mode == PackedScene::PackMode::Authoring) {
                ASSERT_TRUE(copy->ClearPropertyOverride(NodePath("Slider"), "upper_limit"));
                EXPECT_DOUBLE_EQ(slider_of(copy)->GetInitialPosition(), 4.0);
            }
            Object::Delete(copy);
        }
        Object::Delete(inst);
    }
}

TEST(TestPackedScene, MirroredNodeSetQuaternionPreservesMatrixAcrossPackModes) {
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
            {-1.0f, -2.0f, -3.0f}};

    for (const Quaternion& quat : rotations) {
        for (const Vector3& scale : scales) {
            auto* node = Object::New<Node3D>();
            node->SetName("Mirror");
            node->SetPosition({0.5f, -1.25f, 2.0f});
            node->SetScale(scale);
            node->SetQuaternion(quat);

            const Affine3 before = node->GetTransform();
            EXPECT_TRUE(node->GetScale().isApprox(scale, 1.0e-5));

            for (const auto mode : {PackedScene::PackMode::Authoring, PackedScene::PackMode::ExpandInstances}) {
                auto packed = MakeRef<PackedScene>();
                ASSERT_TRUE(packed->Pack(node, mode));
                auto* copy = Object::PointerCastTo<Node3D>(packed->Instantiate());
                ASSERT_NE(copy, nullptr);
                EXPECT_TRUE(copy->GetTransform().matrix().isApprox(before.matrix(), 1.0e-5));
                EXPECT_TRUE(copy->GetScale().isApprox(scale, 1.0e-5));
                Object::Delete(copy);
            }
            Object::Delete(node);
        }
    }
}

TEST(TestPackedScene, p13d_programmatic_instance_properties_and_cache_unify_dependent_replay) {
    using namespace gobot;

    auto* source = Object::New<Joint3D>();
    source->SetName("Joint");
    source->SetJointType(JointType::Continuous);
    source->SetLowerLimit(-1.0);
    source->SetUpperLimit(1.0);
    source->SetJointPosition(5.0);
    source->SetInitialPosition(4.0);
    auto base_asset = MakeRef<PackedScene>();
    ASSERT_TRUE(base_asset->Pack(source));
    Object::Delete(source);

    // 1. Programmatic SceneState carrying instance + properties is normalized into overrides["."]
    //    so InheritedPropertyCache, Instantiate, Pack(Authoring), and Revert all agree.
    auto legacy_state = MakeRef<SceneState>();
    SceneState::NodeData node_data;
    node_data.type = "Joint3D";
    node_data.name = "JointInst";
    node_data.parent = -1;
    node_data.instance = base_asset;
    node_data.properties.push_back({"joint_type", JointType::Revolute});
    node_data.properties.push_back({"lower_limit", 0.0});
    node_data.properties.push_back({"upper_limit", 10.0});
    legacy_state->AddNode(node_data);

    ASSERT_EQ(legacy_state->GetNodeCount(), 1u);
    EXPECT_TRUE(legacy_state->GetNodeData(0)->properties.empty());
    EXPECT_EQ(legacy_state->GetNodeData(0)->overrides.size(), 3u);

    auto legacy_scene = MakeRef<PackedScene>();
    legacy_scene->SetState(legacy_state);
    EXPECT_NEAR(legacy_scene->GetInheritedProperty(NodePath("."), "joint_position").convert<double>(), 5.0, 1.0e-6);
    EXPECT_NEAR(legacy_scene->GetInheritedProperty(NodePath("."), "initial_position").convert<double>(), 4.0, 1.0e-6);

    auto* inst = Object::PointerCastTo<Joint3D>(legacy_scene->Instantiate());
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(inst->GetJointType(), JointType::Revolute);
    EXPECT_NEAR(inst->GetLowerLimit(), 0.0, 1.0e-6);
    EXPECT_NEAR(inst->GetUpperLimit(), 10.0, 1.0e-6);
    EXPECT_NEAR(inst->GetJointPosition(), 5.0, 1.0e-6);
    EXPECT_NEAR(inst->GetInitialPosition(), 4.0, 1.0e-6);
    EXPECT_TRUE(inst->HasPropertyOverride(NodePath("."), "joint_type"));
    EXPECT_TRUE(inst->HasPropertyOverride(NodePath("."), "lower_limit"));
    EXPECT_TRUE(inst->HasPropertyOverride(NodePath("."), "upper_limit"));

    // Repacking the instantiated node in Authoring mode must preserve the normalized overrides.
    auto repacked = MakeRef<PackedScene>();
    ASSERT_TRUE(repacked->Pack(inst, PackedScene::PackMode::Authoring));
    auto* reloaded = Object::PointerCastTo<Joint3D>(repacked->Instantiate());
    ASSERT_NE(reloaded, nullptr);
    EXPECT_EQ(reloaded->GetJointType(), JointType::Revolute);
    EXPECT_NEAR(reloaded->GetLowerLimit(), 0.0, 1.0e-6);
    EXPECT_NEAR(reloaded->GetUpperLimit(), 10.0, 1.0e-6);
    EXPECT_NEAR(reloaded->GetJointPosition(), 5.0, 1.0e-6);
    EXPECT_NEAR(reloaded->GetInitialPosition(), 4.0, 1.0e-6);
    Object::Delete(reloaded);

    inst->SetSceneInstance(legacy_scene);
    ASSERT_TRUE(inst->SetPropertyOverride(NodePath("."), "joint_position", 6.0));
    EXPECT_NEAR(inst->GetJointPosition(), 6.0, 1.0e-6);
    ASSERT_TRUE(inst->ClearPropertyOverride(NodePath("."), "joint_position"));
    EXPECT_NEAR(inst->GetJointPosition(), 5.0, 1.0e-6);
    Object::Delete(inst);

    // 2. Combined instance + properties + overrides on "." lets explicit overrides shadow properties
    //    and survives Instantiate -> Pack(Authoring) -> Instantiate.
    auto mixed_state = MakeRef<SceneState>();
    SceneState::NodeData mixed_data;
    mixed_data.type = "Joint3D";
    mixed_data.name = "MixedJoint";
    mixed_data.parent = -1;
    mixed_data.instance = base_asset;
    mixed_data.properties.push_back({"joint_type", JointType::Revolute});
    mixed_data.properties.push_back({"upper_limit", 2.0});
    mixed_data.overrides.push_back({NodePath("."), "lower_limit", Variant(0.0)});
    mixed_data.overrides.push_back({NodePath("."), "upper_limit", Variant(10.0)});
    mixed_state->AddNode(mixed_data);

    auto mixed_scene = MakeRef<PackedScene>();
    mixed_scene->SetState(mixed_state);
    EXPECT_NEAR(mixed_scene->GetInheritedProperty(NodePath("."), "joint_position").convert<double>(), 5.0, 1.0e-6);
    auto* mixed_inst = Object::PointerCastTo<Joint3D>(mixed_scene->Instantiate());
    ASSERT_NE(mixed_inst, nullptr);
    EXPECT_EQ(mixed_inst->GetJointType(), JointType::Revolute);
    EXPECT_NEAR(mixed_inst->GetUpperLimit(), 10.0, 1.0e-6);
    EXPECT_NEAR(mixed_inst->GetJointPosition(), 5.0, 1.0e-6);

    auto mixed_repacked = MakeRef<PackedScene>();
    ASSERT_TRUE(mixed_repacked->Pack(mixed_inst, PackedScene::PackMode::Authoring));
    auto* mixed_reloaded = Object::PointerCastTo<Joint3D>(mixed_repacked->Instantiate());
    ASSERT_NE(mixed_reloaded, nullptr);
    EXPECT_EQ(mixed_reloaded->GetJointType(), JointType::Revolute);
    EXPECT_NEAR(mixed_reloaded->GetLowerLimit(), 0.0, 1.0e-6);
    EXPECT_NEAR(mixed_reloaded->GetUpperLimit(), 10.0, 1.0e-6);
    EXPECT_NEAR(mixed_reloaded->GetJointPosition(), 5.0, 1.0e-6);
    Object::Delete(mixed_reloaded);
    Object::Delete(mixed_inst);
}

TEST(TestPackedScene, p13d_override_rejects_non_finite_and_overflow_numeric_values) {
    using namespace gobot;

    auto* src_root = Object::New<Node3D>();
    src_root->SetName("AssetRoot");
    auto* src_cam = Object::New<Camera3D>();
    src_cam->SetName("Cam");
    src_cam->SetFovy(75.0);
    src_cam->SetImageWidth(640);
    src_root->AddChild(src_cam);
    auto* src_light = Object::New<DirectionalLight3D>();
    src_light->SetName("Sun");
    src_light->SetIntensity(static_cast<RealType>(2.0));
    src_root->AddChild(src_light);
    auto* src_mesh = Object::New<MeshInstance3D>();
    src_mesh->SetName("Mesh");
    src_mesh->SetSurfaceColor(Color(0.2f, 0.4f, 0.6f, 1.0f));
    src_root->AddChild(src_mesh);

    auto asset = MakeRef<PackedScene>();
    ASSERT_TRUE(asset->Pack(src_root));
    Object::Delete(src_root);

    auto* inst = Object::PointerCastTo<Node3D>(asset->Instantiate());
    ASSERT_NE(inst, nullptr);
    inst->SetSceneInstance(asset);

    auto* cam = Object::PointerCastTo<Camera3D>(inst->GetNodeOrNull(NodePath("Cam")));
    auto* light = Object::PointerCastTo<DirectionalLight3D>(inst->GetNodeOrNull(NodePath("Sun")));
    auto* mesh = Object::PointerCastTo<MeshInstance3D>(inst->GetNodeOrNull(NodePath("Mesh")));
    ASSERT_NE(cam, nullptr);
    ASSERT_NE(light, nullptr);
    ASSERT_NE(mesh, nullptr);

    const RealType nan_val = std::numeric_limits<RealType>::quiet_NaN();
    const RealType inf_val = std::numeric_limits<RealType>::infinity();

    // 1. Non-finite scalar overrides (NaN / +inf / -inf) are rejected before mutating node or recording override.
    EXPECT_FALSE(inst->SetPropertyOverride(NodePath("Cam"), "fov_y", Variant(nan_val)));
    EXPECT_FALSE(inst->SetPropertyOverride(NodePath("Cam"), "fov_y", Variant(inf_val)));
    EXPECT_FALSE(inst->SetPropertyOverride(NodePath("Cam"), "fov_y", Variant(-inf_val)));
    EXPECT_NEAR(cam->GetFovy(), 75.0, 1.0e-6);
    EXPECT_FALSE(inst->HasPropertyOverride(NodePath("Cam"), "fov_y"));

    // 2. SceneCommand path also rejects NaN cleanly without dirtying the command stack.
    SceneCommandStack stack;
    EXPECT_FALSE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            cam->GetInstanceId(), "fov_y", Variant(nan_val))));
    EXPECT_FALSE(stack.CanUndo());
    EXPECT_NEAR(cam->GetFovy(), 75.0, 1.0e-6);
    EXPECT_FALSE(inst->HasPropertyOverride(NodePath("Cam"), "fov_y"));

    // 3. Non-finite compound types (Vector3, Color) and float overflow (1e60 -> float) are rejected.
    EXPECT_FALSE(inst->SetPropertyOverride(NodePath("Cam"), "position", Variant(Vector3(nan_val, 0.0, 0.0))));
    EXPECT_FALSE(inst->SetPropertyOverride(NodePath("Cam"), "position", Variant(Vector3(0.0, inf_val, 0.0))));
    EXPECT_TRUE(cam->GetPosition().isApprox(Vector3(0.0, 0.0, 0.0)));
    EXPECT_FALSE(inst->HasPropertyOverride(NodePath("Cam"), "position"));

    EXPECT_FALSE(inst->SetPropertyOverride(
            NodePath("Mesh"), "surface_color", Variant(Color(std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, 1.0f))));
    EXPECT_FLOAT_EQ(mesh->GetSurfaceColor().red(), 0.2f);
    EXPECT_FALSE(inst->HasPropertyOverride(NodePath("Mesh"), "surface_color"));

    // Fixed-width int32_t overflow (4294967296 -> image_width) is rejected atomically in both f32 and f64.
    EXPECT_FALSE(inst->SetPropertyOverride(
            NodePath("Cam"), "image_width", Variant(std::int64_t{4294967296LL})));
    EXPECT_FALSE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            cam->GetInstanceId(), "image_width", Variant(std::int64_t{4294967296LL}))));
    EXPECT_FALSE(stack.CanUndo());
    EXPECT_EQ(cam->GetImageWidth(), 640);
    EXPECT_FALSE(inst->HasPropertyOverride(NodePath("Cam"), "image_width"));

    // Non-finite values on DirectionalLight3D::intensity are always rejected atomically.
    EXPECT_FALSE(inst->SetPropertyOverride(NodePath("Sun"), "intensity", Variant(nan_val)));
    EXPECT_FALSE(inst->SetPropertyOverride(NodePath("Sun"), "intensity", Variant(inf_val)));
    EXPECT_FALSE(inst->SetPropertyOverride(NodePath("Sun"), "intensity", Variant(-inf_val)));
    EXPECT_FALSE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            light->GetInstanceId(), "intensity", Variant(inf_val))));
    EXPECT_FALSE(stack.CanUndo());
    EXPECT_DOUBLE_EQ(static_cast<double>(light->GetIntensity()), 2.0);
    EXPECT_FALSE(inst->HasPropertyOverride(NodePath("Sun"), "intensity"));

    // DirectionalLight3D::intensity is RealType: 1e60 overflows float in f32 (rejected atomically)
    // but is a valid finite double in f64 (accepted with exact readback, atomic failure isolation, and Undo/Redo).
    if constexpr (std::is_same_v<RealType, float>) {
        EXPECT_FALSE(inst->SetPropertyOverride(NodePath("Sun"), "intensity", Variant(1.0e60)));
        EXPECT_FALSE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                light->GetInstanceId(), "intensity", Variant(1.0e60))));
        EXPECT_FALSE(stack.CanUndo());
        EXPECT_DOUBLE_EQ(static_cast<double>(light->GetIntensity()), 2.0);
        EXPECT_FALSE(inst->HasPropertyOverride(NodePath("Sun"), "intensity"));
    } else {
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                light->GetInstanceId(), "intensity", Variant(1.0e60))));
        EXPECT_TRUE(std::isfinite(light->GetIntensity()));
        EXPECT_DOUBLE_EQ(light->GetIntensity(), 1.0e60);
        PropertyOverride intensity_rec;
        ASSERT_TRUE(inst->TryGetPropertyOverrideRecord(NodePath("Sun"), "intensity", &intensity_rec));
        EXPECT_EQ(intensity_rec.status, PropertyOverrideStatus::Applied);
        EXPECT_DOUBLE_EQ(intensity_rec.value.get_value<double>(), 1.0e60);

        // A rejected non-finite edit leaves the valid f64 value and undo stack intact.
        EXPECT_FALSE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                light->GetInstanceId(), "intensity", Variant(nan_val))));
        EXPECT_DOUBLE_EQ(light->GetIntensity(), 1.0e60);

        ASSERT_TRUE(stack.Undo());
        EXPECT_DOUBLE_EQ(light->GetIntensity(), 2.0);
        EXPECT_FALSE(inst->HasPropertyOverride(NodePath("Sun"), "intensity"));

        ASSERT_TRUE(stack.Redo());
        EXPECT_DOUBLE_EQ(light->GetIntensity(), 1.0e60);
        EXPECT_TRUE(inst->HasPropertyOverride(NodePath("Sun"), "intensity"));

        ASSERT_TRUE(stack.Undo());
        EXPECT_DOUBLE_EQ(light->GetIntensity(), 2.0);
        EXPECT_FALSE(inst->HasPropertyOverride(NodePath("Sun"), "intensity"));

        // Direct override + Pack/Instantiate roundtrip preserves exact large finite double.
        ASSERT_TRUE(inst->SetPropertyOverride(NodePath("Sun"), "intensity", Variant(1.0e60)));
        EXPECT_DOUBLE_EQ(light->GetIntensity(), 1.0e60);
        auto repacked = MakeRef<PackedScene>();
        ASSERT_TRUE(repacked->Pack(inst));
        auto* reloaded = Object::PointerCastTo<Node3D>(repacked->Instantiate());
        ASSERT_NE(reloaded, nullptr);
        auto* reloaded_light = Object::PointerCastTo<DirectionalLight3D>(reloaded->GetNodeOrNull(NodePath("Sun")));
        ASSERT_NE(reloaded_light, nullptr);
        EXPECT_DOUBLE_EQ(reloaded_light->GetIntensity(), 1.0e60);
        Object::Delete(reloaded);
        ASSERT_TRUE(inst->ClearPropertyOverride(NodePath("Sun"), "intensity"));
        light->SetIntensity(2.0);
    }

    // 4. SetNode3DTransformCommand also rejects non-finite transforms before touching node state.
    Affine3 bad_transform = Affine3::Identity();
    bad_transform.translation() = Vector3(nan_val, 1.0, 2.0);
    EXPECT_FALSE(stack.Execute(std::make_unique<SetNode3DTransformCommand>(
            cam->GetInstanceId(), bad_transform, false)));
    EXPECT_TRUE(cam->GetPosition().isApprox(Vector3(0.0, 0.0, 0.0)));
    EXPECT_FALSE(inst->HasPropertyOverride(NodePath("Cam"), "position"));

    Object::Delete(inst);
}

TEST(TestPackedScene, s1_1_optional_link_and_joint_properties_omit_defaults_and_roundtrip_nondefaults) {
    using namespace gobot;

    auto has_property = [](const SceneState::NodeData* data, const std::string& name) -> bool {
        if (data == nullptr) {
            return false;
        }
        for (const auto& entry : data->properties) {
            if (entry.name == name) {
                return true;
            }
        }
        return false;
    };

    // 1. Default Link3D and Joint3D omit S1.1 optional properties to keep .jscn v1 scenes unchanged.
    {
        auto* root = Object::New<Robot3D>();
        root->SetName("DefaultBot");
        auto* link = Object::New<Link3D>();
        link->SetName("Base");
        auto* joint = Object::New<Joint3D>();
        joint->SetName("Hinge");
        link->AddChild(joint);
        root->AddChild(link);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(root));
        Object::Delete(root);

        const Ref<SceneState> state = packed->GetState();
        ASSERT_TRUE(state.IsValid());
        const SceneState::NodeData* link_data = nullptr;
        const SceneState::NodeData* joint_data = nullptr;
        for (std::size_t i = 0; i < state->GetNodeCount(); ++i) {
            const auto* nd = state->GetNodeData(i);
            if (nd->name == "Base") {
                link_data = nd;
            } else if (nd->name == "Hinge") {
                joint_data = nd;
            }
        }
        ASSERT_NE(link_data, nullptr);
        ASSERT_NE(joint_data, nullptr);

        EXPECT_FALSE(has_property(link_data, "gravity_compensation"));
        EXPECT_FALSE(has_property(joint_data, "joint_reference_position"));
        EXPECT_FALSE(has_property(joint_data, "mimic_joint"));
        EXPECT_FALSE(has_property(joint_data, "mimic_multiplier"));
        EXPECT_FALSE(has_property(joint_data, "mimic_offset"));
        EXPECT_FALSE(has_property(joint_data, "mimic_stiffness"));
        EXPECT_FALSE(has_property(joint_data, "mimic_damping"));
        EXPECT_FALSE(has_property(joint_data, "mimic_compliance"));
        EXPECT_FALSE(has_property(joint_data, "mimic_damping_ratio"));
        EXPECT_FALSE(has_property(joint_data, "mimic_impedance"));
    }

    // 2. Non-default S1.1 properties are serialized and survive Pack -> Instantiate.
    {
        auto* root = Object::New<Robot3D>();
        root->SetName("MimicBot");
        auto* link = Object::New<Link3D>();
        link->SetName("CompLink");
        link->SetGravityCompensation(0.75);
        auto* joint = Object::New<Joint3D>();
        joint->SetName("Follower");
        joint->SetJointReferencePosition(0.25);
        joint->SetMimicJoint("Master");
        joint->SetMimicMultiplier(-1.5);
        joint->SetMimicOffset(0.1);
        joint->SetMimicStiffness(2500.0);
        joint->SetMimicDamping(100.0);
        joint->SetMimicCompliance(3.6e-5);
        joint->SetMimicDampingRatio(0.85);
        joint->SetMimicImpedance({0.95, 0.99, 0.001, 0.5, 2.0});
        link->AddChild(joint);
        root->AddChild(link);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(root));
        Object::Delete(root);

        auto* inst = Object::PointerCastTo<Robot3D>(packed->Instantiate());
        ASSERT_NE(inst, nullptr);
        auto* inst_link = Object::PointerCastTo<Link3D>(inst->GetNodeOrNull(NodePath("CompLink")));
        auto* inst_joint = Object::PointerCastTo<Joint3D>(inst->GetNodeOrNull(NodePath("CompLink/Follower")));
        ASSERT_NE(inst_link, nullptr);
        ASSERT_NE(inst_joint, nullptr);
        EXPECT_NEAR(inst_link->GetGravityCompensation(), 0.75, 1.0e-6);
        EXPECT_NEAR(inst_joint->GetJointReferencePosition(), 0.25, 1.0e-6);
        EXPECT_EQ(inst_joint->GetMimicJoint(), "Master");
        EXPECT_NEAR(inst_joint->GetMimicMultiplier(), -1.5, 1.0e-6);
        EXPECT_NEAR(inst_joint->GetMimicOffset(), 0.1, 1.0e-6);
        EXPECT_NEAR(inst_joint->GetMimicStiffness(), 2500.0, 1.0e-3);
        EXPECT_NEAR(inst_joint->GetMimicDamping(), 100.0, 1.0e-4);
        EXPECT_NEAR(inst_joint->GetMimicCompliance(), 3.6e-5, 1.0e-8);
        EXPECT_NEAR(inst_joint->GetMimicDampingRatio(), 0.85, 1.0e-6);
        ASSERT_EQ(inst_joint->GetMimicImpedance().size(), 5u);
        EXPECT_NEAR(inst_joint->GetMimicImpedance()[0], 0.95, 1.0e-6);
        EXPECT_NEAR(inst_joint->GetMimicImpedance()[1], 0.99, 1.0e-6);

        // 3. Instance override resetting non-default prefab value back to default 0.0 survives both pack modes.
        inst->SetSceneInstance(packed);
        ASSERT_TRUE(inst->SetPropertyOverride(NodePath("CompLink"), "gravity_compensation", Variant(RealType(0.0))));
        EXPECT_NEAR(inst_link->GetGravityCompensation(), 0.0, 1.0e-6);
        for (const auto mode : {PackedScene::PackMode::Authoring, PackedScene::PackMode::ExpandInstances}) {
            auto world = MakeRef<PackedScene>();
            ASSERT_TRUE(world->Pack(inst, mode));
            auto* copy = Object::PointerCastTo<Robot3D>(world->Instantiate());
            ASSERT_NE(copy, nullptr);
            auto* copy_link = Object::PointerCastTo<Link3D>(copy->GetNodeOrNull(NodePath("CompLink")));
            ASSERT_NE(copy_link, nullptr);
            EXPECT_NEAR(copy_link->GetGravityCompensation(), 0.0, 1.0e-6);
            Object::Delete(copy);
        }
        Object::Delete(inst);
    }
}
