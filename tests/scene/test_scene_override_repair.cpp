/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/image.hpp"
#include "gobot/core/io/resource_format_scene.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/io/resource_saver.hpp"
#include "gobot/core/object.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/scene/camera_3d.hpp"
#include "gobot/scene/collision_shape_3d.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/light_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/mesh_instance_3d.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/resources/array_mesh.hpp"
#include "gobot/scene/resources/box_shape_3d.hpp"
#include "gobot/scene/resources/material.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/resources/texture.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/scene/scene_command.hpp"
#include "gobot/scene/scene_override_repair.hpp"
#include "gobot/scene/scene_tree.hpp"

namespace gobot {
namespace {

struct NodeDeleter {
    void operator()(Node* node) const {
        if (node != nullptr) {
            Object::Delete(node);
        }
    }
};

using ScopedNode = std::unique_ptr<Node, NodeDeleter>;

Ref<PackedScene> PackAndDelete(Node* root) {
    Ref<PackedScene> scene = MakeRef<PackedScene>();
    EXPECT_TRUE(scene->Pack(root));
    Object::Delete(root);
    return scene;
}

Ref<PackedScene> MakeSimpleSubtree(const std::string& name, const std::string& type = "Camera3D") {
    Node* node = nullptr;
    if (type == "Camera3D") {
        node = Object::New<Camera3D>();
    } else if (type == "Joint3D") {
        node = Object::New<Joint3D>();
    } else {
        node = Object::New<Node3D>();
    }
    node->SetName(name);
    return PackAndDelete(node);
}

// Builds a World PackedScene containing one scene instance of `source_scene` named `instance_name`,
// with explicit serialized overrides and optional local attachments, then instantiates World and
// returns `(world, instance_root)`.
std::pair<ScopedNode, Node*> InstantiateHostWithUnresolved(
        const Ref<PackedScene>& source_scene,
        const std::string& instance_name,
        const std::vector<PropertyOverride>& overrides,
        const std::vector<std::tuple<std::string, std::string, Ref<PackedScene>>>& local_mounts = {}) {
    Ref<PackedScene> world_packed = MakeRef<PackedScene>();
    Ref<SceneState> state = world_packed->GetState();

    SceneState::NodeData world_data;
    world_data.type = "Node3D";
    world_data.name = "World";
    world_data.parent = -1;
    const int world_idx = state->AddNode(world_data);

    SceneState::NodeData inst_data;
    inst_data.type = source_scene->GetState()->GetNodeData(0)->type;
    inst_data.name = instance_name;
    inst_data.parent = world_idx;
    inst_data.instance = source_scene;
    inst_data.overrides = overrides;
    const int inst_idx = state->AddNode(inst_data);

    for (const auto& [parent_subpath, node_name, subtree] : local_mounts) {
        const Ref<SceneState> sub_state = subtree->GetState();
        std::vector<int> index_map(sub_state->GetNodeCount(), -1);
        for (std::size_t i = 0; i < sub_state->GetNodeCount(); ++i) {
            const SceneState::NodeData* sub_node = sub_state->GetNodeData(i);
            SceneState::NodeData mount_data = *sub_node;
            if (i == 0) {
                mount_data.name = node_name;
                mount_data.parent = inst_idx;
                mount_data.parent_subpath = NodePath(parent_subpath);
            } else {
                mount_data.parent = index_map[static_cast<std::size_t>(sub_node->parent)];
            }
            index_map[i] = state->AddNode(mount_data);
        }
    }

    ScopedNode world(world_packed->Instantiate());
    EXPECT_NE(world, nullptr);
    Node* inst = world ? world->GetNodeOrNull(NodePath(instance_name)) : nullptr;
    EXPECT_NE(inst, nullptr);
    return {std::move(world), inst};
}

class NonStoragePropertyNode3D : public Node3D {
    GOBCLASS(NonStoragePropertyNode3D, Node3D)
public:
    void SetTransientFlag(int v) { transient_flag_ = v; }
    int GetTransientFlag() const { return transient_flag_; }
    void SetLockedFlag(int v) { locked_flag_ = v; }
    int GetLockedFlag() const { return locked_flag_; }
    int GetReadOnlyMetric() const { return 7; }

private:
    int transient_flag_{0};
    int locked_flag_{0};
};

class RepairCallbackProbeNode3D : public Node3D {
    GOBCLASS(RepairCallbackProbeNode3D, Node3D)
public:
    static inline std::atomic<int> s_instantiated_count{0};
    static inline std::atomic<int> s_instantiated_with_parent_count{0};

    static void ResetCounters() {
        s_instantiated_count.store(0);
        s_instantiated_with_parent_count.store(0);
    }

    void OnSceneInstantiated() override {
        s_instantiated_count.fetch_add(1);
        if (GetParent() != nullptr) {
            s_instantiated_with_parent_count.fetch_add(1);
        }
        Node3D::OnSceneInstantiated();
    }
};

Ref<PackedScene> MakeProbeSubtree(const std::string& name) {
    auto* node = Object::New<RepairCallbackProbeNode3D>();
    node->SetName(name);
    return PackAndDelete(node);
}

struct ScopedTempSceneIoEnv {
    std::filesystem::path dir;
    ProjectSettings settings;
    ResourceSaver saver;
    ResourceLoader loader;
    Ref<ResourceFormatSaverScene> scene_saver;
    Ref<ResourceFormatLoaderScene> scene_loader;

    explicit ScopedTempSceneIoEnv(const std::string& suffix) {
        dir = std::filesystem::temp_directory_path() /
              ("gobot_p23_repair_" + suffix + "_" + std::to_string(std::rand()));
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        EXPECT_TRUE(settings.SetProjectPath(dir.string()));
        scene_saver = MakeRef<ResourceFormatSaverScene>();
        scene_loader = MakeRef<ResourceFormatLoaderScene>();
        ResourceSaver::AddResourceFormatSaver(scene_saver);
        ResourceLoader::AddResourceFormatLoader(scene_loader);
    }

    ~ScopedTempSceneIoEnv() {
        ResourceSaver::RemoveResourceFormatSaver(scene_saver);
        ResourceLoader::RemoveResourceFormatLoader(scene_loader);
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

} // namespace

TEST(SceneOverrideRepairTest, p23_1_auto_generated_name_helpers) {
    std::string base;
    EXPECT_TRUE(TryUnwrapAutoGeneratedNodeName("@Sensor@2", &base));
    EXPECT_EQ(base, "Sensor");
    EXPECT_TRUE(IsAutoGeneratedNodeName("@Sensor@2"));
    EXPECT_TRUE(IsAutoGeneratedNodeName("@Camera@0"));
    EXPECT_TRUE(IsAutoGeneratedNodeName("@@0"));
    EXPECT_TRUE(IsAutoGeneratedNodeName("@Node3D@legacy_2"));

    EXPECT_FALSE(TryUnwrapAutoGeneratedNodeName("@@0", &base));
    EXPECT_FALSE(TryUnwrapAutoGeneratedNodeName("@Node3D@legacy_2", &base));
    EXPECT_FALSE(TryUnwrapAutoGeneratedNodeName("Sensor", &base));
    EXPECT_FALSE(TryUnwrapAutoGeneratedNodeName("@Sensor@abc", &base));
    EXPECT_FALSE(IsAutoGeneratedNodeName("Sensor"));
    EXPECT_FALSE(IsAutoGeneratedNodeName("@Sensor@abc"));
    EXPECT_FALSE(IsAutoGeneratedNodeName("@Sensor@legacy_"));
}

TEST(SceneOverrideRepairTest, p23_1_ancestor_preserving_insertion_is_high_for_override_and_attachment) {
    // Source hierarchy after re-import: Base/Arm/FixedJoint/Wrist (inserted FixedJoint).
    auto* robot = Object::New<Robot3D>();
    robot->SetName("Robot");
    auto* base = Object::New<Link3D>();
    base->SetName("Base");
    auto* arm = Object::New<Link3D>();
    arm->SetName("Arm");
    auto* fixed = Object::New<Joint3D>();
    fixed->SetName("FixedJoint");
    auto* wrist = Object::New<Joint3D>();
    wrist->SetName("Wrist");
    wrist->SetLowerLimit(-2.0);
    wrist->SetUpperLimit(2.0);
    fixed->AddChild(wrist);
    arm->AddChild(fixed);
    base->AddChild(arm);
    robot->AddChild(base);

    // Add unrelated sibling with another leaf name to make sure tree has multiple nodes.
    auto* other = Object::New<Joint3D>();
    other->SetName("Shoulder");
    base->AddChild(other);

    Ref<PackedScene> robot_scene = PackAndDelete(robot);

    PropertyOverride ov;
    ov.target = NodePath("Base/Arm/Wrist");
    ov.property = "drive_stiffness";
    ov.value = Variant(static_cast<RealType>(125.0));

    auto [world, inst] = InstantiateHostWithUnresolved(
            robot_scene,
            "RobotA",
            {ov},
            {{"Base/Arm/Wrist", "WristCam", MakeSimpleSubtree("WristCam", "Camera3D")}});

    const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
    ASSERT_TRUE(plan.valid);
    ASSERT_EQ(plan.safe_overrides.size(), 1u);
    EXPECT_EQ(plan.manual_overrides.size(), 0u);
    EXPECT_EQ(plan.safe_overrides[0].new_target_path, NodePath("Base/Arm/FixedJoint/Wrist"));
    EXPECT_EQ(plan.safe_overrides[0].confidence, RepairMatchConfidence::High);
    EXPECT_EQ(plan.safe_overrides[0].match_reason, RepairMatchReason::UniqueAncestorPreservingPath);

    ASSERT_EQ(plan.safe_attachments.size(), 1u);
    EXPECT_EQ(plan.manual_attachments.size(), 0u);
    EXPECT_EQ(plan.safe_attachments[0].new_parent_subpath, NodePath("Base/Arm/FixedJoint/Wrist"));
    EXPECT_EQ(plan.safe_attachments[0].confidence, RepairMatchConfidence::High);
    EXPECT_EQ(plan.safe_attachments[0].match_reason, RepairMatchReason::UniqueAncestorPreservingPath);

    // Outer wrapper insertion (Arm/Wrist -> Chassis/Arm/Wrist) is also ancestor-preserving High.
    auto* robot2 = Object::New<Robot3D>();
    robot2->SetName("Robot2");
    auto* chassis = Object::New<Link3D>();
    chassis->SetName("Chassis");
    auto* arm2 = Object::New<Link3D>();
    arm2->SetName("Arm");
    auto* wrist2 = Object::New<Joint3D>();
    wrist2->SetName("Wrist");
    arm2->AddChild(wrist2);
    chassis->AddChild(arm2);
    robot2->AddChild(chassis);
    Ref<PackedScene> robot2_scene = PackAndDelete(robot2);

    PropertyOverride ov2;
    ov2.target = NodePath("Arm/Wrist");
    ov2.property = "drive_stiffness";
    ov2.value = Variant(static_cast<RealType>(90.0));
    auto [world2, inst2] = InstantiateHostWithUnresolved(robot2_scene, "RobotB", {ov2});

    const OverrideRepairPlan plan2 = BuildOverrideRepairPlan(inst2);
    ASSERT_EQ(plan2.safe_overrides.size(), 1u);
    EXPECT_EQ(plan2.safe_overrides[0].new_target_path, NodePath("Chassis/Arm/Wrist"));
    EXPECT_EQ(plan2.safe_overrides[0].confidence, RepairMatchConfidence::High);
    EXPECT_EQ(plan2.safe_overrides[0].match_reason, RepairMatchReason::UniqueAncestorPreservingPath);
}

TEST(SceneOverrideRepairTest, p23_1_frozen_medium_counterexamples_never_enter_safe_actions) {
    // 1. LeftArm/Wrist -> RightArm/Wrist (LeftArm deleted, RightArm remains): Medium UniqueLeafName, NOT High.
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* right_arm = Object::New<Link3D>();
        right_arm->SetName("RightArm");
        auto* wrist = Object::New<Joint3D>();
        wrist->SetName("Wrist");
        right_arm->AddChild(wrist);
        robot->AddChild(right_arm);
        Ref<PackedScene> scene = PackAndDelete(robot);

        PropertyOverride ov;
        ov.target = NodePath("LeftArm/Wrist");
        ov.property = "drive_stiffness";
        ov.value = Variant(static_cast<RealType>(70.0));

        auto [world, inst] = InstantiateHostWithUnresolved(
                scene, "Robot", {ov}, {{"LeftArm/Wrist", "LeftCam", MakeSimpleSubtree("LeftCam")}});
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        EXPECT_TRUE(plan.safe_overrides.empty());
        EXPECT_TRUE(plan.safe_attachments.empty());
        ASSERT_EQ(plan.manual_overrides.size(), 1u);
        EXPECT_EQ(plan.manual_overrides[0].block_reason, RepairBlockReason::BelowHighConfidence);
        ASSERT_TRUE(plan.manual_overrides[0].suggested_candidate.has_value());
        EXPECT_EQ(plan.manual_overrides[0].suggested_candidate->confidence, RepairMatchConfidence::Medium);
        EXPECT_EQ(plan.manual_overrides[0].suggested_candidate->match_reason, RepairMatchReason::UniqueLeafName);

        ASSERT_EQ(plan.manual_attachments.size(), 1u);
        EXPECT_EQ(plan.manual_attachments[0].block_reason, RepairBlockReason::BelowHighConfidence);
        ASSERT_TRUE(plan.manual_attachments[0].suggested_candidate.has_value());
        EXPECT_EQ(plan.manual_attachments[0].suggested_candidate->confidence, RepairMatchConfidence::Medium);
        EXPECT_EQ(plan.manual_attachments[0].suggested_candidate->match_reason, RepairMatchReason::UniqueLeafName);
    }

    // 2. LeftArm/Hand/Wrist -> RightArm/Hand/Wrist (2-segment suffix, ancestor conflict): Medium, NOT High.
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* right_arm = Object::New<Link3D>();
        right_arm->SetName("RightArm");
        auto* hand = Object::New<Link3D>();
        hand->SetName("Hand");
        auto* wrist = Object::New<Joint3D>();
        wrist->SetName("Wrist");
        hand->AddChild(wrist);
        right_arm->AddChild(hand);
        robot->AddChild(right_arm);
        Ref<PackedScene> scene = PackAndDelete(robot);

        PropertyOverride ov;
        ov.target = NodePath("LeftArm/Hand/Wrist");
        ov.property = "drive_stiffness";
        ov.value = Variant(static_cast<RealType>(75.0));

        auto [world, inst] = InstantiateHostWithUnresolved(scene, "Robot", {ov});
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        EXPECT_TRUE(plan.safe_overrides.empty());
        ASSERT_EQ(plan.manual_overrides.size(), 1u);
        EXPECT_EQ(plan.manual_overrides[0].block_reason, RepairBlockReason::BelowHighConfidence);
        ASSERT_TRUE(plan.manual_overrides[0].suggested_candidate.has_value());
        EXPECT_EQ(plan.manual_overrides[0].suggested_candidate->confidence, RepairMatchConfidence::Medium);
        EXPECT_EQ(plan.manual_overrides[0].suggested_candidate->match_reason,
                  RepairMatchReason::PathSuffixAncestorConflict);
    }

    // 3. Pure prefix removal (Chassis/Arm/Wrist -> Arm/Wrist, LeftArm/Hand/Wrist -> Hand/Wrist): Medium, NOT High.
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* wrist = Object::New<Joint3D>();
        wrist->SetName("Wrist");
        arm->AddChild(wrist);
        robot->AddChild(arm);
        Ref<PackedScene> scene = PackAndDelete(robot);

        PropertyOverride ov;
        ov.target = NodePath("Chassis/Arm/Wrist");
        ov.property = "drive_stiffness";
        ov.value = Variant(static_cast<RealType>(60.0));

        auto [world, inst] = InstantiateHostWithUnresolved(scene, "Robot", {ov});
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        EXPECT_TRUE(plan.safe_overrides.empty());
        ASSERT_EQ(plan.manual_overrides.size(), 1u);
        EXPECT_EQ(plan.manual_overrides[0].block_reason, RepairBlockReason::BelowHighConfidence);
        ASSERT_TRUE(plan.manual_overrides[0].suggested_candidate.has_value());
        EXPECT_EQ(plan.manual_overrides[0].suggested_candidate->confidence, RepairMatchConfidence::Medium);
        EXPECT_EQ(plan.manual_overrides[0].suggested_candidate->match_reason, RepairMatchReason::UniquePathSuffix);
    }

    // 4. Single-segment old path Wrist -> Arm/Wrist: Medium UniqueLeafName, NOT High.
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* wrist = Object::New<Joint3D>();
        wrist->SetName("Wrist");
        arm->AddChild(wrist);
        robot->AddChild(arm);
        Ref<PackedScene> scene = PackAndDelete(robot);

        PropertyOverride ov;
        ov.target = NodePath("Wrist");
        ov.property = "drive_stiffness";
        ov.value = Variant(static_cast<RealType>(50.0));

        auto [world, inst] = InstantiateHostWithUnresolved(scene, "Robot", {ov});
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        EXPECT_TRUE(plan.safe_overrides.empty());
        ASSERT_EQ(plan.manual_overrides.size(), 1u);
        EXPECT_EQ(plan.manual_overrides[0].block_reason, RepairBlockReason::BelowHighConfidence);
        ASSERT_TRUE(plan.manual_overrides[0].suggested_candidate.has_value());
        EXPECT_EQ(plan.manual_overrides[0].suggested_candidate->confidence, RepairMatchConfidence::Medium);
        EXPECT_EQ(plan.manual_overrides[0].suggested_candidate->match_reason, RepairMatchReason::UniqueLeafName);
    }
}

TEST(SceneOverrideRepairTest, p23_1_auto_generated_names_capped_at_medium_for_override_and_attachment) {
    // 1. Exact-name ancestor-preserving match with @base@N leaf:
    //    Arm/@Sensor@2 -> Arm/FixedJoint/@Sensor@2 must be Medium (NOT High) for BOTH Override & Attachment.
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* fixed = Object::New<Joint3D>();
        fixed->SetName("FixedJoint");
        // Add 3 siblings named "Sensor" so ResolveFastUniqueChildName produces "@Sensor@2".
        auto* s0 = Object::New<Node3D>();
        s0->SetName("Sensor");
        fixed->AddChild(s0);
        auto* s1 = Object::New<Node3D>();
        s1->SetName("Sensor");
        fixed->AddChild(s1);
        auto* sensor = Object::New<Node3D>();
        sensor->SetName("Sensor");
        fixed->AddChild(sensor);
        ASSERT_EQ(sensor->GetName(), "@Sensor@2");
        arm->AddChild(fixed);
        robot->AddChild(arm);
        Ref<PackedScene> scene = PackAndDelete(robot);

        PropertyOverride ov;
        ov.target = NodePath("Arm/@Sensor@2");
        ov.property = "position";
        ov.value = Variant(Vector3(1.0, 2.0, 3.0));

        auto [world, inst] = InstantiateHostWithUnresolved(
                scene, "Robot", {ov}, {{"Arm/@Sensor@2", "Lens", MakeSimpleSubtree("Lens", "Camera3D")}});

        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        EXPECT_TRUE(plan.safe_overrides.empty());
        EXPECT_TRUE(plan.safe_attachments.empty());

        ASSERT_EQ(plan.manual_overrides.size(), 1u);
        EXPECT_EQ(plan.manual_overrides[0].block_reason, RepairBlockReason::BelowHighConfidence);
        ASSERT_TRUE(plan.manual_overrides[0].suggested_candidate.has_value());
        EXPECT_EQ(plan.manual_overrides[0].suggested_candidate->target_path,
                  NodePath("Arm/FixedJoint/@Sensor@2"));
        EXPECT_EQ(plan.manual_overrides[0].suggested_candidate->confidence, RepairMatchConfidence::Medium);
        EXPECT_EQ(plan.manual_overrides[0].suggested_candidate->match_reason,
                  RepairMatchReason::AutoGeneratedNamePathMatch);

        ASSERT_EQ(plan.manual_attachments.size(), 1u);
        EXPECT_EQ(plan.manual_attachments[0].block_reason, RepairBlockReason::BelowHighConfidence);
        ASSERT_TRUE(plan.manual_attachments[0].suggested_candidate.has_value());
        EXPECT_EQ(plan.manual_attachments[0].suggested_candidate->parent_subpath,
                  NodePath("Arm/FixedJoint/@Sensor@2"));
        EXPECT_EQ(plan.manual_attachments[0].suggested_candidate->confidence, RepairMatchConfidence::Medium);
        EXPECT_EQ(plan.manual_attachments[0].suggested_candidate->match_reason,
                  RepairMatchReason::AutoGeneratedNamePathMatch);
    }

    // 2. Auto-generated ancestor segment (@Arm@1/Wrist -> @Arm@1/FixedJoint/Wrist): capped at Medium.
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* arm0 = Object::New<Link3D>();
        arm0->SetName("Arm");
        robot->AddChild(arm0);
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        robot->AddChild(arm);
        ASSERT_EQ(arm->GetName(), "@Arm@1");
        auto* fixed = Object::New<Joint3D>();
        fixed->SetName("FixedJoint");
        auto* wrist = Object::New<Joint3D>();
        wrist->SetName("Wrist");
        fixed->AddChild(wrist);
        arm->AddChild(fixed);
        Ref<PackedScene> scene = PackAndDelete(robot);

        PropertyOverride ov;
        ov.target = NodePath("@Arm@1/Wrist");
        ov.property = "drive_stiffness";
        ov.value = Variant(static_cast<RealType>(42.0));

        auto [world, inst] = InstantiateHostWithUnresolved(scene, "Robot", {ov});
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        EXPECT_TRUE(plan.safe_overrides.empty());
        ASSERT_EQ(plan.manual_overrides.size(), 1u);
        EXPECT_EQ(plan.manual_overrides[0].block_reason, RepairBlockReason::BelowHighConfidence);
        ASSERT_TRUE(plan.manual_overrides[0].suggested_candidate.has_value());
        EXPECT_EQ(plan.manual_overrides[0].suggested_candidate->confidence, RepairMatchConfidence::Medium);
        EXPECT_EQ(plan.manual_overrides[0].suggested_candidate->match_reason,
                  RepairMatchReason::AutoGeneratedNamePathMatch);
    }

    // 3. Unwrapped logical base name: Arm/@Camera@2 -> Arm/FixedJoint/Camera (Medium UniqueBaseName).
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* cam = Object::New<Camera3D>();
        cam->SetName("Camera");
        arm->AddChild(cam);
        robot->AddChild(arm);
        Ref<PackedScene> scene = PackAndDelete(robot);

        PropertyOverride ov;
        ov.target = NodePath("Arm/@Camera@2");
        ov.property = "fov_y";
        ov.value = Variant(static_cast<RealType>(65.0));

        auto [world, inst] = InstantiateHostWithUnresolved(scene, "Robot", {ov});
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        EXPECT_TRUE(plan.safe_overrides.empty());
        ASSERT_EQ(plan.manual_overrides.size(), 1u);
        ASSERT_TRUE(plan.manual_overrides[0].suggested_candidate.has_value());
        EXPECT_EQ(plan.manual_overrides[0].suggested_candidate->confidence, RepairMatchConfidence::Medium);
        EXPECT_EQ(plan.manual_overrides[0].suggested_candidate->match_reason, RepairMatchReason::UniqueBaseName);
    }
}

TEST(SceneOverrideRepairTest, p23_1_semantic_label_medium_and_ambiguity_across_all_owned_descendants) {
    // Unique semantic_label -> Medium UniqueSemanticLabel (never High).
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* ee = Object::New<Camera3D>();
        ee->SetName("EndEffectorCam");
        ee->SetSemanticLabel("WristCam");
        arm->AddChild(ee);
        robot->AddChild(arm);
        Ref<PackedScene> scene = PackAndDelete(robot);

        PropertyOverride ov;
        ov.target = NodePath("OldMount/WristCam");
        ov.property = "fov_y";
        ov.value = Variant(static_cast<RealType>(55.0));

        auto [world, inst] = InstantiateHostWithUnresolved(scene, "Robot", {ov});
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        EXPECT_TRUE(plan.safe_overrides.empty());
        ASSERT_EQ(plan.manual_overrides.size(), 1u);
        EXPECT_EQ(plan.manual_overrides[0].block_reason, RepairBlockReason::BelowHighConfidence);
        ASSERT_TRUE(plan.manual_overrides[0].suggested_candidate.has_value());
        EXPECT_EQ(plan.manual_overrides[0].suggested_candidate->confidence, RepairMatchConfidence::Medium);
        EXPECT_EQ(plan.manual_overrides[0].suggested_candidate->match_reason,
                  RepairMatchReason::UniqueSemanticLabel);
    }

    // Duplicate semantic_label across owned descendants (even if second node lacks 'fov') -> AmbiguousTie.
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* cam = Object::New<Camera3D>();
        cam->SetName("EndEffectorCam");
        cam->SetSemanticLabel("WristCam");
        auto* other_link = Object::New<Link3D>();
        other_link->SetName("AuxLink");
        other_link->SetSemanticLabel("WristCam");
        robot->AddChild(cam);
        robot->AddChild(other_link);
        Ref<PackedScene> scene = PackAndDelete(robot);

        PropertyOverride ov;
        ov.target = NodePath("OldMount/WristCam");
        ov.property = "fov_y";
        ov.value = Variant(static_cast<RealType>(55.0));

        auto [world, inst] = InstantiateHostWithUnresolved(scene, "Robot", {ov});
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        EXPECT_TRUE(plan.safe_overrides.empty());
        ASSERT_EQ(plan.manual_overrides.size(), 1u);
        EXPECT_EQ(plan.manual_overrides[0].block_reason, RepairBlockReason::AmbiguousTie);
        EXPECT_EQ(plan.manual_overrides[0].tied_candidate_count, 2u);
        EXPECT_FALSE(plan.manual_overrides[0].suggested_candidate.has_value());
    }
}

TEST(SceneOverrideRepairTest, p23_1_tier_tie_stops_without_fallthrough_and_motion_lock_denominator) {
    // 1. Two ancestor-preserving paths tie -> AmbiguousTie (never falls through, neither marked High).
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* branch_a = Object::New<Link3D>();
        branch_a->SetName("BranchA");
        auto* wrist_a = Object::New<Joint3D>();
        wrist_a->SetName("Wrist");
        wrist_a->SetSemanticLabel("Wrist"); // Must not break Tier 1 tie by falling through to Tier 4.
        branch_a->AddChild(wrist_a);
        auto* branch_b = Object::New<Link3D>();
        branch_b->SetName("BranchB");
        auto* wrist_b = Object::New<Joint3D>();
        wrist_b->SetName("Wrist");
        branch_b->AddChild(wrist_b);
        arm->AddChild(branch_a);
        arm->AddChild(branch_b);
        robot->AddChild(arm);
        Ref<PackedScene> scene = PackAndDelete(robot);

        PropertyOverride ov;
        ov.target = NodePath("Arm/Wrist");
        ov.property = "drive_stiffness";
        ov.value = Variant(static_cast<RealType>(88.0));

        auto [world, inst] = InstantiateHostWithUnresolved(scene, "Robot", {ov});
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        EXPECT_TRUE(plan.safe_overrides.empty());
        ASSERT_EQ(plan.manual_overrides.size(), 1u);
        EXPECT_EQ(plan.manual_overrides[0].block_reason, RepairBlockReason::AmbiguousTie);
        EXPECT_EQ(plan.manual_overrides[0].tied_candidate_count, 2u);
        EXPECT_FALSE(plan.manual_overrides[0].suggested_candidate.has_value());
        ASSERT_GE(plan.manual_overrides[0].candidates.size(), 2u);
        EXPECT_EQ(plan.manual_overrides[0].candidates[0].confidence, RepairMatchConfidence::Low);
    }

    // 2. Motion-lock denominator: locked true target + unlocked duplicate -> AmbiguousTie (anti-false-positive).
    //    Single locked true target -> TargetEditLocked.
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* locked_joint = Object::New<Joint3D>();
        locked_joint->SetName("LockedJoint");
        locked_joint->SetJointType(JointType::Revolute);
        locked_joint->SetLowerLimit(-2.0);
        locked_joint->SetUpperLimit(2.0);
        locked_joint->SetMotionReferencePosition(0.0);
        locked_joint->SetJointPosition(0.5);
        auto* locked_wrist = Object::New<Link3D>();
        locked_wrist->SetName("Wrist");
        locked_joint->AddChild(locked_wrist);

        auto* unlocked_joint = Object::New<Joint3D>();
        unlocked_joint->SetName("UnlockedJoint");
        auto* unlocked_wrist = Object::New<Link3D>();
        unlocked_wrist->SetName("Wrist");
        unlocked_joint->AddChild(unlocked_wrist);

        arm->AddChild(locked_joint);
        arm->AddChild(unlocked_joint);
        robot->AddChild(arm);
        robot->SetMode(RobotMode::Motion);
        Ref<PackedScene> scene = PackAndDelete(robot);

        PropertyOverride ov_tie;
        ov_tie.target = NodePath("Arm/Wrist");
        ov_tie.property = "position";
        ov_tie.value = Variant(Vector3(1.0, 0.0, 0.0));

        PropertyOverride ov_single_locked;
        ov_single_locked.target = NodePath("LockedJoint/Wrist");
        ov_single_locked.property = "position";
        ov_single_locked.value = Variant(Vector3(2.0, 0.0, 0.0));

        auto [world, inst] = InstantiateHostWithUnresolved(
                scene,
                "Robot",
                {ov_tie, ov_single_locked},
                {{"Arm/LockedJoint", "LockedCam", MakeSimpleSubtree("LockedCam")}});
        // Add a local insertion path for LockedJoint/Wrist via Arm/LockedJoint/Wrist:
        // Wait: ov_single_locked ("LockedJoint/Wrist") matches Arm/LockedJoint/Wrist uniquely, and is locked!
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        EXPECT_TRUE(plan.safe_overrides.empty());
        ASSERT_EQ(plan.manual_overrides.size(), 2u);
        EXPECT_EQ(plan.manual_overrides[0].block_reason, RepairBlockReason::AmbiguousTie);
        EXPECT_EQ(plan.manual_overrides[0].tied_candidate_count, 2u);
        EXPECT_EQ(plan.manual_overrides[1].block_reason, RepairBlockReason::TargetEditLocked);
        ASSERT_TRUE(plan.manual_overrides[1].suggested_candidate.has_value());
        EXPECT_EQ(plan.manual_overrides[1].suggested_candidate->target_path,
                  NodePath("Arm/LockedJoint/Wrist"));
        EXPECT_TRUE(plan.manual_overrides[1].suggested_candidate->edit_locked);

        // Attachment under LockedJoint (Arm/LockedJoint exists, so test MissingParent to Arm/Sub/LockedJoint):
        EXPECT_TRUE(plan.safe_attachments.empty());
    }

    // 3. Attachment unique High match onto Motion-locked Joint3D -> TargetEditLocked.
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* mount = Object::New<Link3D>();
        mount->SetName("Mount");
        auto* locked_joint = Object::New<Joint3D>();
        locked_joint->SetName("WristJoint");
        locked_joint->SetJointType(JointType::Revolute);
        locked_joint->SetLowerLimit(-2.0);
        locked_joint->SetUpperLimit(2.0);
        locked_joint->SetMotionReferencePosition(0.0);
        locked_joint->SetJointPosition(0.5);
        mount->AddChild(locked_joint);
        arm->AddChild(mount);
        robot->AddChild(arm);
        robot->SetMode(RobotMode::Motion);
        Ref<PackedScene> scene = PackAndDelete(robot);

        auto [world, inst] = InstantiateHostWithUnresolved(
                scene,
                "Robot",
                {},
                {{"Arm/WristJoint", "WristCam", MakeSimpleSubtree("WristCam", "Camera3D")}});
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        EXPECT_TRUE(plan.safe_attachments.empty());
        ASSERT_EQ(plan.manual_attachments.size(), 1u);
        EXPECT_EQ(plan.manual_attachments[0].block_reason, RepairBlockReason::TargetEditLocked);
        ASSERT_TRUE(plan.manual_attachments[0].suggested_candidate.has_value());
        EXPECT_EQ(plan.manual_attachments[0].suggested_candidate->parent_subpath,
                  NodePath("Arm/Mount/WristJoint"));
    }
}

TEST(SceneOverrideRepairTest, p23_1_unresolved_causes_and_boundary_isolation) {
    // Build scene with existing target node having missing, read-only, non-Storage, non-overridable, and rejected props.
    auto* root = Object::New<Node3D>();
    root->SetName("Root");
    auto* arm = Object::New<Node3D>();
    arm->SetName("Arm");
    auto* existing = Object::New<NonStoragePropertyNode3D>();
    existing->SetName("Existing");
    auto* fixed = Object::New<Node3D>();
    fixed->SetName("Fixed");
    auto* other_cam = Object::New<Camera3D>();
    other_cam->SetName("Existing"); // Same name under Fixed, must NOT hijack existing target's MissingProperty!
    fixed->AddChild(other_cam);
    arm->AddChild(existing);
    arm->AddChild(fixed);
    root->AddChild(arm);
    Ref<PackedScene> scene = PackAndDelete(root);

    PropertyOverride missing_prop;
    missing_prop.target = NodePath("Arm/Existing");
    missing_prop.property = "fov_y"; // Missing on NonStoragePropertyNode3D, exists on Camera3D!
    missing_prop.value = Variant(static_cast<RealType>(60.0));

    PropertyOverride readonly_prop;
    readonly_prop.target = NodePath("Arm/Existing");
    readonly_prop.property = "read_only_metric";
    readonly_prop.value = Variant(10);

    PropertyOverride non_storage_prop;
    non_storage_prop.target = NodePath("Arm/Existing");
    non_storage_prop.property = "transient_flag";
    non_storage_prop.value = Variant(1);

    PropertyOverride non_overridable_prop;
    non_overridable_prop.target = NodePath("Arm/Existing");
    non_overridable_prop.property = "locked_flag";
    non_overridable_prop.value = Variant(2);

    PropertyOverride rejected_prop;
    rejected_prop.target = NodePath("Arm/Existing");
    rejected_prop.property = "position";
    rejected_prop.value = Variant(std::string("not_a_vec3"));

    auto [world, inst] = InstantiateHostWithUnresolved(
            scene,
            "Inst",
            {missing_prop, readonly_prop, non_storage_prop, non_overridable_prop, rejected_prop},
            {{"Arm", "Existing", MakeSimpleSubtree("Existing", "Camera3D")}});

    // Also attach a local child inside Inst and verify it is excluded from candidates,
    // and verify inherited nested instances have invalid/empty plans.
    auto* local_cam = Object::New<Camera3D>();
    local_cam->SetName("LocalCam");
    inst->GetNodeOrNull(NodePath("Arm"))->AddChild(local_cam);

    const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
    ASSERT_TRUE(plan.valid);
    EXPECT_TRUE(plan.safe_overrides.empty());
    EXPECT_TRUE(plan.safe_attachments.empty());

    ASSERT_EQ(plan.manual_overrides.size(), 5u);
    EXPECT_EQ(plan.manual_overrides[0].unresolved_cause, UnresolvedOverrideCause::MissingProperty);
    EXPECT_EQ(plan.manual_overrides[0].block_reason, RepairBlockReason::TargetPropertyIncompatible);
    EXPECT_FALSE(plan.manual_overrides[0].suggested_candidate.has_value());

    EXPECT_EQ(plan.manual_overrides[1].unresolved_cause, UnresolvedOverrideCause::ReadOnlyProperty);
    EXPECT_EQ(plan.manual_overrides[1].block_reason, RepairBlockReason::TargetPropertyIncompatible);

    EXPECT_EQ(plan.manual_overrides[2].unresolved_cause, UnresolvedOverrideCause::NotOverridable);
    EXPECT_EQ(plan.manual_overrides[2].block_reason, RepairBlockReason::TargetPropertyIncompatible);

    EXPECT_EQ(plan.manual_overrides[3].unresolved_cause, UnresolvedOverrideCause::NotOverridable);
    EXPECT_EQ(plan.manual_overrides[3].block_reason, RepairBlockReason::TargetPropertyIncompatible);

    EXPECT_EQ(plan.manual_overrides[4].unresolved_cause, UnresolvedOverrideCause::RejectedValue);
    EXPECT_EQ(plan.manual_overrides[4].block_reason, RepairBlockReason::RejectedOverride);

    // LocalCam must never appear in candidates for missing_prop ("fov_y").
    for (const auto& cand : plan.manual_overrides[0].candidates) {
        EXPECT_NE(cand.node_id, local_cam->GetInstanceId());
    }

    // Attachment NameConflict -> AttachmentNameConflict (manual only).
    ASSERT_EQ(plan.manual_attachments.size(), 1u);
    EXPECT_EQ(plan.manual_attachments[0].reason, UnresolvedAttachmentReason::NameConflict);
    EXPECT_EQ(plan.manual_attachments[0].block_reason, RepairBlockReason::AttachmentNameConflict);

    // Non-instance node and inherited nested instance node produce invalid plans.
    EXPECT_FALSE(BuildOverrideRepairPlan(world.get()).valid);
    EXPECT_FALSE(BuildOverrideRepairPlan(inst->GetNodeOrNull(NodePath("Arm"))).valid);
}

TEST(SceneOverrideRepairTest, p23_1_slot_occupied_and_batch_target_collisions) {
    auto* robot = Object::New<Robot3D>();
    robot->SetName("Robot");
    auto* base = Object::New<Link3D>();
    base->SetName("Base");
    auto* mid = Object::New<Link3D>();
    mid->SetName("Mid");
    auto* wrist = Object::New<Joint3D>();
    wrist->SetName("Wrist");
    auto* existing_cam = Object::New<Camera3D>();
    existing_cam->SetName("OccupiedCam");
    wrist->AddChild(existing_cam);
    mid->AddChild(wrist);
    base->AddChild(mid);
    robot->AddChild(base);
    Ref<PackedScene> scene = PackAndDelete(robot);

    // Existing Applied override on Base/Mid/Wrist.drive_damping -> blocks repair mapping there (TargetSlotOccupied).
    PropertyOverride existing_applied;
    existing_applied.target = NodePath("Base/Mid/Wrist");
    existing_applied.property = "drive_damping";
    existing_applied.value = Variant(static_cast<RealType>(5.0));

    PropertyOverride wants_occupied;
    wants_occupied.target = NodePath("Base/Wrist");
    wants_occupied.property = "drive_damping";
    wants_occupied.value = Variant(static_cast<RealType>(10.0));

    // Two overrides mapping to same destination slot (Base/Mid/Wrist.drive_stiffness) -> BOTH demoted!
    PropertyOverride collide_a;
    collide_a.target = NodePath("Base/Wrist");
    collide_a.property = "drive_stiffness";
    collide_a.value = Variant(static_cast<RealType>(50.0));

    PropertyOverride collide_b;
    collide_b.target = NodePath("Mid/Wrist");
    collide_b.property = "drive_stiffness";
    collide_b.value = Variant(static_cast<RealType>(80.0));

    // Attachments:
    // - "OccupiedCam" -> TargetSlotOccupied
    // - "Cam era" + "Camera" both normalize to "Camera" under Base/Mid/Wrist -> BOTH BatchTargetCollision!
    auto [world, inst] = InstantiateHostWithUnresolved(
            scene,
            "Robot",
            {existing_applied, wants_occupied, collide_a, collide_b},
            {{"Base/Wrist", "OccupiedCam", MakeSimpleSubtree("OccupiedCam", "Camera3D")},
             {"Base/Wrist", "Cam era", MakeSimpleSubtree("Camera", "Camera3D")},
             {"Mid/Wrist", "Camera", MakeSimpleSubtree("Camera", "Camera3D")}});

    const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
    ASSERT_TRUE(plan.valid);
    EXPECT_TRUE(plan.safe_overrides.empty());
    EXPECT_TRUE(plan.safe_attachments.empty());

    ASSERT_EQ(plan.manual_overrides.size(), 3u);
    EXPECT_EQ(plan.manual_overrides[0].block_reason, RepairBlockReason::TargetSlotOccupied);
    EXPECT_EQ(plan.manual_overrides[1].block_reason, RepairBlockReason::BatchTargetCollision);
    EXPECT_EQ(plan.manual_overrides[2].block_reason, RepairBlockReason::BatchTargetCollision);

    ASSERT_EQ(plan.manual_attachments.size(), 3u);
    EXPECT_EQ(plan.manual_attachments[0].block_reason, RepairBlockReason::TargetSlotOccupied);
    EXPECT_EQ(plan.manual_attachments[1].block_reason, RepairBlockReason::BatchTargetCollision);
    EXPECT_EQ(plan.manual_attachments[2].block_reason, RepairBlockReason::BatchTargetCollision);
}

TEST(SceneOverrideRepairTest, p23_1_value_fidelity_and_dependent_property_fixed_point_simulation) {
    // 1. Single joint_position / initial_position clamped by target limits -> ValueWouldChange with original & expected.
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* mid = Object::New<Link3D>();
        mid->SetName("Mid");
        auto* wrist = Object::New<Joint3D>();
        wrist->SetName("Wrist");
        wrist->SetJointType(JointType::Revolute);
        wrist->SetLowerLimit(-0.5);
        wrist->SetUpperLimit(0.5);
        mid->AddChild(wrist);
        arm->AddChild(mid);
        robot->AddChild(arm);
        Ref<PackedScene> scene = PackAndDelete(robot);

        PropertyOverride pos_ov;
        pos_ov.target = NodePath("Arm/Wrist");
        pos_ov.property = "joint_position";
        pos_ov.value = Variant(static_cast<RealType>(1.2));

        PropertyOverride init_ov;
        init_ov.target = NodePath("Arm/Wrist");
        init_ov.property = "initial_position";
        init_ov.value = Variant(static_cast<RealType>(1.2));

        auto [world, inst] = InstantiateHostWithUnresolved(scene, "Robot", {pos_ov, init_ov});
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        EXPECT_TRUE(plan.safe_overrides.empty());
        ASSERT_EQ(plan.manual_overrides.size(), 2u);
        for (const auto& item : plan.manual_overrides) {
            EXPECT_EQ(item.block_reason, RepairBlockReason::ValueWouldChange);
            ASSERT_TRUE(item.suggested_candidate.has_value());
            EXPECT_TRUE(item.suggested_candidate->value_would_change);
            EXPECT_NEAR(item.suggested_candidate->original_value.to_double(), 1.2, 1e-6);
            EXPECT_NEAR(item.suggested_candidate->expected_effective_value.to_double(), 0.5, 1e-6);
        }
    }

    // 2. Same batch widens upper_limit to 2.0 AND sets joint_position = 1.2 -> BOTH lossless & safe!
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* mid = Object::New<Link3D>();
        mid->SetName("Mid");
        auto* wrist = Object::New<Joint3D>();
        wrist->SetName("Wrist");
        wrist->SetJointType(JointType::Revolute);
        wrist->SetLowerLimit(-0.5);
        wrist->SetUpperLimit(0.5);
        mid->AddChild(wrist);
        arm->AddChild(mid);
        robot->AddChild(arm);
        Ref<PackedScene> scene = PackAndDelete(robot);

        PropertyOverride upper_ov;
        upper_ov.target = NodePath("Arm/Wrist");
        upper_ov.property = "upper_limit";
        upper_ov.value = Variant(static_cast<RealType>(2.0));

        PropertyOverride pos_ov;
        pos_ov.target = NodePath("Arm/Wrist");
        pos_ov.property = "joint_position";
        pos_ov.value = Variant(static_cast<RealType>(1.2));

        auto [world, inst] = InstantiateHostWithUnresolved(scene, "Robot", {pos_ov, upper_ov});
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        ASSERT_EQ(plan.safe_overrides.size(), 2u);
        EXPECT_TRUE(plan.manual_overrides.empty());
        // Phase 2 non-deferred upper_limit comes BEFORE Phase 3 deferred joint_position!
        EXPECT_EQ(plan.safe_overrides[0].new_property, "upper_limit");
        EXPECT_FALSE(plan.safe_overrides[0].deferred_restore);
        EXPECT_EQ(plan.safe_overrides[1].new_property, "joint_position");
        EXPECT_TRUE(plan.safe_overrides[1].deferred_restore);

        // If upper_limit is occupied by an existing Applied override (0.5), joint_position must demote to ValueWouldChange!
        ASSERT_TRUE(inst->SetPropertyOverride(
                NodePath("Arm/Mid/Wrist"), "upper_limit", Variant(static_cast<RealType>(0.5))));
        const OverrideRepairPlan plan_occupied = BuildOverrideRepairPlan(inst);
        EXPECT_TRUE(plan_occupied.safe_overrides.empty());
        ASSERT_EQ(plan_occupied.manual_overrides.size(), 2u);
        EXPECT_EQ(plan_occupied.manual_overrides[0].block_reason, RepairBlockReason::ValueWouldChange);
        EXPECT_EQ(plan_occupied.manual_overrides[1].block_reason, RepairBlockReason::TargetSlotOccupied);
    }

    // 3. Narrowing upper_limit or switching joint_type conflicts with existing Applied override -> DependentPropertyConflict!
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* mid = Object::New<Link3D>();
        mid->SetName("Mid");
        auto* wrist = Object::New<Joint3D>();
        wrist->SetName("Wrist");
        wrist->SetJointType(JointType::Continuous);
        wrist->SetLowerLimit(-0.5);
        wrist->SetUpperLimit(0.5);
        mid->AddChild(wrist);
        arm->AddChild(mid);
        robot->AddChild(arm);
        Ref<PackedScene> scene = PackAndDelete(robot);

        PropertyOverride existing_init;
        existing_init.target = NodePath("Arm/Mid/Wrist");
        existing_init.property = "initial_position";
        existing_init.value = Variant(static_cast<RealType>(1.2));

        PropertyOverride type_ov;
        type_ov.target = NodePath("Arm/Wrist");
        type_ov.property = "joint_type";
        type_ov.value = Variant(JointType::Revolute);

        auto [world, inst] = InstantiateHostWithUnresolved(scene, "Robot", {existing_init, type_ov});
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        EXPECT_TRUE(plan.safe_overrides.empty());
        ASSERT_EQ(plan.manual_overrides.size(), 1u);
        EXPECT_EQ(plan.manual_overrides[0].block_reason, RepairBlockReason::DependentPropertyConflict);
    }

    // 4. SpotLight3D outer_angle narrowing conflicts with existing Applied inner_angle -> DependentPropertyConflict!
    {
        auto* root = Object::New<Node3D>();
        root->SetName("Rig");
        auto* boom = Object::New<Node3D>();
        boom->SetName("Boom");
        auto* mid = Object::New<Node3D>();
        mid->SetName("Mid");
        auto* spot = Object::New<SpotLight3D>();
        spot->SetName("Lamp");
        spot->SetOuterAngle(50.0);
        spot->SetInnerAngle(35.0);
        mid->AddChild(spot);
        boom->AddChild(mid);
        root->AddChild(boom);
        Ref<PackedScene> scene = PackAndDelete(root);

        PropertyOverride existing_inner;
        existing_inner.target = NodePath("Boom/Mid/Lamp");
        existing_inner.property = "inner_angle";
        existing_inner.value = Variant(static_cast<RealType>(35.0));

        PropertyOverride outer_ov;
        outer_ov.target = NodePath("Boom/Lamp");
        outer_ov.property = "outer_angle";
        outer_ov.value = Variant(static_cast<RealType>(20.0));

        auto [world, inst] = InstantiateHostWithUnresolved(scene, "Rig", {existing_inner, outer_ov});
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        EXPECT_TRUE(plan.safe_overrides.empty());
        ASSERT_EQ(plan.manual_overrides.size(), 1u);
        EXPECT_EQ(plan.manual_overrides[0].block_reason, RepairBlockReason::DependentPropertyConflict);
    }
}

TEST(SceneOverrideRepairTest, p23_1_conservative_cross_node_motion_coupling_gate) {
    // 1. Descendant Robot3D.mode -> Motion together with Joint.joint_position & Joint/Link.position
    //    must be conservatively demoted with DependentPropertyConflict.
    {
        auto* assembly = Object::New<Node3D>();
        assembly->SetName("Assembly");
        auto* cell = Object::New<Node3D>();
        cell->SetName("Cell");
        auto* mount = Object::New<Node3D>();
        mount->SetName("Mount");
        auto* sub_robot = Object::New<Robot3D>();
        sub_robot->SetName("ArmBot");
        auto* joint = Object::New<Joint3D>();
        joint->SetName("Shoulder");
        joint->SetJointType(JointType::Revolute);
        joint->SetLowerLimit(-2.0);
        joint->SetUpperLimit(2.0);
        auto* link = Object::New<Link3D>();
        link->SetName("UpperArm");
        joint->AddChild(link);
        sub_robot->AddChild(joint);
        mount->AddChild(sub_robot);
        cell->AddChild(mount);
        assembly->AddChild(cell);
        Ref<PackedScene> scene = PackAndDelete(assembly);

        PropertyOverride mode_ov;
        mode_ov.target = NodePath("Cell/ArmBot");
        mode_ov.property = "mode";
        mode_ov.value = Variant(RobotMode::Motion);

        PropertyOverride joint_ov;
        joint_ov.target = NodePath("Cell/ArmBot/Shoulder");
        joint_ov.property = "joint_position";
        joint_ov.value = Variant(static_cast<RealType>(0.8));

        PropertyOverride link_ov;
        link_ov.target = NodePath("Cell/ArmBot/Shoulder/UpperArm");
        link_ov.property = "position";
        link_ov.value = Variant(Vector3(1.0, 0.0, 0.0));

        auto [world, inst] = InstantiateHostWithUnresolved(
                scene, "Assembly", {mode_ov, joint_ov, link_ov});
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        EXPECT_TRUE(plan.safe_overrides.empty());
        ASSERT_EQ(plan.manual_overrides.size(), 3u);
        for (const auto& item : plan.manual_overrides) {
            EXPECT_EQ(item.block_reason, RepairBlockReason::DependentPropertyConflict);
        }
    }

    // 2. Active Motion mode (unlocked joint): Joint.joint_position + direct child Link.position -> coupled!
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* mid = Object::New<Link3D>();
        mid->SetName("Mid");
        auto* joint = Object::New<Joint3D>();
        joint->SetName("Elbow");
        joint->SetJointType(JointType::Revolute);
        joint->SetLowerLimit(-2.0);
        joint->SetUpperLimit(2.0);
        auto* link = Object::New<Link3D>();
        link->SetName("Forearm");
        joint->AddChild(link);
        mid->AddChild(joint);
        arm->AddChild(mid);
        robot->AddChild(arm);
        robot->SetMode(RobotMode::Motion);
        Ref<PackedScene> scene = PackAndDelete(robot);

        PropertyOverride joint_ov;
        joint_ov.target = NodePath("Arm/Elbow");
        joint_ov.property = "joint_position";
        joint_ov.value = Variant(static_cast<RealType>(0.6));

        PropertyOverride link_ov;
        link_ov.target = NodePath("Arm/Elbow/Forearm");
        link_ov.property = "position";
        link_ov.value = Variant(Vector3(0.5, 0.0, 0.0));

        auto [world, inst] = InstantiateHostWithUnresolved(scene, "Robot", {joint_ov, link_ov});
        // Put Elbow into unlocked Motion state (motion_mode_enabled=true, assembly_pose_valid=false)
        // matching SyncMotionModeFromAncestorRobot() at zero offset so Forearm.position is unlocked
        // and Rule B (cross-node coupling) is directly exercised.
        auto* live_elbow = Object::PointerCastTo<Joint3D>(inst->GetNodeOrNull(NodePath("Arm/Mid/Elbow")));
        ASSERT_NE(live_elbow, nullptr);
        live_elbow->RestoreMotionReferenceState(0.0, true, false);
        ASSERT_TRUE(live_elbow->IsMotionModeEnabled());
        ASSERT_FALSE(live_elbow->IsMotionEditLocked());

        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        EXPECT_TRUE(plan.safe_overrides.empty());
        ASSERT_EQ(plan.manual_overrides.size(), 2u);
        EXPECT_EQ(plan.manual_overrides[0].block_reason, RepairBlockReason::DependentPropertyConflict);
        EXPECT_EQ(plan.manual_overrides[1].block_reason, RepairBlockReason::DependentPropertyConflict);
    }
}

TEST(SceneOverrideRepairTest, p23_1_fingerprints_detect_inplace_packed_scene_and_resource_mutations) {
    auto* robot = Object::New<Robot3D>();
    robot->SetName("Robot");
    auto* arm = Object::New<Link3D>();
    arm->SetName("Arm");
    auto* mid = Object::New<Link3D>();
    mid->SetName("Mid");
    auto* wrist = Object::New<Joint3D>();
    wrist->SetName("Wrist");
    mid->AddChild(wrist);
    arm->AddChild(mid);
    robot->AddChild(arm);
    Ref<PackedScene> scene = PackAndDelete(robot);

    PropertyOverride ov;
    ov.target = NodePath("Arm/Wrist");
    ov.property = "drive_stiffness";
    ov.value = Variant(static_cast<RealType>(80.0));

    auto [world, inst] = InstantiateHostWithUnresolved(
            scene, "Robot", {ov}, {{"Arm/Wrist", "WristCam", MakeSimpleSubtree("WristCam")}});

    const OverrideRepairPlan plan1 = BuildOverrideRepairPlan(inst);
    ASSERT_EQ(plan1.safe_overrides.size(), 1u);
    ASSERT_EQ(plan1.safe_attachments.size(), 1u);

    // In-place Pack() on attachment subtree changes subtree_fingerprint despite identical pointer.
    Ref<PackedScene> sub_ref = plan1.safe_attachments[0].subtree;
    auto* updated_cam = Object::New<Camera3D>();
    updated_cam->SetName("WristCam");
    updated_cam->SetFovy(90.0);
    ASSERT_TRUE(sub_ref->Pack(updated_cam));
    Object::Delete(updated_cam);

    const OverrideRepairPlan plan2 = BuildOverrideRepairPlan(inst);
    ASSERT_EQ(plan2.safe_attachments.size(), 1u);
    EXPECT_EQ(plan1.safe_attachments[0].subtree.Get(), plan2.safe_attachments[0].subtree.Get());
    EXPECT_NE(plan1.safe_attachments[0].subtree_fingerprint, plan2.safe_attachments[0].subtree_fingerprint);

    // In-place SetState() on instance PackedScene changes scene_instance_fingerprint despite identical pointer.
    Ref<SceneState> new_state = Ref<SceneState>(Object::New<SceneState>());
    new_state->AddNode(*scene->GetState()->GetNodeData(0));
    scene->SetState(new_state);

    const OverrideRepairPlan plan3 = BuildOverrideRepairPlan(inst);
    EXPECT_EQ(plan1.scene_instance.Get(), plan3.scene_instance.Get());
    EXPECT_NE(plan1.scene_instance_fingerprint, plan3.scene_instance_fingerprint);
}

TEST(SceneOverrideRepairTest, p23_2_three_phase_apply_undo_redo_and_object_id_preservation) {
    RepairCallbackProbeNode3D::ResetCounters();

    auto* robot = Object::New<Robot3D>();
    robot->SetName("Robot");
    auto* arm = Object::New<Link3D>();
    arm->SetName("Arm");
    auto* mid = Object::New<Link3D>();
    mid->SetName("Mid");
    auto* wrist = Object::New<Joint3D>();
    wrist->SetName("Wrist");
    wrist->SetJointType(JointType::Revolute);
    wrist->SetLowerLimit(-0.5);
    wrist->SetUpperLimit(0.5);
    auto* existing_child = Object::New<Node3D>();
    existing_child->SetName("ExistingChild");
    wrist->AddChild(existing_child);
    mid->AddChild(wrist);
    arm->AddChild(mid);
    robot->AddChild(arm);
    Ref<PackedScene> scene = PackAndDelete(robot);

    // Interleave manual Medium override + safe overrides (joint_position, initial_position, upper_limit)
    // and manual NameConflict attachment + 2 safe probe attachments.
    PropertyOverride manual_med;
    manual_med.target = NodePath("LeftArm/Wrist"); // Medium UniqueLeafName, stays manual
    manual_med.property = "drive_damping";
    manual_med.value = Variant(static_cast<RealType>(3.0));

    PropertyOverride pos_ov;
    pos_ov.target = NodePath("Arm/Wrist");
    pos_ov.property = "joint_position";
    pos_ov.value = Variant(static_cast<RealType>(1.2));

    PropertyOverride init_ov;
    init_ov.target = NodePath("Arm/Wrist");
    init_ov.property = "initial_position";
    init_ov.value = Variant(static_cast<RealType>(1.1));

    PropertyOverride upper_ov;
    upper_ov.target = NodePath("Arm/Wrist");
    upper_ov.property = "upper_limit";
    upper_ov.value = Variant(static_cast<RealType>(2.0));

    auto [world, inst] = InstantiateHostWithUnresolved(
            scene,
            "Robot",
            {manual_med, pos_ov, init_ov, upper_ov},
            {{"Arm/Mid/Wrist", "ExistingChild", MakeProbeSubtree("ExistingChild")},
             {"Arm/Wrist", "ProbeA", MakeProbeSubtree("ProbeA")},
             {"Arm/Wrist", "ProbeB", MakeProbeSubtree("ProbeB")}});

    ASSERT_EQ(RepairCallbackProbeNode3D::s_instantiated_count.load(), 0);
    ASSERT_EQ(inst->GetUnresolvedInstanceAttachments().size(), 3u);
    const std::uint64_t att_conflict_id = inst->GetUnresolvedInstanceAttachments()[0].id;
    const std::uint64_t att_a_id = inst->GetUnresolvedInstanceAttachments()[1].id;
    const std::uint64_t att_b_id = inst->GetUnresolvedInstanceAttachments()[2].id;

    SceneCommandStack stack;
    const OverrideRepairApplyResult res = ApplySafeOverrideRepairs(inst, &stack);
    EXPECT_EQ(res.status, OverrideRepairApplyStatus::Applied);
    EXPECT_TRUE(res.changed);
    EXPECT_EQ(res.applied_overrides, 3u);
    EXPECT_EQ(res.applied_attachments, 2u);
    EXPECT_EQ(res.remaining_overrides, 1u);
    EXPECT_EQ(res.remaining_attachments, 1u);
    ASSERT_EQ(res.reattached_node_ids.size(), 2u);
    EXPECT_TRUE(stack.IsDirty());
    EXPECT_TRUE(stack.CanUndo());

    // OnSceneInstantiated fired once per mounted probe AFTER parenting.
    EXPECT_EQ(RepairCallbackProbeNode3D::s_instantiated_count.load(), 2);
    EXPECT_EQ(RepairCallbackProbeNode3D::s_instantiated_with_parent_count.load(), 2);

    auto* live_wrist = Object::PointerCastTo<Joint3D>(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist")));
    ASSERT_NE(live_wrist, nullptr);
    EXPECT_NEAR(live_wrist->GetUpperLimit(), 2.0, 1e-6);
    EXPECT_NEAR(live_wrist->GetInitialPosition(), 1.1, 1e-6);
    EXPECT_NEAR(live_wrist->GetJointPosition(), 1.2, 1e-6);

    Node* probe_a = live_wrist->GetNodeOrNull(NodePath("ProbeA"));
    Node* probe_b = live_wrist->GetNodeOrNull(NodePath("ProbeB"));
    ASSERT_NE(probe_a, nullptr);
    ASSERT_NE(probe_b, nullptr);
    const ObjectID id_a = probe_a->GetInstanceId();
    const ObjectID id_b = probe_b->GetInstanceId();
    EXPECT_EQ(res.reattached_node_ids[0], id_a);
    EXPECT_EQ(res.reattached_node_ids[1], id_b);
    EXPECT_FALSE(probe_a->IsInheritedFromSceneInstance());
    EXPECT_FALSE(probe_b->IsInheritedFromSceneInstance());

    // Undo restores exact property values, exact override order, tombstones both probes,
    // and restores unresolved attachments in exact original order [conflict, ProbeA, ProbeB].
    ASSERT_TRUE(stack.Undo());
    EXPECT_FALSE(stack.IsDirty());
    EXPECT_NEAR(live_wrist->GetUpperLimit(), 0.5, 1e-6);
    EXPECT_NEAR(live_wrist->GetInitialPosition(), 0.0, 1e-6);
    EXPECT_NEAR(live_wrist->GetJointPosition(), 0.0, 1e-6);
    EXPECT_EQ(live_wrist->GetNodeOrNull(NodePath("ProbeA")), nullptr);
    EXPECT_EQ(live_wrist->GetNodeOrNull(NodePath("ProbeB")), nullptr);

    auto* tomb_a = Object::PointerCastTo<Node>(ObjectDB::GetInstance(id_a));
    auto* tomb_b = Object::PointerCastTo<Node>(ObjectDB::GetInstance(id_b));
    ASSERT_NE(tomb_a, nullptr);
    ASSERT_NE(tomb_b, nullptr);
    EXPECT_TRUE(tomb_a->IsDeletedInUndo());
    EXPECT_TRUE(tomb_b->IsDeletedInUndo());

    // Verify exact original unresolved attachment order restored!
    ASSERT_EQ(inst->GetUnresolvedInstanceAttachments().size(), 3u);
    EXPECT_EQ(inst->GetUnresolvedInstanceAttachments()[0].id, att_conflict_id);
    EXPECT_EQ(inst->GetUnresolvedInstanceAttachments()[1].id, att_a_id);
    EXPECT_EQ(inst->GetUnresolvedInstanceAttachments()[2].id, att_b_id);

    // Verify exact original override order restored!
    ASSERT_EQ(inst->GetPropertyOverrides().size(), 4u);
    EXPECT_EQ(inst->GetPropertyOverrides()[0].property, "drive_damping");
    EXPECT_EQ(inst->GetPropertyOverrides()[1].property, "joint_position");
    EXPECT_EQ(inst->GetPropertyOverrides()[2].property, "initial_position");
    EXPECT_EQ(inst->GetPropertyOverrides()[3].property, "upper_limit");

    // CollectReferencedPackedScenes covers tombstoned attachment subtrees.
    std::vector<Ref<PackedScene>> retained_scenes;
    stack.CollectReferencedPackedScenes(&retained_scenes);
    EXPECT_GE(retained_scenes.size(), 3u);

    // Redo resurrects exact same ObjectIDs WITHOUT re-firing OnSceneInstantiated!
    ASSERT_TRUE(stack.Redo());
    EXPECT_EQ(RepairCallbackProbeNode3D::s_instantiated_count.load(), 2);
    EXPECT_EQ(live_wrist->GetNodeOrNull(NodePath("ProbeA"))->GetInstanceId(), id_a);
    EXPECT_EQ(live_wrist->GetNodeOrNull(NodePath("ProbeB"))->GetInstanceId(), id_b);
    EXPECT_NEAR(live_wrist->GetUpperLimit(), 2.0, 1e-6);
    EXPECT_NEAR(live_wrist->GetInitialPosition(), 1.1, 1e-6);
    EXPECT_NEAR(live_wrist->GetJointPosition(), 1.2, 1e-6);

    // Undo then clear stack frees tombstoned nodes from ObjectDB.
    ASSERT_TRUE(stack.Undo());
    stack.Clear();
    EXPECT_EQ(ObjectDB::GetInstance(id_a), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(id_b), nullptr);
}

TEST(SceneOverrideRepairTest, p23_2_failure_injection_in_live_scene_tree_rolls_back_with_zero_instantiated_callbacks) {
    auto* robot = Object::New<Robot3D>();
    robot->SetName("Robot");
    auto* arm = Object::New<Link3D>();
    arm->SetName("Arm");
    auto* mid = Object::New<Link3D>();
    mid->SetName("Mid");
    auto* wrist = Object::New<Joint3D>();
    wrist->SetName("Wrist");
    wrist->SetJointType(JointType::Revolute);
    wrist->SetLowerLimit(-0.5);
    wrist->SetUpperLimit(0.5);
    mid->AddChild(wrist);
    arm->AddChild(mid);
    robot->AddChild(arm);
    Ref<PackedScene> scene = PackAndDelete(robot);

    PropertyOverride pos_ov;
    pos_ov.target = NodePath("Arm/Wrist");
    pos_ov.property = "joint_position";
    pos_ov.value = Variant(static_cast<RealType>(1.2));

    PropertyOverride upper_ov;
    upper_ov.target = NodePath("Arm/Wrist");
    upper_ov.property = "upper_limit";
    upper_ov.value = Variant(static_cast<RealType>(2.0));

    auto [world, inst] = InstantiateHostWithUnresolved(
            scene,
            "Robot",
            {pos_ov, upper_ov},
            {{"Arm/Wrist", "ProbeA", MakeProbeSubtree("ProbeA")},
             {"Arm/Wrist", "ProbeB", MakeProbeSubtree("ProbeB")}});

    // Mount into a real headless SceneTree to verify live EnterTree/ExitTree rollback state.
    SceneTree* tree = SceneTree::New<SceneTree>();
    tree->Initialize();
    struct TreeCleanup {
        SceneTree* tree{nullptr};
        ~TreeCleanup() {
            if (tree != nullptr) {
                tree->Finalize();
                SceneTree::Delete(tree);
            }
        }
    } tree_cleanup{tree};
    Node* raw_world = world.release();
    tree->GetRoot()->AddChild(raw_world);
    ASSERT_TRUE(inst->IsInsideTree());

    auto* live_wrist = Object::PointerCastTo<Joint3D>(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist")));
    ASSERT_NE(live_wrist, nullptr);
    ASSERT_TRUE(live_wrist->IsInsideTree());
    const std::uint64_t id0 = inst->GetUnresolvedInstanceAttachments()[0].id;
    const std::uint64_t id1 = inst->GetUnresolvedInstanceAttachments()[1].id;

    SceneCommandStack stack;

    // 1. Attachment #0 mounts into live SceneTree, Attachment #1 fails -> rollback with 0 OnSceneInstantiated!
    {
        RepairCallbackProbeNode3D::ResetCounters();
        detail::ScopedOverrideRepairFailureInjection inject(
                detail::OverrideRepairFailurePoint::InitialAttachmentStep, 1);
        const OverrideRepairApplyResult res = ApplySafeOverrideRepairs(inst, &stack);
        EXPECT_EQ(res.status, OverrideRepairApplyStatus::FailedRolledBack);
        EXPECT_FALSE(res.changed);
        EXPECT_EQ(RepairCallbackProbeNode3D::s_instantiated_count.load(), 0);
        EXPECT_FALSE(stack.IsDirty());
        EXPECT_FALSE(stack.CanUndo());
        EXPECT_FALSE(stack.DidLastOperationMutateScene());
        EXPECT_EQ(live_wrist->GetChildCount(), 0u);
        ASSERT_EQ(inst->GetUnresolvedInstanceAttachments().size(), 2u);
        EXPECT_EQ(inst->GetUnresolvedInstanceAttachments()[0].id, id0);
        EXPECT_EQ(inst->GetUnresolvedInstanceAttachments()[1].id, id1);
    }

    // 2. Both attachments mount + Override #0 (upper_limit) succeeds, Override #1 (joint_position) fails!
    {
        RepairCallbackProbeNode3D::ResetCounters();
        detail::ScopedOverrideRepairFailureInjection inject(
                detail::OverrideRepairFailurePoint::InitialOverrideStep, 1);
        const OverrideRepairApplyResult res = ApplySafeOverrideRepairs(inst, &stack);
        EXPECT_EQ(res.status, OverrideRepairApplyStatus::FailedRolledBack);
        EXPECT_FALSE(res.changed);
        EXPECT_EQ(RepairCallbackProbeNode3D::s_instantiated_count.load(), 0);
        EXPECT_FALSE(stack.IsDirty());
        EXPECT_FALSE(stack.CanUndo());
        EXPECT_FALSE(stack.DidLastOperationMutateScene());
        EXPECT_EQ(live_wrist->GetChildCount(), 0u);
        EXPECT_NEAR(live_wrist->GetUpperLimit(), 0.5, 1e-6);
        EXPECT_NEAR(live_wrist->GetJointPosition(), 0.0, 1e-6);
        ASSERT_EQ(inst->GetPropertyOverrides().size(), 2u);
        EXPECT_EQ(inst->GetPropertyOverrides()[0].property, "joint_position");
        EXPECT_EQ(inst->GetPropertyOverrides()[0].status, PropertyOverrideStatus::Unresolved);
        EXPECT_EQ(inst->GetPropertyOverrides()[1].property, "upper_limit");
        EXPECT_EQ(inst->GetPropertyOverrides()[1].status, PropertyOverrideStatus::Unresolved);
        ASSERT_EQ(inst->GetUnresolvedInstanceAttachments().size(), 2u);
        EXPECT_EQ(inst->GetUnresolvedInstanceAttachments()[0].id, id0);
        EXPECT_EQ(inst->GetUnresolvedInstanceAttachments()[1].id, id1);
    }

    // 3. Stage C real-scene final-state verification fails BEFORE Stage D -> rollback with 0 callbacks!
    {
        RepairCallbackProbeNode3D::ResetCounters();
        detail::ScopedOverrideRepairFailureInjection inject(
                detail::OverrideRepairFailurePoint::InitialFinalVerification, 0);
        const OverrideRepairApplyResult res = ApplySafeOverrideRepairs(inst, &stack);
        EXPECT_EQ(res.status, OverrideRepairApplyStatus::FailedRolledBack);
        EXPECT_FALSE(res.changed);
        EXPECT_EQ(RepairCallbackProbeNode3D::s_instantiated_count.load(), 0);
        EXPECT_FALSE(stack.IsDirty());
        EXPECT_FALSE(stack.CanUndo());
        EXPECT_EQ(live_wrist->GetChildCount(), 0u);
        EXPECT_NEAR(live_wrist->GetUpperLimit(), 0.5, 1e-6);
        EXPECT_NEAR(live_wrist->GetJointPosition(), 0.0, 1e-6);
    }

    // 4. Unrecoverable rollback failure explicitly reports FailedPartialChanges & marks stack dirty!
    {
        RepairCallbackProbeNode3D::ResetCounters();
        detail::ScopedOverrideRepairFailureInjection inject(
                detail::OverrideRepairFailurePoint::InitialOverrideStep, 1, true, true);
        const OverrideRepairApplyResult res = ApplySafeOverrideRepairs(inst, &stack);
        EXPECT_EQ(res.status, OverrideRepairApplyStatus::FailedPartialChanges);
        EXPECT_FALSE(res.changed);
        EXPECT_EQ(RepairCallbackProbeNode3D::s_instantiated_count.load(), 0);
        EXPECT_TRUE(stack.DidLastOperationMutateScene());
        EXPECT_TRUE(stack.IsDirty());
        EXPECT_FALSE(stack.CanUndo());
    }
}

TEST(SceneOverrideRepairTest, p23_2_redo_and_undo_midway_failure_keep_cursor_and_scene_consistent) {
    RepairCallbackProbeNode3D::ResetCounters();

    auto* robot = Object::New<Robot3D>();
    robot->SetName("Robot");
    auto* arm = Object::New<Link3D>();
    arm->SetName("Arm");
    auto* mid = Object::New<Link3D>();
    mid->SetName("Mid");
    auto* wrist = Object::New<Joint3D>();
    wrist->SetName("Wrist");
    wrist->SetJointType(JointType::Revolute);
    wrist->SetLowerLimit(-0.5);
    wrist->SetUpperLimit(0.5);
    mid->AddChild(wrist);
    arm->AddChild(mid);
    robot->AddChild(arm);
    Ref<PackedScene> scene = PackAndDelete(robot);

    PropertyOverride upper_ov;
    upper_ov.target = NodePath("Arm/Wrist");
    upper_ov.property = "upper_limit";
    upper_ov.value = Variant(static_cast<RealType>(2.0));

    PropertyOverride pos_ov;
    pos_ov.target = NodePath("Arm/Wrist");
    pos_ov.property = "joint_position";
    pos_ov.value = Variant(static_cast<RealType>(1.2));

    auto [world, inst] = InstantiateHostWithUnresolved(
            scene,
            "Robot",
            {upper_ov, pos_ov},
            {{"Arm/Wrist", "ProbeA", MakeProbeSubtree("ProbeA")},
             {"Arm/Wrist", "ProbeB", MakeProbeSubtree("ProbeB")}});

    SceneCommandStack stack;
    const OverrideRepairApplyResult res = ApplySafeOverrideRepairs(inst, &stack);
    ASSERT_EQ(res.status, OverrideRepairApplyStatus::Applied);
    ASSERT_EQ(res.reattached_node_ids.size(), 2u);
    const ObjectID id_a = res.reattached_node_ids[0];
    const ObjectID id_b = res.reattached_node_ids[1];
    auto* live_wrist = Object::PointerCastTo<Joint3D>(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist")));
    ASSERT_NE(live_wrist, nullptr);

    // Undo cleanly.
    ASSERT_TRUE(stack.Undo());
    ASSERT_TRUE(stack.CanRedo());

    // Inject failure during RedoAttachmentStep(1): ProbeA must re-tombstone and CanRedo() stay true!
    {
        detail::ScopedOverrideRepairFailureInjection inject(
                detail::OverrideRepairFailurePoint::RedoAttachmentStep, 1);
        EXPECT_FALSE(stack.Redo());
        EXPECT_TRUE(stack.CanRedo());
        EXPECT_FALSE(stack.CanUndo());
        EXPECT_EQ(live_wrist->GetChildCount(), 0u);
        EXPECT_TRUE(Object::PointerCastTo<Node>(ObjectDB::GetInstance(id_a))->IsDeletedInUndo());
        EXPECT_EQ(inst->GetUnresolvedInstanceAttachments().size(), 2u);
    }

    // Inject failure during RedoOverrideStep(1): both attachments & Override #0 must roll back cleanly!
    {
        detail::ScopedOverrideRepairFailureInjection inject(
                detail::OverrideRepairFailurePoint::RedoOverrideStep, 1);
        EXPECT_FALSE(stack.Redo());
        EXPECT_TRUE(stack.CanRedo());
        EXPECT_EQ(live_wrist->GetChildCount(), 0u);
        EXPECT_NEAR(live_wrist->GetUpperLimit(), 0.5, 1e-6);
        EXPECT_NEAR(live_wrist->GetJointPosition(), 0.0, 1e-6);
        EXPECT_EQ(inst->GetUnresolvedInstanceAttachments().size(), 2u);
    }

    // Clean Redo now succeeds with preserved ObjectIDs and zero extra callbacks!
    ASSERT_TRUE(stack.Redo());
    EXPECT_EQ(RepairCallbackProbeNode3D::s_instantiated_count.load(), 2);
    EXPECT_EQ(live_wrist->GetNodeOrNull(NodePath("ProbeA"))->GetInstanceId(), id_a);
    EXPECT_EQ(live_wrist->GetNodeOrNull(NodePath("ProbeB"))->GetInstanceId(), id_b);
    EXPECT_NEAR(live_wrist->GetJointPosition(), 1.2, 1e-6);

    // Inject failure during UndoAttachmentStep(0): forward recovery keeps post-Do state & CanUndo() true!
    {
        detail::ScopedOverrideRepairFailureInjection inject(
                detail::OverrideRepairFailurePoint::UndoAttachmentStep, 0);
        EXPECT_FALSE(stack.Undo());
        EXPECT_TRUE(stack.CanUndo());
        EXPECT_FALSE(stack.CanRedo());
        EXPECT_NE(live_wrist->GetNodeOrNull(NodePath("ProbeA")), nullptr);
        EXPECT_NE(live_wrist->GetNodeOrNull(NodePath("ProbeB")), nullptr);
        EXPECT_NEAR(live_wrist->GetUpperLimit(), 2.0, 1e-6);
        EXPECT_NEAR(live_wrist->GetJointPosition(), 1.2, 1e-6);
    }

    // Clean Undo now succeeds!
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(live_wrist->GetChildCount(), 0u);
    EXPECT_NEAR(live_wrist->GetUpperLimit(), 0.5, 1e-6);
    EXPECT_NEAR(live_wrist->GetJointPosition(), 0.0, 1e-6);
}

TEST(SceneOverrideRepairTest, p23_2_zero_history_limit_has_no_dangling_access_or_spurious_dirty) {
    auto* robot = Object::New<Robot3D>();
    robot->SetName("Robot");
    auto* arm = Object::New<Link3D>();
    arm->SetName("Arm");
    auto* mid = Object::New<Link3D>();
    mid->SetName("Mid");
    auto* wrist = Object::New<Joint3D>();
    wrist->SetName("Wrist");
    mid->AddChild(wrist);
    arm->AddChild(mid);
    robot->AddChild(arm);
    Ref<PackedScene> scene = PackAndDelete(robot);

    // 1. Zero safe items -> NothingToApply, stack stays clean.
    {
        auto [world, inst] = InstantiateHostWithUnresolved(scene, "Robot", {});
        SceneCommandStack stack;
        stack.SetMaxHistorySize(0);
        const OverrideRepairApplyResult res = ApplySafeOverrideRepairs(inst, &stack);
        EXPECT_EQ(res.status, OverrideRepairApplyStatus::NothingToApply);
        EXPECT_FALSE(res.changed);
        EXPECT_FALSE(stack.IsDirty());
    }

    // 2. History limit 0: injected failure stays clean; valid apply returns full result with no UB.
    {
        PropertyOverride ov;
        ov.target = NodePath("Arm/Wrist");
        ov.property = "drive_stiffness";
        ov.value = Variant(static_cast<RealType>(95.0));

        auto [world, inst] = InstantiateHostWithUnresolved(
                scene, "Robot", {ov}, {{"Arm/Wrist", "Cam", MakeSimpleSubtree("Cam")}});

        SceneCommandStack stack;
        stack.SetMaxHistorySize(0);

        {
            detail::ScopedOverrideRepairFailureInjection inject(
                    detail::OverrideRepairFailurePoint::InitialOverrideStep, 0);
            const OverrideRepairApplyResult fail_res = ApplySafeOverrideRepairs(inst, &stack);
            EXPECT_EQ(fail_res.status, OverrideRepairApplyStatus::FailedRolledBack);
            EXPECT_FALSE(fail_res.changed);
            EXPECT_FALSE(stack.IsDirty());
        }

        const OverrideRepairApplyResult ok_res = ApplySafeOverrideRepairs(inst, &stack);
        EXPECT_EQ(ok_res.status, OverrideRepairApplyStatus::Applied);
        EXPECT_TRUE(ok_res.changed);
        EXPECT_EQ(ok_res.applied_overrides, 1u);
        EXPECT_EQ(ok_res.applied_attachments, 1u);
        ASSERT_EQ(ok_res.reattached_node_ids.size(), 1u);
        EXPECT_NE(ObjectDB::GetInstance(ok_res.reattached_node_ids[0]), nullptr);
        EXPECT_TRUE(stack.IsDirty());
        EXPECT_FALSE(stack.CanUndo());
    }
}

TEST(SceneOverrideRepairTest, p23_2_stale_plan_detects_inplace_resources_cache_replace_and_direct_edits) {
    ScopedTempSceneIoEnv temp_env("stale");

    // Create Robot.jscn on disk and load via CacheMode::Reuse.
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* mid = Object::New<Link3D>();
        mid->SetName("Mid");
        auto* wrist = Object::New<Joint3D>();
        wrist->SetName("Wrist");
        wrist->SetLowerLimit(-1.0);
        wrist->SetUpperLimit(1.0);
        auto* mesh = Object::New<MeshInstance3D>();
        mesh->SetName("Mesh");
        wrist->AddChild(mesh);
        mid->AddChild(wrist);
        arm->AddChild(mid);
        robot->AddChild(arm);
        Ref<PackedScene> to_save = PackAndDelete(robot);
        ASSERT_TRUE(ResourceSaver::Save(to_save, "res://Robot.jscn"));
    }

    Ref<PackedScene> cached_robot = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load("res://Robot.jscn", "", ResourceFormatLoader::CacheMode::Reuse));
    ASSERT_TRUE(cached_robot.IsValid());

    Ref<PBRMaterial3D> override_mat = MakeRef<PBRMaterial3D>();
    override_mat->SetAlbedo(Color(0.2f, 0.4f, 0.6f, 1.0f));

    PropertyOverride stiff_ov;
    stiff_ov.target = NodePath("Arm/Wrist");
    stiff_ov.property = "drive_stiffness";
    stiff_ov.value = Variant(static_cast<RealType>(100.0));

    PropertyOverride mat_ov;
    mat_ov.target = NodePath("Arm/Wrist/Mesh");
    mat_ov.property = "material";
    mat_ov.value = Variant(Ref<Material>(override_mat));

    auto [world, inst] = InstantiateHostWithUnresolved(
            cached_robot,
            "Robot",
            {stiff_ov, mat_ov},
            {{"Arm/Wrist", "WristCam", MakeSimpleSubtree("WristCam")}});

    SceneCommandStack stack;

    // 1. Direct C++ mutation on target node (bypassing SceneCommandStack) -> StalePlan.
    {
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        ASSERT_EQ(plan.safe_overrides.size(), 2u);
        auto* live_wrist = Object::PointerCastTo<Joint3D>(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist")));
        ASSERT_NE(live_wrist, nullptr);
        live_wrist->SetUpperLimit(1.5);

        const OverrideRepairApplyResult res = ApplyOverrideRepairPlan(inst, plan, &stack);
        EXPECT_EQ(res.status, OverrideRepairApplyStatus::StalePlan);
        EXPECT_FALSE(res.changed);
        EXPECT_FALSE(stack.IsDirty());
    }

    // 2. In-place mutation of Ref<PBRMaterial3D> inside override value (same pointer!) -> StalePlan.
    {
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        override_mat->SetAlbedo(Color(0.9f, 0.1f, 0.1f, 1.0f));

        const OverrideRepairApplyResult res = ApplyOverrideRepairPlan(inst, plan, &stack);
        EXPECT_EQ(res.status, OverrideRepairApplyStatus::StalePlan);
        EXPECT_FALSE(res.changed);
        EXPECT_FALSE(stack.IsDirty());
    }

    // 3. In-place Pack() on attachment subtree (same PackedScene* pointer!) -> StalePlan.
    {
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        ASSERT_EQ(plan.safe_attachments.size(), 1u);
        auto* updated_cam = Object::New<Camera3D>();
        updated_cam->SetName("WristCam");
        updated_cam->SetFovy(82.0);
        ASSERT_TRUE(plan.safe_attachments[0].subtree->Pack(updated_cam));
        Object::Delete(updated_cam);

        const OverrideRepairApplyResult res = ApplyOverrideRepairPlan(inst, plan, &stack);
        EXPECT_EQ(res.status, OverrideRepairApplyStatus::StalePlan);
        EXPECT_FALSE(res.changed);
        EXPECT_FALSE(stack.IsDirty());
    }

    // 4. In-place CacheMode::Replace on cached Robot.jscn (same PackedScene* pointer!) -> StalePlan.
    {
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        // Save updated Robot.jscn to disk and load with CacheMode::Replace.
        auto* robot2 = Object::New<Robot3D>();
        robot2->SetName("Robot");
        auto* arm2 = Object::New<Link3D>();
        arm2->SetName("Arm");
        auto* mid2 = Object::New<Link3D>();
        mid2->SetName("Mid");
        auto* wrist2 = Object::New<Joint3D>();
        wrist2->SetName("Wrist");
        wrist2->SetDriveDamping(12.0);
        auto* mesh2 = Object::New<MeshInstance3D>();
        mesh2->SetName("Mesh");
        wrist2->AddChild(mesh2);
        mid2->AddChild(wrist2);
        arm2->AddChild(mid2);
        robot2->AddChild(arm2);
        Ref<PackedScene> to_save2 = PackAndDelete(robot2);
        ASSERT_TRUE(ResourceSaver::Save(to_save2, "res://Robot.jscn"));

        Ref<PackedScene> replaced = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://Robot.jscn", "", ResourceFormatLoader::CacheMode::Replace));
        ASSERT_EQ(replaced.Get(), cached_robot.Get());

        const OverrideRepairApplyResult res = ApplyOverrideRepairPlan(inst, plan, &stack);
        EXPECT_EQ(res.status, OverrideRepairApplyStatus::StalePlan);
        EXPECT_FALSE(res.changed);
        EXPECT_FALSE(stack.IsDirty());
    }

    // 5. External occupation of destination slot after preview -> StalePlan (never overwrites).
    {
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        ASSERT_TRUE(inst->SetPropertyOverride(
                NodePath("Arm/Mid/Wrist"), "drive_stiffness", Variant(static_cast<RealType>(777.0))));

        const OverrideRepairApplyResult res = ApplyOverrideRepairPlan(inst, plan, &stack);
        EXPECT_EQ(res.status, OverrideRepairApplyStatus::StalePlan);
        EXPECT_FALSE(res.changed);
        Variant live_val;
        ASSERT_TRUE(inst->TryGetPropertyOverride(NodePath("Arm/Mid/Wrist"), "drive_stiffness", &live_val));
        EXPECT_NEAR(live_val.to_double(), 777.0, 1e-6);
    }

    // 6. Fresh ApplySafeOverrideRepairs repairs remaining safe items cleanly.
    const OverrideRepairApplyResult fresh_res = ApplySafeOverrideRepairs(inst, &stack);
    EXPECT_EQ(fresh_res.status, OverrideRepairApplyStatus::Applied);
    EXPECT_EQ(fresh_res.applied_overrides, 1u); // mat_ov (stiff_ov now blocked by TargetSlotOccupied)
    EXPECT_EQ(fresh_res.applied_attachments, 1u);
    EXPECT_EQ(fresh_res.remaining_overrides, 1u);
    EXPECT_EQ(fresh_res.remaining_attachments, 0u);
}

TEST(SceneOverrideRepairTest, p23_2_end_to_end_reimport_repair_save_nocache_reload_and_instantiate) {
    ScopedTempSceneIoEnv temp_env("e2e");

    // 1. Save v1 Robot.jscn: Base/Arm/Wrist -> TipLink.
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* base = Object::New<Link3D>();
        base->SetName("Base");
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* wrist = Object::New<Joint3D>();
        wrist->SetName("Wrist");
        wrist->SetJointType(JointType::Revolute);
        wrist->SetLowerLimit(-2.0);
        wrist->SetUpperLimit(2.0);
        auto* tip = Object::New<Link3D>();
        tip->SetName("TipLink");
        wrist->AddChild(tip);
        arm->AddChild(wrist);
        base->AddChild(arm);
        robot->AddChild(base);
        Ref<PackedScene> robot_v1 = PackAndDelete(robot);
        ASSERT_TRUE(ResourceSaver::Save(robot_v1, "res://Robot.jscn"));
    }

    // 2. Author World.jscn referencing Robot.jscn with overrides and a local WristCam.
    {
        Ref<PackedScene> robot_ref = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://Robot.jscn", "", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(robot_ref.IsValid());

        auto* world = Object::New<Node3D>();
        world->SetName("World");
        Node* robot_inst = robot_ref->Instantiate();
        ASSERT_NE(robot_inst, nullptr);
        robot_inst->SetName("RobotA");
        robot_inst->SetSceneInstance(robot_ref);
        world->AddChild(robot_inst);

        ASSERT_TRUE(robot_inst->SetPropertyOverride(
                NodePath("Base/Arm/Wrist"), "upper_limit", Variant(static_cast<RealType>(2.5))));
        ASSERT_TRUE(robot_inst->SetPropertyOverride(
                NodePath("Base/Arm/Wrist"), "initial_position", Variant(static_cast<RealType>(1.1))));
        ASSERT_TRUE(robot_inst->SetPropertyOverride(
                NodePath("Base/Arm/Wrist"), "joint_position", Variant(static_cast<RealType>(1.2))));
        ASSERT_TRUE(robot_inst->SetPropertyOverride(
                NodePath("Base/Arm/Wrist/TipLink"), "position", Variant(Vector3(1.0, 2.0, 3.0))));

        auto* local_cam = Object::New<Camera3D>();
        local_cam->SetName("WristCam");
        local_cam->SetFovy(72.0);
        robot_inst->GetNodeOrNull(NodePath("Base/Arm/Wrist"))->AddChild(local_cam);

        Ref<PackedScene> world_packed = PackAndDelete(world);
        ASSERT_TRUE(ResourceSaver::Save(world_packed, "res://World.jscn"));
    }

    // 3. Re-import v2 Robot.jscn inserting FixedJoint above Wrist and narrowing default limits [-0.5, 0.5].
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* base = Object::New<Link3D>();
        base->SetName("Base");
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* fixed = Object::New<Joint3D>();
        fixed->SetName("FixedJoint");
        auto* wrist = Object::New<Joint3D>();
        wrist->SetName("Wrist");
        wrist->SetJointType(JointType::Revolute);
        wrist->SetLowerLimit(-0.5);
        wrist->SetUpperLimit(0.5);
        auto* tip = Object::New<Link3D>();
        tip->SetName("TipLink");
        wrist->AddChild(tip);
        fixed->AddChild(wrist);
        arm->AddChild(fixed);
        base->AddChild(arm);
        robot->AddChild(base);
        Ref<PackedScene> robot_v2 = PackAndDelete(robot);
        ASSERT_TRUE(ResourceSaver::Save(robot_v2, "res://Robot.jscn"));
    }

    // 4. Cold-load World.jscn (CacheMode::Ignore), repair safely, and save back to disk.
    {
        Ref<PackedScene> loaded_world = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://World.jscn", "", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(loaded_world.IsValid());
        ScopedNode world(loaded_world->Instantiate());
        ASSERT_NE(world, nullptr);
        Node* robot_inst = world->GetNodeOrNull(NodePath("RobotA"));
        ASSERT_NE(robot_inst, nullptr);
        EXPECT_EQ(robot_inst->GetPropertyOverrides().size(), 4u);
        EXPECT_EQ(robot_inst->GetUnresolvedInstanceAttachments().size(), 1u);

        SceneCommandStack stack;
        const OverrideRepairApplyResult res = ApplySafeOverrideRepairs(robot_inst, &stack);
        EXPECT_EQ(res.status, OverrideRepairApplyStatus::Applied);
        EXPECT_EQ(res.applied_overrides, 4u);
        EXPECT_EQ(res.applied_attachments, 1u);
        EXPECT_EQ(res.remaining_overrides, 0u);
        EXPECT_EQ(res.remaining_attachments, 0u);

        // Verify Undo -> Redo round-trip on disk-loaded raw_json overrides preserves raw_json & values!
        ASSERT_TRUE(stack.Undo());
        EXPECT_EQ(robot_inst->GetUnresolvedInstanceAttachments().size(), 1u);
        EXPECT_EQ(robot_inst->GetPropertyOverrides().size(), 4u);
        for (const auto& entry : robot_inst->GetPropertyOverrides()) {
            EXPECT_EQ(entry.status, PropertyOverrideStatus::Unresolved);
            EXPECT_TRUE(entry.raw_json.has_value());
        }
        ASSERT_TRUE(stack.Redo());
        EXPECT_EQ(robot_inst->GetUnresolvedInstanceAttachments().size(), 0u);

        Ref<PackedScene> repaired_world = MakeRef<PackedScene>();
        ASSERT_TRUE(repaired_world->Pack(world.get()));
        ASSERT_TRUE(ResourceSaver::Save(repaired_world, "res://World.jscn"));
    }

    // 5. Cold-load repaired World.jscn (CacheMode::Ignore) & Instantiate -> verify 0 warnings & exact values!
    {
        Ref<PackedScene> reloaded_world = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://World.jscn", "", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(reloaded_world.IsValid());
        ScopedNode world(reloaded_world->Instantiate());
        ASSERT_NE(world, nullptr);
        Node* robot_inst = world->GetNodeOrNull(NodePath("RobotA"));
        ASSERT_NE(robot_inst, nullptr);
        EXPECT_EQ(robot_inst->GetUnresolvedInstanceAttachments().size(), 0u);
        for (const auto& entry : robot_inst->GetPropertyOverrides()) {
            EXPECT_EQ(entry.status, PropertyOverrideStatus::Applied);
        }

        auto* wrist = Object::PointerCastTo<Joint3D>(
                robot_inst->GetNodeOrNull(NodePath("Base/Arm/FixedJoint/Wrist")));
        ASSERT_NE(wrist, nullptr);
        EXPECT_NEAR(wrist->GetUpperLimit(), 2.5, 1e-6);
        EXPECT_NEAR(wrist->GetInitialPosition(), 1.1, 1e-6);
        EXPECT_NEAR(wrist->GetJointPosition(), 1.2, 1e-6);

        auto* tip = Object::PointerCastTo<Link3D>(
                robot_inst->GetNodeOrNull(NodePath("Base/Arm/FixedJoint/Wrist/TipLink")));
        ASSERT_NE(tip, nullptr);
        EXPECT_TRUE(tip->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), static_cast<RealType>(1e-5)));

        auto* cam = Object::PointerCastTo<Camera3D>(
                robot_inst->GetNodeOrNull(NodePath("Base/Arm/FixedJoint/Wrist/WristCam")));
        ASSERT_NE(cam, nullptr);
        EXPECT_NEAR(cam->GetFovy(), 72.0, 1e-6);
        EXPECT_FALSE(cam->IsInheritedFromSceneInstance());
    }
}

TEST(SceneOverrideRepairTest, p23_2_motion_mode_assembly_transform_verification_has_no_false_positive) {
    // When a sibling joint is already posed in Motion mode (so its child's display transform differs
    // from its assembly transform) and another property on the child or an unlocked sibling is repaired,
    // Stage C verification reads assembly transforms via ResolveSerializedProperty without false positives.
    auto* robot = Object::New<Robot3D>();
    robot->SetName("Robot");
    auto* arm = Object::New<Link3D>();
    arm->SetName("Arm");
    auto* mid = Object::New<Link3D>();
    mid->SetName("Mid");
    auto* joint = Object::New<Joint3D>();
    joint->SetName("Shoulder");
    joint->SetJointType(JointType::Revolute);
    joint->SetAxis(Vector3(0.0, 0.0, 1.0));
    joint->SetLowerLimit(-2.0);
    joint->SetUpperLimit(2.0);
    joint->SetMotionReferencePosition(0.0);
    joint->SetJointPosition(0.75);
    auto* link = Object::New<Link3D>();
    link->SetName("UpperArm");
    link->SetPosition(Vector3(1.0, 0.0, 0.0));
    joint->AddChild(link);
    mid->AddChild(joint);
    arm->AddChild(mid);
    robot->AddChild(arm);
    robot->SetMode(RobotMode::Motion);
    Ref<PackedScene> scene = PackAndDelete(robot);

    // Existing Applied override on UpperArm.position = (1, 0, 0) (assembly value, while live display
    // position is rotated by 0.75 rad!). Repair UpperArm.mass = 3.5 -> Stage C checks existing Applied
    // overrides on UpperArm via ResolveSerializedProperty and must NOT false-positive!
    PropertyOverride existing_pos;
    existing_pos.target = NodePath("Arm/Mid/Shoulder/UpperArm");
    existing_pos.property = "position";
    existing_pos.value = Variant(Vector3(1.0, 0.0, 0.0));

    PropertyOverride mass_ov;
    mass_ov.target = NodePath("Arm/Shoulder/UpperArm");
    mass_ov.property = "mass";
    mass_ov.value = Variant(static_cast<RealType>(3.5));

    auto [world, inst] = InstantiateHostWithUnresolved(scene, "Robot", {existing_pos, mass_ov});
    auto* live_link = Object::PointerCastTo<Link3D>(
            inst->GetNodeOrNull(NodePath("Arm/Mid/Shoulder/UpperArm")));
    ASSERT_NE(live_link, nullptr);
    // Confirm display transform actually differs from assembly (1, 0, 0)!
    EXPECT_FALSE(live_link->GetPosition().isApprox(Vector3(1.0, 0.0, 0.0), static_cast<RealType>(1e-3)));

    SceneCommandStack stack;
    const OverrideRepairApplyResult res = ApplySafeOverrideRepairs(inst, &stack);
    EXPECT_EQ(res.status, OverrideRepairApplyStatus::Applied);
    EXPECT_EQ(res.applied_overrides, 1u);
    EXPECT_NEAR(live_link->GetMass(), 3.5, 1e-6);
}

TEST(SceneOverrideRepairTest, p23_2_motion_mode_three_phase_mount_under_unlocked_joint_then_pose_undo_redo) {
    // Phase 1 mounts Camera3D under unlocked Motion-mode Joint3D, then Phase 3 poses Joint3D.joint_position
    // (which captures assembly pose and locks Joint3D!). Undo must reverse Phase 3 -> unlock Joint3D ->
    // detach Camera3D cleanly; Redo must resurrect same ObjectID and re-apply pose!
    RepairCallbackProbeNode3D::ResetCounters();

    auto* robot = Object::New<Robot3D>();
    robot->SetName("Robot");
    auto* arm = Object::New<Link3D>();
    arm->SetName("Arm");
    auto* mid = Object::New<Link3D>();
    mid->SetName("Mid");
    auto* wrist = Object::New<Joint3D>();
    wrist->SetName("Wrist");
    wrist->SetJointType(JointType::Revolute);
    wrist->SetAxis(Vector3(0.0, 0.0, 1.0));
    wrist->SetLowerLimit(-2.0);
    wrist->SetUpperLimit(2.0);
    mid->AddChild(wrist);
    arm->AddChild(mid);
    robot->AddChild(arm);
    robot->SetMode(RobotMode::Motion);
    Ref<PackedScene> scene = PackAndDelete(robot);

    PropertyOverride pose_ov;
    pose_ov.target = NodePath("Arm/Wrist");
    pose_ov.property = "joint_position";
    pose_ov.value = Variant(static_cast<RealType>(0.65));

    auto [world, inst] = InstantiateHostWithUnresolved(
            scene,
            "Robot",
            {pose_ov},
            {{"Arm/Wrist", "WristProbe", MakeProbeSubtree("WristProbe")}});

    auto* live_wrist = Object::PointerCastTo<Joint3D>(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist")));
    ASSERT_NE(live_wrist, nullptr);
    live_wrist->RestoreMotionReferenceState(0.0, true, false);
    ASSERT_TRUE(live_wrist->IsMotionModeEnabled());
    ASSERT_FALSE(live_wrist->IsMotionEditLocked());

    SceneCommandStack stack;
    const OverrideRepairApplyResult res = ApplySafeOverrideRepairs(inst, &stack);
    EXPECT_EQ(res.status, OverrideRepairApplyStatus::Applied);
    EXPECT_EQ(res.applied_overrides, 1u);
    EXPECT_EQ(res.applied_attachments, 1u);
    ASSERT_EQ(res.reattached_node_ids.size(), 1u);
    EXPECT_EQ(RepairCallbackProbeNode3D::s_instantiated_count.load(), 1);
    EXPECT_TRUE(live_wrist->IsMotionEditLocked());
    EXPECT_NEAR(live_wrist->GetJointPosition(), 0.65, 1e-6);

    const ObjectID probe_id = res.reattached_node_ids[0];
    ASSERT_NE(live_wrist->GetNodeOrNull(NodePath("WristProbe")), nullptr);

    // Undo unlocks Wrist first (Phase 3), then detaches WristProbe (Phase 1).
    ASSERT_TRUE(stack.Undo());
    EXPECT_FALSE(live_wrist->IsMotionEditLocked());
    EXPECT_NEAR(live_wrist->GetJointPosition(), 0.0, 1e-6);
    EXPECT_EQ(live_wrist->GetNodeOrNull(NodePath("WristProbe")), nullptr);
    EXPECT_EQ(inst->GetUnresolvedInstanceAttachments().size(), 1u);

    // Redo resurrects exact same ObjectID, re-poses Wrist, and re-locks Motion pose!
    ASSERT_TRUE(stack.Redo());
    EXPECT_EQ(RepairCallbackProbeNode3D::s_instantiated_count.load(), 1);
    EXPECT_TRUE(live_wrist->IsMotionEditLocked());
    EXPECT_NEAR(live_wrist->GetJointPosition(), 0.65, 1e-6);
    ASSERT_NE(live_wrist->GetNodeOrNull(NodePath("WristProbe")), nullptr);
    EXPECT_EQ(live_wrist->GetNodeOrNull(NodePath("WristProbe"))->GetInstanceId(), probe_id);
}

class CyclicFingerprintTestResource : public Resource {
    GOBCLASS(CyclicFingerprintTestResource, Resource)
public:
    CyclicFingerprintTestResource() = default;

    void SetPeer(const Ref<CyclicFingerprintTestResource>& peer) { peer_ = peer; }
    [[nodiscard]] const Ref<CyclicFingerprintTestResource>& GetPeer() const { return peer_; }

    void SetTag(int tag) { tag_ = tag; } // Deliberately omits MarkChanged() to verify property-level capture.
    [[nodiscard]] int GetTag() const { return tag_; }

private:
    Ref<CyclicFingerprintTestResource> peer_;
    int tag_{0};
};

class CyclicFingerprintHolderNode3D : public Node3D {
    GOBCLASS(CyclicFingerprintHolderNode3D, Node3D)
public:
    CyclicFingerprintHolderNode3D() = default;

    void SetPayload(const Ref<CyclicFingerprintTestResource>& payload) { payload_ = payload; }
    [[nodiscard]] const Ref<CyclicFingerprintTestResource>& GetPayload() const { return payload_; }

private:
    Ref<CyclicFingerprintTestResource> payload_;
};

TEST(SceneOverrideRepairTest, p23_2b_redo_rejects_in_place_attachment_pack_and_cache_replace_and_preserves_cursor) {
    auto build_robot_scene = []() -> Ref<PackedScene> {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* mid = Object::New<Link3D>();
        mid->SetName("Mid");
        auto* wrist = Object::New<Joint3D>();
        wrist->SetName("Wrist");
        wrist->SetDriveStiffness(10.0);
        mid->AddChild(wrist);
        arm->AddChild(mid);
        robot->AddChild(arm);
        return PackAndDelete(robot);
    };

    // 1. After Undo: in-place Pack() on attachment subtree (75 deg -> 90 deg) must reject Redo cleanly.
    {
        Ref<PackedScene> scene = build_robot_scene();
        PropertyOverride ov;
        ov.target = NodePath("Arm/Wrist");
        ov.property = "drive_stiffness";
        ov.value = Variant(static_cast<RealType>(80.0));

        auto* cam75 = Object::New<Camera3D>();
        cam75->SetName("WristCam");
        cam75->SetFovy(75.0);
        Ref<PackedScene> sub_ref = PackAndDelete(cam75);

        auto [world, inst] = InstantiateHostWithUnresolved(
                scene, "Robot", {ov}, {{"Arm/Wrist", "WristCam", sub_ref}});

        SceneCommandStack stack;
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        ASSERT_EQ(plan.safe_overrides.size(), 1u);
        ASSERT_EQ(plan.safe_attachments.size(), 1u);
        Ref<PackedScene> live_sub_ref = plan.safe_attachments[0].subtree;
        ASSERT_TRUE(live_sub_ref.IsValid());
        ASSERT_EQ(ApplyOverrideRepairPlan(inst, plan, &stack).status, OverrideRepairApplyStatus::Applied);
        ASSERT_TRUE(stack.Undo());
        ASSERT_TRUE(stack.CanRedo());
        ASSERT_FALSE(stack.IsDirty());

        auto* cam90 = Object::New<Camera3D>();
        cam90->SetName("WristCam");
        cam90->SetFovy(90.0);
        ASSERT_TRUE(live_sub_ref->Pack(cam90));
        Object::Delete(cam90);

        EXPECT_FALSE(stack.Redo());
        EXPECT_TRUE(stack.CanRedo());
        EXPECT_FALSE(stack.CanUndo());
        EXPECT_FALSE(stack.IsDirty());
        EXPECT_FALSE(stack.DidLastOperationMutateScene());
        auto* live_wrist = Object::PointerCastTo<Joint3D>(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist")));
        ASSERT_NE(live_wrist, nullptr);
        EXPECT_EQ(live_wrist->GetChildCount(), 0u);
        EXPECT_NEAR(live_wrist->GetDriveStiffness(), 10.0, 1e-6);
        EXPECT_EQ(inst->GetUnresolvedInstanceAttachments().size(), 1u);
    }

    // 2. Before Undo: in-place Pack() on attachment subtree BEFORE Undo must ALSO reject Redo
    //    so a stale 75 deg tombstoned node is never resurrected when the live source record is 90 deg.
    {
        Ref<PackedScene> scene = build_robot_scene();
        auto* cam75 = Object::New<Camera3D>();
        cam75->SetName("WristCam");
        cam75->SetFovy(75.0);
        Ref<PackedScene> sub_ref = PackAndDelete(cam75);

        auto [world, inst] = InstantiateHostWithUnresolved(
                scene, "Robot", {}, {{"Arm/Wrist", "WristCam", sub_ref}});

        SceneCommandStack stack;
        ASSERT_EQ(inst->GetUnresolvedInstanceAttachments().size(), 1u);
        Ref<PackedScene> live_sub_ref = inst->GetUnresolvedInstanceAttachments()[0].subtree;
        ASSERT_TRUE(live_sub_ref.IsValid());
        ASSERT_EQ(ApplySafeOverrideRepairs(inst, &stack).status, OverrideRepairApplyStatus::Applied);

        auto* cam90 = Object::New<Camera3D>();
        cam90->SetName("WristCam");
        cam90->SetFovy(90.0);
        ASSERT_TRUE(live_sub_ref->Pack(cam90));
        Object::Delete(cam90);

        ASSERT_TRUE(stack.Undo());
        EXPECT_FALSE(stack.Redo());
        EXPECT_TRUE(stack.CanRedo());
        EXPECT_FALSE(stack.CanUndo());
        EXPECT_FALSE(stack.IsDirty());
        auto* live_wrist = Object::PointerCastTo<Joint3D>(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist")));
        ASSERT_NE(live_wrist, nullptr);
        EXPECT_EQ(live_wrist->GetChildCount(), 0u);
        EXPECT_EQ(inst->GetUnresolvedInstanceAttachments().size(), 1u);
    }

    // 3. After Undo: CacheMode::Replace updating instance PackedScene in place must reject Redo.
    {
        ScopedTempSceneIoEnv temp_env("redo_cache_replace");
        Ref<PackedScene> robot_v1 = build_robot_scene();
        ASSERT_TRUE(ResourceSaver::Save(robot_v1, "res://Robot.jscn"));

        Ref<PackedScene> cached_robot = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://Robot.jscn", "", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(cached_robot.IsValid());

        PropertyOverride ov;
        ov.target = NodePath("Arm/Wrist");
        ov.property = "drive_stiffness";
        ov.value = Variant(static_cast<RealType>(80.0));

        auto [world, inst] = InstantiateHostWithUnresolved(
                cached_robot, "Robot", {ov}, {{"Arm/Wrist", "WristCam", MakeSimpleSubtree("WristCam")}});

        SceneCommandStack stack;
        ASSERT_EQ(ApplySafeOverrideRepairs(inst, &stack).status, OverrideRepairApplyStatus::Applied);
        ASSERT_TRUE(stack.Undo());

        auto* robot2 = Object::New<Robot3D>();
        robot2->SetName("Robot");
        auto* arm2 = Object::New<Link3D>();
        arm2->SetName("Arm");
        auto* mid2 = Object::New<Link3D>();
        mid2->SetName("Mid");
        auto* wrist2 = Object::New<Joint3D>();
        wrist2->SetName("Wrist");
        wrist2->SetDriveStiffness(25.0);
        mid2->AddChild(wrist2);
        arm2->AddChild(mid2);
        robot2->AddChild(arm2);
        Ref<PackedScene> robot_v2 = PackAndDelete(robot2);
        ASSERT_TRUE(ResourceSaver::Save(robot_v2, "res://Robot.jscn"));

        Ref<PackedScene> replaced = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://Robot.jscn", "", ResourceFormatLoader::CacheMode::Replace));
        ASSERT_EQ(replaced.Get(), cached_robot.Get());

        EXPECT_FALSE(stack.Redo());
        EXPECT_TRUE(stack.CanRedo());
        EXPECT_FALSE(stack.CanUndo());
        EXPECT_FALSE(stack.IsDirty());
        EXPECT_FALSE(stack.DidLastOperationMutateScene());
        EXPECT_EQ(inst->GetUnresolvedInstanceAttachments().size(), 1u);
    }
}

TEST(SceneOverrideRepairTest, p23_2b_redo_rejects_same_key_override_value_status_resource_and_target_state_drift) {
    auto build_scene = []() -> Ref<PackedScene> {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* mid = Object::New<Link3D>();
        mid->SetName("Mid");
        auto* wrist = Object::New<Joint3D>();
        wrist->SetName("Wrist");
        wrist->SetJointType(JointType::Revolute);
        wrist->SetLowerLimit(-2.0);
        wrist->SetUpperLimit(2.0);
        wrist->SetDriveStiffness(10.0);
        auto* mesh = Object::New<MeshInstance3D>();
        mesh->SetName("Mesh");
        wrist->AddChild(mesh);
        auto* helper = Object::New<Joint3D>();
        helper->SetName("Helper");
        helper->SetDriveStiffness(10.0);
        mid->AddChild(wrist);
        arm->AddChild(mid);
        arm->AddChild(helper);
        robot->AddChild(arm);
        return PackAndDelete(robot);
    };

    // 1. Same-key Override record replaced with a different value/status (80.0 -> 95.0) after Undo
    //    via public API -> Redo rejected cleanly without overwriting 95.0!
    {
        Ref<PackedScene> scene = build_scene();
        PropertyOverride ov;
        ov.target = NodePath("Arm/Wrist");
        ov.property = "drive_stiffness";
        ov.value = Variant(static_cast<RealType>(80.0));

        auto [world, inst] = InstantiateHostWithUnresolved(scene, "Robot", {ov});
        SceneCommandStack stack;
        ASSERT_EQ(ApplySafeOverrideRepairs(inst, &stack).status, OverrideRepairApplyStatus::Applied);
        ASSERT_TRUE(stack.Undo());

        // Replace override at identical (Arm/Wrist, drive_stiffness) key with value 95.0.
        auto* helper = Object::PointerCastTo<Joint3D>(inst->GetNodeOrNull(NodePath("Arm/Helper")));
        ASSERT_NE(helper, nullptr);
        ASSERT_TRUE(inst->ClearPropertyOverride(NodePath("Arm/Wrist"), "drive_stiffness"));
        helper->SetName("Wrist");
        ASSERT_TRUE(inst->SetPropertyOverride(
                NodePath("Arm/Wrist"), "drive_stiffness", Variant(static_cast<RealType>(95.0))));
        helper->SetName("Helper");

        EXPECT_FALSE(stack.Redo());
        EXPECT_TRUE(stack.CanRedo());
        EXPECT_FALSE(stack.CanUndo());
        EXPECT_FALSE(stack.IsDirty());
        auto* live_wrist = Object::PointerCastTo<Joint3D>(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist")));
        ASSERT_NE(live_wrist, nullptr);
        EXPECT_NEAR(live_wrist->GetDriveStiffness(), 10.0, 1e-6);
        PropertyOverride live_rec;
        ASSERT_TRUE(inst->TryGetPropertyOverrideRecord(NodePath("Arm/Wrist"), "drive_stiffness", &live_rec));
        EXPECT_NEAR(live_rec.value.to_double(), 95.0, 1e-6);
    }

    // 2. Same-id UnresolvedInstanceAttachment record mutated (different subtree / node_name) after Undo
    //    via public API -> Redo rejected cleanly!
    {
        Ref<PackedScene> scene = build_scene();
        Ref<PackedScene> sub_a = MakeSimpleSubtree("WristCam");
        Ref<PackedScene> sub_b = MakeSimpleSubtree("WristCam");

        auto [world, inst] = InstantiateHostWithUnresolved(
                scene, "Robot", {}, {{"Arm/Wrist", "WristCam", sub_a}});
        ASSERT_EQ(inst->GetUnresolvedInstanceAttachments().size(), 1u);
        const std::uint64_t att_id = inst->GetUnresolvedInstanceAttachments()[0].id;

        SceneCommandStack stack;
        ASSERT_EQ(ApplySafeOverrideRepairs(inst, &stack).status, OverrideRepairApplyStatus::Applied);
        ASSERT_TRUE(stack.Undo());

        UnresolvedInstanceAttachment removed;
        std::size_t removed_idx = 0;
        ASSERT_TRUE(inst->RemoveUnresolvedInstanceAttachment(att_id, &removed, &removed_idx));
        removed.subtree = sub_b; // Different PackedScene under identical attachment id!
        ASSERT_TRUE(inst->InsertUnresolvedInstanceAttachment(removed_idx, std::move(removed)));

        EXPECT_FALSE(stack.Redo());
        EXPECT_TRUE(stack.CanRedo());
        EXPECT_FALSE(stack.IsDirty());
        EXPECT_EQ(inst->GetUnresolvedInstanceAttachments().size(), 1u);
    }

    // 3. Same-key Override holding Ref<PBRMaterial3D> mutated in place after Undo -> Redo rejected cleanly.
    {
        Ref<PackedScene> scene = build_scene();
        Ref<PBRMaterial3D> mat = MakeRef<PBRMaterial3D>();
        mat->SetAlbedo(Color(1.0f, 0.0f, 0.0f, 1.0f));

        PropertyOverride mat_ov;
        mat_ov.target = NodePath("Arm/Wrist/Mesh");
        mat_ov.property = "material";
        mat_ov.value = Variant(Ref<Material>(mat));

        auto [world, inst] = InstantiateHostWithUnresolved(scene, "Robot", {mat_ov});
        SceneCommandStack stack;
        ASSERT_EQ(ApplySafeOverrideRepairs(inst, &stack).status, OverrideRepairApplyStatus::Applied);
        ASSERT_TRUE(stack.Undo());

        mat->SetAlbedo(Color(0.0f, 0.0f, 1.0f, 1.0f));
        EXPECT_FALSE(stack.Redo());
        EXPECT_TRUE(stack.CanRedo());
        EXPECT_FALSE(stack.IsDirty());
        auto* live_mesh = Object::PointerCastTo<MeshInstance3D>(
                inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/Mesh")));
        ASSERT_NE(live_mesh, nullptr);
        EXPECT_FALSE(live_mesh->GetMaterial().IsValid());
    }

    // 4. Target node property mutated directly via C++ after Undo -> Redo rejected before mutating scene.
    {
        Ref<PackedScene> scene = build_scene();
        PropertyOverride pose_ov;
        pose_ov.target = NodePath("Arm/Wrist");
        pose_ov.property = "joint_position";
        pose_ov.value = Variant(static_cast<RealType>(1.2));

        auto [world, inst] = InstantiateHostWithUnresolved(scene, "Robot", {pose_ov});
        auto* live_wrist = Object::PointerCastTo<Joint3D>(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist")));
        ASSERT_NE(live_wrist, nullptr);

        SceneCommandStack stack;
        ASSERT_EQ(ApplySafeOverrideRepairs(inst, &stack).status, OverrideRepairApplyStatus::Applied);
        EXPECT_NEAR(live_wrist->GetJointPosition(), 1.2, 1e-6);
        ASSERT_TRUE(stack.Undo());
        EXPECT_NEAR(live_wrist->GetJointPosition(), 0.0, 1e-6);

        // Shrink upper_limit directly after Undo so 1.2 would silently clamp if Redo ran!
        live_wrist->SetUpperLimit(0.5);
        EXPECT_FALSE(stack.Redo());
        EXPECT_TRUE(stack.CanRedo());
        EXPECT_FALSE(stack.IsDirty());
        EXPECT_NEAR(live_wrist->GetJointPosition(), 0.0, 1e-6);
    }
}

TEST(SceneOverrideRepairTest, p23_2b_packed_scene_fingerprint_tracks_internal_resources_nested_textures_array_mesh_and_cycles) {
    auto build_robot_scene = []() -> Ref<PackedScene> {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* mid = Object::New<Link3D>();
        mid->SetName("Mid");
        auto* wrist = Object::New<Joint3D>();
        wrist->SetName("Wrist");
        mid->AddChild(wrist);
        arm->AddChild(mid);
        robot->AddChild(arm);
        return PackAndDelete(robot);
    };

    // 1. Attachment subtree with MeshInstance3D -> PBRMaterial3D::SetAlbedo() caught on DoInitial AND Redo!
    {
        Ref<PackedScene> robot_scene = build_robot_scene();
        Ref<PBRMaterial3D> mat = MakeRef<PBRMaterial3D>();
        mat->SetAlbedo(Color(1.0f, 0.0f, 0.0f, 1.0f));
        auto* mesh_node = Object::New<MeshInstance3D>();
        mesh_node->SetName("WristMesh");
        mesh_node->SetMaterial(mat);
        Ref<PackedScene> att_scene = PackAndDelete(mesh_node);

        auto [world, inst] = InstantiateHostWithUnresolved(
                robot_scene, "Robot", {}, {{"Arm/Wrist", "WristMesh", att_scene}});

        const PackedSceneFingerprint fp_before = CapturePackedSceneFingerprint(att_scene);
        const OverrideRepairPlan stale_plan = BuildOverrideRepairPlan(inst);
        ASSERT_EQ(stale_plan.safe_attachments.size(), 1u);

        mat->SetAlbedo(Color(0.0f, 1.0f, 0.0f, 1.0f));
        EXPECT_NE(CapturePackedSceneFingerprint(att_scene), fp_before);

        SceneCommandStack stack;
        const OverrideRepairApplyResult stale_res = ApplyOverrideRepairPlan(inst, stale_plan, &stack);
        EXPECT_EQ(stale_res.status, OverrideRepairApplyStatus::StalePlan);
        EXPECT_FALSE(stale_res.changed);
        EXPECT_FALSE(stack.IsDirty());

        // Fresh apply + Undo, then mutate material again -> Redo must be rejected!
        ASSERT_EQ(ApplySafeOverrideRepairs(inst, &stack).status, OverrideRepairApplyStatus::Applied);
        ASSERT_TRUE(stack.Undo());
        mat->SetAlbedo(Color(0.0f, 0.0f, 1.0f, 1.0f));
        EXPECT_FALSE(stack.Redo());
        EXPECT_TRUE(stack.CanRedo());
        EXPECT_FALSE(stack.IsDirty());
    }

    // 2. Attachment subtree with CollisionShape3D -> BoxShape3D::SetSize() (no MarkChanged()!) caught!
    {
        Ref<PackedScene> robot_scene = build_robot_scene();
        Ref<BoxShape3D> box = MakeRef<BoxShape3D>();
        box->SetSize(Vector3(1.0, 1.0, 1.0));
        auto* col = Object::New<CollisionShape3D>();
        col->SetName("WristCol");
        col->SetShape(box);
        Ref<PackedScene> att_scene = PackAndDelete(col);

        auto [world, inst] = InstantiateHostWithUnresolved(
                robot_scene, "Robot", {}, {{"Arm/Wrist", "WristCol", att_scene}});

        const std::uint64_t rev_before = box->GetRevision();
        const OverrideRepairPlan stale_plan = BuildOverrideRepairPlan(inst);
        ASSERT_EQ(stale_plan.safe_attachments.size(), 1u);

        box->SetSize(Vector3(3.0, 3.0, 3.0));
        EXPECT_EQ(box->GetRevision(), rev_before); // Confirm revision did NOT bump, yet fingerprint catches it!

        SceneCommandStack stack;
        EXPECT_EQ(ApplyOverrideRepairPlan(inst, stale_plan, &stack).status, OverrideRepairApplyStatus::StalePlan);
        ASSERT_EQ(ApplySafeOverrideRepairs(inst, &stack).status, OverrideRepairApplyStatus::Applied);
        ASSERT_TRUE(stack.Undo());

        box->SetSize(Vector3(4.0, 4.0, 4.0));
        EXPECT_FALSE(stack.Redo());
        EXPECT_TRUE(stack.CanRedo());
    }

    // 3. Nested resource chain (PBRMaterial3D -> Texture2D -> Image::SetPixel), ArrayMesh surface material,
    //    and NodeData::overrides resource mutations are all captured in PackedSceneFingerprint.
    {
        Ref<Image> img = MakeRef<Image>(2, 2, false, ImageFormat::RGBA8);
        img->Fill(Color(1.0f, 0.0f, 0.0f, 1.0f));
        Ref<Texture2D> tex = MakeRef<Texture2D>();
        tex->SetImage(img);
        Ref<PBRMaterial3D> surface_mat = MakeRef<PBRMaterial3D>();
        surface_mat->SetAlbedo(Color(0.8f, 0.2f, 0.2f, 1.0f));
        surface_mat->SetAlbedoTexture(tex);

        Ref<ArrayMesh> arr_mesh = MakeRef<ArrayMesh>();
        arr_mesh->SetMaterial(surface_mat);
        arr_mesh->SetSurface(
                {Vector3(0.0, 0.0, 0.0), Vector3(1.0, 0.0, 0.0), Vector3(0.0, 1.0, 0.0)},
                {0u, 1u, 2u},
                {Vector3(0.0, 0.0, 1.0), Vector3(0.0, 0.0, 1.0), Vector3(0.0, 0.0, 1.0)},
                {},
                {},
                {});

        auto* mesh_node = Object::New<MeshInstance3D>();
        mesh_node->SetName("TriMesh");
        mesh_node->SetMesh(arr_mesh);
        Ref<PackedScene> mesh_scene = PackAndDelete(mesh_node);

        const PackedSceneFingerprint fp0 = CapturePackedSceneFingerprint(mesh_scene);
        // Mutating pixel deep inside Image (ArrayMesh -> surface_mat -> tex -> img) changes fingerprint!
        img->SetPixel(0, 0, Color(0.0f, 1.0f, 0.0f, 1.0f));
        const PackedSceneFingerprint fp1 = CapturePackedSceneFingerprint(mesh_scene);
        EXPECT_NE(fp0, fp1);

        // Mutating ArrayMesh's surface material albedo changes fingerprint!
        surface_mat->SetAlbedo(Color(0.2f, 0.8f, 0.2f, 1.0f));
        const PackedSceneFingerprint fp2 = CapturePackedSceneFingerprint(mesh_scene);
        EXPECT_NE(fp1, fp2);

        // NodeData::overrides holding a Ref<PBRMaterial3D> is also tracked!
        auto* inner_mesh = Object::New<MeshInstance3D>();
        inner_mesh->SetName("InnerMesh");
        Ref<PackedScene> inner_scene = PackAndDelete(inner_mesh);

        Ref<PBRMaterial3D> ov_mat = MakeRef<PBRMaterial3D>();
        ov_mat->SetAlbedo(Color(0.5f, 0.5f, 0.5f, 1.0f));
        auto* outer_root = Object::New<Node3D>();
        outer_root->SetName("Outer");
        Node* inst_child = inner_scene->Instantiate();
        ASSERT_NE(inst_child, nullptr);
        inst_child->SetName("InnerInst");
        inst_child->SetSceneInstance(inner_scene);
        ASSERT_TRUE(inst_child->SetPropertyOverride(NodePath("."), "material", Variant(Ref<Material>(ov_mat))));
        outer_root->AddChild(inst_child);
        Ref<PackedScene> outer_scene = PackAndDelete(outer_root);

        const PackedSceneFingerprint outer_fp0 = CapturePackedSceneFingerprint(outer_scene);
        ov_mat->SetAlbedo(Color(0.1f, 0.9f, 0.4f, 1.0f));
        const PackedSceneFingerprint outer_fp1 = CapturePackedSceneFingerprint(outer_scene);
        EXPECT_NE(outer_fp0, outer_fp1);
    }

    // 4. Shared references & cyclic Resource graphs terminate cleanly and detect deep scalar mutations.
    {
        Ref<CyclicFingerprintTestResource> res_a = MakeRef<CyclicFingerprintTestResource>();
        Ref<CyclicFingerprintTestResource> res_b = MakeRef<CyclicFingerprintTestResource>();
        res_a->SetTag(1);
        res_b->SetTag(2);
        res_a->SetPeer(res_b);
        res_b->SetPeer(res_a); // Cycle A <-> B!

        auto* root = Object::New<Node3D>();
        root->SetName("CycleRoot");
        auto* holder1 = Object::New<CyclicFingerprintHolderNode3D>();
        holder1->SetName("Holder1");
        holder1->SetPayload(res_a);
        auto* holder2 = Object::New<CyclicFingerprintHolderNode3D>();
        holder2->SetName("Holder2");
        holder2->SetPayload(res_b); // Shared cyclic graph entered from two nodes!
        root->AddChild(holder1);
        root->AddChild(holder2);
        Ref<PackedScene> cycle_scene = PackAndDelete(root);

        const PackedSceneFingerprint fp0 = CapturePackedSceneFingerprint(cycle_scene);
        const PackedSceneFingerprint fp0_repeat = CapturePackedSceneFingerprint(cycle_scene);
        EXPECT_EQ(fp0, fp0_repeat);
        EXPECT_EQ(fp0.resource_entries.size(), 2u);

        res_b->SetTag(42);
        const PackedSceneFingerprint fp1 = CapturePackedSceneFingerprint(cycle_scene);
        EXPECT_NE(fp0, fp1);

        // Break RefCounted cycle cleanly before exiting scope.
        res_a->SetPeer({});
        res_b->SetPeer({});
    }
}

TEST(SceneOverrideRepairTest, p23_2c_redo_rejects_tombstoned_root_and_descendant_property_name_and_resource_mutations) {
    auto build_robot_scene = []() -> Ref<PackedScene> {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* mid = Object::New<Link3D>();
        mid->SetName("Mid");
        auto* wrist = Object::New<Joint3D>();
        wrist->SetName("Wrist");
        wrist->SetDriveStiffness(10.0);
        mid->AddChild(wrist);
        arm->AddChild(mid);
        robot->AddChild(arm);
        return PackAndDelete(robot);
    };

    // 1. After Undo: mutating the retained tombstoned root node property (fov_y: 75 -> 90)
    //    must reject Redo cleanly with StalePlan without mutating scene or cursor, and restoring
    //    the exact state allows a subsequent Redo retry to succeed.
    {
        Ref<PackedScene> scene = build_robot_scene();
        PropertyOverride ov;
        ov.target = NodePath("Arm/Wrist");
        ov.property = "drive_stiffness";
        ov.value = Variant(static_cast<RealType>(80.0));

        auto* cam75 = Object::New<Camera3D>();
        cam75->SetName("WristCam");
        cam75->SetFovy(75.0);
        Ref<PackedScene> sub_ref = PackAndDelete(cam75);

        auto [world, inst] = InstantiateHostWithUnresolved(
                scene, "Robot", {ov}, {{"Arm/Wrist", "WristCam", sub_ref}});

        SceneCommandStack stack;
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        ASSERT_EQ(plan.safe_overrides.size(), 1u);
        ASSERT_EQ(plan.safe_attachments.size(), 1u);
        auto shared_result = std::make_shared<OverrideRepairApplyResult>();
        ASSERT_TRUE(stack.Execute(std::make_unique<ApplyOverrideRepairPlanCommand>(plan, shared_result)));
        ASSERT_EQ(shared_result->status, OverrideRepairApplyStatus::Applied);

        auto* saved_cam = Object::PointerCastTo<Camera3D>(
                inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/WristCam")));
        ASSERT_NE(saved_cam, nullptr);
        ASSERT_NEAR(saved_cam->GetFovy(), 75.0, 1e-6);

        ASSERT_TRUE(stack.Undo());
        ASSERT_TRUE(stack.CanRedo());
        ASSERT_FALSE(stack.IsDirty());
        ASSERT_TRUE(saved_cam->IsDeletedInUndo());
        ASSERT_EQ(saved_cam->GetParent(), nullptr);

        saved_cam->SetFovy(90.0);
        EXPECT_FALSE(stack.Redo());
        EXPECT_EQ(shared_result->status, OverrideRepairApplyStatus::StalePlan);
        EXPECT_TRUE(stack.CanRedo());
        EXPECT_FALSE(stack.CanUndo());
        EXPECT_FALSE(stack.IsDirty());
        EXPECT_FALSE(stack.DidLastOperationMutateScene());
        EXPECT_TRUE(saved_cam->IsDeletedInUndo());
        EXPECT_EQ(saved_cam->GetParent(), nullptr);
        auto* live_wrist = Object::PointerCastTo<Joint3D>(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist")));
        ASSERT_NE(live_wrist, nullptr);
        EXPECT_EQ(live_wrist->GetChildCount(), 0u);
        EXPECT_NEAR(live_wrist->GetDriveStiffness(), 10.0, 1e-6);
        EXPECT_EQ(inst->GetUnresolvedInstanceAttachments().size(), 1u);

        // Root name drift after Undo must also reject Redo.
        saved_cam->SetFovy(75.0);
        saved_cam->SetName("TamperedCam");
        EXPECT_FALSE(stack.Redo());
        EXPECT_EQ(shared_result->status, OverrideRepairApplyStatus::StalePlan);
        EXPECT_TRUE(stack.CanRedo());
        EXPECT_EQ(live_wrist->GetChildCount(), 0u);

        // Restoring the exact pre-tamper state allows Redo to succeed cleanly.
        saved_cam->SetName("WristCam");
        EXPECT_TRUE(stack.Redo());
        EXPECT_EQ(shared_result->status, OverrideRepairApplyStatus::Applied);
        EXPECT_EQ(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/WristCam")), saved_cam);
        EXPECT_NEAR(saved_cam->GetFovy(), 75.0, 1e-6);
        EXPECT_NEAR(live_wrist->GetDriveStiffness(), 80.0, 1e-6);
    }

    // 2. Before Undo: out-of-band direct C++ mutation on mounted attachment BEFORE Undo
    //    must also reject Redo via initial_detached_subtree_snapshot.
    {
        Ref<PackedScene> scene = build_robot_scene();
        auto* cam75 = Object::New<Camera3D>();
        cam75->SetName("WristCam");
        cam75->SetFovy(75.0);
        Ref<PackedScene> sub_ref = PackAndDelete(cam75);

        auto [world, inst] = InstantiateHostWithUnresolved(
                scene, "Robot", {}, {{"Arm/Wrist", "WristCam", sub_ref}});

        SceneCommandStack stack;
        ASSERT_EQ(ApplySafeOverrideRepairs(inst, &stack).status, OverrideRepairApplyStatus::Applied);
        auto* saved_cam = Object::PointerCastTo<Camera3D>(
                inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/WristCam")));
        ASSERT_NE(saved_cam, nullptr);

        // Mutate directly outside the command stack before Undo.
        saved_cam->SetFovy(90.0);
        ASSERT_TRUE(stack.Undo());
        EXPECT_FALSE(stack.Redo());
        EXPECT_TRUE(stack.CanRedo());
        EXPECT_FALSE(stack.CanUndo());
        EXPECT_FALSE(stack.IsDirty());
        EXPECT_EQ(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist"))->GetChildCount(), 0u);
        EXPECT_EQ(inst->GetUnresolvedInstanceAttachments().size(), 1u);
    }

    // 3. After Undo: descendant property, descendant name, and nested resource in-place mutations
    //    (Material albedo, deep Image pixel, and non-revision-bumping BoxShape3D::SetSize) must each
    //    independently reject Redo with StalePlan.
    {
        auto make_sensor_rig_scene = []() -> Ref<PackedScene> {
            Ref<Image> img = MakeRef<Image>(2, 2, false, ImageFormat::RGBA8);
            img->Fill(Color(1.0f, 0.0f, 0.0f, 1.0f));
            Ref<Texture2D> tex = MakeRef<Texture2D>();
            tex->SetImage(img);
            Ref<PBRMaterial3D> mat = MakeRef<PBRMaterial3D>();
            mat->SetAlbedo(Color(0.8f, 0.2f, 0.2f, 1.0f));
            mat->SetAlbedoTexture(tex);
            Ref<BoxShape3D> box_shape = MakeRef<BoxShape3D>();
            box_shape->SetSize(Vector3(1.0, 1.0, 1.0));

            auto* rig = Object::New<Node3D>();
            rig->SetName("SensorRig");
            auto* mesh_child = Object::New<MeshInstance3D>();
            mesh_child->SetName("MeshChild");
            mesh_child->SetCastShadow(true);
            mesh_child->SetMaterial(mat);
            auto* collider_child = Object::New<CollisionShape3D>();
            collider_child->SetName("ColliderChild");
            collider_child->SetPosition(Vector3(0.1, 0.2, 0.3));
            collider_child->SetShape(box_shape);
            rig->AddChild(mesh_child);
            rig->AddChild(collider_child);
            return PackAndDelete(rig);
        };

        // 3a-3c. Descendant scalar property, transform property, and name mutations (reversible).
        {
            Ref<PackedScene> scene = build_robot_scene();
            Ref<PackedScene> rig_scene = make_sensor_rig_scene();
            auto [world, inst] = InstantiateHostWithUnresolved(
                    scene, "Robot", {}, {{"Arm/Wrist", "SensorRig", rig_scene}});

            SceneCommandStack stack;
            const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
            auto shared_result = std::make_shared<OverrideRepairApplyResult>();
            ASSERT_TRUE(stack.Execute(std::make_unique<ApplyOverrideRepairPlanCommand>(plan, shared_result)));
            ASSERT_EQ(shared_result->status, OverrideRepairApplyStatus::Applied);

            auto* live_rig = inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/SensorRig"));
            auto* live_mesh = Object::PointerCastTo<MeshInstance3D>(
                    inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/SensorRig/MeshChild")));
            auto* live_collider = Object::PointerCastTo<CollisionShape3D>(
                    inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/SensorRig/ColliderChild")));
            ASSERT_NE(live_rig, nullptr);
            ASSERT_NE(live_mesh, nullptr);
            ASSERT_NE(live_collider, nullptr);

            ASSERT_TRUE(stack.Undo());

            // 3a. Descendant scalar property mutation.
            live_mesh->SetCastShadow(false);
            EXPECT_FALSE(stack.Redo());
            EXPECT_EQ(shared_result->status, OverrideRepairApplyStatus::StalePlan);
            live_mesh->SetCastShadow(true);

            // 3b. Descendant transform property mutation.
            live_collider->SetPosition(Vector3(9.0, 0.2, 0.3));
            EXPECT_FALSE(stack.Redo());
            EXPECT_EQ(shared_result->status, OverrideRepairApplyStatus::StalePlan);
            live_collider->SetPosition(Vector3(0.1, 0.2, 0.3));

            // 3c. Descendant name mutation.
            live_collider->SetName("RenamedCollider");
            EXPECT_FALSE(stack.Redo());
            EXPECT_EQ(shared_result->status, OverrideRepairApplyStatus::StalePlan);
            live_collider->SetName("ColliderChild");

            // After restoring node properties/names (no resource revision bump), Redo succeeds cleanly.
            EXPECT_TRUE(stack.Redo());
            EXPECT_EQ(shared_result->status, OverrideRepairApplyStatus::Applied);
            EXPECT_EQ(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/SensorRig")), live_rig);
        }

        // 3d. Descendant nested Material albedo mutation (isolated instance).
        {
            Ref<PackedScene> scene = build_robot_scene();
            Ref<PackedScene> rig_scene = make_sensor_rig_scene();
            auto [world, inst] = InstantiateHostWithUnresolved(
                    scene, "Robot", {}, {{"Arm/Wrist", "SensorRig", rig_scene}});

            SceneCommandStack stack;
            const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
            auto shared_result = std::make_shared<OverrideRepairApplyResult>();
            ASSERT_TRUE(stack.Execute(std::make_unique<ApplyOverrideRepairPlanCommand>(plan, shared_result)));
            auto* live_mesh = Object::PointerCastTo<MeshInstance3D>(
                    inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/SensorRig/MeshChild")));
            ASSERT_NE(live_mesh, nullptr);
            Ref<PBRMaterial3D> live_mat = dynamic_pointer_cast<PBRMaterial3D>(live_mesh->GetMaterial());
            ASSERT_TRUE(live_mat.IsValid());

            ASSERT_TRUE(stack.Undo());
            live_mat->SetAlbedo(Color(0.1f, 0.9f, 0.1f, 1.0f));
            EXPECT_FALSE(stack.Redo());
            EXPECT_EQ(shared_result->status, OverrideRepairApplyStatus::StalePlan);
            EXPECT_TRUE(stack.CanRedo());
            EXPECT_EQ(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist"))->GetChildCount(), 0u);
        }

        // 3e. Descendant deep Image pixel mutation (Material -> Texture2D -> Image, isolated instance).
        {
            Ref<PackedScene> scene = build_robot_scene();
            Ref<PackedScene> rig_scene = make_sensor_rig_scene();
            auto [world, inst] = InstantiateHostWithUnresolved(
                    scene, "Robot", {}, {{"Arm/Wrist", "SensorRig", rig_scene}});

            SceneCommandStack stack;
            const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
            auto shared_result = std::make_shared<OverrideRepairApplyResult>();
            ASSERT_TRUE(stack.Execute(std::make_unique<ApplyOverrideRepairPlanCommand>(plan, shared_result)));
            auto* live_mesh = Object::PointerCastTo<MeshInstance3D>(
                    inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/SensorRig/MeshChild")));
            ASSERT_NE(live_mesh, nullptr);
            Ref<PBRMaterial3D> live_mat = dynamic_pointer_cast<PBRMaterial3D>(live_mesh->GetMaterial());
            ASSERT_TRUE(live_mat.IsValid());
            ASSERT_TRUE(live_mat->GetAlbedoTexture().IsValid());
            Ref<Image> live_img = live_mat->GetAlbedoTexture()->GetImage();
            ASSERT_TRUE(live_img.IsValid());

            ASSERT_TRUE(stack.Undo());
            live_img->SetPixel(0, 0, Color(0.0f, 0.0f, 1.0f, 1.0f));
            EXPECT_FALSE(stack.Redo());
            EXPECT_EQ(shared_result->status, OverrideRepairApplyStatus::StalePlan);
            EXPECT_TRUE(stack.CanRedo());
            EXPECT_EQ(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist"))->GetChildCount(), 0u);
        }

        // 3f. Descendant non-revision-bumping BoxShape3D::SetSize mutation (isolated instance).
        {
            Ref<PackedScene> scene = build_robot_scene();
            Ref<PackedScene> rig_scene = make_sensor_rig_scene();
            auto [world, inst] = InstantiateHostWithUnresolved(
                    scene, "Robot", {}, {{"Arm/Wrist", "SensorRig", rig_scene}});

            SceneCommandStack stack;
            const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
            auto shared_result = std::make_shared<OverrideRepairApplyResult>();
            ASSERT_TRUE(stack.Execute(std::make_unique<ApplyOverrideRepairPlanCommand>(plan, shared_result)));
            auto* live_collider = Object::PointerCastTo<CollisionShape3D>(
                    inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/SensorRig/ColliderChild")));
            ASSERT_NE(live_collider, nullptr);
            Ref<BoxShape3D> live_box = dynamic_pointer_cast<BoxShape3D>(live_collider->GetShape());
            ASSERT_TRUE(live_box.IsValid());

            ASSERT_TRUE(stack.Undo());
            const std::uint64_t rev_before = live_box->GetRevision();
            live_box->SetSize(Vector3(2.0, 2.0, 2.0));
            EXPECT_EQ(live_box->GetRevision(), rev_before);
            EXPECT_FALSE(stack.Redo());
            EXPECT_EQ(shared_result->status, OverrideRepairApplyStatus::StalePlan);
            EXPECT_TRUE(stack.CanRedo());
            EXPECT_EQ(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist"))->GetChildCount(), 0u);
        }
    }
}

TEST(SceneOverrideRepairTest, p23_2c_redo_rejects_tombstoned_subtree_topology_and_nested_instance_mutations) {
    auto build_robot_scene = []() -> Ref<PackedScene> {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* mid = Object::New<Link3D>();
        mid->SetName("Mid");
        auto* wrist = Object::New<Joint3D>();
        wrist->SetName("Wrist");
        mid->AddChild(wrist);
        arm->AddChild(mid);
        robot->AddChild(arm);
        return PackAndDelete(robot);
    };

    auto build_two_child_rig = []() -> Ref<PackedScene> {
        auto* rig = Object::New<Node3D>();
        rig->SetName("Rig");
        auto* a = Object::New<Node3D>();
        a->SetName("ChildA");
        a->SetPosition(Vector3(1.0, 0.0, 0.0));
        auto* b = Object::New<Node3D>();
        b->SetName("ChildB");
        b->SetPosition(Vector3(2.0, 0.0, 0.0));
        rig->AddChild(a);
        rig->AddChild(b);
        return PackAndDelete(rig);
    };

    // 1. Adding a child to the attachment subtree before Undo outside the command stack
    //    rejects Redo with StalePlan, and CaptureDetachedSubtreeStateSnapshot directly detects
    //    add/remove/reorder/replace topology diffs as well.
    {
        Ref<PackedScene> scene = build_robot_scene();
        Ref<PackedScene> rig_scene = build_two_child_rig();
        auto [world, inst] = InstantiateHostWithUnresolved(
                scene, "Robot", {}, {{"Arm/Wrist", "Rig", rig_scene}});

        SceneCommandStack stack;
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        auto shared_result = std::make_shared<OverrideRepairApplyResult>();
        ASSERT_TRUE(stack.Execute(std::make_unique<ApplyOverrideRepairPlanCommand>(plan, shared_result)));
        Node* live_rig = inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/Rig"));
        ASSERT_NE(live_rig, nullptr);

        const DetachedSubtreeStateSnapshot snap_clean =
                detail::CaptureDetachedSubtreeStateSnapshot(live_rig);
        auto* extra = Object::New<Node3D>();
        extra->SetName("ExtraChild");
        live_rig->AddChild(extra);
        const DetachedSubtreeStateSnapshot snap_added =
                detail::CaptureDetachedSubtreeStateSnapshot(live_rig);
        EXPECT_NE(snap_clean, snap_added);

        ASSERT_TRUE(stack.Undo());
        EXPECT_FALSE(stack.Redo());
        EXPECT_EQ(shared_result->status, OverrideRepairApplyStatus::StalePlan);
        EXPECT_TRUE(stack.CanRedo());
        EXPECT_EQ(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist"))->GetChildCount(), 0u);
    }

    // 2. Removing a child from the attachment subtree rejects Redo.
    {
        Ref<PackedScene> scene = build_robot_scene();
        Ref<PackedScene> rig_scene = build_two_child_rig();
        auto [world, inst] = InstantiateHostWithUnresolved(
                scene, "Robot", {}, {{"Arm/Wrist", "Rig", rig_scene}});

        SceneCommandStack stack;
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        auto shared_result = std::make_shared<OverrideRepairApplyResult>();
        ASSERT_TRUE(stack.Execute(std::make_unique<ApplyOverrideRepairPlanCommand>(plan, shared_result)));
        Node* live_rig = inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/Rig"));
        Node* child_b = inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/Rig/ChildB"));
        ASSERT_NE(live_rig, nullptr);
        ASSERT_NE(child_b, nullptr);

        live_rig->RemoveChild(child_b);
        Object::Delete(child_b);
        ASSERT_TRUE(stack.Undo());
        EXPECT_FALSE(stack.Redo());
        EXPECT_EQ(shared_result->status, OverrideRepairApplyStatus::StalePlan);
        EXPECT_TRUE(stack.CanRedo());
        EXPECT_EQ(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist"))->GetChildCount(), 0u);
    }

    // 3. Reordering siblings inside the attachment subtree rejects Redo.
    {
        Ref<PackedScene> scene = build_robot_scene();
        Ref<PackedScene> rig_scene = build_two_child_rig();
        auto [world, inst] = InstantiateHostWithUnresolved(
                scene, "Robot", {}, {{"Arm/Wrist", "Rig", rig_scene}});

        SceneCommandStack stack;
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        auto shared_result = std::make_shared<OverrideRepairApplyResult>();
        ASSERT_TRUE(stack.Execute(std::make_unique<ApplyOverrideRepairPlanCommand>(plan, shared_result)));
        Node* live_rig = inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/Rig"));
        Node* child_b = inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/Rig/ChildB"));
        ASSERT_NE(live_rig, nullptr);
        ASSERT_NE(child_b, nullptr);

        live_rig->MoveChild(child_b, 0);
        ASSERT_TRUE(stack.Undo());
        EXPECT_FALSE(stack.Redo());
        EXPECT_EQ(shared_result->status, OverrideRepairApplyStatus::StalePlan);
        EXPECT_TRUE(stack.CanRedo());
        EXPECT_EQ(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist"))->GetChildCount(), 0u);
    }

    // 4. Replacing a descendant with a brand-new node having the exact same name, class, and
    //    property values (different ObjectID) rejects Redo.
    {
        Ref<PackedScene> scene = build_robot_scene();
        Ref<PackedScene> rig_scene = build_two_child_rig();
        auto [world, inst] = InstantiateHostWithUnresolved(
                scene, "Robot", {}, {{"Arm/Wrist", "Rig", rig_scene}});

        SceneCommandStack stack;
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        auto shared_result = std::make_shared<OverrideRepairApplyResult>();
        ASSERT_TRUE(stack.Execute(std::make_unique<ApplyOverrideRepairPlanCommand>(plan, shared_result)));
        Node* live_rig = inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/Rig"));
        Node* child_a = inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/Rig/ChildA"));
        ASSERT_NE(live_rig, nullptr);
        ASSERT_NE(child_a, nullptr);

        live_rig->RemoveChild(child_a);
        Object::Delete(child_a);
        auto* clone_a = Object::New<Node3D>();
        clone_a->SetName("ChildA");
        clone_a->SetPosition(Vector3(1.0, 0.0, 0.0));
        live_rig->AddChild(clone_a);
        live_rig->MoveChild(clone_a, 0);
        ASSERT_TRUE(stack.Undo());

        EXPECT_FALSE(stack.Redo());
        EXPECT_EQ(shared_result->status, OverrideRepairApplyStatus::StalePlan);
        EXPECT_TRUE(stack.CanRedo());
        EXPECT_EQ(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist"))->GetChildCount(), 0u);
    }

    // 5. Nested local scene instance inside tombstoned subtree: override change or scene_instance
    //    detachment after Undo rejects Redo.
    {
        Ref<PackedScene> scene = build_robot_scene();

        auto* gripper_root = Object::New<Node3D>();
        gripper_root->SetName("Gripper");
        auto* finger = Object::New<Node3D>();
        finger->SetName("Finger");
        finger->SetPosition(Vector3(0.0, 0.0, 0.1));
        gripper_root->AddChild(finger);
        Ref<PackedScene> gripper_scene = PackAndDelete(gripper_root);

        auto* mount = Object::New<Node3D>();
        mount->SetName("Mount");
        Node* nested_gripper = gripper_scene->Instantiate();
        ASSERT_NE(nested_gripper, nullptr);
        nested_gripper->SetName("Gripper");
        nested_gripper->SetSceneInstance(gripper_scene);
        mount->AddChild(nested_gripper);
        Ref<PackedScene> mount_scene = PackAndDelete(mount);

        auto [world, inst] = InstantiateHostWithUnresolved(
                scene, "Robot", {}, {{"Arm/Wrist", "Mount", mount_scene}});

        SceneCommandStack stack;
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        auto shared_result = std::make_shared<OverrideRepairApplyResult>();
        ASSERT_TRUE(stack.Execute(std::make_unique<ApplyOverrideRepairPlanCommand>(plan, shared_result)));
        Node* live_gripper = inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/Mount/Gripper"));
        ASSERT_NE(live_gripper, nullptr);
        ASSERT_TRUE(live_gripper->GetSceneInstance().IsValid());
        ASSERT_TRUE(stack.Undo());

        // 5a. Adding an override on the tombstoned nested scene instance rejects Redo.
        ASSERT_TRUE(live_gripper->SetPropertyOverride(
                NodePath("Finger"), "position", Variant(Vector3(0.5, 0.0, 0.1))));
        EXPECT_FALSE(stack.Redo());
        EXPECT_EQ(shared_result->status, OverrideRepairApplyStatus::StalePlan);
        ASSERT_TRUE(live_gripper->ClearPropertyOverride(NodePath("Finger"), "position"));

        // 5b. Detaching scene_instance on the tombstoned nested instance rejects Redo.
        live_gripper->SetSceneInstance({});
        EXPECT_FALSE(stack.Redo());
        EXPECT_EQ(shared_result->status, OverrideRepairApplyStatus::StalePlan);
        EXPECT_TRUE(stack.CanRedo());
        EXPECT_EQ(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist"))->GetChildCount(), 0u);
    }
}

TEST(SceneOverrideRepairTest, p23_2c_redo_succeeds_after_clean_undo_cycles_and_motion_mode_joint_batch) {
    // 1. Legitimate subsequent command undone + multiple Undo/Redo cycles succeed cleanly.
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* mid = Object::New<Link3D>();
        mid->SetName("Mid");
        auto* wrist = Object::New<Joint3D>();
        wrist->SetName("Wrist");
        mid->AddChild(wrist);
        arm->AddChild(mid);
        robot->AddChild(arm);
        Ref<PackedScene> scene = PackAndDelete(robot);

        auto* cam75 = Object::New<Camera3D>();
        cam75->SetName("WristCam");
        cam75->SetFovy(75.0);
        Ref<PackedScene> sub_ref = PackAndDelete(cam75);

        auto [world, inst] = InstantiateHostWithUnresolved(
                scene, "Robot", {}, {{"Arm/Wrist", "WristCam", sub_ref}});

        SceneCommandStack stack;
        ASSERT_EQ(ApplySafeOverrideRepairs(inst, &stack).status, OverrideRepairApplyStatus::Applied);
        auto* cam = Object::PointerCastTo<Camera3D>(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/WristCam")));
        ASSERT_NE(cam, nullptr);
        const ObjectID cam_id = cam->GetInstanceId();

        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                cam_id, "fov_y", Variant(static_cast<RealType>(85.0)))));
        EXPECT_NEAR(cam->GetFovy(), 85.0, 1e-6);

        ASSERT_TRUE(stack.Undo()); // Undoes fov_y = 85 -> back to 75
        EXPECT_NEAR(cam->GetFovy(), 75.0, 1e-6);
        ASSERT_TRUE(stack.Undo()); // Undoes repair -> tombstones WristCam
        ASSERT_TRUE(stack.Redo()); // Redoes repair -> succeeds cleanly
        EXPECT_EQ(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/WristCam")), cam);
        EXPECT_EQ(cam->GetInstanceId(), cam_id);
        ASSERT_TRUE(stack.Undo());
        ASSERT_TRUE(stack.Redo());
        EXPECT_EQ(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/WristCam")), cam);
        EXPECT_NEAR(cam->GetFovy(), 75.0, 1e-6);
    }

    // 2. Motion-mode robot with simultaneous Joint3D.joint_position override and non-articulated
    //    attachment on a Link3D above the locked joint: Do -> Undo -> Redo succeeds cleanly, while
    //    tampering with the tombstoned camera after a second Undo still rejects Redo with StalePlan.
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        robot->SetMode(RobotMode::Motion);
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* mid = Object::New<Link3D>();
        mid->SetName("Mid");
        auto* mount_link = Object::New<Link3D>();
        mount_link->SetName("MountLink");
        auto* wrist = Object::New<Joint3D>();
        wrist->SetName("Wrist");
        wrist->SetJointType(JointType::Revolute);
        wrist->SetAxis(Vector3(0.0, 0.0, 1.0));
        wrist->SetLowerLimit(-1.5);
        wrist->SetUpperLimit(1.5);
        wrist->SetMotionReferencePosition(0.0);
        wrist->SetJointPosition(0.0);
        auto* hand_link = Object::New<Link3D>();
        hand_link->SetName("HandLink");
        hand_link->SetPosition(Vector3(0.5, 0.0, 0.0));
        wrist->AddChild(hand_link);
        mid->AddChild(mount_link);
        mid->AddChild(wrist);
        arm->AddChild(mid);
        robot->AddChild(arm);
        Ref<PackedScene> scene = PackAndDelete(robot);

        PropertyOverride ov;
        ov.target = NodePath("Arm/Wrist");
        ov.property = "joint_position";
        ov.value = Variant(static_cast<RealType>(0.6));

        auto* cam75 = Object::New<Camera3D>();
        cam75->SetName("WristCam");
        cam75->SetFovy(75.0);
        cam75->SetPosition(Vector3(1.0, 0.0, 0.0));
        Ref<PackedScene> sub_ref = PackAndDelete(cam75);

        auto [world, inst] = InstantiateHostWithUnresolved(
                scene, "Robot", {ov}, {{"Arm/MountLink", "WristCam", sub_ref}});

        auto* live_wrist = Object::PointerCastTo<Joint3D>(inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist")));
        auto* live_mount = Object::PointerCastTo<Link3D>(
                inst->GetNodeOrNull(NodePath("Arm/Mid/MountLink")));
        auto* live_hand = Object::PointerCastTo<Link3D>(
                inst->GetNodeOrNull(NodePath("Arm/Mid/Wrist/HandLink")));
        ASSERT_NE(live_wrist, nullptr);
        ASSERT_NE(live_mount, nullptr);
        ASSERT_NE(live_hand, nullptr);
        ASSERT_TRUE(live_wrist->IsMotionModeEnabled());
        ASSERT_NEAR(live_wrist->GetJointPosition(), 0.0, 1e-5);

        SceneCommandStack stack;
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        ASSERT_EQ(plan.safe_overrides.size(), 1u);
        ASSERT_EQ(plan.safe_attachments.size(), 1u);
        auto shared_result = std::make_shared<OverrideRepairApplyResult>();
        ASSERT_TRUE(stack.Execute(std::make_unique<ApplyOverrideRepairPlanCommand>(plan, shared_result)));
        ASSERT_EQ(shared_result->status, OverrideRepairApplyStatus::Applied);
        EXPECT_NEAR(live_wrist->GetJointPosition(), 0.6, 1e-5);
        EXPECT_GT((live_hand->GetPosition() - Vector3(0.5, 0.0, 0.0)).norm(), 0.1);

        auto* saved_cam = Object::PointerCastTo<Camera3D>(
                inst->GetNodeOrNull(NodePath("Arm/Mid/MountLink/WristCam")));
        ASSERT_NE(saved_cam, nullptr);

        ASSERT_TRUE(stack.Undo());
        EXPECT_NEAR(live_wrist->GetJointPosition(), 0.0, 1e-5);
        EXPECT_TRUE(saved_cam->IsDeletedInUndo());

        // Clean Redo must succeed cleanly in Motion mode.
        ASSERT_TRUE(stack.Redo());
        EXPECT_EQ(shared_result->status, OverrideRepairApplyStatus::Applied);
        EXPECT_EQ(inst->GetNodeOrNull(NodePath("Arm/Mid/MountLink/WristCam")), saved_cam);
        EXPECT_NEAR(live_wrist->GetJointPosition(), 0.6, 1e-5);

        // Second Undo followed by tampering with tombstoned WristCam must reject Redo.
        ASSERT_TRUE(stack.Undo());
        saved_cam->SetFovy(90.0);
        EXPECT_FALSE(stack.Redo());
        EXPECT_EQ(shared_result->status, OverrideRepairApplyStatus::StalePlan);
        EXPECT_TRUE(stack.CanRedo());
        EXPECT_EQ(live_mount->GetChildCount(), 0u);
        EXPECT_NEAR(live_wrist->GetJointPosition(), 0.0, 1e-5);
    }

    // 3. Assembly -> Motion transition in the same batch as mounting a non-articulated Camera3D
    //    directly onto a posed Joint3D: Phase 3 ApplyJointMotion shifts WristCam's runtime transform,
    //    Undo restores WristCam's assembly transform and detaches it, and Redo must still succeed
    //    without false-positive transform drift (while post-Undo tampering is still rejected).
    {
        auto* root = Object::New<Node3D>();
        root->SetName("Cell");
        auto* bay = Object::New<Node3D>();
        bay->SetName("Bay");
        auto* sub = Object::New<Node3D>();
        sub->SetName("Sub");
        auto* robot = Object::New<Robot3D>();
        robot->SetName("ArmBot");
        robot->SetMode(RobotMode::Assembly);
        auto* wrist = Object::New<Joint3D>();
        wrist->SetName("Wrist");
        wrist->SetJointType(JointType::Revolute);
        wrist->SetAxis(Vector3(0.0, 0.0, 1.0));
        wrist->SetLowerLimit(-1.5);
        wrist->SetUpperLimit(1.5);
        wrist->SetMotionReferencePosition(0.0);
        wrist->SetJointPosition(0.6);
        robot->AddChild(wrist);
        sub->AddChild(robot);
        bay->AddChild(sub);
        root->AddChild(bay);
        Ref<PackedScene> scene = PackAndDelete(root);

        PropertyOverride ov;
        ov.target = NodePath("Bay/ArmBot");
        ov.property = "mode";
        ov.value = Variant(RobotMode::Motion);

        auto* cam75 = Object::New<Camera3D>();
        cam75->SetName("WristCam");
        cam75->SetFovy(75.0);
        cam75->SetPosition(Vector3(1.0, 0.0, 0.0));
        Ref<PackedScene> sub_ref = PackAndDelete(cam75);

        auto [world, inst] = InstantiateHostWithUnresolved(
                scene, "Cell", {ov}, {{"Bay/ArmBot/Wrist", "WristCam", sub_ref}});

        auto* live_robot = Object::PointerCastTo<Robot3D>(
                inst->GetNodeOrNull(NodePath("Bay/Sub/ArmBot")));
        auto* live_wrist = Object::PointerCastTo<Joint3D>(
                inst->GetNodeOrNull(NodePath("Bay/Sub/ArmBot/Wrist")));
        ASSERT_NE(live_robot, nullptr);
        ASSERT_NE(live_wrist, nullptr);
        ASSERT_EQ(live_robot->GetMode(), RobotMode::Assembly);

        SceneCommandStack stack;
        const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
        ASSERT_EQ(plan.safe_overrides.size(), 1u);
        ASSERT_EQ(plan.safe_attachments.size(), 1u);
        auto shared_result = std::make_shared<OverrideRepairApplyResult>();
        ASSERT_TRUE(stack.Execute(std::make_unique<ApplyOverrideRepairPlanCommand>(plan, shared_result)));
        ASSERT_EQ(shared_result->status, OverrideRepairApplyStatus::Applied);
        EXPECT_EQ(live_robot->GetMode(), RobotMode::Motion);

        auto* saved_cam = Object::PointerCastTo<Camera3D>(
                inst->GetNodeOrNull(NodePath("Bay/Sub/ArmBot/Wrist/WristCam")));
        ASSERT_NE(saved_cam, nullptr);
        // Phase 3 Robot.mode = Motion rotated WristCam away from its authored (1, 0, 0) position.
        EXPECT_GT((saved_cam->GetPosition() - Vector3(1.0, 0.0, 0.0)).norm(), 0.1);

        ASSERT_TRUE(stack.Undo());
        EXPECT_EQ(live_robot->GetMode(), RobotMode::Assembly);
        EXPECT_TRUE(saved_cam->IsDeletedInUndo());
        EXPECT_LT((saved_cam->GetPosition() - Vector3(1.0, 0.0, 0.0)).norm(), 1e-5);

        // Clean Redo succeeds cleanly because Phase-1 pre-Motion transform baseline matches post-Undo.
        ASSERT_TRUE(stack.Redo());
        EXPECT_EQ(shared_result->status, OverrideRepairApplyStatus::Applied);
        EXPECT_EQ(inst->GetNodeOrNull(NodePath("Bay/Sub/ArmBot/Wrist/WristCam")), saved_cam);
        EXPECT_EQ(live_robot->GetMode(), RobotMode::Motion);
        EXPECT_GT((saved_cam->GetPosition() - Vector3(1.0, 0.0, 0.0)).norm(), 0.1);

        // Second Undo followed by tampering with tombstoned WristCam rejects Redo with StalePlan.
        ASSERT_TRUE(stack.Undo());
        saved_cam->SetFovy(90.0);
        EXPECT_FALSE(stack.Redo());
        EXPECT_EQ(shared_result->status, OverrideRepairApplyStatus::StalePlan);
        EXPECT_TRUE(stack.CanRedo());
        EXPECT_EQ(live_wrist->GetChildCount(), 0u);
        EXPECT_EQ(live_robot->GetMode(), RobotMode::Assembly);
    }
}

TEST(SceneOverrideRepairTest, p3_2b_dangling_groups_override_repair_canonicalizes_updates_tree_and_blocks_invalid) {
    // Source prefab after reparenting:
    //   Robot -> Base -> Mid -> Arm (originally Base/Arm)
    //   Robot -> Base -> Mid -> BadLink (originally Base/BadLink)
    //   Robot -> RejectedLink (existing target)
    auto* robot = Object::New<Robot3D>();
    robot->SetName("Robot");
    auto* base = Object::New<Link3D>();
    base->SetName("Base");
    auto* mid = Object::New<Link3D>();
    mid->SetName("Mid");
    auto* arm = Object::New<Link3D>();
    arm->SetName("Arm");
    ASSERT_TRUE(arm->AddToGroup("inherited_arm", true));
    auto* bad_link = Object::New<Link3D>();
    bad_link->SetName("BadLink");
    ASSERT_TRUE(bad_link->AddToGroup("inherited_bad", true));
    auto* rejected_link = Object::New<Link3D>();
    rejected_link->SetName("RejectedLink");
    ASSERT_TRUE(rejected_link->AddToGroup("inherited_rejected", true));
    mid->AddChild(arm);
    mid->AddChild(bad_link);
    base->AddChild(mid);
    robot->AddChild(base);
    robot->AddChild(rejected_link);
    Ref<PackedScene> scene = PackAndDelete(robot);

    // 1. Dangling valid uncanonicalized raw_json ["zeta", "alpha", "zeta"] on old path "Base/Arm"
    //    must auto-repair to "Base/Mid/Arm" WITHOUT ValueWouldChange, canonicalizing to ["alpha", "zeta"].
    PropertyOverride valid_dangling;
    valid_dangling.target = NodePath("Base/Arm");
    valid_dangling.property = "groups";
    valid_dangling.raw_json = Json::array({"zeta", "alpha", "zeta"});
    valid_dangling.status = PropertyOverrideStatus::Unresolved;

    // 2. Dangling invalid group name raw_json ["ok", " bad"] on High-confidence path "Base/BadLink"
    //    must stay blocked (invalid value rejected, not auto-applied).
    PropertyOverride invalid_dangling;
    invalid_dangling.target = NodePath("Base/BadLink");
    invalid_dangling.property = "groups";
    invalid_dangling.raw_json = Json::array({"ok", " bad"});
    invalid_dangling.status = PropertyOverrideStatus::Unresolved;

    // 3. Rejected non-string payload [123] on existing target "RejectedLink" must stay blocked as RejectedOverride.
    PropertyOverride rejected_existing;
    rejected_existing.target = NodePath("RejectedLink");
    rejected_existing.property = "groups";
    rejected_existing.raw_json = Json::array({123});
    rejected_existing.status = PropertyOverrideStatus::Rejected;

    auto [world, inst] = InstantiateHostWithUnresolved(
            scene,
            "Robot",
            {valid_dangling, invalid_dangling, rejected_existing});

    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    Node* raw_world = world.release();
    tree->GetRoot()->AddChild(raw_world);

    Node* live_arm = inst->GetNodeOrNull(NodePath("Base/Mid/Arm"));
    Node* live_bad = inst->GetNodeOrNull(NodePath("Base/Mid/BadLink"));
    Node* live_rejected = inst->GetNodeOrNull(NodePath("RejectedLink"));
    ASSERT_NE(live_arm, nullptr);
    ASSERT_NE(live_bad, nullptr);
    ASSERT_NE(live_rejected, nullptr);
    ASSERT_TRUE(live_arm->AddToGroup("keep_runtime", false));

    const OverrideRepairPlan plan = BuildOverrideRepairPlan(inst);
    ASSERT_EQ(plan.safe_overrides.size(), 1u);
    EXPECT_EQ(plan.safe_overrides[0].source_record.target, NodePath("Base/Arm"));
    EXPECT_EQ(plan.safe_overrides[0].new_target_path, NodePath("Base/Mid/Arm"));
    EXPECT_EQ(plan.safe_overrides[0].new_property, "groups");
    EXPECT_EQ(plan.safe_overrides[0].expected_effective_value.get_value<std::vector<std::string>>(),
              (std::vector<std::string>{"alpha", "zeta"}));

    ASSERT_EQ(plan.manual_overrides.size(), 2u);
    bool saw_invalid_blocked = false;
    bool saw_rejected_blocked = false;
    for (const auto& manual : plan.manual_overrides) {
        if (manual.source_record.target == NodePath("Base/BadLink")) {
            saw_invalid_blocked = true;
            EXPECT_EQ(manual.block_reason, RepairBlockReason::NoCompatibleCandidate);
        } else if (manual.source_record.target == NodePath("RejectedLink")) {
            saw_rejected_blocked = true;
            EXPECT_EQ(manual.block_reason, RepairBlockReason::RejectedOverride);
        }
    }
    EXPECT_TRUE(saw_invalid_blocked);
    EXPECT_TRUE(saw_rejected_blocked);

    SceneCommandStack stack;
    const OverrideRepairApplyResult res = ApplySafeOverrideRepairs(inst, &stack);
    ASSERT_EQ(res.status, OverrideRepairApplyStatus::Applied);
    EXPECT_TRUE(res.changed);
    EXPECT_EQ(live_arm->GetPersistentGroups(), (std::vector<std::string>{"alpha", "zeta"}));
    EXPECT_TRUE(live_arm->IsInRuntimeGroup("keep_runtime"));
    EXPECT_EQ(tree->GetNodesInGroup("alpha"), (std::vector<Node*>{live_arm}));
    EXPECT_EQ(tree->GetNodesInGroup("zeta"), (std::vector<Node*>{live_arm}));
    EXPECT_FALSE(tree->HasGroup("inherited_arm"));
    EXPECT_EQ(live_bad->GetPersistentGroups(), (std::vector<std::string>{"inherited_bad"}));
    EXPECT_EQ(live_rejected->GetPersistentGroups(), (std::vector<std::string>{"inherited_rejected"}));
    EXPECT_TRUE(inst->HasPropertyOverride(NodePath("Base/Mid/Arm"), "groups"));

    // Undo restores inherited groups, SceneTree index, runtime group, and unresolved record.
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(live_arm->GetPersistentGroups(), (std::vector<std::string>{"inherited_arm"}));
    EXPECT_TRUE(live_arm->IsInRuntimeGroup("keep_runtime"));
    EXPECT_FALSE(tree->HasGroup("alpha"));
    EXPECT_FALSE(tree->HasGroup("zeta"));
    EXPECT_EQ(tree->GetNodesInGroup("inherited_arm"), (std::vector<Node*>{live_arm}));

    // Redo reapplies cleanly.
    ASSERT_TRUE(stack.Redo());
    EXPECT_EQ(live_arm->GetPersistentGroups(), (std::vector<std::string>{"alpha", "zeta"}));
    EXPECT_EQ(tree->GetNodesInGroup("alpha"), (std::vector<Node*>{live_arm}));
    EXPECT_TRUE(live_arm->IsInRuntimeGroup("keep_runtime"));

    tree->Finalize();
    Object::Delete(tree);
}

} // namespace gobot

GOBOT_REGISTRATION {
    using namespace gobot;
    USING_ENUM_BITWISE_OPERATORS;

    Class_<NonStoragePropertyNode3D>("NonStoragePropertyNode3D")
            .constructor()(CtorAsRawPtr)
            .property("transient_flag",
                      &NonStoragePropertyNode3D::GetTransientFlag,
                      &NonStoragePropertyNode3D::SetTransientFlag)(
                    AddMetaPropertyInfo(PropertyInfo().SetUsageFlags(PropertyUsageFlags::None)))
            .property("locked_flag",
                      &NonStoragePropertyNode3D::GetLockedFlag,
                      &NonStoragePropertyNode3D::SetLockedFlag)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                    .SetUsageFlags(PropertyUsageFlags::Storage)
                                    .SetInstanceOverridable(false)))
            .property_readonly("read_only_metric", &NonStoragePropertyNode3D::GetReadOnlyMetric);

    Class_<RepairCallbackProbeNode3D>("RepairCallbackProbeNode3D")
            .constructor()(CtorAsRawPtr);

    Class_<CyclicFingerprintTestResource>("CyclicFingerprintTestResource")
            .constructor()(CtorAsRawPtr)
            .property("peer",
                      &CyclicFingerprintTestResource::GetPeer,
                      &CyclicFingerprintTestResource::SetPeer)
            .property("tag",
                      &CyclicFingerprintTestResource::GetTag,
                      &CyclicFingerprintTestResource::SetTag);

    Class_<CyclicFingerprintHolderNode3D>("CyclicFingerprintHolderNode3D")
            .constructor()(CtorAsRawPtr)
            .property("payload",
                      &CyclicFingerprintHolderNode3D::GetPayload,
                      &CyclicFingerprintHolderNode3D::SetPayload);

    Type::register_wrapper_converter_for_base_classes<Ref<CyclicFingerprintTestResource>, Ref<Resource>>();
}
