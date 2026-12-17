/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "editor_test_helpers.hpp"

namespace {

gobot::Ref<gobot::PackedScene> PackNodeForRepairEditorTest(gobot::Node* root) {
    auto packed = gobot::MakeRef<gobot::PackedScene>();
    EXPECT_TRUE(packed->Pack(root));
    gobot::Object::Delete(root);
    return packed;
}

gobot::Node* BuildRepairTestRobotInstance(
        gobot::Node* parent_root,
        const gobot::Ref<gobot::PackedScene>& robot_scene,
        const std::vector<gobot::PropertyOverride>& overrides,
        const std::vector<std::tuple<std::string, std::string, gobot::Ref<gobot::PackedScene>>>& local_mounts) {
    using namespace gobot;
    Ref<PackedScene> world_packed = MakeRef<PackedScene>();
    Ref<SceneState> state = world_packed->GetState();

    SceneState::NodeData world_data;
    world_data.type = "Node3D";
    world_data.name = "TempWorld";
    world_data.parent = -1;
    const int world_idx = state->AddNode(world_data);

    SceneState::NodeData inst_data;
    inst_data.type = robot_scene->GetState()->GetNodeData(0)->type;
    inst_data.name = "Robot";
    inst_data.parent = world_idx;
    inst_data.instance = robot_scene;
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

    Node* temp_world = world_packed->Instantiate();
    EXPECT_NE(temp_world, nullptr);
    Node* robot = temp_world != nullptr ? temp_world->GetNodeOrNull(NodePath("Robot")) : nullptr;
    EXPECT_NE(robot, nullptr);
    if (robot != nullptr) {
        temp_world->RemoveChild(robot);
        parent_root->AddChild(robot);
    }
    if (temp_world != nullptr) {
        Object::Delete(temp_world);
    }
    return robot;
}

gobot::Ref<gobot::PackedScene> BuildP233RobotAsset() {
    using namespace gobot;
    auto* robot = Object::New<Robot3D>();
    robot->SetName("Robot");

    auto* arm = Object::New<Link3D>();
    arm->SetName("Arm");
    auto* mid = Object::New<Link3D>();
    mid->SetName("Mid");

    auto* wrist = Object::New<Joint3D>();
    wrist->SetName("Wrist");
    wrist->SetJointType(JointType::Revolute);
    wrist->SetLowerLimit(-1.0);
    wrist->SetUpperLimit(1.0);
    wrist->SetDriveStiffness(10.0);

    auto* elbow = Object::New<Joint3D>();
    elbow->SetName("Elbow");
    elbow->SetJointType(JointType::Revolute);
    elbow->SetLowerLimit(-1.0);
    elbow->SetUpperLimit(1.0);
    elbow->SetJointPosition(0.0);

    mid->AddChild(wrist);
    mid->AddChild(elbow);
    arm->AddChild(mid);
    robot->AddChild(arm);

    auto* right_arm = Object::New<Link3D>();
    right_arm->SetName("RightArm");
    auto* gripper = Object::New<Node3D>();
    gripper->SetName("Gripper");
    gripper->SetPosition(Vector3(0.0, 0.0, 0.0));
    right_arm->AddChild(gripper);
    robot->AddChild(right_arm);

    return PackNodeForRepairEditorTest(robot);
}

void PrepareHeadlessImGuiFont() {
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1024.0f, 768.0f);
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);
}

void RenderInspectorFrame(gobot::EditorInspector* inspector, const char* window_name) {
    ImGui::NewFrame();
    ImGui::Begin(window_name);
    inspector->OnImGui();
    ImGui::End();
    ImGui::EndFrame();
}

} // namespace

TEST(TestEditorInteractions, p23_3_inspector_candidate_ranking_value_change_preview_and_batch_undo_redo) {
    using namespace gobot;

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    auto* context = editor->GetEngineContext();
    Node* edited_root = editor->GetEditedSceneRoot();

    Ref<PackedScene> robot_scene = BuildP233RobotAsset();

    // Safe High-confidence override: Arm/Wrist -> Arm/Mid/Wrist (drive_stiffness = 80).
    PropertyOverride safe_ov;
    safe_ov.target = NodePath("Arm/Wrist");
    safe_ov.property = "drive_stiffness";
    safe_ov.value = Variant(static_cast<RealType>(80.0));

    // ValueWouldChange override: Arm/Elbow -> Arm/Mid/Elbow (joint_position = 2.5 clamps to 1.0).
    PropertyOverride clamped_ov;
    clamped_ov.target = NodePath("Arm/Elbow");
    clamped_ov.property = "joint_position";
    clamped_ov.value = Variant(static_cast<RealType>(2.5));

    // Medium-confidence UniqueLeafName override: LeftArm/Gripper -> RightArm/Gripper (manual only).
    PropertyOverride medium_ov;
    medium_ov.target = NodePath("LeftArm/Gripper");
    medium_ov.property = "position";
    medium_ov.value = Variant(Vector3(1.0, 2.0, 3.0));

    // Safe High-confidence attachment: Arm/Wrist -> Arm/Mid/Wrist (WristCam, fov_y = 75).
    auto* cam75 = Object::New<Camera3D>();
    cam75->SetName("WristCam");
    cam75->SetFovy(75.0);
    Ref<PackedScene> cam_scene = PackNodeForRepairEditorTest(cam75);

    Node* robot = BuildRepairTestRobotInstance(
            edited_root,
            robot_scene,
            {safe_ov, clamped_ov, medium_ov},
            {{"Arm/Wrist", "WristCam", cam_scene}});
    ASSERT_NE(robot, nullptr);

    // 1. CollectRebindCandidates delegates to Scene layer with confidence ranking & value-change previews.
    {
        PropertyOverride rec;
        ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("Arm/Wrist"), "drive_stiffness", &rec));
        const auto cands = EditorInspector::CollectRebindCandidates(robot, rec, false);
        ASSERT_FALSE(cands.empty());
        EXPECT_EQ(static_cast<std::string>(cands[0].target), "Arm/Mid/Wrist");
        EXPECT_EQ(cands[0].confidence, RepairMatchConfidence::High);
        EXPECT_EQ(cands[0].match_reason, RepairMatchReason::UniqueAncestorPreservingPath);
        EXPECT_FALSE(cands[0].value_would_change);
    }
    {
        PropertyOverride rec;
        ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("Arm/Elbow"), "joint_position", &rec));
        const auto cands = EditorInspector::CollectRebindCandidates(robot, rec, false);
        ASSERT_FALSE(cands.empty());
        EXPECT_EQ(static_cast<std::string>(cands[0].target), "Arm/Mid/Elbow");
        EXPECT_EQ(cands[0].confidence, RepairMatchConfidence::High);
        EXPECT_TRUE(cands[0].value_would_change);
        EXPECT_NE(cands[0].original_value_preview, cands[0].expected_effective_value_preview);
        EXPECT_NE(cands[0].original_value_preview.find("2.5"), std::string::npos);
        EXPECT_NE(cands[0].expected_effective_value_preview.find("1"), std::string::npos);
    }
    {
        PropertyOverride rec;
        ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("LeftArm/Gripper"), "position", &rec));
        const auto cands = EditorInspector::CollectRebindCandidates(robot, rec, false);
        ASSERT_FALSE(cands.empty());
        EXPECT_EQ(static_cast<std::string>(cands[0].target), "RightArm/Gripper");
        EXPECT_EQ(cands[0].confidence, RepairMatchConfidence::Medium);
        EXPECT_EQ(cands[0].match_reason, RepairMatchReason::UniqueLeafName);
    }

    // 2. CollectReattachParentCandidates ranks High-confidence Arm/Mid/Wrist first.
    ASSERT_EQ(robot->GetUnresolvedInstanceAttachments().size(), 1u);
    {
        const auto cands = EditorInspector::CollectReattachParentCandidates(
                robot, robot->GetUnresolvedInstanceAttachments()[0]);
        ASSERT_FALSE(cands.empty());
        EXPECT_EQ(static_cast<std::string>(cands[0].parent_subpath), "Arm/Mid/Wrist");
        EXPECT_EQ(cands[0].confidence, RepairMatchConfidence::High);
        EXPECT_EQ(cands[0].match_reason, RepairMatchReason::UniqueAncestorPreservingPath);
        EXPECT_FALSE(cands[0].has_name_conflict);
    }

    // 3. BuildOverrideRepairPlan partitions safe vs manual (ValueWouldChange & Medium stay manual).
    const OverrideRepairPlan plan = EditorInspector::BuildOverrideRepairPlan(robot);
    ASSERT_TRUE(plan.valid);
    EXPECT_EQ(plan.safe_overrides.size(), 1u);
    EXPECT_EQ(plan.safe_attachments.size(), 1u);
    EXPECT_EQ(plan.manual_overrides.size(), 2u);
    EXPECT_EQ(plan.manual_attachments.size(), 0u);

    // 4. ApplySafeRepairPlan executes in a single undoable command and preserves manual warnings.
    context->MarkSceneClean();
    const OverrideRepairApplyResult apply_res = EditorInspector::ApplySafeRepairPlan(robot, context);
    EXPECT_EQ(apply_res.status, OverrideRepairApplyStatus::Applied);
    EXPECT_EQ(apply_res.applied_overrides, 1u);
    EXPECT_EQ(apply_res.applied_attachments, 1u);
    EXPECT_EQ(apply_res.remaining_overrides, 2u);
    EXPECT_EQ(apply_res.remaining_attachments, 0u);
    EXPECT_TRUE(apply_res.changed);
    EXPECT_TRUE(context->IsSceneDirty());

    auto* live_wrist = Object::PointerCastTo<Joint3D>(robot->GetNodeOrNull(NodePath("Arm/Mid/Wrist")));
    auto* live_elbow = Object::PointerCastTo<Joint3D>(robot->GetNodeOrNull(NodePath("Arm/Mid/Elbow")));
    auto* live_cam = Object::PointerCastTo<Camera3D>(
            robot->GetNodeOrNull(NodePath("Arm/Mid/Wrist/WristCam")));
    ASSERT_NE(live_wrist, nullptr);
    ASSERT_NE(live_elbow, nullptr);
    ASSERT_NE(live_cam, nullptr);
    const ObjectID cam_id = live_cam->GetInstanceId();
    EXPECT_NEAR(live_wrist->GetDriveStiffness(), 80.0, 1e-6);
    EXPECT_NEAR(live_elbow->GetJointPosition(), 0.0, 1e-6); // Clamped item untouched!
    EXPECT_NEAR(live_cam->GetFovy(), 75.0, 1e-6);

    // 5. Re-applying when 0 safe actions remain returns NothingToApply without dirtying clean stack.
    context->MarkSceneClean();
    const std::size_t version_before_noop = context->GetSceneCommandVersion();
    const OverrideRepairApplyResult noop_res = EditorInspector::ApplySafeRepairPlan(robot, context);
    EXPECT_EQ(noop_res.status, OverrideRepairApplyStatus::NothingToApply);
    EXPECT_FALSE(noop_res.changed);
    EXPECT_FALSE(context->IsSceneDirty());
    EXPECT_EQ(context->GetSceneCommandVersion(), version_before_noop);

    // 6. Single Undo reverts both safe override and safe attachment; single Redo restores exact ObjectID.
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_NEAR(live_wrist->GetDriveStiffness(), 10.0, 1e-6);
    EXPECT_EQ(robot->GetNodeOrNull(NodePath("Arm/Mid/Wrist/WristCam")), nullptr);
    EXPECT_EQ(robot->GetUnresolvedInstanceAttachments().size(), 1u);
    EXPECT_EQ(EditorInspector::CollectOverrideWarnings(robot, edited_root).size(), 3u);

    ASSERT_TRUE(context->RedoSceneCommand());
    EXPECT_NEAR(live_wrist->GetDriveStiffness(), 80.0, 1e-6);
    Node* redone_cam = robot->GetNodeOrNull(NodePath("Arm/Mid/Wrist/WristCam"));
    ASSERT_NE(redone_cam, nullptr);
    EXPECT_EQ(redone_cam->GetInstanceId(), cam_id);
    EXPECT_EQ(robot->GetUnresolvedInstanceAttachments().size(), 0u);

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, p23_3_inspector_display_cache_invalidation_and_modal_stale_plan_refresh) {
    using namespace gobot;

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    auto* context = editor->GetEngineContext();
    Node* edited_root = editor->GetEditedSceneRoot();

    Ref<PackedScene> robot_scene = BuildP233RobotAsset();

    PropertyOverride safe_ov;
    safe_ov.target = NodePath("Arm/Wrist");
    safe_ov.property = "drive_stiffness";
    safe_ov.value = Variant(static_cast<RealType>(80.0));

    auto* cam75 = Object::New<Camera3D>();
    cam75->SetName("WristCam");
    cam75->SetFovy(75.0);
    Ref<PackedScene> cam_scene = PackNodeForRepairEditorTest(cam75);

    Node* robot = BuildRepairTestRobotInstance(
            edited_root,
            robot_scene,
            {safe_ov},
            {{"Arm/Wrist", "WristCam", cam_scene}});
    ASSERT_NE(robot, nullptr);

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);
    Variant robot_var(robot);
    auto* inspector = Object::New<EditorInspector>(robot_var);
    PrepareHeadlessImGuiFont();

    // 1. Display cache builds ONCE across multiple unchanged ImGui frames (no per-frame fingerprinting).
    for (int frame = 0; frame < 5; ++frame) {
        RenderInspectorFrame(inspector, "P233CacheTest");
    }
    EXPECT_EQ(inspector->GetRepairPlanDisplayCacheRebuildCount(), 1u);

    // 2. Scene command version change invalidates display cache exactly once.
    ASSERT_TRUE(context->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            robot->GetInstanceId(), "semantic_label", Variant(std::string("arm_unit")))));
    for (int frame = 0; frame < 3; ++frame) {
        RenderInspectorFrame(inspector, "P233CacheTest");
    }
    EXPECT_EQ(inspector->GetRepairPlanDisplayCacheRebuildCount(), 2u);

    // 3. Opening confirmation modal force-rebuilds a fresh preview plan.
    inspector->OpenApplySafeRepairsModal(robot, editor->GetSceneChangeVersion());
    EXPECT_TRUE(inspector->IsApplySafeRepairsModalOpen());
    EXPECT_TRUE(inspector->GetModalStaleNotice().empty());
    EXPECT_EQ(inspector->GetModalRepairPlan().safe_overrides.size(), 1u);
    EXPECT_EQ(inspector->GetModalRepairPlan().safe_attachments.size(), 1u);
    EXPECT_EQ(inspector->GetRepairPlanDisplayCacheRebuildCount(), 3u);

    // 4. Mutate attachment PackedScene in place BEFORE confirming modal -> Confirm returns StalePlan,
    //    refreshes modal plan, sets stale notice, keeps modal open, and does NOT mutate scene.
    ASSERT_EQ(robot->GetUnresolvedInstanceAttachments().size(), 1u);
    Ref<PackedScene> live_sub_ref = robot->GetUnresolvedInstanceAttachments()[0].subtree;
    ASSERT_TRUE(live_sub_ref.IsValid());
    {
        auto* cam90 = Object::New<Camera3D>();
        cam90->SetName("WristCam");
        cam90->SetFovy(90.0);
        ASSERT_TRUE(live_sub_ref->Pack(cam90));
        Object::Delete(cam90);
    }

    context->MarkSceneClean();
    const OverrideRepairApplyResult stale_res = inspector->ConfirmApplySafeRepairsModal(
            robot, context, editor->GetSceneChangeVersion());
    EXPECT_EQ(stale_res.status, OverrideRepairApplyStatus::StalePlan);
    EXPECT_FALSE(stale_res.changed);
    EXPECT_FALSE(context->IsSceneDirty());
    EXPECT_TRUE(inspector->IsApplySafeRepairsModalOpen());
    EXPECT_FALSE(inspector->GetModalStaleNotice().empty());
    EXPECT_EQ(robot->GetNodeOrNull(NodePath("Arm/Mid/Wrist/WristCam")), nullptr);
    EXPECT_EQ(inspector->GetRepairPlanDisplayCacheRebuildCount(), 4u);

    // Render frame while modal + stale notice are active.
    RenderInspectorFrame(inspector, "P233CacheTest");

    // 5. Confirming again applies the refreshed plan cleanly (mounting the 90 deg camera) and closes modal.
    const OverrideRepairApplyResult confirmed_res = inspector->ConfirmApplySafeRepairsModal(
            robot, context, editor->GetSceneChangeVersion());
    EXPECT_EQ(confirmed_res.status, OverrideRepairApplyStatus::Applied);
    EXPECT_TRUE(confirmed_res.changed);
    EXPECT_FALSE(inspector->IsApplySafeRepairsModalOpen());
    EXPECT_TRUE(inspector->GetModalStaleNotice().empty());

    auto* mounted_cam = Object::PointerCastTo<Camera3D>(
            robot->GetNodeOrNull(NodePath("Arm/Mid/Wrist/WristCam")));
    ASSERT_NE(mounted_cam, nullptr);
    EXPECT_NEAR(mounted_cam->GetFovy(), 90.0, 1e-6);

    // 6. Inline single-row Apply Suggestion also re-verifies freshness on click:
    //    if an out-of-band edit makes a cached safe override stale/value-changing, inline apply
    //    rejects cleanly and invalidates display cache without silently clamping.
    {
        PropertyOverride ov_pos;
        ov_pos.target = NodePath("Arm/Elbow");
        ov_pos.property = "joint_position";
        ov_pos.value = Variant(static_cast<RealType>(0.8));

        Node* robot2 = BuildRepairTestRobotInstance(edited_root, robot_scene, {ov_pos}, {});
        ASSERT_NE(robot2, nullptr);
        const OverrideRepairPlan cached_plan =
                inspector->EnsureRepairPlanDisplayCache(robot2, editor->GetSceneChangeVersion(), 1u);
        ASSERT_EQ(cached_plan.safe_overrides.size(), 1u);

        // Out-of-band tightening of Elbow.upper_limit turns 0.8 into ValueWouldChange (0.8 -> 0.5).
        auto* elbow2 = Object::PointerCastTo<Joint3D>(robot2->GetNodeOrNull(NodePath("Arm/Mid/Elbow")));
        ASSERT_NE(elbow2, nullptr);
        elbow2->SetUpperLimit(0.5);

        EXPECT_FALSE(inspector->ApplyInlineSafeOverrideSuggestion(
                robot2,
                NodePath("Arm/Elbow"),
                "joint_position",
                NodePath("Arm/Mid/Elbow"),
                "joint_position",
                context));
        EXPECT_NEAR(elbow2->GetJointPosition(), 0.0, 1e-6);
    }

    Object::Delete(inspector);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, p23_3_inspector_play_mode_blocks_batch_repair_and_headless_imgui_renders_badges) {
    using namespace gobot;

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    auto* context = editor->GetEngineContext();
    Node* edited_root = editor->GetEditedSceneRoot();

    Ref<PackedScene> robot_scene = BuildP233RobotAsset();

    PropertyOverride safe_ov;
    safe_ov.target = NodePath("Arm/Wrist");
    safe_ov.property = "drive_stiffness";
    safe_ov.value = Variant(static_cast<RealType>(80.0));

    PropertyOverride clamped_ov;
    clamped_ov.target = NodePath("Arm/Elbow");
    clamped_ov.property = "joint_position";
    clamped_ov.value = Variant(static_cast<RealType>(2.5));

    PropertyOverride medium_ov;
    medium_ov.target = NodePath("LeftArm/Gripper");
    medium_ov.property = "position";
    medium_ov.value = Variant(Vector3(1.0, 2.0, 3.0));

    auto* cam75 = Object::New<Camera3D>();
    cam75->SetName("WristCam");
    cam75->SetFovy(75.0);
    Ref<PackedScene> cam_scene = PackNodeForRepairEditorTest(cam75);

    Node* robot = BuildRepairTestRobotInstance(
            edited_root,
            robot_scene,
            {safe_ov, clamped_ov, medium_ov},
            {{"Arm/Wrist", "WristCam", cam_scene}});
    ASSERT_NE(robot, nullptr);

    auto* edited_parent = edited_root->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);
    Variant robot_var(robot);
    auto* inspector = Object::New<EditorInspector>(robot_var);
    PrepareHeadlessImGuiFont();

    // 1. Render headless ImGui with High/Medium badges, ValueWouldChange notice, and open modal.
    RenderInspectorFrame(inspector, "P233BadgesRender");
    inspector->OpenApplySafeRepairsModal(robot, editor->GetSceneChangeVersion());
    RenderInspectorFrame(inspector, "P233BadgesRender");

    // 2. Enter Play Mode: both ApplySafeRepairPlan and ApplyPreparedOverrideRepairPlan must reject
    //    without mutating the edited scene or dirtying the command stack.
    ASSERT_TRUE(editor->StartScenePlaySession());
    ASSERT_TRUE(editor->IsScenePlaySessionRunning());
    ASSERT_TRUE(context->IsScenePlayActive());
    context->MarkSceneClean();

    const OverrideRepairPlan prepared = EditorInspector::BuildOverrideRepairPlan(robot);
    ASSERT_TRUE(prepared.HasSafeActions());

    const OverrideRepairApplyResult play_res_1 = EditorInspector::ApplySafeRepairPlan(robot, context);
    EXPECT_EQ(play_res_1.status, OverrideRepairApplyStatus::FailedRolledBack);
    EXPECT_FALSE(play_res_1.changed);
    EXPECT_NE(play_res_1.error.find("Play Mode"), std::string::npos);

    const OverrideRepairApplyResult play_res_2 =
            EditorInspector::ApplyPreparedOverrideRepairPlan(robot, prepared, context);
    EXPECT_EQ(play_res_2.status, OverrideRepairApplyStatus::FailedRolledBack);
    EXPECT_FALSE(play_res_2.changed);
    EXPECT_FALSE(context->IsSceneDirty());
    EXPECT_EQ(robot->GetNodeOrNull(NodePath("Arm/Mid/Wrist/WristCam")), nullptr);
    EXPECT_EQ(robot->GetUnresolvedInstanceAttachments().size(), 1u);

    // Rendering inspector during Play Mode succeeds cleanly with mutation controls disabled.
    RenderInspectorFrame(inspector, "P233PlayModeRender");

    editor->StopScenePlaySession();
    ASSERT_FALSE(editor->IsScenePlaySessionRunning());

    // After stopping Play Mode, ApplySafeRepairPlan succeeds cleanly.
    const OverrideRepairApplyResult post_play_res = EditorInspector::ApplySafeRepairPlan(robot, context);
    EXPECT_EQ(post_play_res.status, OverrideRepairApplyStatus::Applied);
    EXPECT_TRUE(post_play_res.changed);
    EXPECT_NE(robot->GetNodeOrNull(NodePath("Arm/Mid/Wrist/WristCam")), nullptr);

    Object::Delete(inspector);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}
