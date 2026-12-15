/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "editor_test_helpers.hpp"

using gobot::test_editor::ContainsName;
using gobot::test_editor::FindInspectorPropertyEditor;

TEST(TestEditorInteractions, p14c_multi_object_inspector_partial_readonly_undo_revert_reset_and_play_rollback) {
    using namespace gobot;

    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    ResourceSaver::AddResourceFormatSaver(scene_saver, true);

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_p14c_multi_object_inspector_test";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    auto* context = editor->GetEngineContext();
    Node* world = editor->GetEditedSceneRoot();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(world, nullptr);

    // Save a reusable robot source scene with a joint at default stiffness=0, position=(2,0,0).
    Ref<PackedScene> robot_asset;
    {
        auto* src_robot = Object::New<Robot3D>();
        src_robot->SetName("RobotAsset");
        auto* src_joint = Object::New<Joint3D>();
        src_joint->SetName("Hip");
        src_joint->SetPosition(Vector3(2.0, 0.0, 0.0));
        src_joint->SetDriveStiffness(static_cast<RealType>(50.0));
        src_robot->AddChild(src_joint);

        robot_asset = MakeRef<PackedScene>();
        ASSERT_TRUE(robot_asset->Pack(src_robot));
        ASSERT_TRUE(ResourceSaver::Save(robot_asset, "res://robot_p14c.jscn"));
        robot_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://robot_p14c.jscn", "", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(robot_asset.IsValid());
        Object::Delete(src_robot);
    }

    // Build 3 joints: plain, scene-instance, and Motion-locked (position read-only).
    auto* plain_joint = Object::New<Joint3D>();
    plain_joint->SetName("PlainJoint");
    plain_joint->SetPosition(Vector3(1.0, 0.0, 0.0));
    plain_joint->SetDriveStiffness(static_cast<RealType>(10.0));
    world->AddChild(plain_joint);

    Node* inst_robot = robot_asset->Instantiate();
    ASSERT_NE(inst_robot, nullptr);
    inst_robot->SetName("InstRobotA");
    inst_robot->SetSceneInstance(robot_asset);
    world->AddChild(inst_robot);
    auto* inst_joint = Object::PointerCastTo<Joint3D>(inst_robot->GetNodeOrNull(NodePath("Hip")));
    ASSERT_NE(inst_joint, nullptr);

    auto* locked_robot = Object::New<Robot3D>();
    locked_robot->SetName("LockedRobot");
    auto* locked_joint = Object::New<Joint3D>();
    locked_joint->SetName("LockedJoint");
    locked_joint->SetPosition(Vector3(3.0, 0.0, 0.0));
    locked_joint->SetDriveStiffness(static_cast<RealType>(20.0));
    locked_robot->AddChild(locked_joint);
    world->AddChild(locked_robot);
    locked_robot->SetMode(RobotMode::Motion);
    locked_joint->SetJointPosition(static_cast<RealType>(0.5));
    ASSERT_FALSE(locked_joint->CanEditProperty("position"));

    // 1. Homogeneous multi-target inspector: partial read-only summary + atomic batch write + 1-step Undo.
    auto* inspector = Object::New<EditorInspector>(std::vector<Variant>{
            Variant(plain_joint), Variant(inst_joint), Variant(locked_joint)});
    tree->GetRoot()->AddChild(inspector);
    ASSERT_TRUE(inspector->IsMultiTarget());
    EXPECT_EQ(inspector->GetTargetCount(), 3u);

    auto* pos_editor = FindInspectorPropertyEditor(inspector, "position");
    ASSERT_NE(pos_editor, nullptr);
    PropertyDataModel* pos_model = pos_editor->GetPropertyDataModel();
    ASSERT_NE(pos_model, nullptr);
    EXPECT_TRUE(pos_model->HasMixedValues());
    const PropertyProvenanceInfo pos_prov = pos_model->GetProvenanceInfo();
    EXPECT_EQ(pos_prov.writable_target_count, 2u);
    EXPECT_EQ(pos_prov.readonly_target_count, 1u);
    EXPECT_EQ(pos_prov.multi_edit_summary, "Will modify 2/3 nodes (1 read-only)");

    ASSERT_TRUE(pos_model->SetValue(Variant(Vector3(5.0, 6.0, 7.0)), false, 0));
    EXPECT_TRUE(plain_joint->GetPosition().isApprox(Vector3(5.0, 6.0, 7.0), 1.0e-5));
    EXPECT_TRUE(inst_joint->GetPosition().isApprox(Vector3(5.0, 6.0, 7.0), 1.0e-5));
    EXPECT_TRUE(inst_robot->HasPropertyOverride(NodePath("Hip"), "position"));
    EXPECT_TRUE(locked_joint->GetPosition().isApprox(Vector3(3.0, 0.0, 0.0), 1.0e-5));

    // Single Undo restores both writable targets and clears the instance override.
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_FALSE(context->CanUndoSceneCommand());
    EXPECT_TRUE(plain_joint->GetPosition().isApprox(Vector3(1.0, 0.0, 0.0), 1.0e-5));
    EXPECT_TRUE(inst_joint->GetPosition().isApprox(Vector3(2.0, 0.0, 0.0), 1.0e-5));
    EXPECT_FALSE(inst_robot->HasPropertyOverride(NodePath("Hip"), "position"));

    ASSERT_TRUE(context->RedoSceneCommand());
    EXPECT_TRUE(plain_joint->GetPosition().isApprox(Vector3(5.0, 6.0, 7.0), 1.0e-5));
    EXPECT_TRUE(inst_joint->GetPosition().isApprox(Vector3(5.0, 6.0, 7.0), 1.0e-5));

    // 2. RevertToSource and ResetToDefault skip already-default scene-instance targets (no spurious override).
    auto* inst_robot_default = robot_asset->Instantiate();
    ASSERT_NE(inst_robot_default, nullptr);
    inst_robot_default->SetName("InstRobotDefault");
    inst_robot_default->SetSceneInstance(robot_asset);
    world->AddChild(inst_robot_default);
    auto* inst_joint_default = Object::PointerCastTo<Joint3D>(inst_robot_default->GetNodeOrNull(NodePath("Hip")));
    ASSERT_NE(inst_joint_default, nullptr);
    plain_joint->SetDriveDamping(static_cast<RealType>(12.0));
    ASSERT_TRUE(inst_robot->SetPropertyOverride(NodePath("Hip"), "drive_stiffness", Variant(static_cast<RealType>(88.0))));

    auto* insp_reset = Object::New<EditorInspector>(std::vector<Variant>{
            Variant(plain_joint), Variant(inst_joint), Variant(inst_joint_default)});
    tree->GetRoot()->AddChild(insp_reset);

    auto* stiff_editor = FindInspectorPropertyEditor(insp_reset, "drive_stiffness");
    ASSERT_NE(stiff_editor, nullptr);
    ASSERT_TRUE(stiff_editor->GetPropertyDataModel()->RevertToSource());
    EXPECT_FALSE(inst_robot->HasPropertyOverride(NodePath("Hip"), "drive_stiffness"));
    EXPECT_NEAR(inst_joint->GetDriveStiffness(), 50.0, 1.0e-5);
    EXPECT_NEAR(plain_joint->GetDriveStiffness(), 10.0, 1.0e-5);

    auto* damp_editor = FindInspectorPropertyEditor(insp_reset, "drive_damping");
    ASSERT_NE(damp_editor, nullptr);
    ASSERT_TRUE(damp_editor->GetPropertyDataModel()->ResetToDefault());
    EXPECT_NEAR(plain_joint->GetDriveDamping(), 0.0, 1.0e-5);
    EXPECT_FALSE(inst_robot_default->HasPropertyOverride(NodePath("Hip"), "drive_damping"));

    tree->GetRoot()->RemoveChild(insp_reset);
    Object::Delete(insp_reset);
    tree->GetRoot()->RemoveChild(inspector);
    Object::Delete(inspector);

    // 3. Play Mode direct-write atomic rollback (including dependent properties AND silent-reject void setter).
    auto* coupled_a = Object::New<P14CSilentRejectCoupledNode>();
    coupled_a->SetName("CoupledA");
    coupled_a->SetOuterValue(static_cast<RealType>(40.0));
    coupled_a->SetInnerValue(static_cast<RealType>(25.0));
    coupled_a->SetRejectBelowTwenty(false);
    world->AddChild(coupled_a);

    auto* coupled_b = Object::New<P14CSilentRejectCoupledNode>();
    coupled_b->SetName("CoupledB");
    coupled_b->SetOuterValue(static_cast<RealType>(45.0));
    coupled_b->SetInnerValue(static_cast<RealType>(30.0));
    coupled_b->SetRejectBelowTwenty(true);
    world->AddChild(coupled_b);

    auto* spot_a = Object::New<SpotLight3D>();
    spot_a->SetName("PlaySpotA");
    spot_a->SetOuterAngle(static_cast<RealType>(40.0));
    spot_a->SetInnerAngle(static_cast<RealType>(25.0));
    world->AddChild(spot_a);

    auto* spot_b = Object::New<SpotLight3D>();
    spot_b->SetName("PlaySpotB");
    spot_b->SetOuterAngle(static_cast<RealType>(35.0));
    spot_b->SetInnerAngle(static_cast<RealType>(20.0));
    world->AddChild(spot_b);

    auto* edited_parent = world->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);
    context->MarkSceneClean();

    ASSERT_TRUE(editor->StartScenePlaySession());
    Node* runtime_root = editor->GetActiveSceneRoot();
    ASSERT_NE(runtime_root, nullptr);
    auto* rt_a = Object::PointerCastTo<P14CSilentRejectCoupledNode>(runtime_root->GetNodeOrNull(NodePath("CoupledA")));
    auto* rt_b = Object::PointerCastTo<P14CSilentRejectCoupledNode>(runtime_root->GetNodeOrNull(NodePath("CoupledB")));
    auto* rt_spot_a = Object::PointerCastTo<SpotLight3D>(runtime_root->GetNodeOrNull(NodePath("PlaySpotA")));
    auto* rt_spot_b = Object::PointerCastTo<SpotLight3D>(runtime_root->GetNodeOrNull(NodePath("PlaySpotB")));
    ASSERT_NE(rt_a, nullptr);
    ASSERT_NE(rt_b, nullptr);
    ASSERT_NE(rt_spot_a, nullptr);
    ASSERT_NE(rt_spot_b, nullptr);
    ASSERT_TRUE(editor->IsRuntimeNode(rt_a));
    ASSERT_TRUE(editor->IsRuntimeNode(rt_b));

    // Silent-reject setter on rt_b fails mid-batch -> rt_a must roll back BOTH outer_value and dependent inner_value!
    Variant rt_va(rt_a);
    Variant rt_vb(rt_b);
    VariantCache rt_ca(rt_va);
    VariantCache rt_cb(rt_vb);
    PropertyDataModel rt_coupled_model(
            {&rt_ca, &rt_cb},
            rt_a->GetType().get_property("outer_value"));
    EXPECT_FALSE(rt_coupled_model.SetValue(Variant(static_cast<RealType>(10.0)), false, 0));
    EXPECT_NEAR(rt_a->GetOuterValue(), 40.0, 1.0e-5);
    EXPECT_NEAR(rt_a->GetInnerValue(), 25.0, 1.0e-5);
    EXPECT_NEAR(rt_b->GetOuterValue(), 45.0, 1.0e-5);
    EXPECT_NEAR(rt_b->GetInnerValue(), 30.0, 1.0e-5);
    EXPECT_FALSE(editor->IsSceneDirty());

    // Valid write on Play runtime targets succeeds without dirtying edited scene.
    ASSERT_TRUE(rt_coupled_model.SetValue(Variant(static_cast<RealType>(22.0)), false, 0));
    EXPECT_NEAR(rt_a->GetOuterValue(), 22.0, 1.0e-5);
    EXPECT_NEAR(rt_a->GetInnerValue(), 22.0, 1.0e-5);
    EXPECT_NEAR(rt_b->GetOuterValue(), 22.0, 1.0e-5);
    EXPECT_NEAR(rt_b->GetInnerValue(), 22.0, 1.0e-5);
    EXPECT_FALSE(editor->IsSceneDirty());

    // Runtime SpotLight3D batch where second target gets NaN rejects atomically without modifying first light.
    Variant rt_sa_v(rt_spot_a);
    Variant rt_sb_v(rt_spot_b);
    VariantCache rt_sa_c(rt_sa_v);
    VariantCache rt_sb_c(rt_sb_v);
    PropertyDataModel rt_spot_model(
            {&rt_sa_c, &rt_sb_c},
            rt_spot_a->GetType().get_property("outer_angle"));
    EXPECT_FALSE(rt_spot_model.ApplyPerTargetValues(
            [](std::size_t idx, Variant* out_val) -> PropertyTargetApplyDecision {
                *out_val = idx == 0
                        ? Variant(static_cast<RealType>(10.0))
                        : Variant(std::numeric_limits<RealType>::quiet_NaN());
                return PropertyTargetApplyDecision::Write;
            },
            "PlaySpotInvalidBatch",
            false,
            0));
    EXPECT_NEAR(rt_spot_a->GetOuterAngle(), 40.0, 1.0e-5);
    EXPECT_NEAR(rt_spot_a->GetInnerAngle(), 25.0, 1.0e-5);

    editor->StopScenePlaySession();
    EXPECT_NEAR(coupled_a->GetOuterValue(), 40.0, 1.0e-5);
    EXPECT_NEAR(coupled_a->GetInnerValue(), 25.0, 1.0e-5);

    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
    ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    std::filesystem::remove_all(project_dir);
}

TEST(TestEditorInteractions, p14c_heterogeneous_selection_vector_axis_unit_conflict_and_make_unique) {
    using namespace gobot;

    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    ResourceSaver::AddResourceFormatSaver(scene_saver, true);

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_p14c_heterogeneous_selection_test";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    auto* context = editor->GetEngineContext();
    Node* world = editor->GetEditedSceneRoot();

    // 1. Heterogeneous selection: Joint3D + MeshInstance3D -> common Node3D + Node sections only.
    auto* joint_rev = Object::New<Joint3D>();
    joint_rev->SetName("JointRev");
    joint_rev->SetJointType(JointType::Revolute);
    joint_rev->SetPosition(Vector3(1.0, 2.0, 3.0));
    world->AddChild(joint_rev);

    auto shared_mat = MakeRef<PBRMaterial3D>();
    shared_mat->SetRoughness(static_cast<RealType>(0.4));

    auto* mesh_a = Object::New<MeshInstance3D>();
    mesh_a->SetName("MeshA");
    mesh_a->SetMesh(MakeRef<BoxMesh>());
    mesh_a->SetMaterial(shared_mat);
    mesh_a->SetPosition(Vector3(10.0, 20.0, 30.0));
    world->AddChild(mesh_a);

    {
        auto* hetero_insp = Object::New<EditorInspector>(std::vector<Variant>{
                Variant(joint_rev), Variant(mesh_a)});
        tree->GetRoot()->AddChild(hetero_insp);

        const auto sections = hetero_insp->GetVisibleSectionNames();
        const auto props = hetero_insp->GetVisiblePropertyNames();
        EXPECT_TRUE(ContainsName(sections, "Node3D"));
        EXPECT_TRUE(ContainsName(sections, "Node"));
        EXPECT_FALSE(ContainsName(sections, "Joint3D"));
        EXPECT_FALSE(ContainsName(sections, "MeshInstance3D"));
        EXPECT_TRUE(ContainsName(props, "position"));
        EXPECT_FALSE(ContainsName(props, "joint_position"));
        EXPECT_FALSE(ContainsName(props, "material"));

        // Single-axis Vector3 edit preserves each node's distinct X and Y coordinates!
        auto* pos_ed = FindInspectorPropertyEditor(hetero_insp, "position");
        ASSERT_NE(pos_ed, nullptr);
        PropertyDataModel* pos_model = pos_ed->GetPropertyDataModel();
        EXPECT_TRUE(pos_model->HasMixedVectorComponent(0));
        EXPECT_TRUE(pos_model->HasMixedVectorComponent(1));
        EXPECT_TRUE(pos_model->HasMixedVectorComponent(2));

        ASSERT_TRUE(pos_model->SetVectorComponent(2, 99.0, false, 0));
        EXPECT_TRUE(joint_rev->GetPosition().isApprox(Vector3(1.0, 2.0, 99.0), 1.0e-5));
        EXPECT_TRUE(mesh_a->GetPosition().isApprox(Vector3(10.0, 20.0, 99.0), 1.0e-5));
        EXPECT_TRUE(pos_model->HasMixedVectorComponent(0));
        EXPECT_FALSE(pos_model->HasMixedVectorComponent(2));

        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_TRUE(joint_rev->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), 1.0e-5));
        EXPECT_TRUE(mesh_a->GetPosition().isApprox(Vector3(10.0, 20.0, 30.0), 1.0e-5));

        tree->GetRoot()->RemoveChild(hetero_insp);
        Object::Delete(hetero_insp);
    }

    // 2. Unit conflict (Revolute deg vs Prismatic m) disables joint_position; Continuous hides limits across selection.
    auto* joint_pris = Object::New<Joint3D>();
    joint_pris->SetName("JointPris");
    joint_pris->SetJointType(JointType::Prismatic);
    joint_pris->SetJointPosition(static_cast<RealType>(0.25));
    world->AddChild(joint_pris);

    {
        auto* unit_insp = Object::New<EditorInspector>(std::vector<Variant>{
                Variant(joint_rev), Variant(joint_pris)});
        tree->GetRoot()->AddChild(unit_insp);

        auto* q_ed = FindInspectorPropertyEditor(unit_insp, "joint_position");
        ASSERT_NE(q_ed, nullptr);
        PropertyDataModel* q_model = q_ed->GetPropertyDataModel();
        EXPECT_TRUE(q_model->GetDisplayUnit().has_conflict);
        EXPECT_TRUE(q_model->IsPropertyReadOnly());
        EXPECT_FALSE(q_model->SetValue(Variant(static_cast<RealType>(0.5)), false, 0));
        EXPECT_NEAR(joint_rev->GetJointPosition(), 0.0, 1.0e-5);
        EXPECT_NEAR(joint_pris->GetJointPosition(), 0.25, 1.0e-5);

        // Continuous + Revolute: lower_limit / upper_limit hidden via AND intersection.
        joint_pris->SetJointType(JointType::Continuous);
        auto* lower_ed = FindInspectorPropertyEditor(unit_insp, "lower_limit");
        ASSERT_NE(lower_ed, nullptr);
        EXPECT_FALSE(lower_ed->IsConditionallyVisible());
        joint_pris->SetJointType(JointType::Revolute);
        EXPECT_TRUE(lower_ed->IsConditionallyVisible());

        tree->GetRoot()->RemoveChild(unit_insp);
        Object::Delete(unit_insp);
    }

    // 3. Multi-target MakeUnique & ClearResource skip null scene-instance targets (no spurious override).
    auto* mesh_b = Object::New<MeshInstance3D>();
    mesh_b->SetName("MeshB");
    mesh_b->SetMesh(MakeRef<BoxMesh>());
    mesh_b->SetMaterial(shared_mat);
    world->AddChild(mesh_b);

    Ref<PackedScene> empty_mesh_asset;
    {
        auto* src_mesh = Object::New<MeshInstance3D>();
        src_mesh->SetName("EmptyMatMesh");
        src_mesh->SetMesh(MakeRef<BoxMesh>());
        empty_mesh_asset = MakeRef<PackedScene>();
        ASSERT_TRUE(empty_mesh_asset->Pack(src_mesh));
        ASSERT_TRUE(ResourceSaver::Save(empty_mesh_asset, "res://empty_mesh_p14c.jscn"));
        empty_mesh_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://empty_mesh_p14c.jscn", "", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(empty_mesh_asset.IsValid());
        Object::Delete(src_mesh);
    }
    auto* mesh_c = Object::PointerCastTo<MeshInstance3D>(empty_mesh_asset->Instantiate());
    ASSERT_NE(mesh_c, nullptr);
    mesh_c->SetName("MeshCInst");
    mesh_c->SetSceneInstance(empty_mesh_asset);
    world->AddChild(mesh_c);
    ASSERT_FALSE(mesh_c->GetMaterial().IsValid());

    {
        auto* mat_insp = Object::New<EditorInspector>(std::vector<Variant>{
                Variant(mesh_a), Variant(mesh_b), Variant(mesh_c)});
        tree->GetRoot()->AddChild(mat_insp);

        auto* mat_ed = FindInspectorPropertyEditor(mat_insp, "material");
        ASSERT_NE(mat_ed, nullptr);
        PropertyDataModel* mat_model = mat_ed->GetPropertyDataModel();
        ASSERT_TRUE(EditorPropertyResource::CanMakeUnique(mat_model));
        ASSERT_TRUE(EditorPropertyResource::MakeUnique(mat_model));

        ASSERT_TRUE(mesh_a->GetMaterial().IsValid());
        ASSERT_TRUE(mesh_b->GetMaterial().IsValid());
        EXPECT_NE(mesh_a->GetMaterial().Get(), shared_mat.Get());
        EXPECT_NE(mesh_b->GetMaterial().Get(), shared_mat.Get());
        EXPECT_NE(mesh_a->GetMaterial().Get(), mesh_b->GetMaterial().Get());
        EXPECT_FALSE(mesh_c->GetMaterial().IsValid());
        EXPECT_FALSE(mesh_c->HasPropertyOverride(NodePath("."), "material"));

        // Single Undo restores original shared material on both mesh_a and mesh_b.
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(mesh_a->GetMaterial().Get(), shared_mat.Get());
        EXPECT_EQ(mesh_b->GetMaterial().Get(), shared_mat.Get());

        // ClearResource clears mesh_a and mesh_b without authoring a spurious override on mesh_c.
        ASSERT_TRUE(EditorPropertyResource::ClearResource(mat_model));
        EXPECT_FALSE(mesh_a->GetMaterial().IsValid());
        EXPECT_FALSE(mesh_b->GetMaterial().IsValid());
        EXPECT_FALSE(mesh_c->HasPropertyOverride(NodePath("."), "material"));

        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(mesh_a->GetMaterial().Get(), shared_mat.Get());
        EXPECT_EQ(mesh_b->GetMaterial().Get(), shared_mat.Get());

        tree->GetRoot()->RemoveChild(mat_insp);
        Object::Delete(mat_insp);
    }

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
    ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    std::filesystem::remove_all(project_dir);
}

TEST(TestEditorInteractions, p14c_multi_target_containers_per_target_edit_and_length_mismatch) {
    using namespace gobot;

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    auto* context = editor->GetEngineContext();
    Node* world = editor->GetEditedSceneRoot();

    // 1. Fixed-length coupled sequence container: Joint3D::limit_impedance (5 elements).
    auto* joint_a = Object::New<Joint3D>();
    joint_a->SetName("JointA");
    joint_a->SetLimitImpedance({static_cast<RealType>(0.90), static_cast<RealType>(0.95),
                                static_cast<RealType>(0.001), static_cast<RealType>(0.5),
                                static_cast<RealType>(2.0)});
    world->AddChild(joint_a);

    auto* joint_b = Object::New<Joint3D>();
    joint_b->SetName("JointB");
    joint_b->SetLimitImpedance({static_cast<RealType>(0.88), static_cast<RealType>(0.99),
                                static_cast<RealType>(0.002), static_cast<RealType>(0.4),
                                static_cast<RealType>(3.0)});
    world->AddChild(joint_b);

    {
        Variant va(joint_a);
        Variant vb(joint_b);
        VariantCache ca(va);
        VariantCache cb(vb);
        PropertyDataModel imp_prop({&ca, &cb}, joint_a->GetType().get_property("limit_impedance"));
        SequenceContainerDataModel imp_seq(&imp_prop);

        EXPECT_FALSE(imp_seq.CanAddElement());
        EXPECT_FALSE(imp_seq.CanRemoveElement());
        EXPECT_FALSE(imp_seq.CanReorderElements());
        EXPECT_FALSE(imp_seq.CanClear());
        EXPECT_TRUE(imp_seq.CanSetElement(0));
        EXPECT_TRUE(imp_seq.HasMixedElement(0));

        // Edit index 0: each joint keeps its own [1..4] elements!
        ASSERT_TRUE(imp_seq.SetElementValue(0, Variant(static_cast<RealType>(0.85))));
        EXPECT_NEAR(joint_a->GetLimitImpedance()[0], 0.85, 1.0e-5);
        EXPECT_NEAR(joint_a->GetLimitImpedance()[1], 0.95, 1.0e-5);
        EXPECT_NEAR(joint_a->GetLimitImpedance()[4], 2.0, 1.0e-5);
        EXPECT_NEAR(joint_b->GetLimitImpedance()[0], 0.85, 1.0e-5);
        EXPECT_NEAR(joint_b->GetLimitImpedance()[1], 0.99, 1.0e-5);
        EXPECT_NEAR(joint_b->GetLimitImpedance()[4], 3.0, 1.0e-5);

        // Index 0 = 0.97 is valid for joint_b (max=0.99) but invalid for joint_a (max=0.95) -> atomic reject!
        EXPECT_FALSE(imp_seq.SetElementValue(0, Variant(static_cast<RealType>(0.97))));
        EXPECT_NEAR(joint_a->GetLimitImpedance()[0], 0.85, 1.0e-5);
        EXPECT_NEAR(joint_b->GetLimitImpedance()[0], 0.85, 1.0e-5);

        // Single Undo restores both joints' original index 0 values.
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_NEAR(joint_a->GetLimitImpedance()[0], 0.90, 1.0e-5);
        EXPECT_NEAR(joint_b->GetLimitImpedance()[0], 0.88, 1.0e-5);
    }

    // 2. Variable-length sequence container with mismatched lengths: RayCastSensor3D::sample_offsets.
    auto* sensor_a = Object::New<RayCastSensor3D>();
    sensor_a->SetName("SensorA");
    sensor_a->SetSampleOffsets({Vector3(1.0, 0.0, 0.0), Vector3(0.0, 2.0, 0.0), Vector3(0.0, 0.0, 3.0)});
    world->AddChild(sensor_a);

    auto* sensor_b = Object::New<RayCastSensor3D>();
    sensor_b->SetName("SensorB");
    sensor_b->SetSampleOffsets({Vector3(4.0, 5.0, 6.0)});
    world->AddChild(sensor_b);

    {
        Variant va(sensor_a);
        Variant vb(sensor_b);
        VariantCache ca(va);
        VariantCache cb(vb);
        PropertyDataModel offsets_prop({&ca, &cb}, sensor_a->GetType().get_property("sample_offsets"));
        SequenceContainerDataModel offsets_seq(&offsets_prop);

        EXPECT_TRUE(offsets_seq.HasMixedSizes());
        EXPECT_TRUE(offsets_seq.CanSetElement(0));
        EXPECT_FALSE(offsets_seq.CanSetElement(1));
        EXPECT_FALSE(offsets_seq.CanSetElement(2));
        EXPECT_TRUE(offsets_seq.CanRemoveElementAt(0));
        EXPECT_FALSE(offsets_seq.CanRemoveElementAt(2));
        EXPECT_FALSE(offsets_seq.CanMoveElement(0, 1));

        // Edit index 0 modifies each sensor's own vector without overwriting sensor_a's [1] and [2].
        ASSERT_TRUE(offsets_seq.SetElementValue(0, Variant(Vector3(7.0, 8.0, 9.0))));
        ASSERT_EQ(sensor_a->GetSampleOffsets().size(), 3u);
        ASSERT_EQ(sensor_b->GetSampleOffsets().size(), 1u);
        EXPECT_TRUE(sensor_a->GetSampleOffsets()[0].isApprox(Vector3(7.0, 8.0, 9.0), 1.0e-5));
        EXPECT_TRUE(sensor_a->GetSampleOffsets()[1].isApprox(Vector3(0.0, 2.0, 0.0), 1.0e-5));
        EXPECT_TRUE(sensor_a->GetSampleOffsets()[2].isApprox(Vector3(0.0, 0.0, 3.0), 1.0e-5));
        EXPECT_TRUE(sensor_b->GetSampleOffsets()[0].isApprox(Vector3(7.0, 8.0, 9.0), 1.0e-5));

        // Out-of-bounds index on sensor_b is rejected without mutating either sensor.
        EXPECT_FALSE(offsets_seq.SetElementValue(2, Variant(Vector3(1.0, 1.0, 1.0))));
        EXPECT_TRUE(sensor_a->GetSampleOffsets()[2].isApprox(Vector3(0.0, 0.0, 3.0), 1.0e-5));

        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_TRUE(sensor_a->GetSampleOffsets()[0].isApprox(Vector3(1.0, 0.0, 0.0), 1.0e-5));
        EXPECT_TRUE(sensor_b->GetSampleOffsets()[0].isApprox(Vector3(4.0, 5.0, 6.0), 1.0e-5));
    }

    // 3. Multi-target associative container: shared key editable per-target, missing key rejected cleanly.
    auto* map_a = Object::New<P14BContainerTestNode>();
    map_a->SetName("MapA");
    map_a->SetNamedGains({{"alpha", 1.5}, {"only_a", 10.0}});
    world->AddChild(map_a);

    auto* map_b = Object::New<P14BContainerTestNode>();
    map_b->SetName("MapB");
    map_b->SetNamedGains({{"alpha", 2.5}, {"only_b", 20.0}});
    world->AddChild(map_b);

    {
        Variant va(map_a);
        Variant vb(map_b);
        VariantCache ca(va);
        VariantCache cb(vb);
        PropertyDataModel map_prop({&ca, &cb}, map_a->GetType().get_property("named_gains"));
        AssociativeContainerDataModel map_model(&map_prop);

        EXPECT_TRUE(map_model.CanSetEntryValue(Variant(std::string("alpha"))));
        EXPECT_FALSE(map_model.CanSetEntryValue(Variant(std::string("only_a"))));
        EXPECT_FALSE(map_model.CanRemoveKey(Variant(std::string("only_a"))));

        ASSERT_TRUE(map_model.SetEntryValue(Variant(std::string("alpha")), Variant(9.0)));
        EXPECT_DOUBLE_EQ(map_a->GetNamedGains().at("alpha"), 9.0);
        EXPECT_DOUBLE_EQ(map_a->GetNamedGains().at("only_a"), 10.0);
        EXPECT_DOUBLE_EQ(map_b->GetNamedGains().at("alpha"), 9.0);
        EXPECT_DOUBLE_EQ(map_b->GetNamedGains().at("only_b"), 20.0);

        EXPECT_FALSE(map_model.SetEntryValue(Variant(std::string("only_a")), Variant(50.0)));
        EXPECT_DOUBLE_EQ(map_a->GetNamedGains().at("only_a"), 10.0);

        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_DOUBLE_EQ(map_a->GetNamedGains().at("alpha"), 1.5);
        EXPECT_DOUBLE_EQ(map_b->GetNamedGains().at("alpha"), 2.5);
    }

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions, p14c_scene_tree_imgui_multi_select_input_and_play_selection_sync) {
    using namespace gobot;

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    Node* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);

    auto* node_a = Object::New<Node3D>();
    node_a->SetName("NodeA");
    edited_root->AddChild(node_a);

    auto* node_b = Object::New<Node3D>();
    node_b->SetName("NodeB");
    edited_root->AddChild(node_b);

    auto* node_c = Object::New<Node3D>();
    node_c->SetName("NodeC");
    edited_root->AddChild(node_c);

    auto* scene_panel = Object::New<SceneEditorPanel>();
    auto* inspector_panel = Object::New<InspectorPanel>();

    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(900.0f, 700.0f);
    while (io.Fonts->Fonts.Size < 2) {
        io.Fonts->AddFontDefault();
    }
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

    auto render_frame = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(420.0f, 600.0f), ImGuiCond_Always);
        ImGui::Begin("P14cSceneTreeInput");
        scene_panel->OnImGuiContent();
        ImGui::End();

        ImGui::SetNextWindowPos(ImVec2(440.0f, 0.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(420.0f, 600.0f), ImGuiCond_Always);
        ImGui::Begin("P14cInspectorPanel");
        inspector_panel->OnImGuiContent();
        ImGui::End();
        ImGui::EndFrame();
    };

    // Warmup frames so tree rows render and settle layout.
    render_frame();
    render_frame();

    auto get_row_click_pos = [&](const Node* node) -> ImVec2 {
        float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;
        EXPECT_TRUE(scene_panel->TryGetLastRenderedNodeRowRect(
                node->GetInstanceId(), &x0, &y0, &x1, &y1));
        return ImVec2(x0 + (x1 - x0) * 0.35f, 0.5f * (y0 + y1));
    };

    const ImVec2 pos_a = get_row_click_pos(node_a);
    const ImVec2 pos_b = get_row_click_pos(node_b);
    const ImVec2 pos_c = get_row_click_pos(node_c);

    // 1. Plain click NodeA -> single selection {NodeA}, Primary = NodeA.
    io.AddMousePosEvent(pos_a.x, pos_a.y);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_frame();
    EXPECT_EQ(editor->GetSelectionCount(), 1u);
    EXPECT_EQ(editor->GetSelected(), node_a);

    // 2. Ctrl + Left Press on NodeB -> {NodeA, NodeB}, Primary = NodeB.
    io.AddMousePosEvent(pos_b.x, pos_b.y);
    render_frame();
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_frame();
    EXPECT_EQ(editor->GetSelectionCount(), 2u);
    EXPECT_TRUE(editor->IsSelected(node_a));
    EXPECT_TRUE(editor->IsSelected(node_b));
    EXPECT_EQ(editor->GetSelected(), node_b);

    // 3. Release Ctrl and Left mouse button on NodeB -> MUST preserve {NodeA, NodeB} (no collapse!).
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_frame();
    EXPECT_EQ(editor->GetSelectionCount(), 2u);
    EXPECT_TRUE(editor->IsSelected(node_a));
    EXPECT_TRUE(editor->IsSelected(node_b));
    EXPECT_EQ(editor->GetSelected(), node_b);

    // 4. Right-click already-selected NodeA -> preserves {NodeA, NodeB}, promotes Primary to NodeA, opens NodeContext.
    io.AddMousePosEvent(pos_a.x, pos_a.y);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Right, true);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Right, false);
    render_frame();
    EXPECT_EQ(editor->GetSelectionCount(), 2u);
    EXPECT_TRUE(editor->IsSelected(node_a));
    EXPECT_TRUE(editor->IsSelected(node_b));
    EXPECT_EQ(editor->GetSelected(), node_a);

    // Next frame: NodeContext popup is open and STILL does not collapse selection!
    render_frame();
    EXPECT_TRUE(scene_panel->IsNodeContextPopupOpen());
    EXPECT_EQ(editor->GetSelectionCount(), 2u);
    EXPECT_TRUE(editor->IsSelected(node_a));
    EXPECT_TRUE(editor->IsSelected(node_b));
    EXPECT_EQ(editor->GetSelected(), node_a);

    // Close popup with Escape.
    io.AddKeyEvent(ImGuiKey_Escape, true);
    render_frame();
    io.AddKeyEvent(ImGuiKey_Escape, false);
    render_frame();
    EXPECT_FALSE(scene_panel->IsNodeContextPopupOpen());

    // 4b. Dragging an already-selected row away and releasing back on the same row must NOT collapse multi-selection.
    io.AddMousePosEvent(pos_a.x, pos_a.y);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_frame();
    EXPECT_EQ(editor->GetSelectionCount(), 2u);
    io.AddMousePosEvent(pos_a.x + 48.0f, pos_a.y + 32.0f);
    render_frame();
    io.AddMousePosEvent(pos_a.x, pos_a.y);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_frame();
    EXPECT_EQ(editor->GetSelectionCount(), 2u);
    EXPECT_TRUE(editor->IsSelected(node_a));
    EXPECT_TRUE(editor->IsSelected(node_b));

    // Wait past double-click window before performing a separate plain click on NodeA.
    io.DeltaTime = 0.5f;
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(420.0f, 600.0f), ImGuiCond_Always);
    ImGui::Begin("P14cSceneTreeInput");
    scene_panel->OnImGuiContent();
    ImGui::End();
    ImGui::EndFrame();

    // 5. Plain click NodeA (press preserves multi-selection for drag, release collapses to single), then Shift+Click NodeC.
    io.AddMousePosEvent(pos_a.x, pos_a.y);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_frame();
    EXPECT_EQ(editor->GetSelectionCount(), 2u);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_frame();
    EXPECT_EQ(editor->GetSelectionCount(), 1u);
    EXPECT_EQ(editor->GetSelected(), node_a);

    io.AddMousePosEvent(pos_c.x, pos_c.y);
    render_frame();
    io.AddKeyEvent(ImGuiMod_Shift, true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    io.AddKeyEvent(ImGuiMod_Shift, false);
    render_frame();
    EXPECT_EQ(editor->GetSelectionCount(), 3u);
    EXPECT_TRUE(editor->IsSelected(node_a));
    EXPECT_TRUE(editor->IsSelected(node_b));
    EXPECT_TRUE(editor->IsSelected(node_c));
    EXPECT_EQ(editor->GetSelected(), node_c);

    // 6. Play Mode multi-selection sync & runtime node deletion safety.
    auto* edited_parent = edited_root->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);

    editor->SetSelectedNodes({node_a, node_b}, node_b);
    ASSERT_TRUE(editor->StartScenePlaySession());
    Node* runtime_root = editor->GetActiveSceneRoot();
    ASSERT_NE(runtime_root, nullptr);
    Node* rt_a = runtime_root->GetNodeOrNull(NodePath("NodeA"));
    Node* rt_b = runtime_root->GetNodeOrNull(NodePath("NodeB"));
    ASSERT_NE(rt_a, nullptr);
    ASSERT_NE(rt_b, nullptr);
    EXPECT_EQ(editor->GetSelectionCount(), 2u);
    EXPECT_TRUE(editor->IsSelected(rt_a));
    EXPECT_TRUE(editor->IsSelected(rt_b));
    EXPECT_EQ(editor->GetSelected(), rt_b);

    // Deleting runtime primary node removes it safely without dangling pointers.
    runtime_root->RemoveChild(rt_b);
    Object::Delete(rt_b);
    EXPECT_EQ(editor->GetSelectionCount(), 1u);
    EXPECT_EQ(editor->GetSelected(), rt_a);

    editor->StopScenePlaySession();
    EXPECT_EQ(editor->GetSelectionCount(), 1u);
    EXPECT_EQ(editor->GetSelected(), node_a);

    Object::Delete(inspector_panel);
    Object::Delete(scene_panel);
    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions, p14_batch_write_in_outer_tx_is_atomic_and_physics_material_fixed_impedance_rejects) {
    using namespace gobot;

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    Node* edited_root = editor->GetEditedSceneRoot();
    auto* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);

    auto* marker = Object::New<Node3D>();
    marker->SetName("Marker");
    edited_root->AddChild(marker);

    auto* spot_a = Object::New<SpotLight3D>();
    spot_a->SetName("SpotA");
    spot_a->SetOuterAngle(static_cast<RealType>(40.0));
    spot_a->SetInnerAngle(static_cast<RealType>(25.0));
    edited_root->AddChild(spot_a);

    auto* spot_b = Object::New<P14SilentRejectSpotLight3D>();
    spot_b->SetName("SpotB");
    spot_b->SetOuterAngle(static_cast<RealType>(40.0));
    spot_b->SetInnerAngle(static_cast<RealType>(25.0));
    spot_b->SetRejectBelowTwenty(true);
    edited_root->AddChild(spot_b);

    // 1. Failed multi-target batch inside an already-open outer transaction must roll back spot_a
    //    completely (including dependent inner_angle) and must NOT leak into the outer transaction.
    ASSERT_TRUE(context->BeginSceneTransaction("OuterTx"));
    ASSERT_TRUE(context->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            marker->GetInstanceId(), "position", Variant(Vector3(1.0, 2.0, 3.0)))));

    {
        Variant va(spot_a);
        Variant vb(spot_b);
        VariantCache ca(va);
        VariantCache cb(vb);
        PropertyDataModel outer_model(
                {&ca, &cb},
                Type::get<SpotLight3D>().get_property("outer_angle"));
        EXPECT_FALSE(outer_model.SetValue(Variant(static_cast<RealType>(10.0)), false, 0));
    }

    EXPECT_NEAR(spot_a->GetOuterAngle(), 40.0, 1.0e-5);
    EXPECT_NEAR(spot_a->GetInnerAngle(), 25.0, 1.0e-5);
    EXPECT_NEAR(spot_b->GetOuterAngle(), 40.0, 1.0e-5);
    EXPECT_NEAR(spot_b->GetInnerAngle(), 25.0, 1.0e-5);

    // Committing outer transaction commits Marker only, never the failed batch.
    ASSERT_TRUE(context->CommitSceneTransaction());
    EXPECT_TRUE(marker->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), 1.0e-5));
    EXPECT_NEAR(spot_a->GetOuterAngle(), 40.0, 1.0e-5);
    EXPECT_NEAR(spot_a->GetInnerAngle(), 25.0, 1.0e-5);

    // 2. PhysicsMaterial3D::contact_impedance has fixed-size=5 metadata and silent-reject resource setters fail cleanly.
    auto phys_mat = MakeRef<PhysicsMaterial3D>();
    const std::vector<RealType> original_imp = phys_mat->GetContactImpedance();
    ASSERT_EQ(original_imp.size(), 5u);

    Variant mat_var(phys_mat.Get());
    VariantCache mat_cache(mat_var);
    const Property imp_prop = phys_mat->GetType().get_property("contact_impedance");
    ASSERT_TRUE(imp_prop.is_valid());
    PropertyDataModel imp_model(mat_cache, imp_prop);
    EXPECT_EQ(imp_model.GetPropertyInfo().container_info.fixed_size, std::optional<std::size_t>(5u));
    EXPECT_FALSE(imp_model.GetPropertyInfo().container_info.resizable);

    SequenceContainerDataModel imp_seq(&imp_model);
    EXPECT_FALSE(imp_seq.CanAddElement());
    EXPECT_FALSE(imp_seq.CanRemoveElement());
    EXPECT_FALSE(imp_seq.CanClear());
    EXPECT_FALSE(imp_seq.CanReorderElements());
    EXPECT_FALSE(imp_seq.AppendDefaultElement());
    EXPECT_FALSE(imp_seq.RemoveElement(0));
    EXPECT_EQ(imp_seq.GetElementLabel(0), "min");
    EXPECT_EQ(imp_seq.GetElementLabel(4), "power");

    // Direct invalid length (6 elements) and invalid coupled impedance curve must return false.
    std::vector<RealType> six_elems = original_imp;
    six_elems.push_back(static_cast<RealType>(1.0));
    EXPECT_FALSE(imp_model.SetValue(Variant(six_elems), false, 0));
    EXPECT_EQ(phys_mat->GetContactImpedance(), original_imp);

    const std::vector<RealType> bad_curve = {
            static_cast<RealType>(0.98), static_cast<RealType>(0.95),
            static_cast<RealType>(0.001), static_cast<RealType>(0.5), static_cast<RealType>(2.0)};
    EXPECT_FALSE(imp_model.SetValue(Variant(bad_curve), false, 0));
    EXPECT_EQ(phys_mat->GetContactImpedance(), original_imp);

    // Runtime/headless direct path on resource silent-reject setter also returns false.
    PropertyDataModel runtime_imp_model(mat_cache, imp_prop, nullptr, false, {}, true);
    EXPECT_FALSE(runtime_imp_model.SetValue(Variant(six_elems), false, 0));
    EXPECT_FALSE(runtime_imp_model.SetValue(Variant(bad_curve), false, 0));
    EXPECT_EQ(phys_mat->GetContactImpedance(), original_imp);

    // Invalid contact_friction_mode on resource also returns false instead of falsely succeeding.
    PropertyDataModel mode_model(mat_cache, phys_mat->GetType().get_property("contact_friction_mode"));
    EXPECT_FALSE(mode_model.SetValue(Variant(std::string("not_a_mode")), false, 0));
    EXPECT_EQ(phys_mat->GetContactFrictionMode(), "auto");

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, p14_viewport_ctrl_click_toggles_selection_and_nested_material_drag_is_one_undo) {
    using namespace gobot;

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    Node* edited_root = editor->GetEditedSceneRoot();
    auto* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);

    auto* box_a = Object::New<MeshInstance3D>();
    box_a->SetName("BoxA");
    box_a->SetMesh(MakeRef<BoxMesh>());
    box_a->SetPosition(Vector3(-2.0, 0.0, 0.0));
    auto mat_a = MakeRef<PBRMaterial3D>();
    mat_a->SetMetallic(static_cast<RealType>(0.0));
    box_a->SetMaterial(mat_a);
    edited_root->AddChild(box_a);

    auto* box_b = Object::New<MeshInstance3D>();
    box_b->SetName("BoxB");
    box_b->SetMesh(MakeRef<BoxMesh>());
    box_b->SetPosition(Vector3(2.0, 0.0, 0.0));
    edited_root->AddChild(box_b);

    auto* edited_parent = edited_root->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);

    auto* node3d_editor = Node3DEditor::GetInstance();
    ASSERT_NE(node3d_editor, nullptr);
    node3d_editor->ApplySceneViewState({
            .eye = Vector3(0.0, -8.0, 0.0),
            .at = Vector3(0.0, 0.0, 0.0),
            .up = Vector3::UnitZ(),
            .fov_y = 50.0,
    });
    auto* camera = node3d_editor->GetCamera3D();
    ASSERT_NE(camera, nullptr);
    const ImVec2 vp_pos{0.0f, 0.0f};
    const ImVec2 vp_size{800.0f, 600.0f};
    camera->SetAspect(static_cast<RealType>(vp_size.x / vp_size.y));

    auto project_world = [&](const Vector3& world_pt) -> ImVec2 {
        const Matrix4 vp = camera->GetProjectionMatrix() * camera->GetViewMatrix();
        const Vector4 clip = vp * Vector4(world_pt.x(), world_pt.y(), world_pt.z(), 1.0);
        const double ndc_x = clip.x() / clip.w();
        const double ndc_y = clip.y() / clip.w();
        return ImVec2(
                vp_pos.x + static_cast<float>((ndc_x * 0.5 + 0.5) * vp_size.x),
                vp_pos.y + static_cast<float>((0.5 - ndc_y * 0.5) * vp_size.y));
    };

    auto* viewport_panel = Object::New<SceneView3DPanel>();

    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(900.0f, 700.0f);
    while (io.Fonts->Fonts.Size < 2) {
        io.Fonts->AddFontDefault();
    }
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

    auto tick_viewport = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        viewport_panel->ProcessViewportInput(edited_root, vp_pos, vp_size, true, false);
        ImGui::EndFrame();
    };

    const ImVec2 screen_a = project_world(box_a->GetGlobalTransform().translation());
    const ImVec2 screen_b = project_world(box_b->GetGlobalTransform().translation());

    // 1. Plain left-click BoxA -> selects BoxA.
    io.AddMousePosEvent(screen_a.x, screen_a.y);
    tick_viewport();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    tick_viewport();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    tick_viewport();
    EXPECT_EQ(editor->GetSelectionCount(), 1u);
    EXPECT_EQ(editor->GetSelected(), box_a);

    // 2. Ctrl+LeftClick BoxB -> toggles BoxB into multi-selection {BoxA, BoxB} on release (not press).
    io.AddMousePosEvent(screen_b.x, screen_b.y);
    tick_viewport();
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    tick_viewport();
    EXPECT_EQ(editor->GetSelectionCount(), 1u);
    EXPECT_EQ(editor->GetSelected(), box_a);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    tick_viewport();
    EXPECT_EQ(editor->GetSelectionCount(), 2u);
    EXPECT_TRUE(editor->IsSelected(box_a));
    EXPECT_TRUE(editor->IsSelected(box_b));
    EXPECT_EQ(editor->GetSelected(), box_b);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    tick_viewport();

    // 3. Ctrl+LeftClick BoxB again -> toggles BoxB off on release -> {BoxA}.
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    tick_viewport();
    EXPECT_EQ(editor->GetSelectionCount(), 2u);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    tick_viewport();
    EXPECT_EQ(editor->GetSelectionCount(), 1u);
    EXPECT_EQ(editor->GetSelected(), box_a);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    tick_viewport();

    // 3a. Ctrl+LeftClick with small jitter (3 px < 6 px threshold) toggles selection WITHOUT rotating camera.
    {
        static Input* test_input = Input::GetInstance() != nullptr ? Input::GetInstance() : Object::New<Input>();
        test_input->Reset();
        const Vector3 eye_before = camera->GetViewMatrixEye();
        const Vector3 at_before = camera->GetViewMatrixAt();

        const int start_x = static_cast<int>(screen_b.x);
        const int start_y = static_cast<int>(screen_b.y);
        const int jitter_x = start_x + 3;
        const int jitter_y = start_y;

        Event::Fire(MouseMovedEvent(start_x, start_y, 0, 0, MouseButtonMask{}));
        io.AddMousePosEvent(static_cast<float>(start_x), static_cast<float>(start_y));
        tick_viewport();
        node3d_editor->UpdateCamera(1.0 / 60.0);

        Event::Fire(KeyPressedEvent(KeyCode::LeftCtrl, KeyModifiers::None, 0));
        Event::Fire(MouseButtonPressedEvent(MouseButton::Left, 0, 0, MouseButtonClickMode::Single));
        io.AddKeyEvent(ImGuiMod_Ctrl, true);
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        tick_viewport();
        node3d_editor->UpdateCamera(1.0 / 60.0);

        Event::Fire(MouseMovedEvent(jitter_x, jitter_y, 0, 0, MouseButtonMask{}));
        io.AddMousePosEvent(static_cast<float>(jitter_x), static_cast<float>(jitter_y));
        tick_viewport();
        node3d_editor->UpdateCamera(1.0 / 60.0);

        Event::Fire(MouseButtonReleasedEvent(MouseButton::Left, 0, 0, MouseButtonClickMode::Single));
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        tick_viewport();
        node3d_editor->UpdateCamera(1.0 / 60.0);

        Event::Fire(KeyReleasedEvent(KeyCode::LeftCtrl, KeyModifiers::None));
        io.AddKeyEvent(ImGuiMod_Ctrl, false);
        tick_viewport();

        EXPECT_TRUE(camera->GetViewMatrixEye().isApprox(eye_before, 1.0e-6))
                << "Ctrl+LeftClick with 3 px jitter (< 6 px threshold) must not rotate camera.";
        EXPECT_TRUE(camera->GetViewMatrixAt().isApprox(at_before, 1.0e-6));
        EXPECT_EQ(editor->GetSelectionCount(), 2u);
        EXPECT_TRUE(editor->IsSelected(box_a));
        EXPECT_TRUE(editor->IsSelected(box_b));

        // Reset selection back to {BoxA} for Step 3b.
        editor->SetSelected(box_a);
        io.AddMousePosEvent(screen_b.x, screen_b.y);
        tick_viewport();
    }

    // 3b. Ctrl+LeftDrag starting on a model (BoxB) must orbit camera and MUST NOT change selection.
    {
        static Input* test_input = Input::GetInstance() != nullptr ? Input::GetInstance() : Object::New<Input>();
        test_input->Reset();
        const Vector3 eye_before = camera->GetViewMatrixEye();

        const int start_x = static_cast<int>(screen_b.x);
        const int start_y = static_cast<int>(screen_b.y);
        const int drag_x = start_x + 48;
        const int drag_y = start_y;

        Event::Fire(MouseMovedEvent(start_x, start_y, 0, 0, MouseButtonMask{}));
        io.AddMousePosEvent(screen_b.x, screen_b.y);
        tick_viewport();

        Event::Fire(KeyPressedEvent(KeyCode::LeftCtrl, KeyModifiers::None, 0));
        Event::Fire(MouseButtonPressedEvent(MouseButton::Left, 0, 0, MouseButtonClickMode::Single));
        io.AddKeyEvent(ImGuiMod_Ctrl, true);
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        tick_viewport();
        node3d_editor->UpdateCamera(1.0 / 60.0);

        Event::Fire(MouseMovedEvent(drag_x, drag_y, 0, 0, MouseButtonMask{}));
        io.AddMousePosEvent(static_cast<float>(drag_x), static_cast<float>(drag_y));
        tick_viewport();
        node3d_editor->UpdateCamera(1.0 / 60.0);

        Event::Fire(MouseButtonReleasedEvent(MouseButton::Left, 0, 0, MouseButtonClickMode::Single));
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        tick_viewport();
        node3d_editor->UpdateCamera(1.0 / 60.0);

        Event::Fire(KeyReleasedEvent(KeyCode::LeftCtrl, KeyModifiers::None));
        io.AddKeyEvent(ImGuiMod_Ctrl, false);
        tick_viewport();

        EXPECT_GT((camera->GetViewMatrixEye() - eye_before).norm(), 1.0e-3)
                << "Ctrl+LeftDrag starting on a model must orbit the camera.";
        EXPECT_EQ(editor->GetSelectionCount(), 1u)
                << "Ctrl+LeftDrag starting on a model must not toggle selection.";
        EXPECT_EQ(editor->GetSelected(), box_a);
        EXPECT_FALSE(editor->IsSelected(box_b));

        // Restore camera for subsequent projection checks.
        node3d_editor->ApplySceneViewState({
                .eye = Vector3(0.0, -8.0, 0.0),
                .at = Vector3(0.0, 0.0, 0.0),
                .up = Vector3::UnitZ(),
                .fov_y = 50.0,
        });
    }

    // 3c. Ctrl+LeftClick on an already-selected NON-PRIMARY inherited mesh must deselect that mesh
    //     rather than adding the scene instance root.
    {
        auto* proto_root = Object::New<Node3D>();
        proto_root->SetName("ProtoRobot");
        auto* proto_mesh = Object::New<MeshInstance3D>();
        proto_mesh->SetName("InheritedBox");
        proto_mesh->SetMesh(MakeRef<BoxMesh>());
        proto_root->AddChild(proto_mesh);

        Ref<PackedScene> proto_scene = MakeRef<PackedScene>();
        ASSERT_TRUE(proto_scene->Pack(proto_root));
        Object::Delete(proto_root);

        auto* inst = Object::PointerCastTo<Node3D>(proto_scene->Instantiate());
        ASSERT_NE(inst, nullptr);
        inst->SetName("RobotInst");
        inst->SetSceneInstance(proto_scene);
        inst->SetPosition(Vector3(0.0, 0.0, 2.0));
        edited_root->AddChild(inst);
        auto* inherited_mesh = Object::PointerCastTo<MeshInstance3D>(inst->GetNodeOrNull(NodePath("InheritedBox")));
        ASSERT_NE(inherited_mesh, nullptr);
        ASSERT_EQ(Node::FindOutermostSceneInstance(inherited_mesh, edited_root), inst);

        editor->SetSelectedNodes({inherited_mesh, box_a}, box_a);
        ASSERT_EQ(editor->GetSelectionCount(), 2u);
        ASSERT_EQ(editor->GetSelected(), box_a);
        ASSERT_TRUE(editor->IsSelected(inherited_mesh));
        ASSERT_FALSE(editor->IsSelected(inst));

        const ImVec2 screen_inst = project_world(inherited_mesh->GetGlobalTransform().translation());
        io.AddMousePosEvent(screen_inst.x, screen_inst.y);
        tick_viewport();
        io.AddKeyEvent(ImGuiMod_Ctrl, true);
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        tick_viewport();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        tick_viewport();
        io.AddKeyEvent(ImGuiMod_Ctrl, false);
        tick_viewport();

        EXPECT_EQ(editor->GetSelectionCount(), 1u);
        EXPECT_EQ(editor->GetSelected(), box_a);
        EXPECT_FALSE(editor->IsSelected(inherited_mesh));
        EXPECT_FALSE(editor->IsSelected(inst));

        // Restore pointer to BoxB for Alt+Click test below.
        io.AddMousePosEvent(screen_b.x, screen_b.y);
        tick_viewport();
    }

    // 4. Alt+LeftClick BoxB stays camera modifier -> does NOT alter selection.
    io.AddKeyEvent(ImGuiMod_Alt, true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    tick_viewport();
    EXPECT_EQ(editor->GetSelectionCount(), 1u);
    EXPECT_EQ(editor->GetSelected(), box_a);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    tick_viewport();
    io.AddKeyEvent(ImGuiMod_Alt, false);
    tick_viewport();

    // 5. Nested PBRMaterial3D slider drag ('metallic') must merge into ONE Undo step across frames.
    editor->SetSelected(box_a);
    Variant box_a_var(box_a);
    VariantCache box_a_cache(box_a_var);
    auto* res_editor = Object::New<EditorPropertyResource>(
            TypeCategory::Ref,
            std::make_unique<PropertyDataModel>(
                    box_a_cache,
                    box_a->GetType().get_property("material")));

    float res_content_height = 0.0f;
    auto render_res_frame = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(420.0f, 600.0f), ImGuiCond_Always);
        ImGui::Begin("P14NestedResDrag");
        const float y0 = ImGui::GetCursorScreenPos().y;
        res_editor->OnImGui();
        res_content_height = ImGui::GetCursorScreenPos().y - y0;
        ImGui::End();
        ImGui::EndFrame();
    };

    // Warmup frames so nested resource editor builds and lays out Surface -> Metallic slider.
    render_res_frame();
    render_res_frame();
    const float open_res_height = res_content_height;

    // Probe Y coordinate of the 'metallic' slider in the value column; re-open any header clicked during scan.
    float metallic_slider_y = -1.0f;
    const float probe_x_left = 250.0f;
    const float probe_x_mid = 305.0f;
    const float probe_x_right = 365.0f;
    for (float y = 50.0f; y < 300.0f; y += 6.0f) {
        const RealType before = mat_a->GetMetallic();
        io.AddMousePosEvent(probe_x_mid, y);
        render_res_frame();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        render_res_frame();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        render_res_frame();
        if (std::abs(mat_a->GetMetallic() - before) > 1.0e-3) {
            metallic_slider_y = y;
            while (context->CanUndoSceneCommand()) {
                ASSERT_TRUE(context->UndoSceneCommand());
            }
            break;
        }
        if (context->CanUndoSceneCommand()) {
            ASSERT_TRUE(context->UndoSceneCommand());
        }
        if (res_content_height < open_res_height - 10.0f) {
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
            render_res_frame();
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
            render_res_frame();
        }
    }
    ASSERT_GT(metallic_slider_y, 0.0f) << "Could not locate nested PBRMaterial3D::metallic slider.";
    ASSERT_NEAR(mat_a->GetMetallic(), 0.0, 1.0e-5);
    ASSERT_FALSE(context->CanUndoSceneCommand());

    // Continuous drag across 3 distinct X positions while keeping mouse button held down.
    io.AddMousePosEvent(probe_x_left, metallic_slider_y);
    render_res_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_res_frame();
    const RealType v1 = mat_a->GetMetallic();
    EXPECT_GT(v1, 0.0);

    io.AddMousePosEvent(probe_x_mid, metallic_slider_y);
    render_res_frame();
    const RealType v2 = mat_a->GetMetallic();
    EXPECT_GT(v2, v1);

    io.AddMousePosEvent(probe_x_right, metallic_slider_y);
    render_res_frame();
    const RealType v3 = mat_a->GetMetallic();
    EXPECT_GT(v3, v2);

    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_res_frame();

    // A SINGLE Undo must revert the entire drag straight back to 0.0 (not intermediate v2 or v1!).
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_NEAR(mat_a->GetMetallic(), 0.0, 1.0e-5);
    EXPECT_FALSE(context->CanUndoSceneCommand());

    // Two distinct drags must produce two distinct Undo steps.
    io.AddMousePosEvent(probe_x_left, metallic_slider_y);
    render_res_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_res_frame();
    io.AddMousePosEvent(probe_x_mid, metallic_slider_y);
    render_res_frame();
    const RealType after_drag1 = mat_a->GetMetallic();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_res_frame();

    io.AddMousePosEvent(probe_x_mid, metallic_slider_y);
    render_res_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_res_frame();
    io.AddMousePosEvent(probe_x_right, metallic_slider_y);
    render_res_frame();
    const RealType after_drag2 = mat_a->GetMetallic();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_res_frame();
    EXPECT_GT(after_drag2, after_drag1);

    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_NEAR(mat_a->GetMetallic(), after_drag1, 1.0e-5);
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_NEAR(mat_a->GetMetallic(), 0.0, 1.0e-5);
    EXPECT_FALSE(context->CanUndoSceneCommand());

    Object::Delete(res_editor);
    Object::Delete(viewport_panel);
    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}
