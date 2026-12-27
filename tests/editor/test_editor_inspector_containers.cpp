/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "editor_test_helpers.hpp"
#include "gobot/scene/attachment_pad_3d.hpp"

using gobot::test_editor::ContainsName;
using gobot::test_editor::FindInspectorPropertyEditor;

TEST(TestEditorInteractions, P14aInspectorMetadataGroupingConditionalVisibilityAndFilterSync) {
    using namespace gobot;

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    // 1. Joint3D grouping, default_open, Continuous hiding limits while preserving values,
    //    Fixed hiding motion/limits/drive, drive_mode & affine_actuator_enabled conditions.
    auto* joint = Object::New<Joint3D>();
    joint->SetName("KneeJoint");
    joint->SetJointType(JointType::Revolute);
    joint->SetLowerLimit(-1.25);
    joint->SetUpperLimit(2.5);
    joint->SetDriveMode(JointDriveMode::Position);
    joint->SetAffineActuatorEnabled(false);

    Variant joint_var(joint);
    auto* inspector = Object::New<EditorInspector>(joint_var);

    const auto revolute_props = inspector->GetVisiblePropertyNames();
    const auto revolute_groups = inspector->GetVisibleGroupNames();
    EXPECT_TRUE(ContainsName(revolute_groups, "Kinematics"));
    EXPECT_TRUE(ContainsName(revolute_groups, "Limits"));
    EXPECT_TRUE(ContainsName(revolute_groups, "Dynamics"));
    EXPECT_TRUE(ContainsName(revolute_groups, "Drive"));
    EXPECT_TRUE(ContainsName(revolute_groups, "Affine Actuator"));

    EXPECT_TRUE(ContainsName(revolute_props, "joint_position"));
    EXPECT_TRUE(ContainsName(revolute_props, "initial_position"));
    EXPECT_TRUE(ContainsName(revolute_props, "lower_limit"));
    EXPECT_TRUE(ContainsName(revolute_props, "upper_limit"));
    EXPECT_TRUE(ContainsName(revolute_props, "drive_stiffness"));
    EXPECT_TRUE(ContainsName(revolute_props, "affine_actuator_enabled"));
    EXPECT_FALSE(ContainsName(revolute_props, "affine_actuator_control_gain"));

    // Verify Affine Actuator group is collapsed by default while Kinematics is open.
    bool checked_kinematics_open = false;
    bool checked_affine_collapsed = false;
    for (std::size_t i = 0; i < inspector->GetChildCount(); ++i) {
        auto* section = Object::PointerCastTo<EditorInspectorSection>(inspector->GetChild(static_cast<int>(i)));
        if (section == nullptr || section->GetSectionType() != Type::get<Joint3D>()) {
            continue;
        }
        for (std::size_t j = 0; j < section->GetChildCount(); ++j) {
            auto* group = Object::PointerCastTo<EditorInspectorGroup>(section->GetChild(static_cast<int>(j)));
            if (group == nullptr) {
                continue;
            }
            if (group->GetGroupName() == "Kinematics") {
                checked_kinematics_open = group->IsDefaultOpen();
            } else if (group->GetGroupName() == "Affine Actuator") {
                checked_affine_collapsed = !group->IsDefaultOpen();
            }
        }
    }
    EXPECT_TRUE(checked_kinematics_open);
    EXPECT_TRUE(checked_affine_collapsed);

    // Continuous hides lower_limit/upper_limit without discarding stored values; Revolute restores display.
    joint->SetJointType(JointType::Continuous);
    const auto continuous_props = inspector->GetVisiblePropertyNames();
    EXPECT_FALSE(ContainsName(continuous_props, "lower_limit"));
    EXPECT_FALSE(ContainsName(continuous_props, "upper_limit"));
    EXPECT_TRUE(ContainsName(continuous_props, "joint_position"));
    EXPECT_DOUBLE_EQ(joint->GetLowerLimit(), -1.25);
    EXPECT_DOUBLE_EQ(joint->GetUpperLimit(), 2.5);

    // Active filter stays synced when condition flips from hidden -> visible without re-invoking SetPropertyFilter.
    inspector->SetPropertyFilter("lower");
    EXPECT_FALSE(ContainsName(inspector->GetVisiblePropertyNames(), "lower_limit"));
    EXPECT_FALSE(ContainsName(inspector->GetVisibleGroupNames(), "Limits"));
    joint->SetJointType(JointType::Revolute);
    EXPECT_TRUE(ContainsName(inspector->GetVisiblePropertyNames(), "lower_limit"));
    EXPECT_TRUE(ContainsName(inspector->GetVisibleGroupNames(), "Limits"));
    EXPECT_DOUBLE_EQ(joint->GetLowerLimit(), -1.25);
    EXPECT_DOUBLE_EQ(joint->GetUpperLimit(), 2.5);

    // Group-name filtering matches conditional properties inside that group.
    joint->SetAffineActuatorEnabled(true);
    inspector->SetPropertyFilter("Affine");
    EXPECT_TRUE(ContainsName(inspector->GetVisiblePropertyNames(), "affine_actuator_control_gain"));
    inspector->SetPropertyFilter("");

    // Passive drive hides drive_stiffness/drive_damping; Fixed hides non-fixed groups.
    joint->SetDriveMode(JointDriveMode::Passive);
    EXPECT_FALSE(ContainsName(inspector->GetVisiblePropertyNames(), "drive_stiffness"));
    EXPECT_FALSE(ContainsName(inspector->GetVisiblePropertyNames(), "drive_damping"));

    joint->SetJointType(JointType::Fixed);
    const auto fixed_props = inspector->GetVisiblePropertyNames();
    const auto fixed_groups = inspector->GetVisibleGroupNames();
    EXPECT_TRUE(ContainsName(fixed_props, "joint_type"));
    EXPECT_TRUE(ContainsName(fixed_props, "parent_link"));
    EXPECT_FALSE(ContainsName(fixed_props, "axis"));
    EXPECT_FALSE(ContainsName(fixed_props, "joint_position"));
    EXPECT_FALSE(ContainsName(fixed_props, "drive_mode"));
    EXPECT_FALSE(ContainsName(fixed_groups, "Limits"));
    EXPECT_FALSE(ContainsName(fixed_groups, "Dynamics"));
    EXPECT_FALSE(ContainsName(fixed_groups, "Drive"));
    EXPECT_FALSE(ContainsName(fixed_groups, "Affine Actuator"));

    // 2. Link3D, RayCastSensor3D, SpotLight3D conditional visibility.
    auto* link = Object::New<Link3D>();
    link->SetHasInertial(false);
    Variant link_var(link);
    auto* link_inspector = Object::New<EditorInspector>(link_var);
    EXPECT_FALSE(ContainsName(link_inspector->GetVisiblePropertyNames(), "mass"));
    link->SetHasInertial(true);
    EXPECT_TRUE(ContainsName(link_inspector->GetVisiblePropertyNames(), "mass"));

    auto* ray_sensor = Object::New<RayCastSensor3D>();
    ray_sensor->SetPatternMode(RayPatternMode::Grid);
    Variant ray_var(ray_sensor);
    auto* ray_inspector = Object::New<EditorInspector>(ray_var);
    EXPECT_TRUE(ContainsName(ray_inspector->GetVisiblePropertyNames(), "grid_size"));
    EXPECT_TRUE(ContainsName(ray_inspector->GetVisiblePropertyNames(), "grid_resolution"));
    ray_sensor->SetPatternMode(RayPatternMode::Custom);
    EXPECT_FALSE(ContainsName(ray_inspector->GetVisiblePropertyNames(), "grid_size"));
    EXPECT_FALSE(ContainsName(ray_inspector->GetVisiblePropertyNames(), "grid_resolution"));

    auto* spot = Object::New<SpotLight3D>();
    spot->SetShadowEnabled(false);
    Variant spot_var(spot);
    auto* spot_inspector = Object::New<EditorInspector>(spot_var);
    EXPECT_FALSE(ContainsName(spot_inspector->GetVisiblePropertyNames(), "shadow_bias"));
    spot->SetShadowEnabled(true);
    EXPECT_TRUE(ContainsName(spot_inspector->GetVisiblePropertyNames(), "shadow_bias"));

    // 3. Headless ImGui frame render inside SceneTree exercises every Section/Group/Property Begin/End.
    joint->SetJointType(JointType::Revolute);
    joint->SetDriveMode(JointDriveMode::Position);
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    tree->GetRoot()->AddChild(inspector);
    tree->GetRoot()->AddChild(link_inspector);
    tree->GetRoot()->AddChild(spot_inspector);

    ImGuiContext* imgui_ctx = ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = ImVec2(900.0f, 700.0f);
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);
    ImGui::NewFrame();
    ImGui::Begin("P14aMetadataRenderTest");
    inspector->OnImGui();
    link_inspector->OnImGui();
    spot_inspector->OnImGui();
    ImGui::End();
    ImGui::EndFrame();
    ImGui::DestroyContext(imgui_ctx);

    tree->GetRoot()->RemoveChild(inspector);
    tree->GetRoot()->RemoveChild(link_inspector);
    tree->GetRoot()->RemoveChild(spot_inspector);
    Object::Delete(inspector);
    Object::Delete(link_inspector);
    Object::Delete(ray_inspector);
    Object::Delete(spot_inspector);
    Object::Delete(joint);
    Object::Delete(link);
    Object::Delete(ray_sensor);
    Object::Delete(spot);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions, S32aAttachmentPadInspectorMetadataGroupingAndConditionalVisibility) {
    using namespace gobot;

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    auto* pad = Object::New<AttachmentPad3D>();
    pad->SetName("LeftToolPad");
    pad->SetConstraintType(AttachmentPadConstraintType::Weld);

    Variant pad_var(pad);
    auto* inspector = Object::New<EditorInspector>(pad_var);

    const auto groups = inspector->GetVisibleGroupNames();
    EXPECT_TRUE(ContainsName(groups, "Attachment"));
    EXPECT_TRUE(ContainsName(groups, "Geometry"));
    EXPECT_TRUE(ContainsName(groups, "Holding Limits"));
    EXPECT_TRUE(ContainsName(groups, "Compliance"));
    EXPECT_TRUE(ContainsName(groups, "Debug"));

    const auto weld_props = inspector->GetVisiblePropertyNames();
    EXPECT_TRUE(ContainsName(weld_props, "mechanism"));
    EXPECT_TRUE(ContainsName(weld_props, "constraint_type"));
    EXPECT_TRUE(ContainsName(weld_props, "pad_normal"));
    EXPECT_TRUE(ContainsName(weld_props, "contact_point_offsets"));
    EXPECT_TRUE(ContainsName(weld_props, "max_normal_tension_n"));
    EXPECT_TRUE(ContainsName(weld_props, "max_peel_moment_nm"));
    EXPECT_TRUE(ContainsName(weld_props, "constraint_impedance"));
    EXPECT_TRUE(ContainsName(weld_props, "constraint_torque_scale"));

    // Switching to Connect hides constraint_torque_scale without mutating its value.
    pad->SetConstraintTorqueScale(2.25);
    pad->SetConstraintType(AttachmentPadConstraintType::Connect);
    EXPECT_FALSE(ContainsName(inspector->GetVisiblePropertyNames(), "constraint_torque_scale"));
    EXPECT_NEAR(pad->GetConstraintTorqueScale(), 2.25, 1e-6);

    pad->SetConstraintType(AttachmentPadConstraintType::Weld);
    EXPECT_TRUE(ContainsName(inspector->GetVisiblePropertyNames(), "constraint_torque_scale"));

    // Exercise headless ImGui rendering of all AttachmentPad3D Inspector widgets.
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    tree->GetRoot()->AddChild(inspector);

    ImGuiContext* imgui_ctx = ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = ImVec2(900.0f, 700.0f);
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);
    ImGui::NewFrame();
    ImGui::Begin("S32aAttachmentPadInspectorTest");
    inspector->OnImGui();
    ImGui::End();
    ImGui::EndFrame();
    ImGui::DestroyContext(imgui_ctx);

    tree->GetRoot()->RemoveChild(inspector);
    Object::Delete(inspector);
    Object::Delete(pad);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions, P14aInspectorMetadataUnitRulesAndRadiansDegreesConversion) {
    using namespace gobot;

    auto* joint = Object::New<Joint3D>();
    joint->SetJointType(JointType::Revolute);
    Variant joint_var(joint);
    VariantCache cache(joint_var);

    PropertyDataModel pos_model(cache, joint->GetType().get_property("joint_position"));
    PropertyDataModel init_pos_model(cache, joint->GetType().get_property("initial_position"));
    PropertyDataModel vel_model(cache, joint->GetType().get_property("velocity_limit"));
    PropertyDataModel effort_model(cache, joint->GetType().get_property("effort_limit"));

    // Revolute: deg / deg/s / Nm with radian <-> degree conversion on position and velocity.
    EXPECT_EQ(pos_model.GetDisplayUnit().unit, "deg");
    EXPECT_TRUE(pos_model.GetDisplayUnit().radians_as_degrees);
    EXPECT_EQ(init_pos_model.GetDisplayUnit().unit, "deg");
    EXPECT_TRUE(init_pos_model.GetDisplayUnit().radians_as_degrees);
    EXPECT_EQ(vel_model.GetDisplayUnit().unit, "deg/s");
    EXPECT_TRUE(vel_model.GetDisplayUnit().radians_as_degrees);
    EXPECT_EQ(effort_model.GetDisplayUnit().unit, "Nm");
    EXPECT_FALSE(effort_model.GetDisplayUnit().radians_as_degrees);

    constexpr double kHalfPi = 1.5707963267948966;
    EXPECT_NEAR(pos_model.ToDisplayScalar(kHalfPi), 90.0, 1.0e-6);
    double stored = 0.0;
    ASSERT_TRUE(pos_model.FromDisplayScalar(90.0, &stored));
    EXPECT_NEAR(stored, kHalfPi, 1.0e-6);
    EXPECT_FALSE(pos_model.FromDisplayScalar(std::numeric_limits<double>::quiet_NaN(), &stored));
    EXPECT_FALSE(pos_model.FromDisplayScalar(std::numeric_limits<double>::infinity(), &stored));

    // Prismatic: m / m/s / N with identity scaling.
    joint->SetJointType(JointType::Prismatic);
    EXPECT_EQ(pos_model.GetDisplayUnit().unit, "m");
    EXPECT_FALSE(pos_model.GetDisplayUnit().radians_as_degrees);
    EXPECT_EQ(init_pos_model.GetDisplayUnit().unit, "m");
    EXPECT_FALSE(init_pos_model.GetDisplayUnit().radians_as_degrees);
    EXPECT_EQ(vel_model.GetDisplayUnit().unit, "m/s");
    EXPECT_FALSE(vel_model.GetDisplayUnit().radians_as_degrees);
    EXPECT_EQ(effort_model.GetDisplayUnit().unit, "N");
    EXPECT_NEAR(pos_model.ToDisplayScalar(2.5), 2.5, 1.0e-9);
    ASSERT_TRUE(pos_model.FromDisplayScalar(2.5, &stored));
    EXPECT_NEAR(stored, 2.5, 1.0e-9);

    // Camera3D and SpotLight3D range metadata checks.
    auto* cam = Object::New<Camera3D>();
    Variant cam_var(cam);
    VariantCache cam_cache(cam_var);
    PropertyDataModel fov_model(cam_cache, cam->GetType().get_property("fov_y"));
    EXPECT_EQ(fov_model.GetDisplayUnit().unit, "deg");
    EXPECT_FALSE(fov_model.GetDisplayUnit().radians_as_degrees);
    ASSERT_TRUE(fov_model.GetPropertyInfo().range.has_value());
    EXPECT_TRUE(fov_model.GetPropertyInfo().range->use_slider);
    EXPECT_DOUBLE_EQ(*fov_model.GetPropertyInfo().range->min, 1.0);
    EXPECT_DOUBLE_EQ(*fov_model.GetPropertyInfo().range->max, 179.0);

    Object::Delete(cam);
    Object::Delete(joint);
}

TEST(TestEditorInteractions, P14aNestedResourceInspectorMetadataGroupingAndConditionalVisibility) {
    using namespace gobot;

    auto render_server = std::make_unique<RenderServer>();
    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    auto mat = MakeRef<PBRMaterial3D>();
    mat->SetAlphaMode(AlphaMode::Opaque);
    mat->SetNormalTexture(Ref<Texture2D>());
    mat->SetOcclusionTexture(Ref<Texture2D>());

    auto visible = EditorPropertyResource::GetVisibleNestedPropertyNames(mat.Get());
    EXPECT_TRUE(ContainsName(visible, "albedo"));
    EXPECT_TRUE(ContainsName(visible, "metallic"));
    EXPECT_TRUE(ContainsName(visible, "roughness"));
    EXPECT_FALSE(ContainsName(visible, "alpha_cutoff"));
    EXPECT_FALSE(ContainsName(visible, "normal_scale"));
    EXPECT_FALSE(ContainsName(visible, "occlusion_strength"));

    mat->SetAlphaMode(AlphaMode::Mask);
    auto normal_tex = MakeRef<Texture2D>();
    auto occ_tex = MakeRef<Texture2D>();
    mat->SetNormalTexture(normal_tex);
    mat->SetOcclusionTexture(occ_tex);

    visible = EditorPropertyResource::GetVisibleNestedPropertyNames(mat.Get());
    EXPECT_TRUE(ContainsName(visible, "alpha_cutoff"));
    EXPECT_TRUE(ContainsName(visible, "normal_scale"));
    EXPECT_TRUE(ContainsName(visible, "occlusion_strength"));

    auto* mesh_node = Object::New<MeshInstance3D>();
    mesh_node->SetName("MatHolder");
    mesh_node->SetMaterial(mat);

    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    Variant mesh_var(mesh_node);
    auto* inspector = Object::New<EditorInspector>(mesh_var);
    tree->GetRoot()->AddChild(inspector);

    ImGuiContext* imgui_ctx = ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = ImVec2(900.0f, 700.0f);
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);
    ImGui::NewFrame();
    ImGui::Begin("P14aNestedResourceRenderTest");
    inspector->OnImGui();
    ImGui::End();
    ImGui::EndFrame();
    ImGui::DestroyContext(imgui_ctx);

    tree->GetRoot()->RemoveChild(inspector);
    Object::Delete(inspector);
    Object::Delete(mesh_node);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions, P14bSequenceContainerLimitImpedanceFixedConstraintsAndSampleOffsets) {
    using namespace gobot;

    const auto project_dir = std::filesystem::temp_directory_path() / "gobot_p14b_seq_containers_test";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);
    ProjectSettings project_settings;
    ASSERT_TRUE(project_settings.SetProjectPath(project_dir.string()));

    RenderServer render_server;
    SimulationServer simulation;
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    ResourceSaver::AddResourceFormatSaver(scene_saver, true);
    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    // Save source scene with Joint3D and RayCastSensor3D.
    {
        auto* src_root = Object::New<Node3D>();
        src_root->SetName("AssetRoot");
        auto* src_joint = Object::New<Joint3D>();
        src_joint->SetName("Knee");
        src_joint->SetJointType(JointType::Revolute);
        src_joint->SetDriveMode(JointDriveMode::Position);
        src_root->AddChild(src_joint);

        auto* src_ray = Object::New<RayCastSensor3D>();
        src_ray->SetName("Scanner");
        src_ray->SetPatternMode(RayPatternMode::Custom);
        src_ray->SetSampleOffsets({Vector3(0.0, 0.0, 0.0), Vector3(1.0, 0.0, 0.0)});
        src_root->AddChild(src_ray);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(src_root));
        ASSERT_TRUE(ResourceSaver::Save(packed, "res://asset.jscn"));
        Object::Delete(src_root);
    }

    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    tree->GetRoot()->AddChild(editor);
    EngineContext* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);

    // 1. Plain Joint3D: limit_impedance is fixed-size (5) with semantic labels and coupled validation.
    auto* plain_joint = Object::New<Joint3D>();
    plain_joint->SetName("PlainKnee");
    plain_joint->SetJointType(JointType::Revolute);
    plain_joint->SetDriveMode(JointDriveMode::Position);
    editor->GetEditedSceneRoot()->AddChild(plain_joint);

    Variant plain_joint_var(plain_joint);
    VariantCache plain_joint_cache(plain_joint_var);
    PropertyDataModel impedance_prop(plain_joint_cache, plain_joint->GetType().get_property("limit_impedance"));
    SequenceContainerDataModel impedance_seq(&impedance_prop);

    EXPECT_EQ(impedance_seq.GetSize(), 5u);
    EXPECT_FALSE(impedance_seq.CanResize());
    EXPECT_FALSE(impedance_seq.CanAddElement());
    EXPECT_FALSE(impedance_seq.CanRemoveElement());
    EXPECT_FALSE(impedance_seq.CanReorderElements());
    EXPECT_FALSE(impedance_seq.CanClear());
    EXPECT_EQ(impedance_seq.GetElementLabel(0), "min");
    EXPECT_EQ(impedance_seq.GetElementLabel(1), "max");
    EXPECT_EQ(impedance_seq.GetElementLabel(2), "width");
    EXPECT_EQ(impedance_seq.GetElementLabel(3), "midpoint");
    EXPECT_EQ(impedance_seq.GetElementLabel(4), "power");

    // Structural mutations are rejected without touching state or Undo stack.
    EXPECT_FALSE(impedance_seq.AppendDefaultElement());
    EXPECT_FALSE(impedance_seq.InsertElement(0, Variant(0.5)));
    EXPECT_FALSE(impedance_seq.RemoveElement(0));
    EXPECT_FALSE(impedance_seq.MoveElement(0, 1));
    EXPECT_FALSE(impedance_seq.Resize(6));
    EXPECT_FALSE(impedance_seq.Clear());
    EXPECT_FALSE(context->CanUndoSceneCommand());

    // Coupled-constraint rejection (min > max, power < 1, NaN) on plain node fails cleanly.
    const auto original_impedance = plain_joint->GetLimitImpedance();
    EXPECT_FALSE(impedance_seq.SetElementValue(0, Variant(0.99))); // min=0.99 > max=0.95
    EXPECT_FALSE(impedance_seq.SetElementValue(4, Variant(0.5)));  // power < 1
    EXPECT_FALSE(impedance_seq.SetElementValue(2, Variant(std::numeric_limits<double>::quiet_NaN())));
    EXPECT_EQ(plain_joint->GetLimitImpedance(), original_impedance);
    EXPECT_FALSE(context->CanUndoSceneCommand());

    // Valid element update succeeds and supports Undo/Redo.
    ASSERT_TRUE(impedance_seq.SetElementValue(0, Variant(0.85)));
    EXPECT_NEAR(plain_joint->GetLimitImpedance()[0], 0.85, 1.0e-5);
    EXPECT_EQ(impedance_prop.GetProvenanceInfo().provenance, PropertyProvenance::ModifiedFromDefault);
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_NEAR(plain_joint->GetLimitImpedance()[0], original_impedance[0], 1.0e-5);
    EXPECT_EQ(impedance_prop.GetProvenanceInfo().provenance, PropertyProvenance::ClassDefault);
    ASSERT_TRUE(context->RedoSceneCommand());
    EXPECT_NEAR(plain_joint->GetLimitImpedance()[0], 0.85, 1.0e-5);

    // 2. Scene instance: edit limit_impedance & RayCastSensor3D::sample_offsets, verify Override + v4 round-trip + Revert.
    ASSERT_TRUE(editor->AddSceneToEditedScene("res://asset.jscn"));
    Node* inst_root = editor->GetEditedSceneRoot()->GetNodeOrNull(NodePath("AssetRoot"));
    ASSERT_NE(inst_root, nullptr);
    auto* inst_joint = Object::PointerCastTo<Joint3D>(inst_root->GetNodeOrNull(NodePath("Knee")));
    auto* inst_ray = Object::PointerCastTo<RayCastSensor3D>(inst_root->GetNodeOrNull(NodePath("Scanner")));
    ASSERT_NE(inst_joint, nullptr);
    ASSERT_NE(inst_ray, nullptr);

    Variant inst_joint_var(inst_joint);
    VariantCache inst_joint_cache(inst_joint_var);
    PropertyDataModel inst_imp_prop(inst_joint_cache, inst_joint->GetType().get_property("limit_impedance"));
    SequenceContainerDataModel inst_imp_seq(&inst_imp_prop);
    EXPECT_FALSE(inst_imp_seq.SetElementValue(0, Variant(0.98))); // rejected
    EXPECT_FALSE(inst_root->HasPropertyOverride(NodePath("Knee"), "limit_impedance"));
    ASSERT_TRUE(inst_imp_seq.SetElementValue(0, Variant(0.8)));
    EXPECT_TRUE(inst_root->HasPropertyOverride(NodePath("Knee"), "limit_impedance"));
    EXPECT_EQ(inst_imp_prop.GetProvenanceInfo().provenance, PropertyProvenance::AuthoredOverride);

    // Free-length sequence container: RayCastSensor3D::sample_offsets.
    Variant inst_ray_var(inst_ray);
    VariantCache inst_ray_cache(inst_ray_var);
    PropertyDataModel ray_offsets_prop(inst_ray_cache, inst_ray->GetType().get_property("sample_offsets"));
    SequenceContainerDataModel ray_offsets_seq(&ray_offsets_prop);
    EXPECT_TRUE(ray_offsets_seq.CanResize());
    EXPECT_TRUE(ray_offsets_seq.CanAddElement());
    EXPECT_TRUE(ray_offsets_seq.CanRemoveElement());
    EXPECT_TRUE(ray_offsets_seq.CanReorderElements());
    EXPECT_TRUE(ray_offsets_seq.CanClear());
    EXPECT_EQ(ray_offsets_seq.GetSize(), 2u);

    // Reject non-finite Vector3.
    EXPECT_FALSE(ray_offsets_seq.SetElementValue(
            0, Variant(Vector3(std::numeric_limits<RealType>::quiet_NaN(), 0.0, 0.0))));
    EXPECT_EQ(inst_ray->GetSampleOffsets().size(), 2u);

    ASSERT_TRUE(ray_offsets_seq.AppendDefaultElement());
    ASSERT_EQ(ray_offsets_seq.GetSize(), 3u);
    ASSERT_TRUE(ray_offsets_seq.SetElementValue(2, Variant(Vector3(2.0, 3.0, 4.0))));
    ASSERT_TRUE(ray_offsets_seq.MoveElement(2, 0));
    EXPECT_TRUE(inst_ray->GetSampleOffsets()[0].isApprox(Vector3(2.0, 3.0, 4.0)));
    ASSERT_TRUE(ray_offsets_seq.RemoveElement(1));
    ASSERT_EQ(inst_ray->GetSampleOffsets().size(), 2u);
    EXPECT_TRUE(inst_ray->GetSampleOffsets()[0].isApprox(Vector3(2.0, 3.0, 4.0)));
    EXPECT_TRUE(inst_ray->GetSampleOffsets()[1].isApprox(Vector3(1.0, 0.0, 0.0)));

    // Undo / Redo across Remove -> Move -> Set -> Append.
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_EQ(inst_ray->GetSampleOffsets().size(), 3u);
    ASSERT_TRUE(context->RedoSceneCommand());
    EXPECT_EQ(inst_ray->GetSampleOffsets().size(), 2u);

    // Verify EditorInspector exposes limit_impedance, gear, and sample_offsets with container widgets.
    auto* joint_inspector = Object::New<EditorInspector>(inst_joint_var);
    EXPECT_TRUE(ContainsName(joint_inspector->GetVisiblePropertyNames(), "limit_impedance"));
    EXPECT_TRUE(ContainsName(joint_inspector->GetVisiblePropertyNames(), "gear"));
    auto* ray_inspector = Object::New<EditorInspector>(inst_ray_var);
    EXPECT_TRUE(ContainsName(ray_inspector->GetVisiblePropertyNames(), "sample_offsets"));

    // Save world as .jscn v4 and reload; verify container overrides round-trip faithfully.
    ASSERT_TRUE(editor->SaveEditedScene("res://world.jscn"));
    Ref<PackedScene> reloaded_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load("res://world.jscn", "", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(reloaded_scene.IsValid());
    Node* reloaded_world = reloaded_scene->Instantiate();
    ASSERT_NE(reloaded_world, nullptr);
    auto* reloaded_joint = Object::PointerCastTo<Joint3D>(reloaded_world->GetNodeOrNull(NodePath("AssetRoot/Knee")));
    auto* reloaded_ray = Object::PointerCastTo<RayCastSensor3D>(reloaded_world->GetNodeOrNull(NodePath("AssetRoot/Scanner")));
    ASSERT_NE(reloaded_joint, nullptr);
    ASSERT_NE(reloaded_ray, nullptr);
    EXPECT_NEAR(reloaded_joint->GetLimitImpedance()[0], 0.8, 1.0e-5);
    ASSERT_EQ(reloaded_ray->GetSampleOffsets().size(), 2u);
    EXPECT_TRUE(reloaded_ray->GetSampleOffsets()[0].isApprox(Vector3(2.0, 3.0, 4.0)));
    EXPECT_TRUE(reloaded_ray->GetSampleOffsets()[1].isApprox(Vector3(1.0, 0.0, 0.0)));
    Object::Delete(reloaded_world);

    // Revert to Source restores inherited container values.
    ASSERT_TRUE(inst_imp_prop.RevertToSource());
    EXPECT_NEAR(inst_joint->GetLimitImpedance()[0], 0.9, 1.0e-5);
    ASSERT_TRUE(ray_offsets_prop.RevertToSource());
    ASSERT_EQ(inst_ray->GetSampleOffsets().size(), 2u);
    EXPECT_TRUE(inst_ray->GetSampleOffsets()[0].isApprox(Vector3(0.0, 0.0, 0.0)));

    // Play Mode direct write path also enforces limit_impedance validation without mutating edited scene.
    ASSERT_TRUE(editor->StartScenePlaySession());
    auto* live_joint = Object::PointerCastTo<Joint3D>(
            editor->GetActiveSceneRoot()->GetNodeOrNull(NodePath("PlainKnee")));
    ASSERT_NE(live_joint, nullptr);
    Variant live_joint_var(live_joint);
    VariantCache live_joint_cache(live_joint_var);
    PropertyDataModel live_imp_prop(live_joint_cache, live_joint->GetType().get_property("limit_impedance"));
    SequenceContainerDataModel live_imp_seq(&live_imp_prop);
    EXPECT_FALSE(live_imp_seq.SetElementValue(0, Variant(0.99))); // rejected in Play direct path
    EXPECT_NEAR(live_joint->GetLimitImpedance()[0], 0.85, 1.0e-5);
    ASSERT_TRUE(live_imp_seq.SetElementValue(0, Variant(0.75)));
    EXPECT_NEAR(live_joint->GetLimitImpedance()[0], 0.75, 1.0e-5);
    ASSERT_TRUE(editor->StopScene());
    EXPECT_NEAR(plain_joint->GetLimitImpedance()[0], 0.85, 1.0e-5);

    Object::Delete(joint_inspector);
    Object::Delete(ray_inspector);
    tree->GetRoot()->RemoveChild(editor);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
    ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    std::filesystem::remove_all(project_dir);
}

TEST(TestEditorInteractions, P14bAssociativeFixedArrayResourceVectorAndLargePaginationContainers) {
    using namespace gobot;

    const auto project_dir = std::filesystem::temp_directory_path() / "gobot_p14b_assoc_containers_test";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);
    ProjectSettings project_settings;
    ASSERT_TRUE(project_settings.SetProjectPath(project_dir.string()));

    RenderServer render_server;
    SimulationServer simulation;
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    ResourceSaver::AddResourceFormatSaver(scene_saver, true);
    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    tree->GetRoot()->AddChild(editor);
    EngineContext* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);

    auto* node = Object::New<P14BContainerTestNode>();
    node->SetName("ContainerHost");
    std::vector<std::uint32_t> bulk(100);
    for (std::uint32_t i = 0; i < 100; ++i) {
        bulk[i] = i * 2u;
    }
    node->SetBulkIndices(bulk);
    editor->GetEditedSceneRoot()->AddChild(node);

    Variant node_var(node);
    VariantCache node_cache(node_var);

    // 1. Fixed std::array<double, 3>: non-dynamic, editable elements, Undo/Redo works.
    PropertyDataModel fixed_prop(node_cache, node->GetType().get_property("fixed_weights"));
    SequenceContainerDataModel fixed_seq(&fixed_prop);
    EXPECT_FALSE(fixed_seq.IsDynamic());
    EXPECT_FALSE(fixed_seq.CanResize());
    EXPECT_EQ(fixed_seq.GetSize(), 3u);
    ASSERT_TRUE(fixed_seq.SetElementValue(1, Variant(9.5)));
    EXPECT_DOUBLE_EQ(node->GetFixedWeights()[1], 9.5);
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_DOUBLE_EQ(node->GetFixedWeights()[1], 2.0);
    ASSERT_TRUE(context->RedoSceneCommand());
    EXPECT_DOUBLE_EQ(node->GetFixedWeights()[1], 9.5);

    // 2. std::vector<Ref<Material>>: resource references persist via .jscn SubResources.
    PropertyDataModel mats_prop(node_cache, node->GetType().get_property("material_slots"));
    SequenceContainerDataModel mats_seq(&mats_prop);
    auto mat = MakeRef<PBRMaterial3D>();
    mat->SetRoughness(0.35);
    ASSERT_TRUE(mats_seq.InsertElement(0, Variant(Ref<Material>(mat))));
    ASSERT_EQ(node->GetMaterialSlots().size(), 1u);
    EXPECT_EQ(node->GetMaterialSlots()[0].Get(), mat.Get());

    // 3. std::map<std::string, double>: insert, duplicate rejection, set value, rename key, remove, Undo/Redo.
    PropertyDataModel map_prop(node_cache, node->GetType().get_property("named_gains"));
    AssociativeContainerDataModel map_model(&map_prop);
    EXPECT_FALSE(map_model.IsKeyOnlyType());
    EXPECT_EQ(map_model.GetSize(), 2u);
    EXPECT_FALSE(map_model.InsertEntry(Variant(std::string("alpha")), Variant(99.0))); // duplicate rejected
    EXPECT_DOUBLE_EQ(node->GetNamedGains().at("alpha"), 1.5);

    ASSERT_TRUE(map_model.InsertEntry(Variant(std::string("gamma")), Variant(4.5)));
    EXPECT_EQ(node->GetNamedGains().size(), 3u);
    EXPECT_DOUBLE_EQ(node->GetNamedGains().at("gamma"), 4.5);

    ASSERT_TRUE(map_model.SetEntryValue(Variant(std::string("gamma")), Variant(7.25)));
    EXPECT_DOUBLE_EQ(node->GetNamedGains().at("gamma"), 7.25);

    // Non-finite map value rejected.
    EXPECT_FALSE(map_model.SetEntryValue(
            Variant(std::string("gamma")), Variant(std::numeric_limits<double>::infinity())));
    EXPECT_DOUBLE_EQ(node->GetNamedGains().at("gamma"), 7.25);

    // Rename key: duplicate target rejected, unique target succeeds atomically.
    EXPECT_FALSE(map_model.RenameKey(Variant(std::string("gamma")), Variant(std::string("alpha"))));
    ASSERT_TRUE(map_model.RenameKey(Variant(std::string("gamma")), Variant(std::string("delta"))));
    EXPECT_FALSE(node->GetNamedGains().contains("gamma"));
    EXPECT_DOUBLE_EQ(node->GetNamedGains().at("delta"), 7.25);

    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_TRUE(node->GetNamedGains().contains("gamma"));
    EXPECT_FALSE(node->GetNamedGains().contains("delta"));
    ASSERT_TRUE(context->RedoSceneCommand());
    EXPECT_DOUBLE_EQ(node->GetNamedGains().at("delta"), 7.25);

    // 4. std::unordered_map deterministic sorted display order.
    PropertyDataModel umap_prop(node_cache, node->GetType().get_property("unordered_counts"));
    AssociativeContainerDataModel umap_model(&umap_prop);
    const auto sorted_entries = umap_model.GetSortedEntries();
    ASSERT_EQ(sorted_entries.size(), 3u);
    EXPECT_EQ(sorted_entries[0].key.to_string(), "alpha");
    EXPECT_EQ(sorted_entries[1].key.to_string(), "mid");
    EXPECT_EQ(sorted_entries[2].key.to_string(), "zeta");

    // 5. std::set<std::string> key-only operations + duplicate rejection.
    PropertyDataModel set_prop(node_cache, node->GetType().get_property("tag_set"));
    AssociativeContainerDataModel set_model(&set_prop);
    EXPECT_TRUE(set_model.IsKeyOnlyType());
    EXPECT_FALSE(set_model.InsertKey(Variant(std::string("arm"))));
    ASSERT_TRUE(set_model.InsertKey(Variant(std::string("right"))));
    EXPECT_TRUE(node->GetTagSet().contains("right"));
    ASSERT_TRUE(set_model.RenameKey(Variant(std::string("right")), Variant(std::string("wrist"))));
    EXPECT_TRUE(node->GetTagSet().contains("wrist"));
    EXPECT_FALSE(node->GetTagSet().contains("right"));
    ASSERT_TRUE(set_model.RemoveKey(Variant(std::string("left"))));
    EXPECT_FALSE(node->GetTagSet().contains("left"));

    // 6. Save & reload .jscn v4 with sequence, associative, and resource-vector properties.
    ASSERT_TRUE(editor->SaveEditedScene("res://containers.jscn"));
    Ref<PackedScene> loaded = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load("res://containers.jscn", "", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(loaded.IsValid());
    Node* loaded_root = loaded->Instantiate();
    ASSERT_NE(loaded_root, nullptr);
    auto* loaded_node = Object::PointerCastTo<P14BContainerTestNode>(
            loaded_root->GetNodeOrNull(NodePath("ContainerHost")));
    ASSERT_NE(loaded_node, nullptr);
    EXPECT_DOUBLE_EQ(loaded_node->GetFixedWeights()[1], 9.5);
    ASSERT_EQ(loaded_node->GetMaterialSlots().size(), 1u);
    ASSERT_TRUE(loaded_node->GetMaterialSlots()[0].IsValid());
    EXPECT_DOUBLE_EQ(loaded_node->GetNamedGains().at("delta"), 7.25);
    EXPECT_TRUE(loaded_node->GetTagSet().contains("wrist"));
    EXPECT_FALSE(loaded_node->GetTagSet().contains("left"));
    EXPECT_EQ(loaded_node->GetBulkIndices().size(), 100u);
    Object::Delete(loaded_root);

    // 7. Headless ImGui render of all container widgets (including 100-item paginated vector).
    auto* inspector = Object::New<EditorInspector>(node_var);
    tree->GetRoot()->AddChild(inspector);
    ImGuiContext* imgui_ctx = ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = ImVec2(900.0f, 700.0f);
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);
    ImGui::NewFrame();
    ImGui::Begin("P14bContainerRenderTest");
    inspector->OnImGui();
    ImGui::End();
    ImGui::EndFrame();
    ImGui::DestroyContext(imgui_ctx);

    tree->GetRoot()->RemoveChild(inspector);
    Object::Delete(inspector);
    tree->GetRoot()->RemoveChild(editor);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
    ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    std::filesystem::remove_all(project_dir);
}

TEST(TestEditorInteractions, p14_container_imgui_add_button_stable_open_state_and_pagination_clamp) {
    using namespace gobot;

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    Node* edited_root = editor->GetEditedSceneRoot();

    auto* sensor = Object::New<RayCastSensor3D>();
    sensor->SetName("RaySensor");
    sensor->SetSampleOffsets({Vector3(1.0, 0.0, 0.0)});
    edited_root->AddChild(sensor);

    auto* map_node = Object::New<P14BContainerTestNode>();
    map_node->SetName("MapNode");
    edited_root->AddChild(map_node);

    Variant sensor_var(sensor);
    VariantCache sensor_cache(sensor_var);
    auto* seq_editor = Object::New<EditorPropertySequenceContainer>(
            TypeCategory::Array,
            std::make_unique<PropertyDataModel>(
                    sensor_cache,
                    sensor->GetType().get_property("sample_offsets")));

    Variant map_var(map_node);
    VariantCache map_cache(map_var);
    auto* map_editor = Object::New<EditorPropertyAssociativeContainer>(
            TypeCategory::Dictionary,
            std::make_unique<PropertyDataModel>(
                    map_cache,
                    map_node->GetType().get_property("named_gains")));

    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(900.0f, 900.0f);
    while (io.Fonts->Fonts.Size < 2) {
        io.Fonts->AddFontDefault();
    }
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

    ImVec2 seq_origin{0.0f, 0.0f};
    float seq_height = 0.0f;
    float frame_h = 0.0f;
    float header_click_x = 0.0f;
    float add_click_x = 0.0f;
    float next_page_x = 0.0f;
    float page_row_y = 0.0f;

    auto render_seq_frame = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(480.0f, 820.0f), ImGuiCond_Always);
        ImGui::Begin("P14ContainerUI");
        seq_origin = ImGui::GetCursorScreenPos();
        frame_h = ImGui::GetFrameHeight();
        const std::string label = fmt::format("Array [{}]", sensor->GetSampleOffsets().size());
        const ImGuiStyle& st = ImGui::GetStyle();
        const float text_w = ImGui::GetFontSize() + ImGui::CalcTextSize(label.c_str()).x + st.FramePadding.x * 2.0f;
        header_click_x = seq_origin.x + 12.0f;
        add_click_x = seq_origin.x + text_w + st.FramePadding.x + st.ItemSpacing.x +
                      ImGui::CalcTextSize(ICON_MDI_PLUS).x * 0.5f + st.FramePadding.x;

        // Pagination row coordinates when count > 32.
        const float indent_x = seq_origin.x + st.IndentSpacing;
        page_row_y = seq_origin.y + frame_h + st.ItemSpacing.y + ImGui::GetFontSize() * 0.5f;
        const std::string page_text = fmt::format("0-31 / {} (p.1/2)", sensor->GetSampleOffsets().size());
        const float prev_w = ImGui::CalcTextSize("<").x + st.FramePadding.x * 2.0f;
        const float page_text_w = ImGui::CalcTextSize(page_text.c_str()).x;
        next_page_x = indent_x + prev_w + st.ItemSpacing.x + page_text_w + st.ItemSpacing.x +
                      ImGui::CalcTextSize(">").x * 0.5f + st.FramePadding.x;

        seq_editor->OnImGuiContent();
        seq_height = ImGui::GetCursorScreenPos().y - seq_origin.y;
        ImGui::End();
        ImGui::EndFrame();
    };

    auto click_at = [&](float x, float y) {
        io.AddMousePosEvent(x, y);
        render_seq_frame();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        render_seq_frame();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        render_seq_frame();
    };

    render_seq_frame();
    render_seq_frame();
    const float closed_height = seq_height;

    // 1. Clicking '+' while collapsed must append an element and MUST NOT be stolen by header to expand.
    click_at(add_click_x, seq_origin.y + frame_h * 0.5f);
    EXPECT_EQ(sensor->GetSampleOffsets().size(), 2u);
    EXPECT_NEAR(seq_height, closed_height, 2.0f);

    // 2. Clicking header opens the container; clicking '+' again appends AND keeps container open (no collapse on count change).
    click_at(header_click_x, seq_origin.y + frame_h * 0.5f);
    EXPECT_GT(seq_height, closed_height + frame_h);

    click_at(add_click_x, seq_origin.y + frame_h * 0.5f);
    EXPECT_EQ(sensor->GetSampleOffsets().size(), 3u);
    EXPECT_GT(seq_height, closed_height + frame_h * 2.0f);

    // 3. Populate 33 items, navigate to page 2 (index 1), delete item 32 -> drops to 32 items and clamps back to page 0!
    std::vector<Vector3> offsets33;
    offsets33.reserve(33);
    for (int i = 0; i < 33; ++i) {
        offsets33.emplace_back(static_cast<RealType>(i), 0.0, 0.0);
    }
    sensor->SetSampleOffsets(offsets33);
    render_seq_frame();
    EXPECT_EQ(seq_editor->GetCurrentPageIndex(), 0u);

    click_at(next_page_x, page_row_y);
    EXPECT_EQ(seq_editor->GetCurrentPageIndex(), 1u);

    // On page 1 (only item 32), removing item 32 must clamp page_index back to 0 so page isn't empty.
    const float page2_height_before = seq_height;
    ASSERT_TRUE(seq_editor->GetContainerModel().RemoveElement(32));
    render_seq_frame();
    EXPECT_EQ(sensor->GetSampleOffsets().size(), 32u);
    EXPECT_EQ(seq_editor->GetCurrentPageIndex(), 0u);
    EXPECT_GT(seq_height, page2_height_before + frame_h * 10.0f);

    // 4. Associative container also clamps page_index when dropping from 33 entries to 32 entries.
    std::map<std::string, double> gains33;
    for (int i = 0; i < 33; ++i) {
        gains33[fmt::format("k{:02d}", i)] = static_cast<double>(i);
    }
    map_node->SetNamedGains(gains33);
    auto render_map_frame = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(480.0f, 820.0f), ImGuiCond_Always);
        ImGui::Begin("P14MapContainerUI");
        map_editor->OnImGuiContent();
        ImGui::End();
        ImGui::EndFrame();
    };
    render_map_frame();
    ASSERT_TRUE(map_editor->GetContainerModel().RemoveKey(Variant(std::string("k32"))));
    render_map_frame();
    EXPECT_EQ(map_node->GetNamedGains().size(), 32u);
    EXPECT_EQ(map_editor->GetCurrentPageIndex(), 0u);

    Object::Delete(seq_editor);
    Object::Delete(map_editor);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions,
     p14_review_r2_multi_container_axis_atomic_revert_resource_clamp_and_large_array_paging) {
    using namespace gobot;

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    Node* edited_root = editor->GetEditedSceneRoot();
    auto* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);

    // 1. Multi-selection container Vector3 editing must only apply the dragged axis to each target,
    //    preserving untouched axes (Y, Z) per target and merging the drag into one Undo step.
    auto* sensor_a = Object::New<RayCastSensor3D>();
    sensor_a->SetName("RayA");
    sensor_a->SetSampleOffsets({Vector3(1.0, 2.0, 3.0)});
    edited_root->AddChild(sensor_a);

    auto* sensor_b = Object::New<RayCastSensor3D>();
    sensor_b->SetName("RayB");
    sensor_b->SetSampleOffsets({Vector3(4.0, 5.0, 6.0)});
    edited_root->AddChild(sensor_b);

    Variant var_a(sensor_a);
    Variant var_b(sensor_b);
    VariantCache cache_a(var_a);
    VariantCache cache_b(var_b);
    auto multi_offsets_model = std::make_unique<PropertyDataModel>(
            std::vector<VariantCache*>{&cache_a, &cache_b},
            sensor_a->GetType().get_property("sample_offsets"),
            nullptr);
    auto* seq_editor = Object::New<EditorPropertySequenceContainer>(
            TypeCategory::Array, std::move(multi_offsets_model));

    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(900.0f, 900.0f);
    while (io.Fonts->Fonts.Size < 2) {
        io.Fonts->AddFontDefault();
    }
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

    ImVec2 seq_origin{0.0f, 0.0f};
    float frame_h = 0.0f;
    auto render_multi_seq = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(480.0f, 400.0f), ImGuiCond_Always);
        ImGui::Begin("P14MultiSeqDrag");
        seq_origin = ImGui::GetCursorScreenPos();
        frame_h = ImGui::GetFrameHeight();
        seq_editor->OnImGuiContent();
        ImGui::End();
        ImGui::EndFrame();
    };

    render_multi_seq();
    render_multi_seq();
    // Click header to open array.
    io.AddMousePosEvent(seq_origin.x + 12.0f, seq_origin.y + frame_h * 0.5f);
    render_multi_seq();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_multi_seq();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_multi_seq();

    // Drag ONLY the X component of row 0 horizontally across 2 frames.
    const ImGuiStyle& st = ImGui::GetStyle();
    const float row0_y = seq_origin.y + frame_h + st.ItemSpacing.y + frame_h * 0.5f;
    const float label_w = ImGui::CalcTextSize("[0] *").x;
    const float x_drag_start = seq_origin.x + st.IndentSpacing + label_w + st.ItemSpacing.x + 16.0f;

    io.AddMousePosEvent(x_drag_start, row0_y);
    render_multi_seq();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_multi_seq();
    io.AddMousePosEvent(x_drag_start + 25.0f, row0_y);
    render_multi_seq();
    io.AddMousePosEvent(x_drag_start + 50.0f, row0_y);
    render_multi_seq();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_multi_seq();

    const Vector3 a_after = sensor_a->GetSampleOffsets()[0];
    const Vector3 b_after = sensor_b->GetSampleOffsets()[0];
    EXPECT_GT(a_after.x(), 1.5);
    EXPECT_NEAR(a_after.x(), b_after.x(), 1.0e-5);
    EXPECT_NEAR(a_after.y(), 2.0, 1.0e-5);
    EXPECT_NEAR(a_after.z(), 3.0, 1.0e-5);
    EXPECT_NEAR(b_after.y(), 5.0, 1.0e-5) << "Multi-select container X drag must not clobber target B's Y.";
    EXPECT_NEAR(b_after.z(), 6.0, 1.0e-5) << "Multi-select container X drag must not clobber target B's Z.";

    // Single Undo must revert the entire multi-frame drag on both sensors back to original vectors.
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_TRUE(sensor_a->GetSampleOffsets()[0].isApprox(Vector3(1.0, 2.0, 3.0), 1.0e-5));
    EXPECT_TRUE(sensor_b->GetSampleOffsets()[0].isApprox(Vector3(4.0, 5.0, 6.0), 1.0e-5));
    EXPECT_FALSE(context->CanUndoSceneCommand());

    // Also verify associative container per-component multi-target edit preserves untouched axes.
    auto* map_a = Object::New<P14BContainerTestNode>();
    map_a->SetName("MapA");
    map_a->SetNamedOffsets({{"p0", Vector3(1.0, 2.0, 3.0)}});
    edited_root->AddChild(map_a);

    auto* map_b = Object::New<P14BContainerTestNode>();
    map_b->SetName("MapB");
    map_b->SetNamedOffsets({{"p0", Vector3(4.0, 5.0, 6.0)}});
    edited_root->AddChild(map_b);

    Variant map_var_a(map_a);
    Variant map_var_b(map_b);
    VariantCache map_cache_a(map_var_a);
    VariantCache map_cache_b(map_var_b);
    PropertyDataModel multi_map_prop(
            std::vector<VariantCache*>{&map_cache_a, &map_cache_b},
            map_a->GetType().get_property("named_offsets"),
            nullptr);
    AssociativeContainerDataModel multi_map_model(&multi_map_prop);
    ASSERT_TRUE(multi_map_model.SetEntryValueComponents(
            Variant(std::string("p0")), Variant(Vector3(9.5, 2.0, 3.0)), 1u << 0u, false, 0));
    EXPECT_TRUE(map_a->GetNamedOffsets().at("p0").isApprox(Vector3(9.5, 2.0, 3.0), 1.0e-5));
    EXPECT_TRUE(map_b->GetNamedOffsets().at("p0").isApprox(Vector3(9.5, 5.0, 6.0), 1.0e-5));
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_TRUE(map_a->GetNamedOffsets().at("p0").isApprox(Vector3(1.0, 2.0, 3.0), 1.0e-5));
    EXPECT_TRUE(map_b->GetNamedOffsets().at("p0").isApprox(Vector3(4.0, 5.0, 6.0), 1.0e-5));

    // 2. Batch RevertToSource inside an already-open outer transaction must roll back completely
    //    when a later target rejects clearing, while preserving unrelated outer transaction edits.
    auto* proto_light = Object::New<P14SilentRejectSpotLight3D>();
    proto_light->SetName("SpotProto");
    proto_light->SetOuterAngle(static_cast<RealType>(40.0));
    proto_light->SetInnerAngle(static_cast<RealType>(25.0));
    Ref<PackedScene> light_scene = MakeRef<PackedScene>();
    ASSERT_TRUE(light_scene->Pack(proto_light));
    Object::Delete(proto_light);

    auto* inst_a = Object::PointerCastTo<P14SilentRejectSpotLight3D>(light_scene->Instantiate());
    auto* inst_b = Object::PointerCastTo<P14SilentRejectSpotLight3D>(light_scene->Instantiate());
    ASSERT_NE(inst_a, nullptr);
    ASSERT_NE(inst_b, nullptr);
    inst_a->SetName("SpotInstA");
    inst_a->SetSceneInstance(light_scene);
    inst_b->SetName("SpotInstB");
    inst_b->SetSceneInstance(light_scene);
    edited_root->AddChild(inst_a);
    edited_root->AddChild(inst_b);

    ASSERT_TRUE(inst_a->SetPropertyOverride(NodePath("."), "outer_angle", Variant(static_cast<RealType>(20.0))));
    ASSERT_TRUE(inst_b->SetPropertyOverride(NodePath("."), "outer_angle", Variant(static_cast<RealType>(20.0))));
    // Allow provenance inspection to include inst_b in the batch, then reject inside ClearPropertyOverride().
    inst_b->SetAllowCanEditChecks(1);

    auto* unrelated = Object::New<Node3D>();
    unrelated->SetName("UnrelatedNode");
    edited_root->AddChild(unrelated);

    Variant ia_var(inst_a);
    Variant ib_var(inst_b);
    VariantCache ia_cache(ia_var);
    VariantCache ib_cache(ib_var);
    PropertyDataModel multi_revert_model(
            std::vector<VariantCache*>{&ia_cache, &ib_cache},
            inst_a->GetType().get_property("outer_angle"),
            nullptr);

    ASSERT_TRUE(context->BeginSceneTransaction("OuterEditTx"));
    ASSERT_TRUE(context->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            unrelated->GetInstanceId(), "position", Variant(Vector3(7.0, 0.0, 0.0)))));
    EXPECT_FALSE(multi_revert_model.RevertToSource());
    EXPECT_TRUE(inst_a->HasPropertyOverride(NodePath("."), "outer_angle"))
            << "Failed batch RevertToSource inside outer transaction must roll back first instance override.";
    EXPECT_NEAR(inst_a->GetOuterAngle(), 20.0, 1.0e-5);
    EXPECT_TRUE(inst_b->HasPropertyOverride(NodePath("."), "outer_angle"));
    EXPECT_NEAR(inst_b->GetOuterAngle(), 20.0, 1.0e-5);
    ASSERT_TRUE(context->IsInSceneTransaction());
    ASSERT_TRUE(context->CommitSceneTransaction());
    EXPECT_TRUE(unrelated->GetPosition().isApprox(Vector3(7.0, 0.0, 0.0), 1.0e-5));
    EXPECT_TRUE(inst_a->HasPropertyOverride(NodePath("."), "outer_angle"));
    EXPECT_NEAR(inst_a->GetOuterAngle(), 20.0, 1.0e-5);

    // 3. Valid resource clamping onto the current value must succeed (not be misclassified as silent reject),
    //    while genuinely invalid values must still be rejected.
    auto pbr = MakeRef<PBRMaterial3D>();
    pbr->SetMetallic(static_cast<RealType>(1.0));
    Variant effective;
    EXPECT_TRUE(Node::ApplyValidatedPropertyValue(
            pbr.Get(), "metallic", Variant(static_cast<RealType>(1.5)), &effective));
    EXPECT_NEAR(effective.convert<RealType>(), 1.0, 1.0e-5);
    EXPECT_NEAR(pbr->GetMetallic(), 1.0, 1.0e-5);

    pbr->SetMetallic(static_cast<RealType>(0.0));
    Variant pbr_var(pbr.Get());
    VariantCache pbr_cache(pbr_var);
    PropertyDataModel pbr_metallic_model(pbr_cache, pbr->GetType().get_property("metallic"));
    EXPECT_TRUE(pbr_metallic_model.SetValue(Variant(static_cast<RealType>(-0.5)), false));
    EXPECT_NEAR(pbr->GetMetallic(), 0.0, 1.0e-5);

    auto box_mesh = MakeRef<BoxMesh>();
    box_mesh->SetSize(Vector3(0.0, 1.0, 1.0));
    EXPECT_TRUE(Node::ApplyValidatedPropertyValue(
            box_mesh.Get(), "size", Variant(Vector3(-2.0, 1.0, 1.0)), &effective));
    EXPECT_TRUE(box_mesh->GetSize().isApprox(Vector3(0.0, 1.0, 1.0), 1.0e-5));

    auto cyl_mesh = MakeRef<CylinderMesh>();
    cyl_mesh->SetRadialSegments(3);
    EXPECT_TRUE(Node::ApplyValidatedPropertyValue(cyl_mesh.Get(), "radial_segments", Variant(1), &effective));
    EXPECT_EQ(cyl_mesh->GetRadialSegments(), 3);
    EXPECT_FALSE(Node::ApplyValidatedPropertyValue(
            cyl_mesh.Get(), "radius", Variant(static_cast<RealType>(-1.0)), &effective));

    auto phys_mat = MakeRef<PhysicsMaterial3D>();
    EXPECT_FALSE(Node::ApplyValidatedPropertyValue(
            phys_mat.Get(), "contact_impedance",
            Variant(std::vector<RealType>{0.9, 0.95, 0.001}), &effective));
    EXPECT_TRUE(Node::ApplyValidatedPropertyValue(
            phys_mat.Get(), "contact_impedance",
            Variant(std::vector<RealType>{0.85, 0.95, 0.001, 0.5, 2.0}), &effective));

    auto box_shape = MakeRef<BoxShape3D>();
    EXPECT_FALSE(Node::ApplyValidatedPropertyValue(
            box_shape.Get(), "size", Variant(Vector3(-1.0, 1.0, 1.0)), &effective));
    auto sphere_shape = MakeRef<SphereShape3D>();
    EXPECT_FALSE(Node::ApplyValidatedPropertyValue(
            sphere_shape.Get(), "radius", Variant(-0.25f), &effective));

    // 4. Large 1,000,000-element sequence container paged rendering must snapshot once per frame
    //    instead of copying the entire array on every visible row.
    auto* bulk_node = Object::New<P14BContainerTestNode>();
    bulk_node->SetName("BulkNode");
    std::vector<std::uint32_t> million_indices(1'000'000u);
    for (std::uint32_t k = 0; k < 1'000'000u; ++k) {
        million_indices[k] = k;
    }
    bulk_node->SetBulkIndices(million_indices);
    edited_root->AddChild(bulk_node);

    Variant bulk_var(bulk_node);
    VariantCache bulk_cache(bulk_var);
    auto* bulk_editor = Object::New<EditorPropertySequenceContainer>(
            TypeCategory::Array,
            std::make_unique<PropertyDataModel>(
                    bulk_cache,
                    bulk_node->GetType().get_property("bulk_indices")));

    ImVec2 bulk_origin{0.0f, 0.0f};
    auto render_bulk_frame = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(480.0f, 820.0f), ImGuiCond_Always);
        ImGui::Begin("P14LargeArrayPaging");
        bulk_origin = ImGui::GetCursorScreenPos();
        frame_h = ImGui::GetFrameHeight();
        bulk_editor->OnImGuiContent();
        ImGui::End();
        ImGui::EndFrame();
    };

    render_bulk_frame();
    // Open header so all 32 paginated rows render.
    io.AddMousePosEvent(bulk_origin.x + 12.0f, bulk_origin.y + frame_h * 0.5f);
    render_bulk_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_bulk_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_bulk_frame();

    bulk_node->ResetBulkIndicesGetterCalls();
    render_bulk_frame();
    EXPECT_EQ(bulk_node->GetBulkIndicesGetterCalls(), 1)
            << "Rendering a 32-row page of a 1,000,000-element array must snapshot the container once per frame.";

    Object::Delete(bulk_editor);
    Object::Delete(seq_editor);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions,
     p14_review_r3_readonly_primary_drag_accumulation_and_large_map_paging) {
    using namespace gobot;

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    Node* edited_root = editor->GetEditedSceneRoot();
    auto* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);

    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(900.0f, 900.0f);
    while (io.Fonts->Fonts.Size < 2) {
        io.Fonts->AddFontDefault();
    }
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

    // 1. Sequence container multi-select with READ-ONLY primary (X=1) and WRITABLE secondary (X=4):
    //    dragging +20 px on two consecutive frames must accumulate on the writable target without stalling.
    auto* seq_primary = Object::New<P14BContainerTestNode>();
    seq_primary->SetName("SeqLockedPrimary");
    seq_primary->SetVecItems({Vector3(1.0, 2.0, 3.0)});
    seq_primary->SetLockEdits(true);
    edited_root->AddChild(seq_primary);

    auto* seq_secondary = Object::New<P14BContainerTestNode>();
    seq_secondary->SetName("SeqWritableSecondary");
    seq_secondary->SetVecItems({Vector3(4.0, 5.0, 6.0)});
    edited_root->AddChild(seq_secondary);

    Variant seq_var_a(seq_primary);
    Variant seq_var_b(seq_secondary);
    VariantCache seq_cache_a(seq_var_a);
    VariantCache seq_cache_b(seq_var_b);
    auto seq_prop = std::make_unique<PropertyDataModel>(
            std::vector<VariantCache*>{&seq_cache_a, &seq_cache_b},
            seq_primary->GetType().get_property("vec_items"),
            nullptr);
    auto* seq_editor = Object::New<EditorPropertySequenceContainer>(
            TypeCategory::Array, std::move(seq_prop));

    ImVec2 seq_origin{0.0f, 0.0f};
    float frame_h = 0.0f;
    auto render_seq = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(480.0f, 400.0f), ImGuiCond_Always);
        ImGui::Begin("P14R3ReadOnlyPrimarySeq");
        seq_origin = ImGui::GetCursorScreenPos();
        frame_h = ImGui::GetFrameHeight();
        seq_editor->OnImGuiContent();
        ImGui::End();
        ImGui::EndFrame();
    };

    render_seq();
    render_seq();
    io.AddMousePosEvent(seq_origin.x + 12.0f, seq_origin.y + frame_h * 0.5f);
    render_seq();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_seq();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_seq();

    const ImGuiStyle& st = ImGui::GetStyle();
    const float seq_row0_y = seq_origin.y + frame_h + st.ItemSpacing.y + frame_h * 0.5f;
    const float seq_label_w = ImGui::CalcTextSize("[0] *").x;
    const float seq_x_start = seq_origin.x + st.IndentSpacing + seq_label_w + st.ItemSpacing.x + 16.0f;

    io.AddMousePosEvent(seq_x_start, seq_row0_y);
    render_seq();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_seq();
    io.AddMousePosEvent(seq_x_start + 20.0f, seq_row0_y);
    render_seq();
    const double seq_x_frame1 = seq_secondary->GetVecItems()[0].x();

    io.AddMousePosEvent(seq_x_start + 40.0f, seq_row0_y);
    render_seq();
    const double seq_x_frame2 = seq_secondary->GetVecItems()[0].x();

    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_seq();

    EXPECT_TRUE(seq_primary->GetVecItems()[0].isApprox(Vector3(1.0, 2.0, 3.0), 1.0e-5))
            << "Locked primary container target must not be mutated.";
    EXPECT_GT(seq_x_frame1, 4.5);
    EXPECT_GT(seq_x_frame2, seq_x_frame1 + 0.5)
            << "Second drag frame must accumulate instead of resetting to locked primary value.";
    EXPECT_NEAR(seq_secondary->GetVecItems()[0].y(), 5.0, 1.0e-5);
    EXPECT_NEAR(seq_secondary->GetVecItems()[0].z(), 6.0, 1.0e-5);

    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_TRUE(seq_secondary->GetVecItems()[0].isApprox(Vector3(4.0, 5.0, 6.0), 1.0e-5));
    EXPECT_FALSE(context->CanUndoSceneCommand());

    // 2. Associative container multi-select with READ-ONLY primary and WRITABLE secondary:
    //    dragging map entry X across two frames must also accumulate cleanly.
    auto* map_primary = Object::New<P14BContainerTestNode>();
    map_primary->SetName("MapLockedPrimary");
    map_primary->SetNamedOffsets({{"p0", Vector3(1.0, 2.0, 3.0)}});
    map_primary->SetLockEdits(true);
    edited_root->AddChild(map_primary);

    auto* map_secondary = Object::New<P14BContainerTestNode>();
    map_secondary->SetName("MapWritableSecondary");
    map_secondary->SetNamedOffsets({{"p0", Vector3(4.0, 5.0, 6.0)}});
    edited_root->AddChild(map_secondary);

    Variant map_var_a(map_primary);
    Variant map_var_b(map_secondary);
    VariantCache map_cache_a(map_var_a);
    VariantCache map_cache_b(map_var_b);
    auto map_prop = std::make_unique<PropertyDataModel>(
            std::vector<VariantCache*>{&map_cache_a, &map_cache_b},
            map_primary->GetType().get_property("named_offsets"),
            nullptr);
    auto* map_editor = Object::New<EditorPropertyAssociativeContainer>(
            TypeCategory::Dictionary, std::move(map_prop));

    ImVec2 map_origin{0.0f, 0.0f};
    float map_avail_w = 0.0f;
    auto render_map = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(480.0f, 400.0f), ImGuiCond_Always);
        ImGui::Begin("P14R3ReadOnlyPrimaryMap");
        map_origin = ImGui::GetCursorScreenPos();
        map_avail_w = ImGui::GetContentRegionAvail().x;
        frame_h = ImGui::GetFrameHeight();
        map_editor->OnImGuiContent();
        ImGui::End();
        ImGui::EndFrame();
    };

    render_map();
    render_map();
    io.AddMousePosEvent(map_origin.x + 12.0f, map_origin.y + frame_h * 0.5f);
    render_map();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_map();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_map();

    // Row 0 sits below header + "New key..." Add row.
    const float map_row0_y = map_origin.y + (frame_h + st.ItemSpacing.y) * 2.0f + frame_h * 0.5f;
    const float inner_avail = std::max(
            40.0f,
            (map_avail_w - st.IndentSpacing) - (frame_h + st.ItemInnerSpacing.x));
    const float key_w = std::max(40.0f, inner_avail * 0.38f);
    const float map_x_start = map_origin.x + st.IndentSpacing + key_w + st.ItemInnerSpacing.x + 16.0f;

    io.AddMousePosEvent(map_x_start, map_row0_y);
    render_map();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_map();
    io.AddMousePosEvent(map_x_start + 20.0f, map_row0_y);
    render_map();
    const double map_x_frame1 = map_secondary->GetNamedOffsets().at("p0").x();

    io.AddMousePosEvent(map_x_start + 40.0f, map_row0_y);
    render_map();
    const double map_x_frame2 = map_secondary->GetNamedOffsets().at("p0").x();

    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_map();

    EXPECT_TRUE(map_primary->GetNamedOffsets().at("p0").isApprox(Vector3(1.0, 2.0, 3.0), 1.0e-5));
    EXPECT_GT(map_x_frame1, 4.5);
    EXPECT_GT(map_x_frame2, map_x_frame1 + 0.5);
    EXPECT_NEAR(map_secondary->GetNamedOffsets().at("p0").y(), 5.0, 1.0e-5);
    EXPECT_NEAR(map_secondary->GetNamedOffsets().at("p0").z(), 6.0, 1.0e-5);

    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_TRUE(map_secondary->GetNamedOffsets().at("p0").isApprox(Vector3(4.0, 5.0, 6.0), 1.0e-5));
    EXPECT_FALSE(context->CanUndoSceneCommand());

    // 3. Regular Vector3 multi-select with READ-ONLY primary and WRITABLE secondary starting at equal value:
    //    dragging X across two frames must stay active (not flip to mixed input mid-drag) and accumulate.
    auto* vec_primary = Object::New<P14BContainerTestNode>();
    vec_primary->SetName("VecLockedPrimary");
    vec_primary->SetPosition(Vector3(1.0, 2.0, 3.0));
    vec_primary->SetLockEdits(true);
    edited_root->AddChild(vec_primary);

    auto* vec_secondary = Object::New<P14BContainerTestNode>();
    vec_secondary->SetName("VecWritableSecondary");
    vec_secondary->SetPosition(Vector3(1.0, 2.0, 3.0));
    edited_root->AddChild(vec_secondary);

    Variant vec_var_a(vec_primary);
    Variant vec_var_b(vec_secondary);
    VariantCache vec_cache_a(vec_var_a);
    VariantCache vec_cache_b(vec_var_b);
    auto vec_prop = std::make_unique<PropertyDataModel>(
            std::vector<VariantCache*>{&vec_cache_a, &vec_cache_b},
            vec_primary->GetType().get_property("position"),
            nullptr);
    const TypeCategory pos_category = GetTypeCategory(vec_primary->GetType().get_property("position").get_type());
    auto* vec_editor = Object::New<EditorPropertyVector3>(
            pos_category, std::move(vec_prop));

    ImVec2 vec_origin{0.0f, 0.0f};
    auto render_vec = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(480.0f, 200.0f), ImGuiCond_Always);
        ImGui::Begin("P14R3ReadOnlyPrimaryVec3");
        vec_origin = ImGui::GetCursorScreenPos();
        frame_h = ImGui::GetFrameHeight();
        vec_editor->OnImGuiContent();
        ImGui::End();
        ImGui::EndFrame();
    };

    render_vec();
    render_vec();
    const float vec_y = vec_origin.y + frame_h * 0.5f;
    const float vec_x_start = vec_origin.x + (frame_h + 3.0f) + 16.0f;

    io.AddMousePosEvent(vec_x_start, vec_y);
    render_vec();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_vec();
    io.AddMousePosEvent(vec_x_start + 20.0f, vec_y);
    render_vec();
    const double vec_x_frame1 = vec_secondary->GetPosition().x();

    io.AddMousePosEvent(vec_x_start + 40.0f, vec_y);
    render_vec();
    const double vec_x_frame2 = vec_secondary->GetPosition().x();

    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_vec();

    EXPECT_TRUE(vec_primary->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), 1.0e-5));
    EXPECT_GT(vec_x_frame1, 1.5);
    EXPECT_GT(vec_x_frame2, vec_x_frame1 + 0.5);
    EXPECT_NEAR(vec_secondary->GetPosition().y(), 2.0, 1.0e-5);
    EXPECT_NEAR(vec_secondary->GetPosition().z(), 3.0, 1.0e-5);

    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_TRUE(vec_secondary->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), 1.0e-5));
    EXPECT_FALSE(context->CanUndoSceneCommand());

    // 4. Large associative container paging (100,000 entries):
    //    verify exact sorted page slices for both std::map and std::unordered_map,
    //    single getter snapshot per frame, and fast page queries.
    auto* large_map_node = Object::New<P14BContainerTestNode>();
    large_map_node->SetName("LargeMapNode");
    constexpr std::size_t kLargeMapSize = 100'000u;
    std::map<std::string, double> large_ordered;
    std::unordered_map<std::string, int> large_unordered;
    large_unordered.reserve(kLargeMapSize);
    for (std::size_t i = 0; i < kLargeMapSize; ++i) {
        const std::string key = fmt::format("k{:06d}", i);
        large_ordered.emplace(key, static_cast<double>(i));
        large_unordered.emplace(key, static_cast<int>(i));
    }
    large_map_node->SetNamedGains(large_ordered);
    large_map_node->SetUnorderedCounts(large_unordered);
    edited_root->AddChild(large_map_node);

    Variant large_var(large_map_node);
    VariantCache large_cache(large_var);
    PropertyDataModel ordered_prop(large_cache, large_map_node->GetType().get_property("named_gains"));
    AssociativeContainerDataModel ordered_model(&ordered_prop);
    {
        AssociativeContainerDataModel::ScopedReadSnapshot snap(&ordered_model);
        std::size_t total = 0;
        const auto p0 = ordered_model.GetSortedEntriesPage(0, 32, &total);
        EXPECT_EQ(total, kLargeMapSize);
        ASSERT_EQ(p0.size(), 32u);
        EXPECT_EQ(p0.front().key.to_string(), "k000000");
        EXPECT_DOUBLE_EQ(p0.front().value.to_double(), 0.0);
        EXPECT_EQ(p0.back().key.to_string(), "k000031");
        EXPECT_DOUBLE_EQ(p0.back().value.to_double(), 31.0);

        const auto p_last = ordered_model.GetSortedEntriesPage(kLargeMapSize - 32u, 32, &total);
        ASSERT_EQ(p_last.size(), 32u);
        EXPECT_EQ(p_last.front().key.to_string(), "k099968");
        EXPECT_EQ(p_last.back().key.to_string(), "k099999");
    }

    PropertyDataModel unordered_prop(large_cache, large_map_node->GetType().get_property("unordered_counts"));
    AssociativeContainerDataModel unordered_model(&unordered_prop);
    {
        AssociativeContainerDataModel::ScopedReadSnapshot snap(&unordered_model);
        std::size_t total = 0;
        const auto p0 = unordered_model.GetSortedEntriesPage(0, 32, &total);
        EXPECT_EQ(total, kLargeMapSize);
        ASSERT_EQ(p0.size(), 32u);
        EXPECT_EQ(p0.front().key.to_string(), "k000000");
        EXPECT_EQ(p0.front().value.to_int32(), 0);
        EXPECT_EQ(p0.back().key.to_string(), "k000031");
        EXPECT_EQ(p0.back().value.to_int32(), 31);

        const auto p_mid = unordered_model.GetSortedEntriesPage(50'000u, 32, &total);
        ASSERT_EQ(p_mid.size(), 32u);
        EXPECT_EQ(p_mid.front().key.to_string(), "k050000");
        EXPECT_EQ(p_mid.front().value.to_int32(), 50000);
        EXPECT_EQ(p_mid.back().key.to_string(), "k050031");
        EXPECT_EQ(p_mid.back().value.to_int32(), 50031);
    }

    // Verify rendering an open page of the 100k map snapshots once per frame.
    auto* large_map_editor = Object::New<EditorPropertyAssociativeContainer>(
            TypeCategory::Dictionary,
            std::make_unique<PropertyDataModel>(
                    large_cache,
                    large_map_node->GetType().get_property("named_gains")));
    ImVec2 large_origin{0.0f, 0.0f};
    auto render_large_map = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(480.0f, 820.0f), ImGuiCond_Always);
        ImGui::Begin("P14R3LargeMapPaging");
        large_origin = ImGui::GetCursorScreenPos();
        frame_h = ImGui::GetFrameHeight();
        large_map_editor->OnImGuiContent();
        ImGui::End();
        ImGui::EndFrame();
    };
    render_large_map();
    io.AddMousePosEvent(large_origin.x + 12.0f, large_origin.y + frame_h * 0.5f);
    render_large_map();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_large_map();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_large_map();

    large_map_node->ResetNamedGainsGetterCalls();
    render_large_map();
    EXPECT_EQ(large_map_node->GetNamedGainsGetterCalls(), 1);

    // FormatVariantPreview on a 100k map must return exact first 3 entries.
    const std::string ordered_preview = PropertyDataModel::FormatVariantPreview(Variant(large_ordered), 128);
    EXPECT_NE(ordered_preview.find("\"k000000\""), std::string::npos);
    EXPECT_NE(ordered_preview.find("\"k000002\""), std::string::npos);
    EXPECT_NE(ordered_preview.find("100000 entries"), std::string::npos);

    Object::Delete(large_map_editor);
    Object::Delete(vec_editor);
    Object::Delete(map_editor);
    Object::Delete(seq_editor);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions, p14_review_r4_assoc_exact_key_order_nan_heap_and_long_key_drag_undo) {
    using namespace gobot;
    // 1. Exact 64-bit unsigned integer key ordering across bounded-heap and nth_element pages.
    {
        constexpr std::uint64_t kBase = std::uint64_t{1} << 63;
        std::unordered_map<std::uint64_t, int> values;
        for (int index = 0; index < 128; ++index) {
            values.emplace(kBase + static_cast<std::uint64_t>(index), index);
        }
        Variant input(values);
        VariantCache cache(input);
        AssociativeContainerDataModel model(cache);

        std::set<std::uint64_t> seen;
        for (std::size_t offset = 0; offset < values.size(); offset += 32) {
            std::size_t total = 0;
            const auto entries = model.GetSortedEntriesPage(offset, 32, &total);
            EXPECT_EQ(total, values.size());
            ASSERT_EQ(entries.size(), 32u);
            for (std::size_t row = 0; row < entries.size(); ++row) {
                const std::uint64_t key = entries[row].key.to_uint64();
                EXPECT_EQ(key, kBase + offset + row);
                EXPECT_EQ(entries[row].value.to_int32(), static_cast<int>(offset + row));
                seen.insert(key);
            }
        }
        EXPECT_EQ(seen.size(), values.size());

        const std::string preview = PropertyDataModel::FormatVariantPreview(input, 128);
        EXPECT_NE(preview.find("9223372036854...: 0"), std::string::npos) << preview;
        EXPECT_NE(preview.find(": 1"), std::string::npos) << preview;
        EXPECT_NE(preview.find(": 2"), std::string::npos) << preview;
    }

    // 2. Exact 64-bit signed integer key ordering (high positive and low negative values).
    {
        constexpr std::int64_t kHighBase = std::int64_t{1} << 62;
        constexpr std::int64_t kLowBase = std::numeric_limits<std::int64_t>::min() + 1000;
        std::unordered_map<std::int64_t, int> values;
        std::vector<std::int64_t> expected_keys;
        for (int i = 0; i < 64; ++i) {
            const std::int64_t lo = kLowBase + i;
            const std::int64_t hi = kHighBase + i;
            values.emplace(lo, i);
            values.emplace(hi, 64 + i);
            expected_keys.push_back(lo);
            expected_keys.push_back(hi);
        }
        std::sort(expected_keys.begin(), expected_keys.end());
        Variant input(values);
        VariantCache cache(input);
        AssociativeContainerDataModel model(cache);

        std::size_t idx = 0;
        for (std::size_t offset = 0; offset < values.size(); offset += 32) {
            const auto entries = model.GetSortedEntriesPage(offset, 32);
            ASSERT_EQ(entries.size(), 32u);
            for (const auto& entry : entries) {
                EXPECT_EQ(entry.key.to_int64(), expected_keys[idx++]);
            }
        }
        EXPECT_EQ(idx, expected_keys.size());
    }

    // 3. NaN keys must sort after all finite keys in both bounded-heap and nth_element paths,
    //    and every entry (including duplicate NaN keys) must partition cleanly across pages.
    {
        std::unordered_map<double, int> values;
        values.reserve(200);
        const double nan_key = std::numeric_limits<double>::quiet_NaN();
        const auto nan_bucket = values.bucket(nan_key);
        double min_finite = -1.0;
        for (int index = 0; values.size() < 160u; ++index) {
            if (values.bucket(static_cast<double>(index)) == nan_bucket) {
                continue;
            }
            if (values.empty()) {
                min_finite = static_cast<double>(index);
            }
            values.emplace(static_cast<double>(index), index);
        }
        for (int index = 0; index < 40; ++index) {
            values.emplace(nan_key, 10000 + index);
        }
        ASSERT_EQ(values.size(), 200u);
        ASSERT_TRUE(std::isnan(values.begin()->first));

        Variant input(values);
        VariantCache cache(input);
        AssociativeContainerDataModel model(cache);

        std::set<int> seen_payloads;
        std::size_t finite_seen = 0;
        std::size_t nan_seen = 0;
        double prev_finite = -std::numeric_limits<double>::infinity();
        for (std::size_t offset = 0; offset < values.size(); offset += 32) {
            const auto entries = model.GetSortedEntriesPage(offset, 32);
            ASSERT_EQ(entries.size(), std::min<std::size_t>(32u, values.size() - offset));
            if (offset == 0) {
                EXPECT_DOUBLE_EQ(entries.front().key.to_double(), min_finite);
            }
            for (const auto& entry : entries) {
                const double k = entry.key.to_double();
                if (std::isnan(k)) {
                    EXPECT_EQ(finite_seen, 160u) << "All finite keys must precede NaN keys";
                    ++nan_seen;
                } else {
                    EXPECT_EQ(nan_seen, 0u);
                    EXPECT_GT(k, prev_finite);
                    prev_finite = k;
                    ++finite_seen;
                }
                seen_payloads.insert(entry.value.to_int32());
            }
        }
        EXPECT_EQ(finite_seen, 160u);
        EXPECT_EQ(nan_seen, 40u);
        EXPECT_EQ(seen_payloads.size(), values.size());

        const std::string preview = PropertyDataModel::FormatVariantPreview(input, 128);
        EXPECT_EQ(preview.find("nan"), std::string::npos);
        EXPECT_EQ(preview.find("NaN"), std::string::npos);
    }

    // 4. Map drag gesture identity uses exact entry keys, not truncated sort_key previews:
    //    two long keys sharing the same 128-char preview must keep a multi-frame drag as 1 Undo step.
    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    EngineContext* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);
    Node* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);

    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(900.0f, 900.0f);
    while (io.Fonts->Fonts.Size < 2) {
        io.Fonts->AddFontDefault();
    }
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

    const std::string prefix(150, 'a');
    const std::string key_a = prefix + 'a';
    const std::string key_b = prefix + 'b';
    auto* node = Object::New<P14BContainerTestNode>();
    node->SetName("LongKeyMapNode");
    edited_root->AddChild(node);
    node->SetNamedOffsets({{key_a, Vector3(1.0, 2.0, 3.0)}, {key_b, Vector3(4.0, 5.0, 6.0)}});

    Variant node_var(node);
    VariantCache node_cache(node_var);
    auto prop = std::make_unique<PropertyDataModel>(node_cache, node->GetType().get_property("named_offsets"));
    AssociativeContainerDataModel model(prop.get());
    const auto initial_entries = model.GetSortedEntriesPage(0, 2);
    ASSERT_EQ(initial_entries.size(), 2u);
    ASSERT_EQ(initial_entries[0].sort_key, initial_entries[1].sort_key);

    auto* widget = Object::New<EditorPropertyAssociativeContainer>(TypeCategory::Dictionary, std::move(prop));
    ImVec2 first_component{0.0f, 0.0f};
    auto draw = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(520.0f, 400.0f), ImGuiCond_Always);
        ImGui::Begin("P14R4LongKeyMapDrag");
        const ImVec2 origin = ImGui::GetCursorScreenPos();
        const ImGuiStyle& style = ImGui::GetStyle();
        const float row_h = ImGui::GetFrameHeight();
        const float button_w = model.CanRemoveEntry() ? (row_h + style.ItemInnerSpacing.x) : 0.0f;
        const float avail_w = ImGui::GetContentRegionAvail().x - style.IndentSpacing - button_w;
        const float key_w = std::max(40.0f, avail_w * 0.38f);
        const float row_index = model.CanAddEntry() ? 2.0f : 1.0f;
        first_component = ImVec2(origin.x + style.IndentSpacing + key_w + style.ItemInnerSpacing.x + 16.0f,
                                 origin.y + row_index * (row_h + style.ItemSpacing.y) + row_h * 0.5f);
        ImGui::SetNextItemOpen(true, ImGuiCond_Always);
        widget->OnImGuiContent();
        ImGui::End();
        ImGui::EndFrame();
    };

    draw();
    io.AddMousePosEvent(first_component.x, first_component.y);
    draw();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    draw();
    io.AddMousePosEvent(first_component.x + 20.0f, first_component.y);
    draw();
    const double first_x = node->GetNamedOffsets().at(key_a).x();
    io.AddMousePosEvent(first_component.x + 40.0f, first_component.y);
    draw();
    const double second_x = node->GetNamedOffsets().at(key_a).x();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    draw();

    EXPECT_GT(first_x, 1.0);
    EXPECT_GT(second_x, first_x);
    EXPECT_DOUBLE_EQ(node->GetNamedOffsets().at(key_b).x(), 4.0);
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_DOUBLE_EQ(node->GetNamedOffsets().at(key_a).x(), 1.0);
    EXPECT_FALSE(context->CanUndoSceneCommand());

    Object::Delete(widget);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions, p14_review_r5_multimap_duplicate_key_mutations_blocked_and_unique_keys_work) {
    using namespace gobot;

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    auto* editor = Object::New<Editor>();
    tree->GetRoot()->AddChild(editor);
    EngineContext* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);

    Node* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);

    auto* node_a = Object::New<P14R5AssocEdgeTestNode>();
    node_a->SetName("MultiA");
    edited_root->AddChild(node_a);

    const std::multimap<int, int> initial_multi{{1, 10}, {1, 20}, {2, 30}};
    node_a->SetMultiValues(initial_multi);

    {
        Variant node_var(node_a);
        VariantCache node_cache(node_var);
        PropertyDataModel prop(node_cache, node_a->GetType().get_property("multi_values"));
        AssociativeContainerDataModel model(&prop);

        ASSERT_EQ(model.GetSortedEntries().size(), 3u);
        EXPECT_TRUE(model.HasDuplicateKey(Variant(1)));
        EXPECT_FALSE(model.CanSetEntryValue(Variant(1)));
        EXPECT_FALSE(model.CanRenameKey(Variant(1)));
        EXPECT_FALSE(model.CanRemoveKey(Variant(1)));
        Variant ambig_val;
        EXPECT_FALSE(model.TryGetValue(Variant(1), &ambig_val));

        EXPECT_FALSE(model.SetEntryValue(Variant(1), Variant(42)));
        EXPECT_EQ(node_a->GetMultiValues(), initial_multi);
        EXPECT_FALSE(model.RenameKey(Variant(1), Variant(3)));
        EXPECT_EQ(node_a->GetMultiValues(), initial_multi);
        EXPECT_FALSE(model.RemoveKey(Variant(1)));
        EXPECT_EQ(node_a->GetMultiValues(), initial_multi);
        EXPECT_FALSE(context->CanUndoSceneCommand());

        // Unique key 2 in the same multimap remains safely editable, preserving sibling duplicates.
        EXPECT_FALSE(model.HasDuplicateKey(Variant(2)));
        EXPECT_TRUE(model.CanSetEntryValue(Variant(2)));
        EXPECT_TRUE(model.CanRenameKey(Variant(2)));
        EXPECT_TRUE(model.CanRemoveKey(Variant(2)));
        Variant unique_val;
        ASSERT_TRUE(model.TryGetValue(Variant(2), &unique_val));
        EXPECT_EQ(unique_val.to_int32(), 30);

        ASSERT_TRUE(model.SetEntryValue(Variant(2), Variant(99)));
        EXPECT_EQ(node_a->GetMultiValues(), (std::multimap<int, int>{{1, 10}, {1, 20}, {2, 99}}));
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(node_a->GetMultiValues(), initial_multi);
        ASSERT_TRUE(context->RedoSceneCommand());
        EXPECT_EQ(node_a->GetMultiValues(), (std::multimap<int, int>{{1, 10}, {1, 20}, {2, 99}}));
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(node_a->GetMultiValues(), initial_multi);

        EXPECT_FALSE(model.RenameKey(Variant(2), Variant(1)));
        EXPECT_EQ(node_a->GetMultiValues(), initial_multi);
        ASSERT_TRUE(model.RenameKey(Variant(2), Variant(3)));
        EXPECT_EQ(node_a->GetMultiValues(), (std::multimap<int, int>{{1, 10}, {1, 20}, {3, 30}}));
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(node_a->GetMultiValues(), initial_multi);

        ASSERT_TRUE(model.RemoveKey(Variant(2)));
        EXPECT_EQ(node_a->GetMultiValues(), (std::multimap<int, int>{{1, 10}, {1, 20}}));
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(node_a->GetMultiValues(), initial_multi);

        ASSERT_TRUE(model.InsertEntry(Variant(4), Variant(40)));
        EXPECT_EQ(node_a->GetMultiValues(), (std::multimap<int, int>{{1, 10}, {1, 20}, {2, 30}, {4, 40}}));
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(node_a->GetMultiValues(), initial_multi);
    }

    // Also verify unordered_multimap and multiset duplicate-key protection.
    {
        const std::unordered_multimap<int, int> initial_umulti{{1, 10}, {1, 20}, {2, 30}};
        node_a->SetUnorderedMultiValues(initial_umulti);
        Variant node_var(node_a);
        VariantCache node_cache(node_var);
        PropertyDataModel prop(node_cache, node_a->GetType().get_property("unordered_multi_values"));
        AssociativeContainerDataModel model(&prop);

        EXPECT_TRUE(model.HasDuplicateKey(Variant(1)));
        EXPECT_FALSE(model.SetEntryValue(Variant(1), Variant(42)));
        EXPECT_FALSE(model.RenameKey(Variant(1), Variant(3)));
        EXPECT_FALSE(model.RemoveKey(Variant(1)));
        EXPECT_EQ(node_a->GetUnorderedMultiValues().size(), 3u);
        ASSERT_TRUE(model.SetEntryValue(Variant(2), Variant(77)));
        EXPECT_EQ(node_a->GetUnorderedMultiValues().count(1), 2u);
        EXPECT_EQ(node_a->GetUnorderedMultiValues().find(2)->second, 77);
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(node_a->GetUnorderedMultiValues().find(2)->second, 30);
    }
    {
        const std::multiset<int> initial_tags{1, 1, 2};
        node_a->SetMultiTags(initial_tags);
        Variant node_var(node_a);
        VariantCache node_cache(node_var);
        PropertyDataModel prop(node_cache, node_a->GetType().get_property("multi_tags"));
        AssociativeContainerDataModel model(&prop);

        EXPECT_TRUE(model.HasDuplicateKey(Variant(1)));
        EXPECT_FALSE(model.CanRenameKey(Variant(1)));
        EXPECT_FALSE(model.CanRemoveKey(Variant(1)));
        EXPECT_FALSE(model.RenameKey(Variant(1), Variant(3)));
        EXPECT_FALSE(model.RemoveKey(Variant(1)));
        EXPECT_EQ(node_a->GetMultiTags(), initial_tags);
        ASSERT_TRUE(model.RenameKey(Variant(2), Variant(3)));
        EXPECT_EQ(node_a->GetMultiTags(), (std::multiset<int>{1, 1, 3}));
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(node_a->GetMultiTags(), initial_tags);
    }

    // Multi-target: if any writable target has duplicate key 1, key 1 is blocked for the batch.
    {
        auto* node_b = Object::New<P14R5AssocEdgeTestNode>();
        node_b->SetName("MultiB");
        edited_root->AddChild(node_b);
        const std::multimap<int, int> a_only_unique{{1, 10}, {2, 30}};
        const std::multimap<int, int> b_has_dup{{1, 10}, {1, 20}, {2, 40}};
        node_a->SetMultiValues(a_only_unique);
        node_b->SetMultiValues(b_has_dup);

        Variant primary_var(node_a);
        VariantCache primary_cache(primary_var);
        Variant secondary_var(node_b);
        VariantCache secondary_cache(secondary_var);
        PropertyDataModel prop(std::vector<VariantCache*>{&primary_cache, &secondary_cache},
                               node_a->GetType().get_property("multi_values"));
        AssociativeContainerDataModel model(&prop);

        EXPECT_TRUE(model.HasDuplicateKey(Variant(1)));
        EXPECT_FALSE(model.CanSetEntryValue(Variant(1)));
        EXPECT_FALSE(model.CanRenameKey(Variant(1)));
        EXPECT_FALSE(model.CanRemoveKey(Variant(1)));
        EXPECT_FALSE(model.SetEntryValue(Variant(1), Variant(55)));
        EXPECT_FALSE(model.RenameKey(Variant(1), Variant(9)));
        EXPECT_FALSE(model.RemoveKey(Variant(1)));
        EXPECT_EQ(node_a->GetMultiValues(), a_only_unique);
        EXPECT_EQ(node_b->GetMultiValues(), b_has_dup);

        ASSERT_TRUE(model.SetEntryValue(Variant(2), Variant(88)));
        EXPECT_EQ(node_a->GetMultiValues(), (std::multimap<int, int>{{1, 10}, {2, 88}}));
        EXPECT_EQ(node_b->GetMultiValues(), (std::multimap<int, int>{{1, 10}, {1, 20}, {2, 88}}));
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(node_a->GetMultiValues(), a_only_unique);
        EXPECT_EQ(node_b->GetMultiValues(), b_has_dup);
    }

    // Inspector UI: clicking the disabled remove button on a duplicate-key row does not delete siblings.
    {
        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(900.0f, 900.0f);
        while (io.Fonts->Fonts.Size < 2) {
            io.Fonts->AddFontDefault();
        }
        unsigned char* font_pixels = nullptr;
        int font_w = 0;
        int font_h = 0;
        io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

        node_a->SetMultiValues(initial_multi);
        Variant node_var(node_a);
        VariantCache node_cache(node_var);
        auto prop = std::make_unique<PropertyDataModel>(
                node_cache, node_a->GetType().get_property("multi_values"));
        auto* widget = Object::New<EditorPropertyAssociativeContainer>(
                TypeCategory::Dictionary, std::move(prop));

        ImVec2 first_remove_btn{0.0f, 0.0f};
        auto draw = [&]() {
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
            ImGui::SetNextWindowSize(ImVec2(520.0f, 400.0f), ImGuiCond_Always);
            ImGui::Begin("P14R5MultiMapUI");
            const ImVec2 origin = ImGui::GetCursorScreenPos();
            const ImGuiStyle& style = ImGui::GetStyle();
            const float row_h = ImGui::GetFrameHeight();
            const float avail_x = ImGui::GetContentRegionAvail().x;
            first_remove_btn = ImVec2(
                    origin.x + avail_x - row_h * 0.5f,
                    origin.y + 2.0f * (row_h + style.ItemSpacing.y) + row_h * 0.5f);
            ImGui::SetNextItemOpen(true, ImGuiCond_Always);
            widget->OnImGuiContent();
            ImGui::End();
            ImGui::EndFrame();
        };

        draw();
        io.AddMousePosEvent(first_remove_btn.x, first_remove_btn.y);
        draw();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        draw();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        draw();
        EXPECT_EQ(node_a->GetMultiValues(), initial_multi);

        Object::Delete(widget);
    }

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions, p14_review_r5_inspector_signed_unsigned_integer_keys_and_bounds) {
    using namespace gobot;

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    auto* editor = Object::New<Editor>();
    tree->GetRoot()->AddChild(editor);
    EngineContext* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);

    Node* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);

    auto* node = Object::New<P14R5AssocEdgeTestNode>();
    node->SetName("IntKeyNode");
    edited_root->AddChild(node);

    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(900.0f, 900.0f);
    while (io.Fonts->Fonts.Size < 2) {
        io.Fonts->AddFontDefault();
    }
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

    auto type_and_enter_at = [&](const std::function<void()>& draw_fn,
                                 const ImVec2& target_pos,
                                 const std::string& text) {
        io.AddMousePosEvent(target_pos.x, target_pos.y);
        draw_fn();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        draw_fn();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        draw_fn();
        ASSERT_TRUE(io.WantTextInput);
        io.AddInputCharactersUTF8(text.c_str());
        draw_fn();
        io.AddKeyEvent(ImGuiKey_Enter, true);
        draw_fn();
        io.AddKeyEvent(ImGuiKey_Enter, false);
        draw_fn();
    };

    // 1. uint64_t map: accept full unsigned 64-bit range, reject overflow/negative/garbage, and inline rename.
    {
        Variant node_var(node);
        VariantCache node_cache(node_var);
        auto prop = std::make_unique<PropertyDataModel>(
                node_cache, node->GetType().get_property("u64_keys"));
        auto* widget = Object::New<EditorPropertyAssociativeContainer>(
                TypeCategory::Dictionary, std::move(prop));

        ImVec2 add_box{0.0f, 0.0f};
        ImVec2 first_row_key_box{0.0f, 0.0f};
        auto draw = [&]() {
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
            ImGui::SetNextWindowSize(ImVec2(520.0f, 400.0f), ImGuiCond_Always);
            ImGui::Begin("P14R5U64Keys");
            const ImVec2 origin = ImGui::GetCursorScreenPos();
            const ImGuiStyle& style = ImGui::GetStyle();
            const float row_h = ImGui::GetFrameHeight();
            add_box = ImVec2(origin.x + style.IndentSpacing + 16.0f,
                             origin.y + (row_h + style.ItemSpacing.y) + row_h * 0.5f);
            first_row_key_box = ImVec2(origin.x + style.IndentSpacing + 16.0f,
                                       origin.y + 2.0f * (row_h + style.ItemSpacing.y) + row_h * 0.5f);
            ImGui::SetNextItemOpen(true, ImGuiCond_Always);
            widget->OnImGuiContent();
            ImGui::End();
            ImGui::EndFrame();
        };

        draw();
        constexpr std::uint64_t kHighBit = std::uint64_t{1} << 63;
        type_and_enter_at(draw, add_box, "9223372036854775808");
        EXPECT_TRUE(node->GetU64Keys().contains(kHighBit));
        EXPECT_FALSE(node->GetU64Keys().contains(std::uint64_t{9223372036854775807ULL}));

        type_and_enter_at(draw, add_box, "18446744073709551615");
        EXPECT_TRUE(node->GetU64Keys().contains(std::numeric_limits<std::uint64_t>::max()));
        EXPECT_EQ(node->GetU64Keys().size(), 2u);

        // Overflow, negative, and trailing garbage must all be rejected cleanly.
        type_and_enter_at(draw, add_box, "18446744073709551616");
        type_and_enter_at(draw, add_box, "-1");
        type_and_enter_at(draw, add_box, "42abc");
        EXPECT_EQ(node->GetU64Keys().size(), 2u);

        // Inline rename of an existing uint64_t key: reject overflow/negative, accept valid high-bit key.
        node->SetU64Keys({{5ULL, 77}});
        draw();
        type_and_enter_at(draw, first_row_key_box, "18446744073709551616");
        EXPECT_EQ(node->GetU64Keys(), (std::map<std::uint64_t, int>{{5ULL, 77}}));
        type_and_enter_at(draw, first_row_key_box, "-1");
        EXPECT_EQ(node->GetU64Keys(), (std::map<std::uint64_t, int>{{5ULL, 77}}));
        type_and_enter_at(draw, first_row_key_box, "9223372036854775809");
        EXPECT_EQ(node->GetU64Keys(), (std::map<std::uint64_t, int>{{kHighBit + 1ULL, 77}}));
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(node->GetU64Keys(), (std::map<std::uint64_t, int>{{5ULL, 77}}));

        Object::Delete(widget);
    }

    // 2. int64_t map: accept INT64_MIN, reject INT64_MAX + 1 and INT64_MIN - 1 without clamping.
    {
        Variant node_var(node);
        VariantCache node_cache(node_var);
        auto prop = std::make_unique<PropertyDataModel>(
                node_cache, node->GetType().get_property("i64_keys"));
        auto* widget = Object::New<EditorPropertyAssociativeContainer>(
                TypeCategory::Dictionary, std::move(prop));

        ImVec2 add_box{0.0f, 0.0f};
        auto draw = [&]() {
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
            ImGui::SetNextWindowSize(ImVec2(520.0f, 400.0f), ImGuiCond_Always);
            ImGui::Begin("P14R5I64Keys");
            const ImVec2 origin = ImGui::GetCursorScreenPos();
            const ImGuiStyle& style = ImGui::GetStyle();
            const float row_h = ImGui::GetFrameHeight();
            add_box = ImVec2(origin.x + style.IndentSpacing + 16.0f,
                             origin.y + (row_h + style.ItemSpacing.y) + row_h * 0.5f);
            ImGui::SetNextItemOpen(true, ImGuiCond_Always);
            widget->OnImGuiContent();
            ImGui::End();
            ImGui::EndFrame();
        };

        draw();
        type_and_enter_at(draw, add_box, "9223372036854775808");
        type_and_enter_at(draw, add_box, "-9223372036854775809");
        EXPECT_TRUE(node->GetI64Keys().empty());
        type_and_enter_at(draw, add_box, "-9223372036854775808");
        EXPECT_EQ(node->GetI64Keys().size(), 1u);
        EXPECT_TRUE(node->GetI64Keys().contains(std::numeric_limits<std::int64_t>::min()));

        Object::Delete(widget);
    }

    // 3. Narrow uint8_t and int8_t maps: reject out-of-range values rather than clamping.
    {
        Variant node_var(node);
        VariantCache node_cache(node_var);
        auto u8_prop = std::make_unique<PropertyDataModel>(
                node_cache, node->GetType().get_property("u8_keys"));
        auto* u8_widget = Object::New<EditorPropertyAssociativeContainer>(
                TypeCategory::Dictionary, std::move(u8_prop));

        ImVec2 add_box{0.0f, 0.0f};
        auto draw_u8 = [&]() {
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
            ImGui::SetNextWindowSize(ImVec2(520.0f, 400.0f), ImGuiCond_Always);
            ImGui::Begin("P14R5U8Keys");
            const ImVec2 origin = ImGui::GetCursorScreenPos();
            const ImGuiStyle& style = ImGui::GetStyle();
            const float row_h = ImGui::GetFrameHeight();
            add_box = ImVec2(origin.x + style.IndentSpacing + 16.0f,
                             origin.y + (row_h + style.ItemSpacing.y) + row_h * 0.5f);
            ImGui::SetNextItemOpen(true, ImGuiCond_Always);
            u8_widget->OnImGuiContent();
            ImGui::End();
            ImGui::EndFrame();
        };

        draw_u8();
        type_and_enter_at(draw_u8, add_box, "256");
        type_and_enter_at(draw_u8, add_box, "-1");
        EXPECT_TRUE(node->GetU8Keys().empty());
        type_and_enter_at(draw_u8, add_box, "255");
        EXPECT_EQ(node->GetU8Keys(), (std::map<std::uint8_t, int>{{255u, 0}}));
        Object::Delete(u8_widget);

        auto i8_prop = std::make_unique<PropertyDataModel>(
                node_cache, node->GetType().get_property("i8_keys"));
        auto* i8_widget = Object::New<EditorPropertyAssociativeContainer>(
                TypeCategory::Dictionary, std::move(i8_prop));

        auto draw_i8 = [&]() {
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
            ImGui::SetNextWindowSize(ImVec2(520.0f, 400.0f), ImGuiCond_Always);
            ImGui::Begin("P14R5I8Keys");
            const ImVec2 origin = ImGui::GetCursorScreenPos();
            const ImGuiStyle& style = ImGui::GetStyle();
            const float row_h = ImGui::GetFrameHeight();
            add_box = ImVec2(origin.x + style.IndentSpacing + 16.0f,
                             origin.y + (row_h + style.ItemSpacing.y) + row_h * 0.5f);
            ImGui::SetNextItemOpen(true, ImGuiCond_Always);
            i8_widget->OnImGuiContent();
            ImGui::End();
            ImGui::EndFrame();
        };

        draw_i8();
        type_and_enter_at(draw_i8, add_box, "128");
        type_and_enter_at(draw_i8, add_box, "-129");
        EXPECT_TRUE(node->GetI8Keys().empty());
        type_and_enter_at(draw_i8, add_box, "-128");
        EXPECT_EQ(node->GetI8Keys(), (std::map<std::int8_t, int>{{static_cast<std::int8_t>(-128), 0}}));
        Object::Delete(i8_widget);
    }

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}
