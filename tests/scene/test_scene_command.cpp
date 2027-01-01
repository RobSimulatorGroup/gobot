#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/python_script.hpp"
#include "gobot/core/io/resource_format_scene.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/io/resource_saver.hpp"
#include "gobot/core/object.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/rendering/render_server.hpp"
#include "gobot/scene/camera_3d.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/light_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/mesh_instance_3d.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/scene/resources/material.hpp"
#include "gobot/scene/resources/primitive_mesh.hpp"
#include "gobot/scene/scene_command.hpp"
#include "gobot/scene/scene_tree.hpp"
#include "gobot/simulation/simulation_server.hpp"

namespace gobot {

class RejectLargeScaleNode3D : public Node3D {
    GOBCLASS(RejectLargeScaleNode3D, Node3D)
public:
    bool ValidatePropertyValue(
            const std::string& property_name,
            const Variant& value,
            Variant* out_accepted_value) const override {
        if (property_name == "scale") {
            bool ok = false;
            const Vector3 scale = value.convert<Vector3>(&ok);
            if (!ok || scale.x() > static_cast<RealType>(5.0)) {
                return false;
            }
        }
        return Node3D::ValidatePropertyValue(property_name, value, out_accepted_value);
    }
};

class SilentRejectCoupledNode3D : public Node3D {
    GOBCLASS(SilentRejectCoupledNode3D, Node3D)
public:
    void SetOuterValue(RealType value) {
        if (reject_below_twenty && value < static_cast<RealType>(20.0)) {
            return;
        }
        outer_value_ = value;
        inner_value_ = std::min(inner_value_, outer_value_);
    }
    RealType GetOuterValue() const { return outer_value_; }

    void SetInnerValue(RealType value) {
        inner_value_ = std::min(value, outer_value_);
    }
    RealType GetInnerValue() const { return inner_value_; }

    bool reject_below_twenty{false};

private:
    RealType outer_value_{static_cast<RealType>(40.0)};
    RealType inner_value_{static_cast<RealType>(25.0)};
};

class P21bCommandProbeNode : public Node3D {
    GOBCLASS(P21bCommandProbeNode, Node3D)
public:
    static inline int s_instantiated_count = 0;
    static inline std::string s_last_parent_name;

    void OnSceneInstantiated() override {
        ++s_instantiated_count;
        s_last_parent_name = GetParent() != nullptr ? GetParent()->GetName() : std::string();
        Node3D::OnSceneInstantiated();
    }
};

} // namespace gobot

GOBOT_REGISTRATION {
    gobot::Class_<gobot::P21bCommandProbeNode>("P21bCommandProbeNode")
            .constructor()(CtorAsRawPtr);

    gobot::Class_<gobot::RejectLargeScaleNode3D>("RejectLargeScaleNode3D")
            .constructor()(CtorAsRawPtr);

    gobot::Class_<gobot::SilentRejectCoupledNode3D>("SilentRejectCoupledNode3D")
            .constructor()(CtorAsRawPtr)
            .property("outer_value",
                      &gobot::SilentRejectCoupledNode3D::GetOuterValue,
                      &gobot::SilentRejectCoupledNode3D::SetOuterValue)(
                    gobot::AddMetaPropertyInfo(gobot::PropertyInfo().SetRestorePriority(20)))
            .property("inner_value",
                      &gobot::SilentRejectCoupledNode3D::GetInnerValue,
                      &gobot::SilentRejectCoupledNode3D::SetInnerValue)(
                    gobot::AddMetaPropertyInfo(
                            gobot::PropertyInfo()
                                .SetRestorePriority(30)
                                .SetDependsOn({"outer_value"})));
}

namespace {

class TestSceneCommand : public ::testing::Test {
protected:
    void SetUp() override {
        setenv("HOME", "/tmp/gobot-test-home", 1);
    }

    void TearDown() override {
        if (root != nullptr) {
            gobot::Object::Delete(root);
            root = nullptr;
        }
        if (detached != nullptr && detached->GetParent() == nullptr) {
            gobot::Object::Delete(detached);
            detached = nullptr;
        }
    }

    gobot::Node3D* root{nullptr};
    gobot::Node3D* detached{nullptr};
};

} // namespace

TEST_F(TestSceneCommand, tracks_dirty_clean_undo_and_redo) {
    root = gobot::Object::New<gobot::Node3D>();
    root->SetName("root");

    gobot::SceneCommandStack stack;
    stack.MarkClean();
    ASSERT_FALSE(stack.IsDirty());

    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::SetNodePropertyCommand>(
            root->GetInstanceId(),
            "position",
            gobot::Variant(gobot::Vector3(1.0, 2.0, 3.0)))));

    EXPECT_TRUE(stack.IsDirty());
    EXPECT_TRUE(root->GetPosition().isApprox(gobot::Vector3(1.0, 2.0, 3.0), CMP_EPSILON));

    ASSERT_TRUE(stack.Undo());
    EXPECT_FALSE(stack.IsDirty());
    EXPECT_TRUE(root->GetPosition().isApprox(gobot::Vector3::Zero(), CMP_EPSILON));

    ASSERT_TRUE(stack.Redo());
    EXPECT_TRUE(stack.IsDirty());
    EXPECT_TRUE(root->GetPosition().isApprox(gobot::Vector3(1.0, 2.0, 3.0), CMP_EPSILON));
}

TEST_F(TestSceneCommand, set_node_visible_property_can_undo_and_redo) {
    root = gobot::Object::New<gobot::Node3D>();
    root->SetName("root");

    gobot::SceneCommandStack stack;
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::SetNodePropertyCommand>(
            root->GetInstanceId(),
            "visible",
            gobot::Variant(false))));
    EXPECT_FALSE(root->IsVisible());

    ASSERT_TRUE(stack.Undo());
    EXPECT_TRUE(root->IsVisible());

    ASSERT_TRUE(stack.Redo());
    EXPECT_FALSE(root->IsVisible());
}

TEST_F(TestSceneCommand, transaction_undoes_as_one_command) {
    root = gobot::Object::New<gobot::Node3D>();
    root->SetName("root");

    gobot::SceneCommandStack stack;
    stack.MarkClean();
    ASSERT_TRUE(stack.BeginTransaction("Move and rename"));
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::RenameNodeCommand>(root->GetInstanceId(), "renamed")));
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::SetNodePropertyCommand>(
            root->GetInstanceId(),
            "position",
            gobot::Variant(gobot::Vector3(4.0, 5.0, 6.0)))));
    ASSERT_TRUE(stack.CommitTransaction());

    EXPECT_EQ(root->GetName(), "renamed");
    EXPECT_TRUE(root->GetPosition().isApprox(gobot::Vector3(4.0, 5.0, 6.0), CMP_EPSILON));

    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(root->GetName(), "root");
    EXPECT_TRUE(root->GetPosition().isApprox(gobot::Vector3::Zero(), CMP_EPSILON));

    ASSERT_TRUE(stack.Redo());
    EXPECT_EQ(root->GetName(), "renamed");
    EXPECT_TRUE(root->GetPosition().isApprox(gobot::Vector3(4.0, 5.0, 6.0), CMP_EPSILON));
}

TEST_F(TestSceneCommand, cancelled_transaction_reverts_executed_commands) {
    root = gobot::Object::New<gobot::Node3D>();
    root->SetName("root");

    gobot::SceneCommandStack stack;
    ASSERT_TRUE(stack.BeginTransaction("Cancel me"));
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::RenameNodeCommand>(root->GetInstanceId(), "cancelled")));
    ASSERT_TRUE(stack.CancelTransaction());

    EXPECT_EQ(root->GetName(), "root");
    EXPECT_FALSE(stack.CanUndo());
}

TEST_F(TestSceneCommand, delete_undo_preserves_object_id_and_frees_on_history_clear) {
    root = gobot::Object::New<gobot::Node3D>();
    root->SetName("root");
    detached = gobot::Object::New<gobot::Node3D>();
    detached->SetName("child");
    root->AddChild(detached);

    const gobot::ObjectID old_child_id = detached->GetInstanceId();
    gobot::SceneCommandStack stack;
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::RemoveChildNodeCommand>(
            root->GetInstanceId(),
            detached->GetInstanceId(),
            true)));
    gobot::Node* tombstoned = detached;
    detached = nullptr;

    EXPECT_EQ(root->GetChildCount(), 0);
    EXPECT_EQ(gobot::ObjectDB::GetInstance(old_child_id), tombstoned);
    EXPECT_TRUE(tombstoned->IsDeletedInUndo());

    ASSERT_TRUE(stack.Undo());
    ASSERT_EQ(root->GetChildCount(), 1);
    gobot::Node* restored = root->GetChild(0);
    ASSERT_EQ(restored, tombstoned);
    EXPECT_EQ(restored->GetName(), "child");
    EXPECT_EQ(restored->GetInstanceId(), old_child_id);
    EXPECT_FALSE(restored->IsDeletedInUndo());

    ASSERT_TRUE(stack.Redo());
    EXPECT_TRUE(tombstoned->IsDeletedInUndo());
    stack.Clear();
    EXPECT_EQ(gobot::ObjectDB::GetInstance(old_child_id), nullptr);
}

TEST_F(TestSceneCommand, numeric_property_commands_convert_to_reflected_property_type) {
    root = gobot::Object::New<gobot::Node3D>();
    root->SetName("root");
    auto* joint = gobot::Object::New<gobot::Joint3D>();
    joint->SetName("slider");
    joint->SetJointType(gobot::JointType::Prismatic);
    root->AddChild(joint);

    gobot::SceneCommandStack stack;
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::SetNodePropertyCommand>(
            joint->GetInstanceId(),
            "lower_limit",
            gobot::Variant(-2.0f))));
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::SetNodePropertyCommand>(
            joint->GetInstanceId(),
            "upper_limit",
            gobot::Variant(2.0f))));
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::SetNodePropertyCommand>(
            joint->GetInstanceId(),
            "joint_position",
            gobot::Variant(0.5f))));

    EXPECT_NEAR(joint->GetLowerLimit(), -2.0, CMP_EPSILON);
    EXPECT_NEAR(joint->GetUpperLimit(), 2.0, CMP_EPSILON);
    EXPECT_NEAR(joint->GetJointPosition(), 0.5, CMP_EPSILON);

    ASSERT_TRUE(stack.Undo());
    EXPECT_NEAR(joint->GetJointPosition(), 0.0, CMP_EPSILON);
}

TEST_F(TestSceneCommand, resource_file_rename_can_undo_and_redo) {
    auto* project_settings = gobot::Object::New<gobot::ProjectSettings>();
    const std::filesystem::path temp_root =
            std::filesystem::temp_directory_path() / "gobot_resource_rename_command_test";
    std::error_code error;
    std::filesystem::remove_all(temp_root, error);
    ASSERT_TRUE(std::filesystem::create_directories(temp_root, error));
    ASSERT_FALSE(error);

    ASSERT_TRUE(gobot::ProjectSettings::GetInstance()->SetProjectPath(temp_root.string()));

    const std::filesystem::path old_path = temp_root / "old_name.py";
    const std::filesystem::path new_path = temp_root / "new_name.py";
    {
        std::ofstream output(old_path, std::ios::out | std::ios::trunc);
        ASSERT_TRUE(output.is_open());
        output << "print('rename test')\n";
    }
    auto python_script_loader = gobot::MakeRef<gobot::ResourceFormatLoaderPythonScript>();
    gobot::ResourceLoader::AddResourceFormatLoader(python_script_loader, true);
    gobot::Ref<gobot::Resource> resource = gobot::ResourceLoader::Load("res://old_name.py", "PythonScript");
    ASSERT_TRUE(resource.IsValid());
    EXPECT_EQ(resource->GetPath(), "res://old_name.py");

    gobot::SceneCommandStack stack;
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::RenameResourceFileCommand>(
            "res://old_name.py",
            "res://new_name.py")));
    EXPECT_FALSE(stack.IsDirty());
    EXPECT_FALSE(std::filesystem::exists(old_path));
    EXPECT_TRUE(std::filesystem::exists(new_path));
    EXPECT_EQ(resource->GetPath(), "res://new_name.py");

    ASSERT_TRUE(stack.Undo());
    EXPECT_FALSE(stack.IsDirty());
    EXPECT_TRUE(std::filesystem::exists(old_path));
    EXPECT_FALSE(std::filesystem::exists(new_path));
    EXPECT_EQ(resource->GetPath(), "res://old_name.py");

    ASSERT_TRUE(stack.Redo());
    EXPECT_FALSE(stack.IsDirty());
    EXPECT_FALSE(std::filesystem::exists(old_path));
    EXPECT_TRUE(std::filesystem::exists(new_path));
    EXPECT_EQ(resource->GetPath(), "res://new_name.py");

    resource.Reset();
    gobot::ResourceLoader::RemoveResourceFormatLoader(python_script_loader);
    python_script_loader.Reset();
    std::filesystem::remove_all(temp_root, error);
    gobot::Object::Delete(project_settings);
}

TEST_F(TestSceneCommand, resource_file_rename_updates_scene_external_resource_paths) {
    auto* project_settings = gobot::Object::New<gobot::ProjectSettings>();
    const std::filesystem::path temp_root =
            std::filesystem::temp_directory_path() / "gobot_resource_rename_scene_reference_test";
    std::error_code error;
    std::filesystem::remove_all(temp_root, error);
    ASSERT_TRUE(std::filesystem::create_directories(temp_root / "scripts", error));
    ASSERT_FALSE(error);

    ASSERT_TRUE(gobot::ProjectSettings::GetInstance()->SetProjectPath(temp_root.string()));

    const std::filesystem::path old_path = temp_root / "scripts" / "cartpole.py";
    const std::filesystem::path new_path = temp_root / "scripts" / "cartpole_controller.py";
    {
        std::ofstream output(old_path, std::ios::out | std::ios::trunc);
        ASSERT_TRUE(output.is_open());
        output << "print('rename scene reference test')\n";
    }

    const std::filesystem::path scene_path = temp_root / "cartpole.jscn";
    {
        std::ofstream output(scene_path, std::ios::out | std::ios::trunc);
        ASSERT_TRUE(output.is_open());
        output << R"({
    "__EXT_RESOURCES__": [
        {
            "__ID__": "script_1",
            "__PATH__": "res://scripts/cartpole.py",
            "__TYPE__": "PythonScript"
        },
        {
            "__ID__": "scene_1",
            "__PATH__": "res://robot.jscn",
            "__TYPE__": "PackedScene"
        }
    ],
    "__META_TYPE__": "SCENE",
    "__NODES__": [],
    "__SUB_RESOURCES__": [],
    "__TYPE__": "PackedScene",
    "__VERSION__": 1
})";
    }

    gobot::SceneCommandStack stack;
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::RenameResourceFileCommand>(
            "res://scripts/cartpole.py",
            "res://scripts/cartpole_controller.py")));
    EXPECT_FALSE(std::filesystem::exists(old_path));
    EXPECT_TRUE(std::filesystem::exists(new_path));

    std::ifstream renamed_scene(scene_path);
    ASSERT_TRUE(renamed_scene.is_open());
    std::string renamed_scene_text((std::istreambuf_iterator<char>(renamed_scene)),
                                   std::istreambuf_iterator<char>());
    EXPECT_NE(renamed_scene_text.find("res://scripts/cartpole_controller.py"), std::string::npos);
    EXPECT_EQ(renamed_scene_text.find("res://scripts/cartpole.py"), std::string::npos);
    EXPECT_NE(renamed_scene_text.find("res://robot.jscn"), std::string::npos);

    ASSERT_TRUE(stack.Undo());
    EXPECT_TRUE(std::filesystem::exists(old_path));
    EXPECT_FALSE(std::filesystem::exists(new_path));

    std::ifstream restored_scene(scene_path);
    ASSERT_TRUE(restored_scene.is_open());
    std::string restored_scene_text((std::istreambuf_iterator<char>(restored_scene)),
                                    std::istreambuf_iterator<char>());
    EXPECT_NE(restored_scene_text.find("res://scripts/cartpole.py"), std::string::npos);
    EXPECT_EQ(restored_scene_text.find("res://scripts/cartpole_controller.py"), std::string::npos);

    std::filesystem::remove_all(temp_root, error);
    gobot::Object::Delete(project_settings);
}

TEST_F(TestSceneCommand, dirty_state_survives_branch_truncation_after_undo) {
    root = gobot::Object::New<gobot::Node3D>();
    root->SetName("Initial");

    gobot::SceneCommandStack stack;
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::RenameNodeCommand>(root->GetInstanceId(), "A")));
    stack.MarkClean();
    ASSERT_FALSE(stack.IsDirty());

    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(root->GetName(), "Initial");
    EXPECT_TRUE(stack.IsDirty());

    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::RenameNodeCommand>(root->GetInstanceId(), "B")));
    EXPECT_EQ(root->GetName(), "B");
    EXPECT_TRUE(stack.IsDirty());
}

TEST_F(TestSceneCommand, editing_same_node_after_mark_clean_marks_dirty_and_preserves_saved_undo_state) {
    root = gobot::Object::New<gobot::Node3D>();
    root->SetName("Initial");

    gobot::SceneCommandStack stack;
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::RenameNodeCommand>(root->GetInstanceId(), "A")));
    stack.MarkClean();
    ASSERT_FALSE(stack.IsDirty());

    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::RenameNodeCommand>(root->GetInstanceId(), "B")));
    EXPECT_EQ(root->GetName(), "B");
    EXPECT_TRUE(stack.IsDirty());

    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(root->GetName(), "A");
    EXPECT_FALSE(stack.IsDirty());
}

TEST_F(TestSceneCommand, saving_during_a_transaction_tracks_the_exact_saved_scene) {
    root = gobot::Object::New<gobot::Node3D>();
    root->SetName("Initial");
    gobot::SceneCommandStack stack;
    auto rename = [&](const char* name) {
        return stack.Execute(std::make_unique<gobot::RenameNodeCommand>(root->GetInstanceId(), name));
    };

    ASSERT_TRUE(stack.BeginTransaction("cancel saved edit"));
    ASSERT_TRUE(rename("Saved"));
    stack.MarkClean();
    EXPECT_FALSE(stack.IsDirty());
    ASSERT_TRUE(stack.CancelTransaction());
    EXPECT_EQ(root->GetName(), "Initial");
    EXPECT_TRUE(stack.IsDirty());

    ASSERT_TRUE(stack.BeginTransaction("commit saved edit"));
    ASSERT_TRUE(rename("Latest"));
    stack.MarkClean();
    ASSERT_TRUE(stack.CommitTransaction());
    EXPECT_FALSE(stack.IsDirty());
    ASSERT_TRUE(stack.Undo());
    EXPECT_TRUE(stack.IsDirty());
    ASSERT_TRUE(stack.Redo());
    EXPECT_FALSE(stack.IsDirty());

    ASSERT_TRUE(stack.BeginTransaction("edit again after saving"));
    ASSERT_TRUE(rename("Intermediate"));
    stack.MarkClean();
    ASSERT_TRUE(rename("Final"));
    EXPECT_TRUE(stack.IsDirty());
    ASSERT_TRUE(stack.CommitTransaction());
    EXPECT_TRUE(stack.IsDirty());
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(root->GetName(), "Latest");
    EXPECT_TRUE(stack.IsDirty());
}

TEST_F(TestSceneCommand, cancelling_a_temporary_reattachment_preserves_the_original_redo) {
    root = gobot::Object::New<gobot::Node3D>();
    auto* other_parent = gobot::Object::New<gobot::Node3D>();
    root->AddChild(other_parent);
    auto* child = gobot::Object::New<gobot::Node3D>();
    const auto id = child->GetInstanceId();
    gobot::SceneCommandStack stack;
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::AddChildNodeCommand>(
            root->GetInstanceId(), id, false)));
    ASSERT_TRUE(stack.Undo());
    ASSERT_TRUE(stack.BeginTransaction("test a different parent"));
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::AddChildNodeCommand>(
            other_parent->GetInstanceId(), id, false)));
    ASSERT_TRUE(stack.CancelTransaction());
    ASSERT_TRUE(stack.Redo());
    ASSERT_EQ(gobot::ObjectDB::GetInstance(id), child);
    EXPECT_EQ(child->GetParent(), root);
}

TEST_F(TestSceneCommand, cancelling_caller_owned_reattachment_preserves_node_and_detach_history) {
    using namespace gobot;
    root = Object::New<Node3D>();
    auto* other_parent = Object::New<Node>();
    root->AddChild(other_parent);
    auto* child = Object::New<Node>();
    root->AddChild(child);
    const ObjectID id = child->GetInstanceId();
    SceneCommandStack stack;
    ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(root->GetInstanceId(), id, false)));

    for (int attempt = 0; attempt < 2; ++attempt) {
        ASSERT_TRUE(stack.BeginTransaction("Try another parent"));
        ASSERT_TRUE(stack.Execute(std::make_unique<AddChildNodeCommand>(other_parent->GetInstanceId(), id, false)));
        ASSERT_TRUE(stack.CancelTransaction());
        ASSERT_EQ(ObjectDB::GetInstance(id), child);
        EXPECT_EQ(child->GetParent(), nullptr);
    }
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(child->GetParent(), root);
    ASSERT_TRUE(stack.Redo());
    stack.Clear();
    ASSERT_EQ(ObjectDB::GetInstance(id), child);
    root->AddChild(child);
    EXPECT_EQ(child->GetParent(), root);
}

TEST_F(TestSceneCommand, truncating_a_committed_reattachment_preserves_earlier_detach_and_edits) {
    using namespace gobot;
    root = Object::New<Node3D>();
    root->SetName("Root");
    auto* other_parent = Object::New<Node>();
    root->AddChild(other_parent);
    auto* child = Object::New<Node>();
    child->SetName("Original");
    root->AddChild(child);
    const ObjectID id = child->GetInstanceId();
    SceneCommandStack stack;

    ASSERT_TRUE(stack.Execute(std::make_unique<RenameNodeCommand>(id, "Edited")));
    ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(root->GetInstanceId(), id, false)));
    ASSERT_TRUE(stack.BeginTransaction("Reattach under another parent"));
    ASSERT_TRUE(stack.Execute(std::make_unique<AddChildNodeCommand>(other_parent->GetInstanceId(), id, false)));
    ASSERT_TRUE(stack.CommitTransaction());
    ASSERT_TRUE(stack.Undo());

    ASSERT_TRUE(stack.Execute(std::make_unique<RenameNodeCommand>(root->GetInstanceId(), "Branched")));
    EXPECT_FALSE(stack.CanRedo());
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(root->GetName(), "Root");
    ASSERT_TRUE(stack.Undo());
    ASSERT_EQ(ObjectDB::GetInstance(id), child);
    EXPECT_EQ(child->GetParent(), root);
    EXPECT_EQ(child->GetName(), "Edited");
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(child->GetName(), "Original");
    EXPECT_FALSE(stack.CanUndo());
}

TEST_F(TestSceneCommand, cancelling_new_node_add_releases_subtree_and_committed_add_is_owned_by_history) {
    using namespace gobot;
    root = Object::New<Node3D>();
    SceneCommandStack stack;
    auto* created = Object::New<Node>();
    auto* descendant = Object::New<Node>();
    created->AddChild(descendant);
    const ObjectID created_id = created->GetInstanceId();
    const ObjectID descendant_id = descendant->GetInstanceId();
    ASSERT_TRUE(stack.BeginTransaction("Create a child"));
    ASSERT_TRUE(stack.Execute(std::make_unique<AddChildNodeCommand>(root->GetInstanceId(), created_id, false)));
    ASSERT_TRUE(stack.CancelTransaction());
    EXPECT_EQ(ObjectDB::GetInstance(created_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(descendant_id), nullptr);

    auto* existing = Object::New<Node>();
    root->AddChild(existing);
    const ObjectID existing_id = existing->GetInstanceId();
    ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(root->GetInstanceId(), existing_id, false)));
    ASSERT_TRUE(stack.BeginTransaction("Commit a reattachment"));
    ASSERT_TRUE(stack.Execute(std::make_unique<AddChildNodeCommand>(root->GetInstanceId(), existing_id, false)));
    ASSERT_TRUE(stack.CommitTransaction());
    ASSERT_TRUE(stack.Undo());
    ASSERT_EQ(ObjectDB::GetInstance(existing_id), existing);
    stack.Clear();
    EXPECT_EQ(ObjectDB::GetInstance(existing_id), nullptr);
}

TEST_F(TestSceneCommand, truncating_non_dirtying_command_preserves_clean_boundary_on_next_dirty_edit) {
    auto* project_settings = gobot::Object::New<gobot::ProjectSettings>();
    const std::filesystem::path temp_root =
            std::filesystem::temp_directory_path() / "gobot_non_dirty_clean_boundary_test";
    std::error_code error;
    std::filesystem::remove_all(temp_root, error);
    ASSERT_TRUE(std::filesystem::create_directories(temp_root, error));
    ASSERT_FALSE(error);
    ASSERT_TRUE(gobot::ProjectSettings::GetInstance()->SetProjectPath(temp_root.string()));

    const std::filesystem::path old_path = temp_root / "a.py";
    {
        std::ofstream output(old_path, std::ios::out | std::ios::trunc);
        ASSERT_TRUE(output.is_open());
        output << "x = 1\n";
    }

    root = gobot::Object::New<gobot::Node3D>();
    root->SetName("Initial");

    gobot::SceneCommandStack stack;
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::RenameNodeCommand>(root->GetInstanceId(), "A")));
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::RenameResourceFileCommand>(
            "res://a.py",
            "res://b.py")));
    stack.MarkClean();
    ASSERT_FALSE(stack.IsDirty());

    // Undo only the non-dirtying resource rename; scene is still equal to the saved state "A".
    ASSERT_TRUE(stack.Undo());
    EXPECT_FALSE(stack.IsDirty());

    // Now mutate the scene: truncating the non-dirtying command must not let the new edit collide with clean_index_.
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::RenameNodeCommand>(root->GetInstanceId(), "B")));
    EXPECT_EQ(root->GetName(), "B");
    EXPECT_TRUE(stack.IsDirty());

    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(root->GetName(), "A");
    EXPECT_FALSE(stack.IsDirty());

    std::filesystem::remove_all(temp_root, error);
    gobot::Object::Delete(project_settings);
}

TEST_F(TestSceneCommand, invalid_reparent_and_add_child_fail_without_mutating_parent_or_history) {
    root = gobot::Object::New<gobot::Node3D>();
    root->SetName("Root");
    auto* child = gobot::Object::New<gobot::Node3D>();
    child->SetName("Child");
    auto* grandchild = gobot::Object::New<gobot::Node3D>();
    grandchild->SetName("Grandchild");
    root->AddChild(child);
    child->AddChild(grandchild);

    gobot::SceneCommandStack stack;
    LOG_OFF;
    EXPECT_FALSE(stack.Execute(std::make_unique<gobot::ReparentNodeCommand>(
            child->GetInstanceId(),
            child->GetInstanceId())));
    EXPECT_FALSE(stack.Execute(std::make_unique<gobot::ReparentNodeCommand>(
            child->GetInstanceId(),
            grandchild->GetInstanceId())));
    EXPECT_FALSE(stack.Execute(std::make_unique<gobot::AddChildNodeCommand>(
            grandchild->GetInstanceId(),
            root->GetInstanceId(),
            false)));
    LOG_ON;

    EXPECT_EQ(child->GetParent(), root);
    EXPECT_EQ(grandchild->GetParent(), child);
    EXPECT_FALSE(stack.CanUndo());
    EXPECT_FALSE(stack.IsDirty());
}

TEST_F(TestSceneCommand, detached_add_command_nodes_cleanup_on_truncation_and_cancel_while_detach_command_preserves_caller_ownership) {
    root = gobot::Object::New<gobot::Node3D>();
    root->SetName("Root");

    gobot::SceneCommandStack stack;

    // 1) AddChildNodeCommand undone then truncated deletes the detached subtree.
    auto* added = gobot::Object::New<gobot::Node3D>();
    added->SetName("Added");
    const gobot::ObjectID added_id = added->GetInstanceId();
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::AddChildNodeCommand>(
            root->GetInstanceId(),
            added_id,
            false)));
    ASSERT_TRUE(stack.Undo());
    ASSERT_NE(gobot::ObjectDB::GetInstance(added_id), nullptr);
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::RenameNodeCommand>(root->GetInstanceId(), "RootRenamed")));
    EXPECT_EQ(gobot::ObjectDB::GetInstance(added_id), nullptr);

    // 2) AddPackedSceneChildCommand inside a cancelled transaction cleans up on cancel.
    auto* template_node = gobot::Object::New<gobot::Node3D>();
    template_node->SetName("Template");
    auto packed = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed->Pack(template_node));
    gobot::Object::Delete(template_node);

    ASSERT_TRUE(stack.BeginTransaction("Add and cancel"));
    auto add_packed_cmd = std::make_unique<gobot::AddPackedSceneChildCommand>(
            root->GetInstanceId(),
            packed,
            false,
            false);
    gobot::AddPackedSceneChildCommand* add_packed_ptr = add_packed_cmd.get();
    ASSERT_TRUE(stack.Execute(std::move(add_packed_cmd)));
    const gobot::ObjectID packed_child_id = add_packed_ptr->GetChildId();
    ASSERT_NE(gobot::ObjectDB::GetInstance(packed_child_id), nullptr);
    ASSERT_TRUE(stack.CancelTransaction());
    EXPECT_EQ(gobot::ObjectDB::GetInstance(packed_child_id), nullptr);

    // 3) RemoveChildNodeCommand(delete_child = false) keeps node alive after Clear() so caller can reuse/reattach.
    detached = gobot::Object::New<gobot::Node3D>();
    detached->SetName("KeepAlive");
    root->AddChild(detached);
    const gobot::ObjectID detached_id = detached->GetInstanceId();
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::RemoveChildNodeCommand>(
            root->GetInstanceId(),
            detached_id,
            false)));
    stack.Clear();
    ASSERT_NE(gobot::ObjectDB::GetInstance(detached_id), nullptr);
    EXPECT_EQ(detached->GetParent(), nullptr);
    // Re-attaching the caller-owned node still works cleanly.
    root->AddChild(detached);
    EXPECT_EQ(detached->GetParent(), root);
    detached = nullptr;
}

TEST_F(TestSceneCommand, p12_override_commands_undo_redo_merge_and_revert_fidelity) {
    using namespace gobot;

    // Build nested prefabs: Hand -> finger_joint; Robot -> arm -> Hand (inner override 50) + knee (100, limits 0..10, pos 4).
    auto* hand_src = Object::New<Node3D>();
    hand_src->SetName("Gripper");
    auto* finger_src = Object::New<Joint3D>();
    finger_src->SetName("finger_joint");
    finger_src->SetDriveStiffness(30.0);
    hand_src->AddChild(finger_src);
    auto hand_prefab = MakeRef<PackedScene>();
    ASSERT_TRUE(hand_prefab->Pack(hand_src));
    Object::Delete(hand_src);

    auto* robot_src = Object::New<Node3D>();
    robot_src->SetName("Robot");
    auto* knee_src = Object::New<Joint3D>();
    knee_src->SetName("Knee");
    knee_src->SetJointType(JointType::Revolute);
    knee_src->SetLowerLimit(0.0);
    knee_src->SetUpperLimit(10.0);
    knee_src->SetJointPosition(4.0);
    knee_src->SetDriveStiffness(100.0);
    robot_src->AddChild(knee_src);
    auto* arm_src = Object::New<Node3D>();
    arm_src->SetName("arm");
    robot_src->AddChild(arm_src);
    Node* hand_in_robot = hand_prefab->Instantiate();
    ASSERT_NE(hand_in_robot, nullptr);
    hand_in_robot->SetName("Hand");
    hand_in_robot->SetSceneInstance(hand_prefab);
    arm_src->AddChild(hand_in_robot);
    ASSERT_TRUE(hand_in_robot->SetPropertyOverride(NodePath("finger_joint"), "drive_stiffness", 50.0));
    auto robot_prefab = MakeRef<PackedScene>();
    ASSERT_TRUE(robot_prefab->Pack(robot_src));
    Object::Delete(robot_src);

    root = Object::New<Node3D>();
    root->SetName("World");
    Node* robot_a = robot_prefab->Instantiate();
    ASSERT_NE(robot_a, nullptr);
    robot_a->SetName("Robot_A");
    robot_a->SetSceneInstance(robot_prefab);
    root->AddChild(robot_a);

    auto* knee = Object::PointerCastTo<Joint3D>(robot_a->GetNodeOrNull(NodePath("Knee")));
    auto* finger = Object::PointerCastTo<Joint3D>(robot_a->GetNodeOrNull(NodePath("arm/Hand/finger_joint")));
    ASSERT_NE(knee, nullptr);
    ASSERT_NE(finger, nullptr);

    SceneCommandStack stack;

    // 1. SetObjectPropertyCommand creates override, Undo clears override & restores source, Redo restores override.
    ASSERT_TRUE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(
            knee->GetInstanceId(), "drive_stiffness", Variant(80.0))));
    EXPECT_TRUE(robot_a->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
    EXPECT_DOUBLE_EQ(knee->GetDriveStiffness(), 80.0);

    ASSERT_TRUE(stack.Undo());
    EXPECT_FALSE(robot_a->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
    EXPECT_DOUBLE_EQ(knee->GetDriveStiffness(), 100.0);

    ASSERT_TRUE(stack.Redo());
    EXPECT_TRUE(robot_a->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
    EXPECT_DOUBLE_EQ(knee->GetDriveStiffness(), 80.0);

    // 2. Modifying an existing override (distinct command after MarkClean to avoid merge) restores previous override on Undo.
    stack.MarkClean();
    ASSERT_TRUE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(
            knee->GetInstanceId(), "drive_stiffness", Variant(60.0))));
    EXPECT_TRUE(robot_a->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
    EXPECT_DOUBLE_EQ(knee->GetDriveStiffness(), 60.0);

    ASSERT_TRUE(stack.Undo());
    EXPECT_TRUE(robot_a->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
    EXPECT_DOUBLE_EQ(knee->GetDriveStiffness(), 80.0);

    ASSERT_TRUE(stack.Redo());
    EXPECT_TRUE(robot_a->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
    EXPECT_DOUBLE_EQ(knee->GetDriveStiffness(), 60.0);

    // 3. ClearPropertyOverrideCommand (Revert) restores source and Undo re-applies override.
    ASSERT_TRUE(stack.Execute(std::make_unique<ClearPropertyOverrideCommand>(
            robot_a->GetInstanceId(), NodePath("Knee"), "drive_stiffness")));
    EXPECT_FALSE(robot_a->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
    EXPECT_DOUBLE_EQ(knee->GetDriveStiffness(), 100.0);

    ASSERT_TRUE(stack.Undo());
    EXPECT_TRUE(robot_a->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
    EXPECT_DOUBLE_EQ(knee->GetDriveStiffness(), 60.0);

    ASSERT_TRUE(stack.Redo());
    EXPECT_FALSE(robot_a->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
    EXPECT_DOUBLE_EQ(knee->GetDriveStiffness(), 100.0);

    // 4. Equal-to-source edit (100.0 -> 100.0) explicitly creates override and Undo clears it.
    ASSERT_TRUE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(
            knee->GetInstanceId(), "drive_stiffness", Variant(100.0))));
    EXPECT_TRUE(robot_a->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
    EXPECT_DOUBLE_EQ(knee->GetDriveStiffness(), 100.0);
    ASSERT_TRUE(stack.Undo());
    EXPECT_FALSE(robot_a->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
    ASSERT_TRUE(stack.Redo());
    EXPECT_TRUE(robot_a->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
    ASSERT_TRUE(stack.Undo());

    // 5. MergeWith across repeated edits from un-overridden state clears override on single Undo.
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            knee->GetInstanceId(), "drive_damping", Variant(6.0))));
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            knee->GetInstanceId(), "drive_damping", Variant(9.0))));
    EXPECT_TRUE(robot_a->HasPropertyOverride(NodePath("Knee"), "drive_damping"));
    EXPECT_DOUBLE_EQ(knee->GetDriveDamping(), 9.0);
    ASSERT_TRUE(stack.Undo());
    EXPECT_FALSE(robot_a->HasPropertyOverride(NodePath("Knee"), "drive_damping"));
    ASSERT_TRUE(stack.Redo());
    EXPECT_TRUE(robot_a->HasPropertyOverride(NodePath("Knee"), "drive_damping"));
    EXPECT_DOUBLE_EQ(knee->GetDriveDamping(), 9.0);

    // 6. Coupled property command (upper_limit 10 -> 1 clamps joint_position 4 -> 1; Undo restores both).
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            knee->GetInstanceId(), "upper_limit", Variant(1.0))));
    EXPECT_DOUBLE_EQ(knee->GetUpperLimit(), 1.0);
    EXPECT_DOUBLE_EQ(knee->GetJointPosition(), 1.0);
    ASSERT_TRUE(stack.Undo());
    EXPECT_FALSE(robot_a->HasPropertyOverride(NodePath("Knee"), "upper_limit"));
    EXPECT_DOUBLE_EQ(knee->GetUpperLimit(), 10.0);
    EXPECT_DOUBLE_EQ(knee->GetJointPosition(), 4.0);

    // 7. Nested scene instance edit via SetNodePropertyCommand routes to outermost Robot_A and undoes to 50.0.
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            finger->GetInstanceId(), "drive_stiffness", Variant(85.0))));
    EXPECT_TRUE(robot_a->HasPropertyOverride(NodePath("arm/Hand/finger_joint"), "drive_stiffness"));
    EXPECT_DOUBLE_EQ(finger->GetDriveStiffness(), 85.0);
    ASSERT_TRUE(stack.Undo());
    EXPECT_FALSE(robot_a->HasPropertyOverride(NodePath("arm/Hand/finger_joint"), "drive_stiffness"));
    EXPECT_DOUBLE_EQ(finger->GetDriveStiffness(), 50.0);

    // 8. Rejected value fails cleanly without mutating override state or undo stack.
    const std::size_t version_before_reject = stack.GetVersion();
    LOG_OFF;
    EXPECT_FALSE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(
            knee->GetInstanceId(), "drive_stiffness", Variant(-5.0))));
    LOG_ON;
    EXPECT_EQ(stack.GetVersion(), version_before_reject);
    EXPECT_FALSE(robot_a->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
    EXPECT_DOUBLE_EQ(knee->GetDriveStiffness(), 100.0);

    // 9. ClearPropertyOverrideCommand works on dangling overrides and Undo restores the dangling record.
    auto dangling_state = MakeRef<SceneState>();
    SceneState::NodeData inst_data;
    inst_data.type = "Node3D";
    inst_data.name = "DanglingRobot";
    inst_data.parent = -1;
    inst_data.instance = robot_prefab;
    inst_data.overrides.push_back({NodePath("deleted/old_joint"), "drive_stiffness", Variant(), Json(77.0)});
    dangling_state->AddNode(inst_data);
    auto dangling_world = MakeRef<PackedScene>();
    dangling_world->SetState(dangling_state);
    Node* dangling_inst = dangling_world->Instantiate();
    ASSERT_NE(dangling_inst, nullptr);
    root->AddChild(dangling_inst);
    ASSERT_TRUE(dangling_inst->HasPropertyOverride(NodePath("deleted/old_joint"), "drive_stiffness"));

    ASSERT_TRUE(stack.Execute(std::make_unique<ClearPropertyOverrideCommand>(
            dangling_inst->GetInstanceId(), NodePath("deleted/old_joint"), "drive_stiffness")));
    EXPECT_FALSE(dangling_inst->HasPropertyOverride(NodePath("deleted/old_joint"), "drive_stiffness"));
    ASSERT_TRUE(stack.Undo());
    EXPECT_TRUE(dangling_inst->HasPropertyOverride(NodePath("deleted/old_joint"), "drive_stiffness"));
    ASSERT_EQ(dangling_inst->GetPropertyOverrides().size(), 1u);
    ASSERT_TRUE(dangling_inst->GetPropertyOverrides()[0].raw_json.has_value());
    EXPECT_DOUBLE_EQ(dangling_inst->GetPropertyOverrides()[0].raw_json->get<double>(), 77.0);
    ASSERT_TRUE(stack.Redo());
    EXPECT_FALSE(dangling_inst->HasPropertyOverride(NodePath("deleted/old_joint"), "drive_stiffness"));
}

TEST_F(TestSceneCommand, p12_transform_command_authors_minimal_overrides_and_undoes_cleanly) {
    using namespace gobot;

    auto* src = Object::New<Node3D>();
    src->SetName("Robot");
    src->SetPosition(Vector3(1.0, 0.0, 0.0));
    auto prefab = MakeRef<PackedScene>();
    ASSERT_TRUE(prefab->Pack(src));
    Object::Delete(src);

    root = Object::New<Node3D>();
    root->SetName("World");
    auto* robot = Object::PointerCastTo<Node3D>(prefab->Instantiate());
    ASSERT_NE(robot, nullptr);
    robot->SetName("Robot_A");
    robot->SetSceneInstance(prefab);
    root->AddChild(robot);

    SceneCommandStack stack;
    Affine3 moved = Affine3::Identity();
    moved.translation() = Vector3(5.0, 2.0, -1.0);
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNode3DTransformCommand>(
            robot->GetInstanceId(), moved, false)));

    EXPECT_TRUE(robot->GetPosition().isApprox(Vector3(5.0, 2.0, -1.0), 1e-4));
    EXPECT_TRUE(robot->HasPropertyOverride(NodePath("."), "position"));
    EXPECT_FALSE(robot->HasPropertyOverride(NodePath("."), "rotation_degrees"));
    EXPECT_FALSE(robot->HasPropertyOverride(NodePath("."), "scale"));

    // Packed scene preserves the gizmo move while leaving rotation/scale inherited.
    auto world = MakeRef<PackedScene>();
    ASSERT_TRUE(world->Pack(root));
    Node* restored = world->Instantiate();
    ASSERT_NE(restored, nullptr);
    auto* restored_robot = Object::PointerCastTo<Node3D>(restored->GetNodeOrNull(NodePath("Robot_A")));
    ASSERT_NE(restored_robot, nullptr);
    EXPECT_TRUE(restored_robot->GetPosition().isApprox(Vector3(5.0, 2.0, -1.0), 1e-4));
    Object::Delete(restored);

    ASSERT_TRUE(stack.Undo());
    EXPECT_FALSE(robot->HasPropertyOverride(NodePath("."), "position"));
    EXPECT_TRUE(robot->GetPosition().isApprox(Vector3(1.0, 0.0, 0.0), 1e-4));

    ASSERT_TRUE(stack.Redo());
    EXPECT_TRUE(robot->HasPropertyOverride(NodePath("."), "position"));
    EXPECT_TRUE(robot->GetPosition().isApprox(Vector3(5.0, 2.0, -1.0), 1e-4));
}

TEST_F(TestSceneCommand, p12_rename_resource_file_preserves_instance_overrides_and_rewrites_override_refs) {
    using namespace gobot;

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_p12_rename_override_refs";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir / "robots");
    std::filesystem::create_directories(project_dir / "mats");

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    RenderServer render_server;
    ResourceSaver saver;
    ResourceLoader loader;
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    ResourceSaver::AddResourceFormatSaver(scene_saver);
    ResourceLoader::AddResourceFormatLoader(scene_loader);
    struct ResourceCleanup {
        Ref<ResourceFormatSaverScene> saver;
        Ref<ResourceFormatLoaderScene> loader;
        std::filesystem::path dir;
        ~ResourceCleanup() {
            ResourceSaver::RemoveResourceFormatSaver(saver);
            ResourceLoader::RemoveResourceFormatLoader(loader);
            std::filesystem::remove_all(dir);
        }
    } cleanup{scene_saver, scene_loader, project_dir};

    auto red_mat = MakeRef<PBRMaterial3D>();
    red_mat->SetRoughness(0.18f);
    red_mat->SetPath("res://red.jres", true);
    ASSERT_TRUE(ResourceSaver::Save(red_mat, "res://red.jres"));

    auto* robot_src = Object::New<Node3D>();
    robot_src->SetName("Robot");
    auto* knee_src = Object::New<Joint3D>();
    knee_src->SetName("Knee");
    knee_src->SetDriveStiffness(100.0);
    robot_src->AddChild(knee_src);
    auto* vis_src = Object::New<MeshInstance3D>();
    vis_src->SetName("Visual");
    robot_src->AddChild(vis_src);
    auto robot_scene = MakeRef<PackedScene>();
    ASSERT_TRUE(robot_scene->Pack(robot_src));
    Object::Delete(robot_src);
    robot_scene->SetPath("res://robot.jscn", true);
    ASSERT_TRUE(ResourceSaver::Save(robot_scene, "res://robot.jscn"));

    root = Object::New<Node3D>();
    root->SetName("World");
    Node* robot_a = robot_scene->Instantiate();
    ASSERT_NE(robot_a, nullptr);
    robot_a->SetName("Robot_A");
    robot_a->SetSceneInstance(robot_scene);
    root->AddChild(robot_a);
    ASSERT_TRUE(robot_a->SetPropertyOverride(NodePath("Knee"), "drive_stiffness", 80.0));
    ASSERT_TRUE(robot_a->SetPropertyOverride(NodePath("Visual"), "material", Variant(Ref<Material>(red_mat))));

    auto world_scene = MakeRef<PackedScene>();
    ASSERT_TRUE(world_scene->Pack(root));
    ASSERT_TRUE(ResourceSaver::Save(world_scene, "res://world.jscn"));

    SceneCommandStack stack;
    // 1. Moving robot.jscn -> robots/robot.jscn must preserve open-scene overrides on Robot_A.
    ASSERT_TRUE(stack.Execute(std::make_unique<RenameResourceFileCommand>(
            "res://robot.jscn", "res://robots/robot.jscn", root->GetInstanceId())));
    ASSERT_TRUE(robot_a->GetSceneInstance().IsValid());
    EXPECT_EQ(robot_a->GetSceneInstance()->GetPath(), "res://robots/robot.jscn");
    EXPECT_TRUE(robot_a->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
    EXPECT_TRUE(robot_a->HasPropertyOverride(NodePath("Visual"), "material"));

    // 2. Moving red.jres -> mats/crimson.jres updates both open-scene override ref and world.jscn on disk.
    ASSERT_TRUE(stack.Execute(std::make_unique<RenameResourceFileCommand>(
            "res://red.jres", "res://mats/crimson.jres", root->GetInstanceId())));
    Variant mat_override;
    ASSERT_TRUE(robot_a->TryGetPropertyOverride(NodePath("Visual"), "material", &mat_override));
    auto updated_mat = mat_override.convert<Ref<Resource>>();
    ASSERT_TRUE(updated_mat.IsValid());
    EXPECT_EQ(updated_mat->GetPath(), "res://mats/crimson.jres");

    // Cold reload world.jscn from disk after both moves succeeds cleanly!
    auto reloaded_world = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load("res://world.jscn", "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(reloaded_world.IsValid());
    Node* cold_world = reloaded_world->Instantiate();
    ASSERT_NE(cold_world, nullptr);
    EXPECT_DOUBLE_EQ(cold_world->GetNodeOrNull(NodePath("Robot_A/Knee"))->Get("drive_stiffness").convert<double>(), 80.0);
    auto* cold_vis = Object::PointerCastTo<MeshInstance3D>(cold_world->GetNodeOrNull(NodePath("Robot_A/Visual")));
    ASSERT_NE(cold_vis, nullptr);
    auto cold_mat = dynamic_pointer_cast<PBRMaterial3D>(cold_vis->GetMaterial());
    ASSERT_TRUE(cold_mat.IsValid());
    EXPECT_FLOAT_EQ(cold_mat->GetRoughness(), 0.18f);
    Object::Delete(cold_world);

    // Undo restores original file paths cleanly.
    ASSERT_TRUE(stack.Undo());
    ASSERT_TRUE(stack.Undo());
    EXPECT_TRUE(std::filesystem::exists(project_dir / "robot.jscn"));
    EXPECT_TRUE(std::filesystem::exists(project_dir / "red.jres"));
    EXPECT_TRUE(robot_a->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
}

TEST_F(TestSceneCommand, p12e_inner_instance_structural_commands_are_blocked_while_root_is_allowed) {
    using namespace gobot;

    auto* hand_src = Object::New<Node3D>();
    hand_src->SetName("Hand");
    auto* finger_src = Object::New<Joint3D>();
    finger_src->SetName("Finger");
    finger_src->SetDriveStiffness(40.0);
    hand_src->AddChild(finger_src);
    auto hand_prefab = MakeRef<PackedScene>();
    ASSERT_TRUE(hand_prefab->Pack(hand_src));
    Object::Delete(hand_src);

    auto* robot_src = Object::New<Node3D>();
    robot_src->SetName("Robot");
    auto* left_src = Object::New<Joint3D>();
    left_src->SetName("Left");
    left_src->SetDriveStiffness(100.0);
    robot_src->AddChild(left_src);
    auto* right_src = Object::New<Joint3D>();
    right_src->SetName("Right");
    right_src->SetDriveStiffness(200.0);
    robot_src->AddChild(right_src);
    Node* hand_in_robot = hand_prefab->Instantiate();
    ASSERT_NE(hand_in_robot, nullptr);
    hand_in_robot->SetSceneInstance(hand_prefab);
    robot_src->AddChild(hand_in_robot);
    auto robot_prefab = MakeRef<PackedScene>();
    ASSERT_TRUE(robot_prefab->Pack(robot_src));
    Object::Delete(robot_src);

    root = Object::New<Node3D>();
    root->SetName("World");
    auto* group = Object::New<Node3D>();
    group->SetName("Group");
    root->AddChild(group);
    auto* external_node = Object::New<Node3D>();
    external_node->SetName("External");
    root->AddChild(external_node);

    Node* robot_a = robot_prefab->Instantiate();
    ASSERT_NE(robot_a, nullptr);
    robot_a->SetName("Robot_A");
    robot_a->SetSceneInstance(robot_prefab);
    root->AddChild(robot_a);

    auto* left = Object::PointerCastTo<Joint3D>(robot_a->GetNodeOrNull(NodePath("Left")));
    auto* right = Object::PointerCastTo<Joint3D>(robot_a->GetNodeOrNull(NodePath("Right")));
    Node* hand = robot_a->GetNodeOrNull(NodePath("Hand"));
    auto* finger = Object::PointerCastTo<Joint3D>(robot_a->GetNodeOrNull(NodePath("Hand/Finger")));
    ASSERT_NE(left, nullptr);
    ASSERT_NE(right, nullptr);
    ASSERT_NE(hand, nullptr);
    ASSERT_NE(finger, nullptr);

    SceneCommandStack stack;

    // 1. Renaming inherited internal nodes (direct child or nested inner instance root) is rejected.
    EXPECT_FALSE(stack.Execute(std::make_unique<RenameNodeCommand>(left->GetInstanceId(), "Temp")));
    EXPECT_FALSE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(left->GetInstanceId(), "name", Variant(std::string("Temp")))));
    EXPECT_FALSE(stack.Execute(std::make_unique<SetNodePropertyCommand>(left->GetInstanceId(), "name", Variant(std::string("Temp")))));
    EXPECT_FALSE(stack.Execute(std::make_unique<RenameNodeCommand>(hand->GetInstanceId(), "HandRenamed")));
    EXPECT_FALSE(stack.Execute(std::make_unique<RenameNodeCommand>(finger->GetInstanceId(), "FingerRenamed")));
    EXPECT_EQ(left->GetName(), "Left");
    EXPECT_EQ(right->GetName(), "Right");
    EXPECT_EQ(hand->GetName(), "Hand");
    EXPECT_EQ(finger->GetName(), "Finger");

    // 2. Removing inherited nodes inside a scene instance is rejected.
    EXPECT_FALSE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(robot_a->GetInstanceId(), left->GetInstanceId(), false)));
    EXPECT_FALSE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(robot_a->GetInstanceId(), left->GetInstanceId(), true)));
    EXPECT_FALSE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(hand->GetInstanceId(), finger->GetInstanceId(), false)));
    EXPECT_EQ(left->GetParent(), robot_a);
    EXPECT_EQ(finger->GetParent(), hand);

    // 3. Reparenting inherited nodes out of an instance is rejected, while reparenting
    //    external nodes into an instance creates a local child (reverted below via Undo).
    EXPECT_FALSE(stack.Execute(std::make_unique<ReparentNodeCommand>(left->GetInstanceId(), root->GetInstanceId())));
    EXPECT_FALSE(stack.Execute(std::make_unique<ReparentNodeCommand>(finger->GetInstanceId(), group->GetInstanceId())));
    EXPECT_EQ(left->GetParent(), robot_a);

    ASSERT_TRUE(stack.Execute(std::make_unique<ReparentNodeCommand>(external_node->GetInstanceId(), robot_a->GetInstanceId())));
    EXPECT_EQ(external_node->GetParent(), robot_a);
    EXPECT_TRUE(Node::IsLocalChildInsideSceneInstance(external_node, root));
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(external_node->GetParent(), root);

    ASSERT_TRUE(stack.Execute(std::make_unique<ReparentNodeCommand>(external_node->GetInstanceId(), left->GetInstanceId())));
    EXPECT_EQ(external_node->GetParent(), left);
    EXPECT_TRUE(Node::IsLocalChildInsideSceneInstance(external_node, root));
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(external_node->GetParent(), root);

    // 4. Adding new local nodes or packed scenes under a scene instance root or inherited descendant succeeds
    //    and cleanly undoes without disturbing inherited children.
    auto* detached = Object::New<Node3D>();
    detached->SetName("Detached");
    const std::size_t children_before = robot_a->GetChildCount();
    ASSERT_TRUE(stack.Execute(std::make_unique<AddChildNodeCommand>(robot_a->GetInstanceId(), detached->GetInstanceId(), false)));
    EXPECT_EQ(detached->GetParent(), robot_a);
    EXPECT_TRUE(Node::IsLocalChildInsideSceneInstance(detached, root));
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(detached->GetParent(), nullptr);
    ASSERT_TRUE(stack.Execute(std::make_unique<AddChildNodeCommand>(left->GetInstanceId(), detached->GetInstanceId(), false)));
    EXPECT_EQ(detached->GetParent(), left);
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(detached->GetParent(), nullptr);

    ASSERT_TRUE(stack.Execute(std::make_unique<AddPackedSceneChildCommand>(robot_a->GetInstanceId(), hand_prefab, true, true)));
    EXPECT_EQ(robot_a->GetChildCount(), children_before + 1);
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(robot_a->GetChildCount(), children_before);
    ASSERT_TRUE(stack.Execute(std::make_unique<AddPackedSceneChildCommand>(left->GetInstanceId(), hand_prefab, true, true)));
    EXPECT_EQ(left->GetChildCount(), 1u);
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(left->GetChildCount(), 0u);
    stack.Clear();

    // Property override on Left still binds cleanly to Left and never misbinds to Right.
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(left->GetInstanceId(), "drive_stiffness", Variant(55.0))));
    auto packed_world = MakeRef<PackedScene>();
    ASSERT_TRUE(packed_world->Pack(root));
    Node* fresh = packed_world->Instantiate();
    ASSERT_NE(fresh, nullptr);
    EXPECT_DOUBLE_EQ(fresh->GetNodeOrNull(NodePath("Robot_A/Left"))->Get("drive_stiffness").convert<double>(), 55.0);
    EXPECT_DOUBLE_EQ(fresh->GetNodeOrNull(NodePath("Robot_A/Right"))->Get("drive_stiffness").convert<double>(), 200.0);
    Object::Delete(fresh);

    // 5. Outermost scene instance root itself CAN still be renamed, reparented to an ordinary node, and removed.
    ASSERT_TRUE(stack.Execute(std::make_unique<RenameNodeCommand>(robot_a->GetInstanceId(), "Robot_Renamed")));
    EXPECT_EQ(robot_a->GetName(), "Robot_Renamed");
    ASSERT_TRUE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(robot_a->GetInstanceId(), "name", Variant(std::string("Robot_PropName")))));
    EXPECT_EQ(robot_a->GetName(), "Robot_PropName");
    ASSERT_TRUE(stack.Execute(std::make_unique<ReparentNodeCommand>(robot_a->GetInstanceId(), group->GetInstanceId())));
    EXPECT_EQ(robot_a->GetParent(), group);
    ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(group->GetInstanceId(), robot_a->GetInstanceId(), false)));
    EXPECT_EQ(robot_a->GetParent(), nullptr);
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(robot_a->GetParent(), group);
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(robot_a->GetParent(), root);
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(robot_a->GetName(), "Robot_Renamed");
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(robot_a->GetName(), "Robot_A");
}

TEST_F(TestSceneCommand, p12e_undo_preserves_unclamped_authored_override_value) {
    using namespace gobot;

    auto* src = Object::New<Joint3D>();
    src->SetName("Knee");
    src->SetJointType(JointType::Revolute);
    src->SetLowerLimit(0.0);
    src->SetUpperLimit(10.0);
    src->SetJointPosition(4.0);
    src->SetDriveStiffness(100.0);
    auto asset = MakeRef<PackedScene>();
    ASSERT_TRUE(asset->Pack(src));
    Object::Delete(src);

    auto* joint = Object::PointerCastTo<Joint3D>(asset->Instantiate());
    ASSERT_NE(joint, nullptr);
    root = joint;
    joint->SetSceneInstance(asset);

    const NodePath self_path(".");
    ASSERT_TRUE(joint->SetPropertyOverride(self_path, "joint_position", 7.0));
    ASSERT_TRUE(joint->SetPropertyOverride(self_path, "upper_limit", 1.0));
    ASSERT_DOUBLE_EQ(joint->GetJointPosition(), 1.0);

    Variant stored;
    ASSERT_TRUE(joint->TryGetPropertyOverride(self_path, "joint_position", &stored));
    ASSERT_DOUBLE_EQ(stored.convert<double>(), 7.0);

    // 1. Undoing ClearPropertyOverrideCommand restores unclamped authored value 7.0 while keeping live 1.0.
    ClearPropertyOverrideCommand revert(joint->GetInstanceId(), self_path, "joint_position");
    ASSERT_TRUE(revert.Do());
    EXPECT_FALSE(joint->HasPropertyOverride(self_path, "joint_position"));
    ASSERT_TRUE(revert.Undo());
    ASSERT_TRUE(joint->TryGetPropertyOverride(self_path, "joint_position", &stored));
    EXPECT_DOUBLE_EQ(stored.convert<double>(), 7.0);
    EXPECT_DOUBLE_EQ(joint->GetJointPosition(), 1.0);

    // 2. Undoing SetObjectPropertyCommand / SetNodePropertyCommand also restores unclamped 7.0.
    SetObjectPropertyCommand edit_obj(joint->GetInstanceId(), "joint_position", Variant(0.5));
    ASSERT_TRUE(edit_obj.Do());
    EXPECT_DOUBLE_EQ(joint->GetJointPosition(), 0.5);
    ASSERT_TRUE(edit_obj.Undo());
    ASSERT_TRUE(joint->TryGetPropertyOverride(self_path, "joint_position", &stored));
    EXPECT_DOUBLE_EQ(stored.convert<double>(), 7.0);
    EXPECT_DOUBLE_EQ(joint->GetJointPosition(), 1.0);

    SetNodePropertyCommand edit_node(joint->GetInstanceId(), "joint_position", Variant(0.25));
    ASSERT_TRUE(edit_node.Do());
    EXPECT_DOUBLE_EQ(joint->GetJointPosition(), 0.25);
    ASSERT_TRUE(edit_node.Undo());
    ASSERT_TRUE(joint->TryGetPropertyOverride(self_path, "joint_position", &stored));
    EXPECT_DOUBLE_EQ(stored.convert<double>(), 7.0);

    // Clearing upper_limit reveals the preserved unclamped 7.0 override.
    ASSERT_TRUE(joint->ClearPropertyOverride(self_path, "upper_limit"));
    EXPECT_DOUBLE_EQ(joint->GetJointPosition(), 7.0);
}

TEST_F(TestSceneCommand, p12e_small_transform_persists_and_undoes_without_unrecorded_drift) {
    using namespace gobot;

    auto* src = Object::New<Joint3D>();
    src->SetName("Knee");
    src->SetEulerDegree(Vector3(30.0, 45.0, 60.0));
    auto asset = MakeRef<PackedScene>();
    ASSERT_TRUE(asset->Pack(src));
    Object::Delete(src);

    auto* joint = Object::PointerCastTo<Joint3D>(asset->Instantiate());
    ASSERT_NE(joint, nullptr);
    root = joint;
    joint->SetSceneInstance(asset);

    const Vector3 initial_rotation = joint->GetEulerDegree();
    Affine3 moved = joint->GetTransform();
    moved.translation() = Vector3(static_cast<RealType>(0.000005), 0.0, 0.0);

    SetNode3DTransformCommand move(joint->GetInstanceId(), moved, false);
    ASSERT_TRUE(move.Do());
    EXPECT_TRUE(joint->HasPropertyOverride(NodePath("."), "position"));
    EXPECT_FALSE(joint->HasPropertyOverride(NodePath("."), "rotation_degrees"));
    EXPECT_FALSE(joint->HasPropertyOverride(NodePath("."), "scale"));
    EXPECT_NEAR(static_cast<double>(joint->GetPosition().x()), 0.000005, 1e-9);
    EXPECT_TRUE(joint->GetEulerDegree().isApprox(initial_rotation, static_cast<RealType>(1e-6)));

    auto world = MakeRef<PackedScene>();
    ASSERT_TRUE(world->Pack(joint));
    auto* fresh = Object::PointerCastTo<Joint3D>(world->Instantiate());
    ASSERT_NE(fresh, nullptr);
    EXPECT_NEAR(static_cast<double>(fresh->GetPosition().x()),
                static_cast<double>(joint->GetPosition().x()),
                1e-9);
    EXPECT_TRUE(fresh->GetEulerDegree().isApprox(joint->GetEulerDegree(), static_cast<RealType>(1e-5)));
    Object::Delete(fresh);

    ASSERT_TRUE(move.Undo());
    EXPECT_FALSE(joint->HasPropertyOverride(NodePath("."), "position"));
    EXPECT_NEAR(static_cast<double>(joint->GetPosition().x()), 0.0, 1e-9);
    EXPECT_TRUE(joint->GetEulerDegree().isApprox(initial_rotation, static_cast<RealType>(1e-6)));
}

TEST_F(TestSceneCommand, p12e_editing_and_reverting_historical_rejected_override_undoes_cleanly) {
    using namespace gobot;

    auto* src = Object::New<Joint3D>();
    src->SetName("Knee");
    src->SetDriveStiffness(100.0);
    auto asset = MakeRef<PackedScene>();
    ASSERT_TRUE(asset->Pack(src));
    Object::Delete(src);

    SceneState::NodeData data;
    data.parent = -1;
    data.name = "Knee";
    data.type = "Joint3D";
    data.instance = asset;
    data.overrides.push_back({NodePath("."), "drive_stiffness", Variant(-5.0)});
    auto world = MakeRef<PackedScene>();
    world->GetState()->AddNode(data);

    // Inherited query ignores the invalid historical override.
    EXPECT_DOUBLE_EQ(world->GetInheritedProperty(NodePath("."), "drive_stiffness").convert<double>(), 100.0);

    auto* joint = Object::PointerCastTo<Joint3D>(world->Instantiate());
    ASSERT_NE(joint, nullptr);
    root = joint;
    ASSERT_DOUBLE_EQ(joint->GetDriveStiffness(), 100.0);

    PropertyOverride record;
    ASSERT_TRUE(joint->TryGetPropertyOverrideRecord(NodePath("."), "drive_stiffness", &record));
    EXPECT_EQ(record.status, PropertyOverrideStatus::Rejected);
    EXPECT_DOUBLE_EQ(record.value.convert<double>(), -5.0);

    // Editing over a historical rejected override succeeds and Undo restores live 100.0 + Rejected record.
    SetObjectPropertyCommand edit(joint->GetInstanceId(), "drive_stiffness", Variant(50.0));
    ASSERT_TRUE(edit.Do());
    EXPECT_DOUBLE_EQ(joint->GetDriveStiffness(), 50.0);
    ASSERT_TRUE(joint->TryGetPropertyOverrideRecord(NodePath("."), "drive_stiffness", &record));
    EXPECT_EQ(record.status, PropertyOverrideStatus::Applied);

    ASSERT_TRUE(edit.Undo());
    EXPECT_DOUBLE_EQ(joint->GetDriveStiffness(), 100.0);
    ASSERT_TRUE(joint->TryGetPropertyOverrideRecord(NodePath("."), "drive_stiffness", &record));
    EXPECT_EQ(record.status, PropertyOverrideStatus::Rejected);
    EXPECT_DOUBLE_EQ(record.value.convert<double>(), -5.0);

    // Reverting a historical rejected override also undoes cleanly.
    ClearPropertyOverrideCommand clear_cmd(joint->GetInstanceId(), NodePath("."), "drive_stiffness");
    ASSERT_TRUE(clear_cmd.Do());
    EXPECT_FALSE(joint->HasPropertyOverride(NodePath("."), "drive_stiffness"));
    EXPECT_DOUBLE_EQ(joint->GetDriveStiffness(), 100.0);

    ASSERT_TRUE(clear_cmd.Undo());
    EXPECT_DOUBLE_EQ(joint->GetDriveStiffness(), 100.0);
    ASSERT_TRUE(joint->TryGetPropertyOverrideRecord(NodePath("."), "drive_stiffness", &record));
    EXPECT_EQ(record.status, PropertyOverrideStatus::Rejected);
    EXPECT_DOUBLE_EQ(record.value.convert<double>(), -5.0);
}

TEST_F(TestSceneCommand, p12g_motion_mode_edit_guards_and_consecutive_undo_restore_kinematic_state) {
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

    // 1. P0-2: Motion mode rejects assembly transform edits on Joint3D and driven direct children BEFORE mutation.
    {
        auto* world_root = Object::New<Node3D>();
        world_root->SetName("World");
        root = world_root;

        Robot3D* robot = make_slider_robot(0.0, true);
        world_root->AddChild(robot);
        auto* slider = Object::PointerCastTo<Joint3D>(robot->GetNodeOrNull(NodePath("Slider")));
        auto* link = Object::PointerCastTo<Node3D>(robot->GetNodeOrNull(NodePath("Slider/Link")));
        ASSERT_NE(slider, nullptr);
        ASSERT_NE(link, nullptr);

        SceneCommandStack stack;
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                link->GetInstanceId(), "position", Variant(Vector3(5.0, 0.0, 0.0)))));
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                robot->GetInstanceId(), "mode", Variant(RobotMode::Motion))));
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                slider->GetInstanceId(), "joint_position", Variant(2.0))));
        ASSERT_TRUE(link->GetPosition().isApprox(Vector3(7.0, 0.0, 0.0), 1.0e-5));

        const std::size_t version_before_rejected = stack.GetVersion();
        EXPECT_FALSE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                link->GetInstanceId(), "position", Variant(Vector3(12.0, 0.0, 0.0)))));
        EXPECT_FALSE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(
                link->GetInstanceId(), "rotation_degrees", Variant(Vector3(0.0, 0.0, 45.0)))));
        EXPECT_FALSE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                slider->GetInstanceId(), "position", Variant(Vector3(3.0, 0.0, 0.0)))));
        EXPECT_FALSE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(
                slider->GetInstanceId(), "scale", Variant(Vector3(2.0, 2.0, 2.0)))));

        Affine3 moved = Affine3::Identity();
        moved.translation() = Vector3(9.0, 0.0, 0.0);
        EXPECT_FALSE(stack.Execute(std::make_unique<SetNode3DTransformCommand>(
                link->GetInstanceId(), moved, false)));
        EXPECT_FALSE(stack.Execute(std::make_unique<SetNode3DTransformCommand>(
                link->GetInstanceId(), moved, true)));
        EXPECT_FALSE(stack.Execute(std::make_unique<SetNode3DTransformCommand>(
                slider->GetInstanceId(), moved, false)));
        EXPECT_FALSE(stack.Execute(std::make_unique<SetNode3DTransformCommand>(
                slider->GetInstanceId(), moved, true)));
        EXPECT_FALSE(stack.Execute(std::make_unique<ClearPropertyOverrideCommand>(
                robot->GetInstanceId(), NodePath("Slider/Link"), "position")));

        EXPECT_FALSE(robot->SetPropertyOverride(NodePath("Slider/Link"), "position", Vector3(12.0, 0.0, 0.0)));
        EXPECT_FALSE(robot->SetPropertyOverride(NodePath("Slider"), "position", Vector3(3.0, 0.0, 0.0)));
        EXPECT_FALSE(robot->ClearPropertyOverride(NodePath("Slider/Link"), "position"));

        EXPECT_EQ(stack.GetVersion(), version_before_rejected);
        EXPECT_TRUE(link->GetPosition().isApprox(Vector3(7.0, 0.0, 0.0), 1.0e-5));
        EXPECT_TRUE(slider->GetPosition().isApprox(Vector3(0.0, 0.0, 0.0), 1.0e-5));
        EXPECT_FALSE(robot->HasPropertyOverride(NodePath("Slider"), "position"));

        // Moving Robot3D root itself remains allowed in Motion mode.
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                robot->GetInstanceId(), "position", Variant(Vector3(10.0, 0.0, 0.0)))));
        EXPECT_TRUE(robot->GetPosition().isApprox(Vector3(10.0, 0.0, 0.0), 1.0e-5));
        ASSERT_TRUE(stack.Undo());
        EXPECT_TRUE(robot->GetPosition().isApprox(Vector3(0.0, 0.0, 0.0), 1.0e-5));

        // 2. P1-2: Axis edit and Undo in Motion mode both update live pose immediately.
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                slider->GetInstanceId(), "axis", Variant(Vector3(0.0, 1.0, 0.0)))));
        EXPECT_TRUE(link->GetPosition().isApprox(Vector3(5.0, 2.0, 0.0), 1.0e-5));
        ASSERT_TRUE(stack.Undo());
        EXPECT_TRUE(link->GetPosition().isApprox(Vector3(7.0, 0.0, 0.0), 1.0e-5));

        // 3. P0-3: Consecutive Undo after Assembly switch and joint edit restores exact Motion pose and q_ref.
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                robot->GetInstanceId(), "mode", Variant(RobotMode::Assembly))));
        ASSERT_TRUE(link->GetPosition().isApprox(Vector3(5.0, 0.0, 0.0), 1.0e-5));
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                slider->GetInstanceId(), "joint_position", Variant(3.0))));
        EXPECT_DOUBLE_EQ(slider->GetJointPosition(), 3.0);
        EXPECT_DOUBLE_EQ(slider->GetMotionReferencePosition(), 0.0);

        ASSERT_TRUE(stack.Undo());
        EXPECT_DOUBLE_EQ(slider->GetJointPosition(), 2.0);
        EXPECT_DOUBLE_EQ(slider->GetMotionReferencePosition(), 0.0);
        EXPECT_EQ(robot->GetMode(), RobotMode::Assembly);

        ASSERT_TRUE(stack.Undo());
        EXPECT_EQ(robot->GetMode(), RobotMode::Motion);
        EXPECT_DOUBLE_EQ(slider->GetJointPosition(), 2.0);
        EXPECT_DOUBLE_EQ(slider->GetMotionReferencePosition(), 0.0);
        EXPECT_TRUE(link->GetPosition().isApprox(Vector3(7.0, 0.0, 0.0), 1.0e-5));

        ASSERT_TRUE(stack.Redo());
        ASSERT_TRUE(stack.Redo());
        EXPECT_EQ(robot->GetMode(), RobotMode::Assembly);
        EXPECT_DOUBLE_EQ(slider->GetJointPosition(), 3.0);
        EXPECT_DOUBLE_EQ(slider->GetMotionReferencePosition(), 0.0);
    }

    // 4. Non-instance brand-new robot consecutive Undo restores both motion reference state and clamped joint_position.
    {
        Robot3D* robot = make_slider_robot(0.0, false);
        auto* slider = Object::PointerCastTo<Joint3D>(robot->GetNodeOrNull(NodePath("Slider")));
        auto* link = Object::PointerCastTo<Node3D>(robot->GetNodeOrNull(NodePath("Slider/Link")));
        ASSERT_NE(slider, nullptr);
        ASSERT_NE(link, nullptr);

        SceneCommandStack stack;
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                slider->GetInstanceId(), "joint_position", Variant(1.0))));
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                robot->GetInstanceId(), "mode", Variant(RobotMode::Motion))));
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                slider->GetInstanceId(), "joint_position", Variant(3.0))));
        EXPECT_TRUE(link->GetPosition().isApprox(Vector3(2.0, 0.0, 0.0), 1.0e-5));

        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                robot->GetInstanceId(), "mode", Variant(RobotMode::Assembly))));
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                slider->GetInstanceId(), "joint_position", Variant(5.0))));
        ASSERT_TRUE(stack.Undo());
        ASSERT_TRUE(stack.Undo());
        EXPECT_EQ(robot->GetMode(), RobotMode::Motion);
        EXPECT_DOUBLE_EQ(slider->GetJointPosition(), 3.0);
        EXPECT_DOUBLE_EQ(slider->GetMotionReferencePosition(), 1.0);
        EXPECT_TRUE(link->GetPosition().isApprox(Vector3(2.0, 0.0, 0.0), 1.0e-5));

        // Undo all the way back to pristine initial state.
        ASSERT_TRUE(stack.Undo());
        ASSERT_TRUE(stack.Undo());
        ASSERT_TRUE(stack.Undo());
        EXPECT_EQ(robot->GetMode(), RobotMode::Assembly);
        EXPECT_DOUBLE_EQ(slider->GetJointPosition(), 0.0);
        EXPECT_DOUBLE_EQ(slider->GetMotionReferencePosition(), 0.0);
        EXPECT_FALSE(slider->HasAuthoredMotionReference());

        // Non-instance upper_limit clamp Undo restores previous joint_position and pose.
        slider->SetJointPosition(4.0);
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                robot->GetInstanceId(), "mode", Variant(RobotMode::Motion))));
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                slider->GetInstanceId(), "upper_limit", Variant(2.0))));
        EXPECT_DOUBLE_EQ(slider->GetJointPosition(), 2.0);
        EXPECT_DOUBLE_EQ(slider->GetMotionReferencePosition(), 4.0);
        EXPECT_TRUE(link->GetPosition().isApprox(Vector3(-2.0, 0.0, 0.0), 1.0e-5));

        ASSERT_TRUE(stack.Undo());
        EXPECT_DOUBLE_EQ(slider->GetUpperLimit(), 10.0);
        EXPECT_DOUBLE_EQ(slider->GetJointPosition(), 4.0);
        EXPECT_DOUBLE_EQ(slider->GetMotionReferencePosition(), 4.0);
        EXPECT_TRUE(link->GetPosition().isApprox(Vector3(0.0, 0.0, 0.0), 1.0e-5));

        Object::Delete(robot);
    }
}

TEST_F(TestSceneCommand, p12h_motion_hierarchy_edit_guards_and_initial_position_limit_undo) {
    using namespace gobot;

    auto* world_root = Object::New<Node3D>();
    world_root->SetName("World");
    root = world_root;

    auto* group = Object::New<Node3D>();
    group->SetName("Group");
    world_root->AddChild(group);

    auto* robot = Object::New<Robot3D>();
    robot->SetName("Robot");
    auto* slider = Object::New<Joint3D>();
    slider->SetName("Slider");
    slider->SetJointType(JointType::Prismatic);
    slider->SetAxis(Vector3(1.0, 0.0, 0.0));
    slider->SetLowerLimit(0.0);
    slider->SetUpperLimit(10.0);
    slider->SetJointPosition(0.0);
    slider->SetInitialPosition(4.0);
    robot->AddChild(slider);
    auto* link = Object::New<Link3D>();
    link->SetName("Link");
    slider->AddChild(link);
    world_root->AddChild(robot);

    auto* extra = Object::New<Link3D>();
    extra->SetName("ExtraLink");
    auto* extra_joint = Object::New<Joint3D>();
    extra_joint->SetName("ExtraJoint");
    auto extra_asset = MakeRef<PackedScene>();
    ASSERT_TRUE(extra_asset->Pack(extra));

    SceneCommandStack stack;

    // 1. P1-1: Non-instance upper_limit change clamps initial_position consistently across save/reload and Undo.
    {
        SetNodePropertyCommand edit(slider->GetInstanceId(), "upper_limit", Variant(2.0));
        ASSERT_TRUE(edit.Do());
        EXPECT_DOUBLE_EQ(slider->GetInitialPosition(), 2.0);
        for (PackedScene::PackMode mode : {PackedScene::PackMode::Authoring, PackedScene::PackMode::ExpandInstances}) {
            auto packed = MakeRef<PackedScene>();
            ASSERT_TRUE(packed->Pack(robot, mode));
            Node* copy = packed->Instantiate();
            ASSERT_NE(copy, nullptr);
            auto* copy_slider = Object::PointerCastTo<Joint3D>(copy->GetNodeOrNull(NodePath("Slider")));
            ASSERT_NE(copy_slider, nullptr);
            EXPECT_DOUBLE_EQ(copy_slider->GetInitialPosition(), 2.0);
            Object::Delete(copy);
        }
        ASSERT_TRUE(edit.Undo());
        EXPECT_DOUBLE_EQ(slider->GetUpperLimit(), 10.0);
        EXPECT_DOUBLE_EQ(slider->GetInitialPosition(), 4.0);
    }

    // 2. P0-2: Motion mode rejects structural Add/Remove/Reparent inside the driven Robot/Joint hierarchy.
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            robot->GetInstanceId(), "mode", Variant(RobotMode::Motion))));
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            slider->GetInstanceId(), "joint_position", Variant(2.0))));

    const std::size_t version_before_rejected = stack.GetVersion();
    EXPECT_FALSE(stack.Execute(std::make_unique<AddChildNodeCommand>(
            slider->GetInstanceId(), extra->GetInstanceId(), false)));
    EXPECT_FALSE(stack.Execute(std::make_unique<AddChildNodeCommand>(
            robot->GetInstanceId(), extra_joint->GetInstanceId(), false)));
    EXPECT_FALSE(stack.Execute(std::make_unique<AddPackedSceneChildCommand>(
            slider->GetInstanceId(), extra_asset, false, true)));
    EXPECT_FALSE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
            slider->GetInstanceId(), link->GetInstanceId(), false)));
    EXPECT_FALSE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
            robot->GetInstanceId(), slider->GetInstanceId(), false)));
    EXPECT_FALSE(stack.Execute(std::make_unique<ReparentNodeCommand>(
            link->GetInstanceId(), robot->GetInstanceId())));
    EXPECT_FALSE(stack.Execute(std::make_unique<ReparentNodeCommand>(
            link->GetInstanceId(), world_root->GetInstanceId())));
    EXPECT_FALSE(stack.Execute(std::make_unique<ReparentNodeCommand>(
            slider->GetInstanceId(), group->GetInstanceId())));
    EXPECT_FALSE(stack.Execute(std::make_unique<ReparentNodeCommand>(
            group->GetInstanceId(), slider->GetInstanceId())));

    EXPECT_EQ(stack.GetVersion(), version_before_rejected);
    EXPECT_EQ(link->GetParent(), slider);
    EXPECT_EQ(slider->GetParent(), robot);
    EXPECT_EQ(extra->GetParent(), nullptr);
    EXPECT_EQ(extra_joint->GetParent(), nullptr);
    Object::Delete(extra_joint);

    // Reparenting the whole Robot3D under another World group remains allowed in Motion mode.
    ASSERT_TRUE(stack.Execute(std::make_unique<ReparentNodeCommand>(
            robot->GetInstanceId(), group->GetInstanceId())));
    EXPECT_EQ(robot->GetParent(), group);
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(robot->GetParent(), world_root);

    // Switching back to Assembly mode re-enables structural edits and Undo/Redo cleanly.
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            robot->GetInstanceId(), "mode", Variant(RobotMode::Assembly))));
    ASSERT_TRUE(stack.Execute(std::make_unique<AddChildNodeCommand>(
            slider->GetInstanceId(), extra->GetInstanceId(), false)));
    EXPECT_EQ(extra->GetParent(), slider);
    ASSERT_TRUE(stack.Execute(std::make_unique<ReparentNodeCommand>(
            link->GetInstanceId(), robot->GetInstanceId())));
    EXPECT_EQ(link->GetParent(), robot);
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(link->GetParent(), slider);
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(extra->GetParent(), nullptr);
}

TEST_F(TestSceneCommand, p12i_merged_limit_redo_and_motion_attach_sync) {
    using namespace gobot;

    auto make_robot = [](bool as_instance) -> Robot3D* {
        auto* source = Object::New<Robot3D>();
        source->SetName("Robot");
        auto* slider = Object::New<Joint3D>();
        slider->SetName("Slider");
        slider->SetJointType(JointType::Prismatic);
        slider->SetAxis(Vector3(1.0, 0.0, 0.0));
        slider->SetLowerLimit(0.0);
        slider->SetUpperLimit(10.0);
        slider->SetJointPosition(0.0);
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
        Node* inst = asset->Instantiate();
        EXPECT_NE(inst, nullptr);
        inst->SetSceneInstance(asset);
        return Object::PointerCastTo<Robot3D>(inst);
    };

    auto check_merged_limits = [&](auto make_cmd, bool as_instance, RealType expected_after_6) {
        Robot3D* robot = make_robot(as_instance);
        auto* slider = Object::PointerCastTo<Joint3D>(robot->GetNodeOrNull(NodePath("Slider")));
        auto* link = Object::PointerCastTo<Node3D>(robot->GetNodeOrNull(NodePath("Slider/Link")));
        ASSERT_NE(slider, nullptr);
        ASSERT_NE(link, nullptr);

        SceneCommandStack stack;
        ASSERT_TRUE(stack.Execute(make_cmd(slider->GetInstanceId(), "initial_position", Variant(4.0))));
        ASSERT_TRUE(stack.Execute(make_cmd(robot->GetInstanceId(), "mode", Variant(RobotMode::Motion))));
        ASSERT_TRUE(stack.Execute(make_cmd(slider->GetInstanceId(), "joint_position", Variant(4.0))));
        ASSERT_TRUE(stack.Execute(make_cmd(slider->GetInstanceId(), "upper_limit", Variant(2.0))));
        ASSERT_TRUE(stack.Execute(make_cmd(slider->GetInstanceId(), "upper_limit", Variant(6.0))));
        EXPECT_DOUBLE_EQ(slider->GetUpperLimit(), 6.0);
        EXPECT_DOUBLE_EQ(slider->GetJointPosition(), expected_after_6);
        EXPECT_DOUBLE_EQ(slider->GetInitialPosition(), expected_after_6);
        EXPECT_TRUE(link->GetPosition().isApprox(Vector3(expected_after_6, 0.0, 0.0), 1.0e-5));

        auto saved_scene = MakeRef<PackedScene>();
        ASSERT_TRUE(saved_scene->Pack(robot));
        stack.MarkClean();
        ASSERT_FALSE(stack.IsDirty());

        ASSERT_TRUE(stack.Undo());
        EXPECT_TRUE(stack.IsDirty());
        EXPECT_DOUBLE_EQ(slider->GetUpperLimit(), 10.0);
        EXPECT_DOUBLE_EQ(slider->GetJointPosition(), 4.0);
        EXPECT_DOUBLE_EQ(slider->GetInitialPosition(), 4.0);
        EXPECT_TRUE(link->GetPosition().isApprox(Vector3(4.0, 0.0, 0.0), 1.0e-5));

        ASSERT_TRUE(stack.Redo());
        EXPECT_FALSE(stack.IsDirty());
        EXPECT_DOUBLE_EQ(slider->GetUpperLimit(), 6.0);
        EXPECT_DOUBLE_EQ(slider->GetJointPosition(), expected_after_6);
        EXPECT_DOUBLE_EQ(slider->GetInitialPosition(), expected_after_6);
        EXPECT_TRUE(link->GetPosition().isApprox(Vector3(expected_after_6, 0.0, 0.0), 1.0e-5));

        Node* reloaded = saved_scene->Instantiate();
        ASSERT_NE(reloaded, nullptr);
        auto* reloaded_slider = Object::PointerCastTo<Joint3D>(reloaded->GetNodeOrNull(NodePath("Slider")));
        auto* reloaded_link = Object::PointerCastTo<Node3D>(reloaded->GetNodeOrNull(NodePath("Slider/Link")));
        ASSERT_NE(reloaded_slider, nullptr);
        ASSERT_NE(reloaded_link, nullptr);
        EXPECT_DOUBLE_EQ(reloaded_slider->GetUpperLimit(), slider->GetUpperLimit());
        EXPECT_DOUBLE_EQ(reloaded_slider->GetJointPosition(), slider->GetJointPosition());
        EXPECT_DOUBLE_EQ(reloaded_slider->GetInitialPosition(), slider->GetInitialPosition());
        EXPECT_TRUE(reloaded_link->GetPosition().isApprox(link->GetPosition(), 1.0e-5));
        Object::Delete(reloaded);

        // Multi-step merge chain (10 -> 2 -> 6 -> 1 -> 8) on plain node preserves final clamped state across Undo/Redo.
        if (!as_instance) {
            ASSERT_TRUE(stack.Execute(make_cmd(slider->GetInstanceId(), "upper_limit", Variant(1.0))));
            ASSERT_TRUE(stack.Execute(make_cmd(slider->GetInstanceId(), "upper_limit", Variant(8.0))));
            EXPECT_DOUBLE_EQ(slider->GetJointPosition(), 1.0);
            EXPECT_DOUBLE_EQ(slider->GetInitialPosition(), 1.0);
            ASSERT_TRUE(stack.Undo());
            EXPECT_DOUBLE_EQ(slider->GetUpperLimit(), 6.0);
            EXPECT_DOUBLE_EQ(slider->GetJointPosition(), 2.0);
            EXPECT_DOUBLE_EQ(slider->GetInitialPosition(), 2.0);
            ASSERT_TRUE(stack.Redo());
            EXPECT_DOUBLE_EQ(slider->GetUpperLimit(), 8.0);
            EXPECT_DOUBLE_EQ(slider->GetJointPosition(), 1.0);
            EXPECT_DOUBLE_EQ(slider->GetInitialPosition(), 1.0);
            EXPECT_TRUE(link->GetPosition().isApprox(Vector3(1.0, 0.0, 0.0), 1.0e-5));
        }

        Object::Delete(robot);
    };

    check_merged_limits(
            [](ObjectID id, std::string prop, Variant val) {
                return std::make_unique<SetNodePropertyCommand>(id, std::move(prop), std::move(val));
            },
            false,
            2.0);
    check_merged_limits(
            [](ObjectID id, std::string prop, Variant val) {
                return std::make_unique<SetObjectPropertyCommand>(id, std::move(prop), std::move(val));
            },
            false,
            2.0);
    check_merged_limits(
            [](ObjectID id, std::string prop, Variant val) {
                return std::make_unique<SetObjectPropertyCommand>(id, std::move(prop), std::move(val));
            },
            true,
            4.0);

    auto check_motion_roundtrip = [](Robot3D* robot, const NodePath& slider_path, const NodePath& link_path, RealType expected_x) {
        auto* live_slider = Object::PointerCastTo<Joint3D>(robot->GetNodeOrNull(slider_path));
        auto* live_link = Object::PointerCastTo<Node3D>(robot->GetNodeOrNull(link_path));
        ASSERT_NE(live_slider, nullptr);
        ASSERT_NE(live_link, nullptr);
        EXPECT_TRUE(live_slider->IsMotionModeEnabled());
        EXPECT_TRUE(live_link->GetPosition().isApprox(Vector3(expected_x, 0.0, 0.0), 1.0e-5));
        for (PackedScene::PackMode mode : {PackedScene::PackMode::Authoring, PackedScene::PackMode::ExpandInstances}) {
            auto packed = MakeRef<PackedScene>();
            ASSERT_TRUE(packed->Pack(robot, mode));
            Node* copy = packed->Instantiate();
            ASSERT_NE(copy, nullptr);
            auto* copy_slider = Object::PointerCastTo<Joint3D>(copy->GetNodeOrNull(slider_path));
            auto* copy_link = Object::PointerCastTo<Node3D>(copy->GetNodeOrNull(link_path));
            ASSERT_NE(copy_slider, nullptr);
            ASSERT_NE(copy_link, nullptr);
            EXPECT_TRUE(copy_slider->IsMotionModeEnabled());
            EXPECT_DOUBLE_EQ(copy_slider->GetJointPosition(), live_slider->GetJointPosition());
            EXPECT_DOUBLE_EQ(copy_slider->GetMotionReferencePosition(), live_slider->GetMotionReferencePosition());
            EXPECT_TRUE(copy_link->GetPosition().isApprox(live_link->GetPosition(), 1.0e-5));
            Object::Delete(copy);
        }
    };

    // P0-2a: Empty Robot3D in Motion mode -> reparent Joint3D directly, edit q, verify round-trip and Undo.
    {
        auto* world = Object::New<Node3D>();
        world->SetName("World");
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Empty");
        world->AddChild(robot);
        robot->SetMode(RobotMode::Motion);

        Robot3D* src = make_robot(false);
        auto joint_asset = MakeRef<PackedScene>();
        ASSERT_TRUE(joint_asset->Pack(src->GetNodeOrNull(NodePath("Slider"))));
        Object::Delete(src);

        auto* slider = Object::PointerCastTo<Joint3D>(joint_asset->Instantiate());
        ASSERT_NE(slider, nullptr);
        world->AddChild(slider);
        EXPECT_FALSE(slider->IsMotionModeEnabled());

        SceneCommandStack stack;
        ASSERT_TRUE(stack.Execute(std::make_unique<ReparentNodeCommand>(
                slider->GetInstanceId(), robot->GetInstanceId())));
        EXPECT_TRUE(slider->IsMotionModeEnabled());
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                slider->GetInstanceId(), "joint_position", Variant(2.0))));
        check_motion_roundtrip(robot, NodePath("Slider"), NodePath("Slider/Link"), 2.0);

        // Undo joint move and reparent cleanly restores detached non-motion state.
        ASSERT_TRUE(stack.Undo());
        ASSERT_TRUE(stack.Undo());
        EXPECT_EQ(slider->GetParent(), world);
        EXPECT_FALSE(slider->IsMotionModeEnabled());
        auto* link = Object::PointerCastTo<Node3D>(slider->GetNodeOrNull(NodePath("Link")));
        ASSERT_NE(link, nullptr);
        EXPECT_TRUE(link->GetPosition().isApprox(Vector3::Zero(), 1.0e-5));

        Object::Delete(world);
    }

    // P0-2b: Indirect attach through plain Link3D & top-down script construction in Motion mode.
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("TopDown");
        robot->SetMode(RobotMode::Motion);

        auto* frame = Object::New<Link3D>();
        frame->SetName("Frame");
        auto* slider = Object::New<Joint3D>();
        slider->SetName("Slider");
        slider->SetJointType(JointType::Prismatic);
        slider->SetAxis(Vector3(1.0, 0.0, 0.0));
        slider->SetLowerLimit(0.0);
        slider->SetUpperLimit(10.0);
        auto* link = Object::New<Link3D>();
        link->SetName("Link");

        SceneCommandStack stack;
        ASSERT_TRUE(stack.Execute(std::make_unique<AddChildNodeCommand>(
                robot->GetInstanceId(), frame->GetInstanceId(), false)));
        ASSERT_TRUE(stack.Execute(std::make_unique<AddChildNodeCommand>(
                frame->GetInstanceId(), slider->GetInstanceId(), false)));
        EXPECT_TRUE(slider->IsMotionModeEnabled());
        ASSERT_TRUE(stack.Execute(std::make_unique<AddChildNodeCommand>(
                slider->GetInstanceId(), link->GetInstanceId(), false)));
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                link->GetInstanceId(), "position", Variant(Vector3(5.0, 0.0, 0.0)))));
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                slider->GetInstanceId(), "joint_position", Variant(2.0))));
        check_motion_roundtrip(robot, NodePath("Frame/Slider"), NodePath("Frame/Slider/Link"), 7.0);

        // Once posed in Motion mode, assembly edits and structural mutations are locked.
        EXPECT_FALSE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                link->GetInstanceId(), "position", Variant(Vector3(1.0, 0.0, 0.0)))));
        EXPECT_FALSE(stack.Execute(std::make_unique<ReparentNodeCommand>(
                link->GetInstanceId(), robot->GetInstanceId())));

        // Indirect subtree attach (arm -> nested_slider -> nested_link) into an empty Motion robot.
        auto* robot2 = Object::New<Robot3D>();
        robot2->SetName("SubtreeHost");
        robot2->SetMode(RobotMode::Motion);
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        auto* sub_slider = Object::New<Joint3D>();
        sub_slider->SetName("SubSlider");
        sub_slider->SetJointType(JointType::Prismatic);
        sub_slider->SetAxis(Vector3(1.0, 0.0, 0.0));
        sub_slider->SetLowerLimit(0.0);
        sub_slider->SetUpperLimit(10.0);
        sub_slider->SetMotionReferencePosition(0.0);
        sub_slider->SetJointPosition(3.0);
        auto* sub_link = Object::New<Link3D>();
        sub_link->SetName("SubLink");
        sub_slider->AddChild(sub_link);
        arm->AddChild(sub_slider);
        EXPECT_FALSE(sub_slider->IsMotionModeEnabled());
        EXPECT_TRUE(sub_link->GetPosition().isApprox(Vector3::Zero(), 1.0e-5));

        // Attaching pre-displaced subtree immediately applies motion pose.
        robot2->AddChild(arm);
        check_motion_roundtrip(robot2, NodePath("Arm/SubSlider"), NodePath("Arm/SubSlider/SubLink"), 3.0);

        // Detaching restores assembly pose and disables motion mode.
        robot2->RemoveChild(arm);
        EXPECT_FALSE(sub_slider->IsMotionModeEnabled());
        EXPECT_TRUE(sub_link->GetPosition().isApprox(Vector3::Zero(), 1.0e-5));

        // Moving a whole Motion Robot3D under an Assembly parent preserves its own joints' motion mode.
        auto* outer_assembly = Object::New<Robot3D>();
        outer_assembly->SetName("OuterAssembly");
        outer_assembly->SetMode(RobotMode::Assembly);
        outer_assembly->AddChild(robot);
        EXPECT_TRUE(slider->IsMotionModeEnabled());
        EXPECT_TRUE(link->GetPosition().isApprox(Vector3(7.0, 0.0, 0.0), 1.0e-5));
        outer_assembly->RemoveChild(robot);
        EXPECT_TRUE(slider->IsMotionModeEnabled());

        Object::Delete(outer_assembly);
        Object::Delete(arm);
        Object::Delete(robot2);
        Object::Delete(robot);
    }
}

TEST_F(TestSceneCommand, p12i_undo_first_drive_releases_assembly_pose_cache_and_nested_robot_guard) {
    using namespace gobot;

    auto verify_roundtrip_x = [](Robot3D* robot, const NodePath& link_path, RealType expected_x) {
        auto* live_link = Object::PointerCastTo<Node3D>(robot->GetNodeOrNull(link_path));
        ASSERT_NE(live_link, nullptr);
        EXPECT_TRUE(live_link->GetPosition().isApprox(Vector3(expected_x, 0.0, 0.0), 1.0e-5));
        for (PackedScene::PackMode mode : {PackedScene::PackMode::Authoring, PackedScene::PackMode::ExpandInstances}) {
            SCOPED_TRACE(mode == PackedScene::PackMode::Authoring ? "Authoring" : "ExpandInstances");
            auto packed = MakeRef<PackedScene>();
            ASSERT_TRUE(packed->Pack(robot, mode));
            Node* copy = packed->Instantiate();
            ASSERT_NE(copy, nullptr);
            auto* copy_link = Object::PointerCastTo<Node3D>(copy->GetNodeOrNull(link_path));
            ASSERT_NE(copy_link, nullptr);
            EXPECT_TRUE(copy_link->GetPosition().isApprox(Vector3(expected_x, 0.0, 0.0), 1.0e-5));
            Object::Delete(copy);
        }
    };

    auto make_empty_motion_bot = [](bool joint_as_instance) -> Robot3D* {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Bot");
        robot->SetMode(RobotMode::Motion);
        auto* joint = Object::New<Joint3D>();
        joint->SetName("Slider");
        joint->SetJointType(JointType::Prismatic);
        joint->SetAxis(Vector3(1.0, 0.0, 0.0));
        joint->SetLowerLimit(-10.0);
        joint->SetUpperLimit(10.0);
        auto* link = Object::New<Link3D>();
        link->SetName("Link");
        joint->AddChild(link);
        if (!joint_as_instance) {
            robot->AddChild(joint);
            return robot;
        }
        auto joint_asset = MakeRef<PackedScene>();
        EXPECT_TRUE(joint_asset->Pack(joint));
        Object::Delete(joint);
        Node* joint_inst = joint_asset->Instantiate();
        EXPECT_NE(joint_inst, nullptr);
        joint_inst->SetSceneInstance(joint_asset);
        robot->AddChild(joint_inst);
        return robot;
    };

    // 1. Exact 4-step Undo/Redo sequence across SetObjectPropertyCommand, SetNodePropertyCommand,
    //    and scene-instance Joint3D: Undo drive -> Undo assembly offset -> Authoring & Play == 0
    //    -> Redo -> 5 -> Redo -> 7.
    auto check_four_step_undo_redo = [&](auto make_cmd, bool joint_as_instance) {
        Robot3D* robot = make_empty_motion_bot(joint_as_instance);
        auto* joint = Object::PointerCastTo<Joint3D>(robot->GetNodeOrNull(NodePath("Slider")));
        auto* link = Object::PointerCastTo<Link3D>(robot->GetNodeOrNull(NodePath("Slider/Link")));
        ASSERT_NE(joint, nullptr);
        ASSERT_NE(link, nullptr);

        SceneCommandStack stack;
        EXPECT_TRUE(joint->IsMotionModeEnabled());
        EXPECT_FALSE(joint->IsMotionEditLocked());

        ASSERT_TRUE(stack.Execute(make_cmd(link->GetInstanceId(), "position", Variant(Vector3(5.0, 0.0, 0.0)))));
        EXPECT_FALSE(joint->IsMotionEditLocked());
        ASSERT_TRUE(stack.Execute(make_cmd(joint->GetInstanceId(), "joint_position", Variant(2.0))));
        EXPECT_TRUE(joint->IsMotionEditLocked());
        verify_roundtrip_x(robot, NodePath("Slider/Link"), 7.0);

        ASSERT_TRUE(stack.Undo());
        EXPECT_DOUBLE_EQ(joint->GetJointPosition(), 0.0);
        EXPECT_FALSE(joint->IsMotionEditLocked());
        verify_roundtrip_x(robot, NodePath("Slider/Link"), 5.0);

        ASSERT_TRUE(stack.Undo());
        EXPECT_FALSE(joint->IsMotionEditLocked());
        verify_roundtrip_x(robot, NodePath("Slider/Link"), 0.0);

        ASSERT_TRUE(stack.Redo());
        EXPECT_FALSE(joint->IsMotionEditLocked());
        verify_roundtrip_x(robot, NodePath("Slider/Link"), 5.0);

        ASSERT_TRUE(stack.Redo());
        EXPECT_TRUE(joint->IsMotionEditLocked());
        verify_roundtrip_x(robot, NodePath("Slider/Link"), 7.0);

        // Undo first drive and author a brand-new assembly offset + re-drive.
        ASSERT_TRUE(stack.Undo());
        EXPECT_FALSE(joint->IsMotionEditLocked());
        ASSERT_TRUE(stack.Execute(make_cmd(link->GetInstanceId(), "position", Variant(Vector3(9.0, 0.0, 0.0)))));
        verify_roundtrip_x(robot, NodePath("Slider/Link"), 9.0);
        ASSERT_TRUE(stack.Execute(make_cmd(joint->GetInstanceId(), "joint_position", Variant(2.0))));
        EXPECT_TRUE(joint->IsMotionEditLocked());
        verify_roundtrip_x(robot, NodePath("Slider/Link"), 11.0);

        Object::Delete(robot);
    };

    check_four_step_undo_redo(
            [](ObjectID id, std::string prop, Variant val) {
                return std::make_unique<SetObjectPropertyCommand>(id, std::move(prop), std::move(val));
            },
            false);
    check_four_step_undo_redo(
            [](ObjectID id, std::string prop, Variant val) {
                return std::make_unique<SetNodePropertyCommand>(id, std::move(prop), std::move(val));
            },
            false);
    check_four_step_undo_redo(
            [](ObjectID id, std::string prop, Variant val) {
                return std::make_unique<SetObjectPropertyCommand>(id, std::move(prop), std::move(val));
            },
            true);

    // 2. Merged first drive back to zero (0 -> 2 -> 0) and limit-triggered first drive (lower_limit: -10 -> 2).
    {
        Robot3D* robot = make_empty_motion_bot(false);
        auto* joint = Object::PointerCastTo<Joint3D>(robot->GetNodeOrNull(NodePath("Slider")));
        auto* link = Object::PointerCastTo<Link3D>(robot->GetNodeOrNull(NodePath("Slider/Link")));
        ASSERT_NE(joint, nullptr);
        ASSERT_NE(link, nullptr);

        SceneCommandStack stack;
        Affine3 offset_transform = Affine3::Identity();
        offset_transform.translation() = Vector3(5.0, 0.0, 0.0);
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNode3DTransformCommand>(
                link->GetInstanceId(),
                offset_transform,
                false)));
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                joint->GetInstanceId(), "joint_position", Variant(2.0))));
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                joint->GetInstanceId(), "joint_position", Variant(0.0))));
        EXPECT_TRUE(joint->IsMotionEditLocked());
        EXPECT_TRUE(joint->HasAuthoredMotionReference());

        ASSERT_TRUE(stack.Undo());
        EXPECT_FALSE(joint->IsMotionEditLocked());
        EXPECT_FALSE(joint->HasAuthoredMotionReference());
        ASSERT_TRUE(stack.Undo());
        verify_roundtrip_x(robot, NodePath("Slider/Link"), 0.0);

        ASSERT_TRUE(stack.Redo());
        EXPECT_FALSE(joint->IsMotionEditLocked());
        verify_roundtrip_x(robot, NodePath("Slider/Link"), 5.0);
        ASSERT_TRUE(stack.Redo());
        EXPECT_TRUE(joint->IsMotionEditLocked());
        EXPECT_TRUE(joint->HasAuthoredMotionReference());
        verify_roundtrip_x(robot, NodePath("Slider/Link"), 5.0);

        // Limit-clamp triggered first drive.
        ASSERT_TRUE(stack.Undo());
        EXPECT_FALSE(joint->IsMotionEditLocked());
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                joint->GetInstanceId(), "lower_limit", Variant(2.0))));
        EXPECT_TRUE(joint->IsMotionEditLocked());
        verify_roundtrip_x(robot, NodePath("Slider/Link"), 7.0);
        ASSERT_TRUE(stack.Undo());
        EXPECT_FALSE(joint->IsMotionEditLocked());
        verify_roundtrip_x(robot, NodePath("Slider/Link"), 5.0);
        ASSERT_TRUE(stack.Undo());
        verify_roundtrip_x(robot, NodePath("Slider/Link"), 0.0);
        ASSERT_TRUE(stack.Redo());
        verify_roundtrip_x(robot, NodePath("Slider/Link"), 5.0);
        ASSERT_TRUE(stack.Redo());
        EXPECT_TRUE(joint->IsMotionEditLocked());
        verify_roundtrip_x(robot, NodePath("Slider/Link"), 7.0);

        Object::Delete(robot);
    }

    // 3. Undoing Robot3D::mode change from unlocked Motion preserves unlocked assembly state.
    {
        Robot3D* robot = make_empty_motion_bot(false);
        auto* joint = Object::PointerCastTo<Joint3D>(robot->GetNodeOrNull(NodePath("Slider")));
        auto* link = Object::PointerCastTo<Link3D>(robot->GetNodeOrNull(NodePath("Slider/Link")));
        ASSERT_NE(joint, nullptr);
        ASSERT_NE(link, nullptr);

        SceneCommandStack stack;
        ASSERT_TRUE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(
                link->GetInstanceId(), "position", Variant(Vector3(5.0, 0.0, 0.0)))));
        ASSERT_TRUE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(
                robot->GetInstanceId(), "mode", Variant(RobotMode::Assembly))));
        EXPECT_FALSE(joint->IsMotionModeEnabled());
        ASSERT_TRUE(stack.Undo());
        EXPECT_TRUE(joint->IsMotionModeEnabled());
        EXPECT_FALSE(joint->IsMotionEditLocked());
        ASSERT_TRUE(stack.Undo());
        verify_roundtrip_x(robot, NodePath("Slider/Link"), 0.0);
        ASSERT_TRUE(stack.Redo());
        verify_roundtrip_x(robot, NodePath("Slider/Link"), 5.0);
        ASSERT_TRUE(stack.Redo());
        EXPECT_EQ(robot->GetMode(), RobotMode::Assembly);
        verify_roundtrip_x(robot, NodePath("Slider/Link"), 5.0);

        Object::Delete(robot);
    }

    // 4. Outer locked Motion Robot3D does not block structural edits inside a nested Assembly Robot3D.
    {
        auto* outer = Object::New<Robot3D>();
        outer->SetName("Outer");
        auto* outer_joint = Object::New<Joint3D>();
        outer_joint->SetName("OuterJoint");
        outer_joint->SetJointType(JointType::Prismatic);
        outer_joint->SetAxis(Vector3(1.0, 0.0, 0.0));
        auto* outer_link = Object::New<Link3D>();
        outer_link->SetName("OuterLink");
        outer_joint->AddChild(outer_link);
        outer->AddChild(outer_joint);

        auto* inner = Object::New<Robot3D>();
        inner->SetName("Inner");
        inner->SetMode(RobotMode::Assembly);
        auto* inner_link = Object::New<Link3D>();
        inner_link->SetName("InnerLink");
        inner->AddChild(inner_link);
        outer->AddChild(inner);

        outer->SetMode(RobotMode::Motion);
        ASSERT_TRUE(outer_joint->IsMotionEditLocked());
        EXPECT_EQ(inner->GetMode(), RobotMode::Assembly);

        auto* direct_inner_joint = Object::New<Joint3D>();
        direct_inner_joint->SetName("DirectInnerJoint");
        auto* indirect_inner_joint = Object::New<Joint3D>();
        indirect_inner_joint->SetName("IndirectInnerJoint");
        auto* blocked_outer_joint = Object::New<Joint3D>();
        blocked_outer_joint->SetName("BlockedOuterJoint");
        auto* blocked_under_outer_joint = Object::New<Link3D>();
        blocked_under_outer_joint->SetName("BlockedUnderOuterJoint");

        SceneCommandStack stack;
        ASSERT_TRUE(stack.Execute(std::make_unique<AddChildNodeCommand>(
                inner->GetInstanceId(), direct_inner_joint->GetInstanceId(), false)));
        EXPECT_EQ(direct_inner_joint->GetParent(), inner);
        EXPECT_FALSE(direct_inner_joint->IsMotionModeEnabled());

        ASSERT_TRUE(stack.Execute(std::make_unique<AddChildNodeCommand>(
                inner_link->GetInstanceId(), indirect_inner_joint->GetInstanceId(), false)));
        EXPECT_EQ(indirect_inner_joint->GetParent(), inner_link);
        EXPECT_FALSE(indirect_inner_joint->IsMotionModeEnabled());

        // Outer robot and its locked joint still reject articulated mutations belonging to Outer.
        EXPECT_FALSE(stack.Execute(std::make_unique<AddChildNodeCommand>(
                outer->GetInstanceId(), blocked_outer_joint->GetInstanceId(), false)));
        EXPECT_FALSE(stack.Execute(std::make_unique<AddChildNodeCommand>(
                outer_joint->GetInstanceId(), blocked_under_outer_joint->GetInstanceId(), false)));
        EXPECT_FALSE(stack.Execute(std::make_unique<ReparentNodeCommand>(
                direct_inner_joint->GetInstanceId(), outer->GetInstanceId())));

        Object::Delete(blocked_outer_joint);
        Object::Delete(blocked_under_outer_joint);
        Object::Delete(outer);
    }
}

TEST_F(TestSceneCommand, p12i_adjacent_joint_chain_preserves_pose_across_order_pack_and_undo) {
    using namespace gobot;

    auto compose_pose = [](Node* root, const std::initializer_list<const char*>& paths) -> Vector3 {
        Affine3 composed = Affine3::Identity();
        for (const char* path : paths) {
            auto* node = Object::PointerCastTo<Node3D>(root->GetNodeOrNull(NodePath(path)));
            EXPECT_NE(node, nullptr) << "missing node at " << path;
            if (node != nullptr) {
                composed = composed * node->GetTransform();
            }
        }
        return composed.translation();
    };

    // 1. Scene-instance adjacent Prismatic X -> Y -> Tip in both edit orders (X then Y, Y then X),
    //    with both zero and non-zero assembly offsets, across Authoring, ExpandInstances, and Undo/Redo.
    for (bool x_first : {true, false}) {
        for (bool with_offsets : {false, true}) {
            SCOPED_TRACE(std::string(x_first ? "X_first_" : "Y_first_") +
                         (with_offsets ? "with_offsets" : "zero_offsets"));
            const Vector3 x_offset = with_offsets ? Vector3(0.5, 0.0, 0.0) : Vector3::Zero();
            const Vector3 y_offset = with_offsets ? Vector3(0.0, 0.25, 0.0) : Vector3::Zero();
            const Vector3 tip_offset = with_offsets ? Vector3(0.0, 0.0, 0.75) : Vector3::Zero();

            auto* source = Object::New<Robot3D>();
            source->SetName("Bot");
            auto* source_x = Object::New<Joint3D>();
            source_x->SetName("X");
            source_x->SetJointType(JointType::Prismatic);
            source_x->SetAxis(Vector3(1.0, 0.0, 0.0));
            source_x->SetPosition(x_offset);
            auto* source_y = Object::New<Joint3D>();
            source_y->SetName("Y");
            source_y->SetJointType(JointType::Prismatic);
            source_y->SetAxis(Vector3(0.0, 1.0, 0.0));
            source_y->SetPosition(y_offset);
            auto* source_tip = Object::New<Link3D>();
            source_tip->SetName("Tip");
            source_tip->SetPosition(tip_offset);
            source->AddChild(source_x);
            source_x->AddChild(source_y);
            source_y->AddChild(source_tip);

            auto asset = MakeRef<PackedScene>();
            ASSERT_TRUE(asset->Pack(source));
            Object::Delete(source);

            auto* world = Object::New<Node3D>();
            world->SetName("World");
            Node* bot = asset->Instantiate();
            ASSERT_NE(bot, nullptr);
            bot->SetSceneInstance(asset);
            world->AddChild(bot);

            SceneCommandStack stack;
            auto set_prop = [&](const char* path, const char* name, Variant value) {
                return stack.Execute(std::make_unique<SetObjectPropertyCommand>(
                        bot->GetNodeOrNull(NodePath(path))->GetInstanceId(), name, std::move(value)));
            };

            ASSERT_TRUE(set_prop(".", "mode", Variant(RobotMode::Motion)));
            if (x_first) {
                ASSERT_TRUE(set_prop("X", "joint_position", Variant(2.0)));
                ASSERT_TRUE(set_prop("X/Y", "joint_position", Variant(3.0)));
            } else {
                ASSERT_TRUE(set_prop("X/Y", "joint_position", Variant(3.0)));
                ASSERT_TRUE(set_prop("X", "joint_position", Variant(2.0)));
            }

            const Vector3 expected_motion_tip = x_offset + y_offset + tip_offset + Vector3(2.0, 3.0, 0.0);
            const Vector3 expected_assembly_tip = x_offset + y_offset + tip_offset;
            const auto paths = {"Bot", "Bot/X", "Bot/X/Y", "Bot/X/Y/Tip"};
            ASSERT_TRUE(compose_pose(world, paths).isApprox(expected_motion_tip, 1.0e-5));

            for (auto mode : {PackedScene::PackMode::Authoring, PackedScene::PackMode::ExpandInstances}) {
                auto packed = MakeRef<PackedScene>();
                ASSERT_TRUE(packed->Pack(world, mode));
                Node* restored = packed->Instantiate();
                ASSERT_NE(restored, nullptr);
                EXPECT_TRUE(compose_pose(restored, paths).isApprox(expected_motion_tip, 1.0e-5));
                Object::Delete(restored);
            }

            // Axis edit on child joint preserves parent joint displacement on child joint.
            ASSERT_TRUE(set_prop("X/Y", "axis", Variant(Vector3(0.0, 0.0, 1.0))));
            EXPECT_TRUE(compose_pose(world, paths).isApprox(
                    x_offset + y_offset + tip_offset + Vector3(2.0, 0.0, 3.0), 1.0e-5));
            ASSERT_TRUE(stack.Undo());
            EXPECT_TRUE(compose_pose(world, paths).isApprox(expected_motion_tip, 1.0e-5));

            // Switching to Assembly restores exact assembly pose and Undoes cleanly back to Motion.
            ASSERT_TRUE(set_prop(".", "mode", Variant(RobotMode::Assembly)));
            EXPECT_TRUE(compose_pose(world, paths).isApprox(expected_assembly_tip, 1.0e-5));
            ASSERT_TRUE(stack.Undo());
            EXPECT_TRUE(compose_pose(world, paths).isApprox(expected_motion_tip, 1.0e-5));

            Object::Delete(world);
        }
    }

    // 2. Plain Robot3D with adjacent X -> Y -> Tip (both dynamic attach in Motion and Assembly->Motion).
    for (bool dynamic_attach : {true, false}) {
        SCOPED_TRACE(dynamic_attach ? "dynamic_attach" : "assembly_first");
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Stage");
        if (dynamic_attach) {
            robot->SetMode(RobotMode::Motion);
        }
        auto* outer = Object::New<Joint3D>();
        outer->SetName("X");
        outer->SetJointType(JointType::Prismatic);
        outer->SetAxis(Vector3(1.0, 0.0, 0.0));
        auto* inner = Object::New<Joint3D>();
        inner->SetName("Y");
        inner->SetJointType(JointType::Prismatic);
        inner->SetAxis(Vector3(0.0, 1.0, 0.0));
        auto* tip = Object::New<Link3D>();
        tip->SetName("Tip");
        inner->AddChild(tip);
        outer->AddChild(inner);
        robot->AddChild(outer);

        SceneCommandStack stack;
        if (!dynamic_attach) {
            ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                    robot->GetInstanceId(), "mode", Variant(RobotMode::Motion))));
        }

        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                outer->GetInstanceId(), "joint_position", Variant(2.0))));
        EXPECT_TRUE(inner->GetPosition().isApprox(Vector3(2.0, 0.0, 0.0), 1.0e-5));
        EXPECT_TRUE(tip->GetPosition().isApprox(Vector3::Zero(), 1.0e-5));

        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                inner->GetInstanceId(), "joint_position", Variant(3.0))));
        EXPECT_TRUE(inner->GetPosition().isApprox(Vector3(2.0, 0.0, 0.0), 1.0e-5));
        EXPECT_TRUE(tip->GetPosition().isApprox(Vector3(0.0, 3.0, 0.0), 1.0e-5));

        for (auto mode : {PackedScene::PackMode::Authoring, PackedScene::PackMode::ExpandInstances}) {
            auto packed = MakeRef<PackedScene>();
            ASSERT_TRUE(packed->Pack(robot, mode));
            Node* restored = packed->Instantiate();
            ASSERT_NE(restored, nullptr);
            EXPECT_TRUE(compose_pose(restored, {"X", "X/Y", "X/Y/Tip"}).isApprox(
                    Vector3(2.0, 3.0, 0.0), 1.0e-5));
            Object::Delete(restored);
        }

        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                robot->GetInstanceId(), "mode", Variant(RobotMode::Assembly))));
        EXPECT_TRUE(inner->GetPosition().isApprox(Vector3::Zero(), 1.0e-5));
        EXPECT_TRUE(tip->GetPosition().isApprox(Vector3::Zero(), 1.0e-5));

        ASSERT_TRUE(stack.Undo());
        EXPECT_TRUE(inner->GetPosition().isApprox(Vector3(2.0, 0.0, 0.0), 1.0e-5));
        EXPECT_TRUE(tip->GetPosition().isApprox(Vector3(0.0, 3.0, 0.0), 1.0e-5));

        ASSERT_TRUE(stack.Undo());
        EXPECT_TRUE(inner->GetPosition().isApprox(Vector3(2.0, 0.0, 0.0), 1.0e-5));
        EXPECT_TRUE(tip->GetPosition().isApprox(Vector3::Zero(), 1.0e-5));

        ASSERT_TRUE(stack.Undo());
        EXPECT_TRUE(inner->GetPosition().isApprox(Vector3::Zero(), 1.0e-5));
        EXPECT_TRUE(tip->GetPosition().isApprox(Vector3::Zero(), 1.0e-5));

        ASSERT_TRUE(stack.Redo());
        EXPECT_TRUE(inner->GetPosition().isApprox(Vector3(2.0, 0.0, 0.0), 1.0e-5));
        EXPECT_TRUE(tip->GetPosition().isApprox(Vector3::Zero(), 1.0e-5));

        ASSERT_TRUE(stack.Redo());
        EXPECT_TRUE(inner->GetPosition().isApprox(Vector3(2.0, 0.0, 0.0), 1.0e-5));
        EXPECT_TRUE(tip->GetPosition().isApprox(Vector3(0.0, 3.0, 0.0), 1.0e-5));

        Object::Delete(robot);
    }

    // 3. Mixed 3-joint chain (Revolute Z -> Prismatic X -> Prismatic Y -> Tip) matches exact FK.
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("PlanarBot");
        auto* j1 = Object::New<Joint3D>();
        j1->SetName("Yaw");
        j1->SetJointType(JointType::Revolute);
        j1->SetAxis(Vector3(0.0, 0.0, 1.0));
        auto* j2 = Object::New<Joint3D>();
        j2->SetName("SlideX");
        j2->SetJointType(JointType::Prismatic);
        j2->SetAxis(Vector3(1.0, 0.0, 0.0));
        j2->SetPosition(Vector3(1.0, 0.0, 0.0));
        auto* j3 = Object::New<Joint3D>();
        j3->SetName("SlideY");
        j3->SetJointType(JointType::Prismatic);
        j3->SetAxis(Vector3(0.0, 1.0, 0.0));
        auto* tip = Object::New<Link3D>();
        tip->SetName("Tip");
        tip->SetPosition(Vector3(0.0, 0.5, 0.0));
        robot->AddChild(j1);
        j1->AddChild(j2);
        j2->AddChild(j3);
        j3->AddChild(tip);

        const RealType half_pi = static_cast<RealType>(1.5707963267948966);
        robot->SetMode(RobotMode::Motion);
        j1->SetJointPosition(half_pi);
        j2->SetJointPosition(3.0);
        j3->SetJointPosition(2.0);
        // RotZ(pi/2) * (Trans(1,0,0) * Trans(3,0,0) * Trans(0,2,0) * Trans(0,0.5,0)) = RotZ(pi/2)*(4, 2.5, 0) = (-2.5, 4, 0)
        const Vector3 expected(-2.5, 4.0, 0.0);
        const auto paths = {"Yaw", "Yaw/SlideX", "Yaw/SlideX/SlideY", "Yaw/SlideX/SlideY/Tip"};
        EXPECT_TRUE(compose_pose(robot, paths).isApprox(expected, 1.0e-5));

        for (auto mode : {PackedScene::PackMode::Authoring, PackedScene::PackMode::ExpandInstances}) {
            auto packed = MakeRef<PackedScene>();
            ASSERT_TRUE(packed->Pack(robot, mode));
            Node* restored = packed->Instantiate();
            ASSERT_NE(restored, nullptr);
            EXPECT_TRUE(compose_pose(restored, paths).isApprox(expected, 1.0e-5));
            Object::Delete(restored);
        }

        Object::Delete(robot);
    }
}

TEST_F(TestSceneCommand, p12i_rotated_scaled_joint_child_preserves_full_matrix_across_pack_and_undo) {
    using namespace gobot;

    auto compose_matrix = [](Node* root, std::initializer_list<const char*> paths) -> Affine3 {
        Affine3 composed = Affine3::Identity();
        for (const char* path : paths) {
            auto* n = Object::PointerCastTo<Node3D>(root->GetNodeOrNull(NodePath(path)));
            EXPECT_NE(n, nullptr) << "Missing node at " << path;
            if (n != nullptr) {
                composed = composed * n->GetTransform();
            }
        }
        return composed;
    };

    // 1. Scene-instance Prismatic joint child with rotation and uniform / non-uniform / signed scale.
    for (const Vector3& scale : {
                 Vector3(1.0, 1.0, 1.0),
                 Vector3(1.0, 2.0, 3.0),
                 Vector3(-1.0, 2.0, 3.0),
                 Vector3(-1.0, -2.0, 3.0)}) {
        auto* source = Object::New<Robot3D>();
        source->SetName("Bot");
        auto* joint = Object::New<Joint3D>();
        joint->SetName("X");
        joint->SetJointType(JointType::Prismatic);
        joint->SetAxis(Vector3(1.0, 0.0, 0.0));
        auto* link = Object::New<Link3D>();
        link->SetName("Tip");
        source->AddChild(joint);
        joint->AddChild(link);

        auto asset = MakeRef<PackedScene>();
        ASSERT_TRUE(asset->Pack(source));
        Object::Delete(source);

        auto* world = Object::New<Node3D>();
        world->SetName("World");
        Node* bot = asset->Instantiate();
        ASSERT_NE(bot, nullptr);
        bot->SetSceneInstance(asset);
        world->AddChild(bot);

        SceneCommandStack commands;
        auto set = [&](const char* path, const char* key, Variant value) {
            return commands.Execute(std::make_unique<SetObjectPropertyCommand>(
                    bot->GetNodeOrNull(NodePath(path))->GetInstanceId(), key, std::move(value)));
        };

        ASSERT_TRUE(set("X/Tip", "rotation_degrees", Variant(Vector3(30.0, 20.0, 10.0))));
        ASSERT_TRUE(set("X/Tip", "scale", Variant(scale)));
        auto tip_matrix = [](Node* root) -> Affine3 {
            return Object::PointerCastTo<Node3D>(root->GetNodeOrNull(NodePath("Bot/X/Tip")))->GetTransform();
        };

        const Affine3 assembly = tip_matrix(world);
        ASSERT_TRUE(set(".", "mode", Variant(RobotMode::Motion)));
        ASSERT_TRUE(set("X", "joint_position", Variant(2.0)));
        const Affine3 live = tip_matrix(world);
        EXPECT_TRUE(live.linear().isApprox(assembly.linear(), 1.0e-5));

        for (auto mode : {PackedScene::PackMode::Authoring, PackedScene::PackMode::ExpandInstances}) {
            SCOPED_TRACE(mode == PackedScene::PackMode::Authoring ? "Prismatic/Authoring" : "Prismatic/ExpandInstances");
            auto packed = MakeRef<PackedScene>();
            ASSERT_TRUE(packed->Pack(world, mode));
            Node* restored = packed->Instantiate();
            ASSERT_NE(restored, nullptr);
            EXPECT_TRUE(live.matrix().isApprox(tip_matrix(restored).matrix(), 1.0e-5));
            Object::Delete(restored);
        }

        // Toggle back to Assembly, verify full assembly matrix survives Node3D dirty decomposition and Pack/Expand.
        ASSERT_TRUE(set(".", "mode", Variant(RobotMode::Assembly)));
        EXPECT_TRUE(assembly.matrix().isApprox(tip_matrix(world).matrix(), 1.0e-5));
        for (auto mode : {PackedScene::PackMode::Authoring, PackedScene::PackMode::ExpandInstances}) {
            auto packed = MakeRef<PackedScene>();
            ASSERT_TRUE(packed->Pack(world, mode));
            Node* restored = packed->Instantiate();
            ASSERT_NE(restored, nullptr);
            EXPECT_TRUE(assembly.matrix().isApprox(tip_matrix(restored).matrix(), 1.0e-5));
            Object::Delete(restored);
        }

        // Undo back to Motion keeps exact live matrix.
        ASSERT_TRUE(commands.Undo());
        EXPECT_TRUE(live.matrix().isApprox(tip_matrix(world).matrix(), 1.0e-5));
        Object::Delete(world);
    }

    // 2. Plain and scene-instance Revolute joint with offset, rotation, and non-uniform scale.
    for (bool as_instance : {false, true}) {
        SCOPED_TRACE(as_instance ? "Revolute/Instance" : "Revolute/Plain");
        auto* source = Object::New<Robot3D>();
        source->SetName("Arm");
        auto* hinge = Object::New<Joint3D>();
        hinge->SetName("Hinge");
        hinge->SetJointType(JointType::Revolute);
        hinge->SetAxis(Vector3(1.0, 1.0, 1.0).normalized());
        auto* tip = Object::New<Link3D>();
        tip->SetName("Tip");
        source->AddChild(hinge);
        hinge->AddChild(tip);

        Node* root = nullptr;
        Node* arm = nullptr;
        if (as_instance) {
            auto asset = MakeRef<PackedScene>();
            ASSERT_TRUE(asset->Pack(source));
            Object::Delete(source);
            root = Object::New<Node3D>();
            root->SetName("World");
            arm = asset->Instantiate();
            ASSERT_NE(arm, nullptr);
            arm->SetSceneInstance(asset);
            root->AddChild(arm);
        } else {
            root = source;
            arm = source;
        }

        SceneCommandStack commands;
        auto set = [&](const char* path, const char* key, Variant value) {
            return commands.Execute(std::make_unique<SetObjectPropertyCommand>(
                    arm->GetNodeOrNull(NodePath(path))->GetInstanceId(), key, std::move(value)));
        };

        ASSERT_TRUE(set("Hinge/Tip", "position", Variant(Vector3(0.5, -1.0, 0.25))));
        ASSERT_TRUE(set("Hinge/Tip", "rotation_degrees", Variant(Vector3(30.0, 20.0, 10.0))));
        ASSERT_TRUE(set("Hinge/Tip", "scale", Variant(Vector3(1.0, 2.0, 3.0))));
        const auto get_tip_matrix = [as_instance](Node* r) -> Affine3 {
            const char* p = as_instance ? "Arm/Hinge/Tip" : "Hinge/Tip";
            return Object::PointerCastTo<Node3D>(r->GetNodeOrNull(NodePath(p)))->GetTransform();
        };

        const Affine3 assembly = get_tip_matrix(root);
        ASSERT_TRUE(set(".", "mode", Variant(RobotMode::Motion)));
        ASSERT_TRUE(set("Hinge", "joint_position", Variant(0.75)));
        const Affine3 live = get_tip_matrix(root);

        for (auto mode : {PackedScene::PackMode::Authoring, PackedScene::PackMode::ExpandInstances}) {
            auto packed = MakeRef<PackedScene>();
            ASSERT_TRUE(packed->Pack(root, mode));
            Node* restored = packed->Instantiate();
            ASSERT_NE(restored, nullptr);
            EXPECT_TRUE(live.matrix().isApprox(get_tip_matrix(restored).matrix(), 1.0e-5));
            Object::Delete(restored);
        }

        ASSERT_TRUE(commands.Undo());
        EXPECT_TRUE(assembly.matrix().isApprox(get_tip_matrix(root).matrix(), 1.0e-5));
        ASSERT_TRUE(commands.Redo());
        EXPECT_TRUE(live.matrix().isApprox(get_tip_matrix(root).matrix(), 1.0e-5));
        Object::Delete(root);
    }

    // 3. Adjacent Joint3D chain where both child joint and tip carry rotation + non-uniform scale,
    // plus SetNode3DTransformCommand on a rotated non-uniformly scaled scene-instance node.
    {
        auto* source = Object::New<Robot3D>();
        source->SetName("Bot");
        auto* jx = Object::New<Joint3D>();
        jx->SetName("X");
        jx->SetJointType(JointType::Prismatic);
        jx->SetAxis(Vector3(1.0, 0.0, 0.0));
        auto* jy = Object::New<Joint3D>();
        jy->SetName("Y");
        jy->SetJointType(JointType::Prismatic);
        jy->SetAxis(Vector3(0.0, 1.0, 0.0));
        auto* tip = Object::New<Link3D>();
        tip->SetName("Tip");
        source->AddChild(jx);
        jx->AddChild(jy);
        jy->AddChild(tip);

        auto asset = MakeRef<PackedScene>();
        ASSERT_TRUE(asset->Pack(source));
        Object::Delete(source);

        auto* world = Object::New<Node3D>();
        world->SetName("World");
        Node* bot = asset->Instantiate();
        ASSERT_NE(bot, nullptr);
        bot->SetSceneInstance(asset);
        world->AddChild(bot);

        SceneCommandStack commands;
        Affine3 y_target = Affine3::Identity();
        y_target.translation() = Vector3(0.25, -0.5, 0.75);
        y_target.SetEulerAngleScaled(
                Vector3(DEG_TO_RAD(25.0), DEG_TO_RAD(-15.0), DEG_TO_RAD(40.0)),
                Vector3(1.0, 1.5, 2.0),
                EulerOrder::SXYZ);
        ASSERT_TRUE(commands.Execute(std::make_unique<SetNode3DTransformCommand>(
                bot->GetNodeOrNull(NodePath("X/Y"))->GetInstanceId(), y_target, false)));

        Affine3 tip_target = Affine3::Identity();
        tip_target.translation() = Vector3(0.0, 1.0, 0.0);
        tip_target.SetEulerAngleScaled(
                Vector3(DEG_TO_RAD(30.0), DEG_TO_RAD(20.0), DEG_TO_RAD(10.0)),
                Vector3(1.0, 2.0, 3.0),
                EulerOrder::SXYZ);
        ASSERT_TRUE(commands.Execute(std::make_unique<SetNode3DTransformCommand>(
                bot->GetNodeOrNull(NodePath("X/Y/Tip"))->GetInstanceId(), tip_target, false)));

        ASSERT_TRUE(commands.Execute(std::make_unique<SetObjectPropertyCommand>(
                bot->GetInstanceId(), "mode", Variant(RobotMode::Motion))));
        ASSERT_TRUE(commands.Execute(std::make_unique<SetObjectPropertyCommand>(
                bot->GetNodeOrNull(NodePath("X"))->GetInstanceId(), "joint_position", Variant(2.0))));
        ASSERT_TRUE(commands.Execute(std::make_unique<SetObjectPropertyCommand>(
                bot->GetNodeOrNull(NodePath("X/Y"))->GetInstanceId(), "joint_position", Variant(3.0))));

        const auto paths = {"Bot", "Bot/X", "Bot/X/Y", "Bot/X/Y/Tip"};
        const Affine3 live_composed = compose_matrix(world, paths);

        for (auto mode : {PackedScene::PackMode::Authoring, PackedScene::PackMode::ExpandInstances}) {
            auto packed = MakeRef<PackedScene>();
            ASSERT_TRUE(packed->Pack(world, mode));
            Node* restored = packed->Instantiate();
            ASSERT_NE(restored, nullptr);
            EXPECT_TRUE(live_composed.matrix().isApprox(compose_matrix(restored, paths).matrix(), 1.0e-5));
            Object::Delete(restored);
        }

        Object::Delete(world);
    }
}

TEST_F(TestSceneCommand, p13a_motion_mode_auxiliary_packed_scene_matches_add_child_rules) {
    using namespace gobot;

    auto* world = Object::New<Node3D>();
    world->SetName("World");
    auto* robot = Object::New<Robot3D>();
    robot->SetName("Robot");
    auto* base_link = Object::New<Link3D>();
    base_link->SetName("BaseLink");
    robot->AddChild(base_link);
    auto* slider = Object::New<Joint3D>();
    slider->SetName("Slider");
    slider->SetJointType(JointType::Prismatic);
    slider->SetAxis(Vector3(1.0, 0.0, 0.0));
    slider->SetLowerLimit(0.0);
    slider->SetUpperLimit(10.0);
    auto* link = Object::New<Link3D>();
    link->SetName("Link");
    slider->AddChild(link);
    robot->AddChild(slider);
    world->AddChild(robot);

    // Build an auxiliary PackedScene (Camera3D under Node3D, no Joint3D).
    auto* aux_src = Object::New<Node3D>();
    aux_src->SetName("CameraMount");
    auto* cam_src = Object::New<Camera3D>();
    cam_src->SetName("SensorCam");
    aux_src->AddChild(cam_src);
    auto aux_asset = MakeRef<PackedScene>();
    ASSERT_TRUE(aux_asset->Pack(aux_src));
    Object::Delete(aux_src);

    // Build an articulated PackedScene (contains a Joint3D).
    auto* joint_src = Object::New<Node3D>();
    joint_src->SetName("ArmModule");
    auto* extra_joint = Object::New<Joint3D>();
    extra_joint->SetName("ExtraJoint");
    joint_src->AddChild(extra_joint);
    auto joint_asset = MakeRef<PackedScene>();
    ASSERT_TRUE(joint_asset->Pack(joint_src));
    Object::Delete(joint_src);

    SceneCommandStack stack;
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            robot->GetInstanceId(), "mode", Variant(RobotMode::Motion))));
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            slider->GetInstanceId(), "joint_position", Variant(2.0))));

    // Adding an auxiliary PackedScene under Robot3D or its non-driven BaseLink succeeds, matching AddChildNodeCommand.
    auto add_aux_robot = std::make_unique<AddPackedSceneChildCommand>(
            robot->GetInstanceId(), aux_asset, true, true);
    AddPackedSceneChildCommand* add_aux_robot_ptr = add_aux_robot.get();
    ASSERT_TRUE(stack.Execute(std::move(add_aux_robot)));
    EXPECT_TRUE(add_aux_robot_ptr->GetChildId().IsValid());
    ASSERT_NE(robot->GetNodeOrNull(NodePath("CameraMount")), nullptr);

    auto add_aux_base = std::make_unique<AddPackedSceneChildCommand>(
            base_link->GetInstanceId(), aux_asset, true, true);
    ASSERT_TRUE(stack.Execute(std::move(add_aux_base)));
    ASSERT_NE(base_link->GetNodeOrNull(NodePath("CameraMount")), nullptr);

    // Undo / Redo of auxiliary packed scene insertion works cleanly.
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(base_link->GetNodeOrNull(NodePath("CameraMount")), nullptr);
    ASSERT_TRUE(stack.Redo());
    EXPECT_NE(base_link->GetNodeOrNull(NodePath("CameraMount")), nullptr);

    // Adding any PackedScene under a locked Joint3D (or its driven child subtree) is rejected without leaking child_id.
    const std::size_t stack_version_before_reject = stack.GetVersion();
    const std::size_t slider_children_before = slider->GetChildCount();
    EXPECT_FALSE(stack.Execute(std::make_unique<AddPackedSceneChildCommand>(
            slider->GetInstanceId(), aux_asset, true, true)));
    EXPECT_EQ(slider->GetChildCount(), slider_children_before);
    EXPECT_EQ(stack.GetVersion(), stack_version_before_reject);
    {
        AddPackedSceneChildCommand direct_slider_cmd(slider->GetInstanceId(), aux_asset, true, true);
        EXPECT_FALSE(direct_slider_cmd.Do());
        EXPECT_FALSE(direct_slider_cmd.GetChildId().IsValid());
    }

    auto add_aux_driven_link = std::make_unique<AddPackedSceneChildCommand>(
            link->GetInstanceId(), aux_asset, true, true);
    EXPECT_FALSE(stack.Execute(std::move(add_aux_driven_link)));

    // Adding a PackedScene containing a Joint3D under Robot3D or BaseLink is rejected and cleaned up.
    EXPECT_FALSE(stack.Execute(std::make_unique<AddPackedSceneChildCommand>(
            robot->GetInstanceId(), joint_asset, true, true)));
    EXPECT_EQ(robot->GetNodeOrNull(NodePath("ArmModule")), nullptr);
    EXPECT_EQ(stack.GetVersion(), stack_version_before_reject);
    {
        AddPackedSceneChildCommand direct_joint_cmd(robot->GetInstanceId(), joint_asset, true, true);
        EXPECT_FALSE(direct_joint_cmd.Do());
        EXPECT_FALSE(direct_joint_cmd.GetChildId().IsValid());
    }

    auto add_joint_base = std::make_unique<AddPackedSceneChildCommand>(
            base_link->GetInstanceId(), joint_asset, true, true);
    EXPECT_FALSE(stack.Execute(std::move(add_joint_base)));
    EXPECT_EQ(base_link->GetNodeOrNull(NodePath("ArmModule")), nullptr);

    Object::Delete(world);
}

TEST_F(TestSceneCommand, p13d_rebind_property_override_command_scalar_resource_rollback_and_undo) {
    using namespace gobot;
    RenderServer render_server;

    auto* src_robot = Object::New<Robot3D>();
    src_robot->SetName("Robot");
    auto* j_a = Object::New<Joint3D>();
    j_a->SetName("JointA");
    j_a->SetDriveStiffness(100.0);
    auto* j_b = Object::New<Joint3D>();
    j_b->SetName("JointB");
    j_b->SetDriveStiffness(120.0);
    auto* mesh_a = Object::New<MeshInstance3D>();
    mesh_a->SetName("MeshA");
    mesh_a->SetPosition(Vector3(2.0, 3.0, 4.0));
    auto* mesh_b = Object::New<MeshInstance3D>();
    mesh_b->SetName("MeshB");
    auto* cam = Object::New<Camera3D>();
    cam->SetName("Cam");
    cam->SetImageWidth(640);
    src_robot->AddChild(j_a);
    src_robot->AddChild(j_b);
    src_robot->AddChild(mesh_a);
    src_robot->AddChild(mesh_b);
    src_robot->AddChild(cam);

    auto asset = MakeRef<PackedScene>();
    ASSERT_TRUE(asset->Pack(src_robot));
    Object::Delete(src_robot);

    auto custom_mat = MakeRef<PBRMaterial3D>();
    custom_mat->SetAlbedo(Color(0.2f, 0.8f, 0.4f, 1.0f));

    // Construct a world scene containing unresolved (raw_json + resource) and rejected overrides.
    SceneState::NodeData world_root_data;
    world_root_data.type = "Node3D";
    world_root_data.name = "World";
    world_root_data.parent = -1;

    SceneState::NodeData robot_data;
    robot_data.type = "Robot3D";
    robot_data.name = "Robot_A";
    robot_data.parent = 0;
    robot_data.instance = asset;
    robot_data.overrides.push_back({
            NodePath("OldJoint"),
            "drive_stiffness",
            Variant(),
            Json(85.0),
            PropertyOverrideStatus::Unresolved});
    robot_data.overrides.push_back({
            NodePath("OldMesh"),
            "material",
            Variant(Ref<Resource>(custom_mat)),
            std::nullopt,
            PropertyOverrideStatus::Unresolved});
    robot_data.overrides.push_back({
            NodePath("JointA"),
            "drive_stiffness",
            Variant(-5.0),
            std::nullopt,
            PropertyOverrideStatus::Rejected});
    robot_data.overrides.push_back({
            NodePath("JointB"),
            "drive_stiffness",
            Variant(60.0),
            std::nullopt,
            PropertyOverrideStatus::Applied});
    robot_data.overrides.push_back({
            NodePath("OldColorNode"),
            "surface_color",
            Variant(),
            Json{{"red", 1.0}, {"green", 0.2}, {"blue", 0.1}, {"alpha", 1.0}},
            PropertyOverrideStatus::Unresolved});
    robot_data.overrides.push_back({
            NodePath("OldVec2Node"),
            "size",
            Variant(),
            Json{{"matrix_data", {{"rows", 2}, {"cols", 1}, {"storage", {1.0, 2.0}}}}},
            PropertyOverrideStatus::Unresolved});
    robot_data.overrides.push_back({
            NodePath("OldVec3Node"),
            "position",
            Variant(),
            Json{{"matrix_data", {{"rows", 3}, {"cols", 1}, {"storage", {5.0, 6.0, 7.0}}}}},
            PropertyOverrideStatus::Unresolved});
    robot_data.overrides.push_back({
            NodePath("RemovedCam"),
            "fov_y",
            Variant(),
            Json(1e60),
            PropertyOverrideStatus::Unresolved});
    robot_data.overrides.push_back({
            NodePath("RemovedNegCam"),
            "fov_y",
            Variant(),
            Json(-1e60),
            PropertyOverrideStatus::Unresolved});
    robot_data.overrides.push_back({
            NodePath("OverflowVec3Node"),
            "position",
            Variant(),
            Json{{"matrix_data", {{"rows", 3}, {"cols", 1}, {"storage", {1e60, 0.0, 0.0}}}}},
            PropertyOverrideStatus::Unresolved});
    robot_data.overrides.push_back({
            NodePath("OverflowColorNode"),
            "surface_color",
            Variant(),
            Json{{"red", 1e60}, {"green", 0.0}, {"blue", 0.0}, {"alpha", 1.0}},
            PropertyOverrideStatus::Unresolved});
    robot_data.overrides.push_back({
            NodePath("OverflowWidthNode"),
            "image_width",
            Variant(),
            Json(4294967296LL),
            PropertyOverrideStatus::Unresolved});
    robot_data.overrides.push_back({
            NodePath("TypedInfVec3Node"),
            "position",
            Variant(Vector3(std::numeric_limits<RealType>::infinity(), 1.0, 2.0)),
            std::nullopt,
            PropertyOverrideStatus::Unresolved});

    auto world_packed = MakeRef<PackedScene>();
    world_packed->GetState()->AddNode(world_root_data);
    world_packed->GetState()->AddNode(robot_data);

    Node* world = world_packed->Instantiate();
    ASSERT_NE(world, nullptr);
    Node* robot = world->GetNodeOrNull(NodePath("Robot_A"));
    ASSERT_NE(robot, nullptr);
    auto* live_jb = Object::PointerCastTo<Joint3D>(robot->GetNodeOrNull(NodePath("JointB")));
    auto* live_mesh_a = Object::PointerCastTo<MeshInstance3D>(robot->GetNodeOrNull(NodePath("MeshA")));
    auto* live_mesh_b = Object::PointerCastTo<MeshInstance3D>(robot->GetNodeOrNull(NodePath("MeshB")));
    auto* live_cam = Object::PointerCastTo<Camera3D>(robot->GetNodeOrNull(NodePath("Cam")));
    ASSERT_NE(live_jb, nullptr);
    ASSERT_NE(live_mesh_a, nullptr);
    ASSERT_NE(live_mesh_b, nullptr);
    ASSERT_NE(live_cam, nullptr);
    const RealType initial_fovy = live_cam->GetFovy();
    const int initial_image_width = live_cam->GetImageWidth();
    const Color initial_mesh_a_color = live_mesh_a->GetSurfaceColor();
    ASSERT_DOUBLE_EQ(live_jb->GetDriveStiffness(), 60.0);

    SceneCommandStack stack;

    // 1. Incompatible destination types or rejected values must fail atomically with zero data loss.
    EXPECT_FALSE(stack.Execute(std::make_unique<RebindPropertyOverrideCommand>(
            robot->GetInstanceId(), NodePath("OldJoint"), "drive_stiffness", NodePath("MeshA"), "material")));
    EXPECT_FALSE(stack.Execute(std::make_unique<RebindPropertyOverrideCommand>(
            robot->GetInstanceId(), NodePath("OldMesh"), "material", NodePath("MeshA"), "mesh")));
    EXPECT_FALSE(stack.Execute(std::make_unique<RebindPropertyOverrideCommand>(
            robot->GetInstanceId(), NodePath("JointA"), "drive_stiffness", NodePath("JointB"), "drive_stiffness")));

    PropertyOverride check;
    ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("OldJoint"), "drive_stiffness", &check));
    EXPECT_EQ(check.status, PropertyOverrideStatus::Unresolved);
    ASSERT_TRUE(check.raw_json.has_value());
    EXPECT_DOUBLE_EQ(check.raw_json->get<double>(), 85.0);
    EXPECT_DOUBLE_EQ(live_jb->GetDriveStiffness(), 60.0);

    // 2. Rebind raw_json scalar override onto JointB (replacing its existing 60.0 override), then Undo & Redo.
    ASSERT_TRUE(stack.Execute(std::make_unique<RebindPropertyOverrideCommand>(
            robot->GetInstanceId(), NodePath("OldJoint"), "drive_stiffness", NodePath("JointB"), "drive_stiffness")));
    EXPECT_FALSE(robot->HasPropertyOverride(NodePath("OldJoint"), "drive_stiffness"));
    EXPECT_DOUBLE_EQ(live_jb->GetDriveStiffness(), 85.0);
    ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("JointB"), "drive_stiffness", &check));
    EXPECT_EQ(check.status, PropertyOverrideStatus::Applied);
    EXPECT_DOUBLE_EQ(check.value.convert<double>(), 85.0);

    ASSERT_TRUE(stack.Undo());
    EXPECT_DOUBLE_EQ(live_jb->GetDriveStiffness(), 60.0);
    ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("JointB"), "drive_stiffness", &check));
    EXPECT_EQ(check.status, PropertyOverrideStatus::Applied);
    EXPECT_DOUBLE_EQ(check.value.convert<double>(), 60.0);
    ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("OldJoint"), "drive_stiffness", &check));
    EXPECT_EQ(check.status, PropertyOverrideStatus::Unresolved);
    ASSERT_TRUE(check.raw_json.has_value());
    EXPECT_DOUBLE_EQ(check.raw_json->get<double>(), 85.0);

    ASSERT_TRUE(stack.Redo());
    EXPECT_FALSE(robot->HasPropertyOverride(NodePath("OldJoint"), "drive_stiffness"));
    EXPECT_DOUBLE_EQ(live_jb->GetDriveStiffness(), 85.0);

    // 3. Rebind unresolved resource override onto MeshB, then Undo & Redo.
    ASSERT_TRUE(stack.Execute(std::make_unique<RebindPropertyOverrideCommand>(
            robot->GetInstanceId(), NodePath("OldMesh"), "material", NodePath("MeshB"), "material")));
    EXPECT_FALSE(robot->HasPropertyOverride(NodePath("OldMesh"), "material"));
    EXPECT_EQ(live_mesh_b->GetMaterial().Get(), custom_mat.Get());

    ASSERT_TRUE(stack.Undo());
    EXPECT_FALSE(live_mesh_b->GetMaterial().IsValid());
    ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("OldMesh"), "material", &check));
    EXPECT_EQ(check.status, PropertyOverrideStatus::Unresolved);
    EXPECT_EQ(check.value.convert<Ref<Resource>>().Get(), custom_mat.Get());

    // 4. Structurally incompatible raw_json payloads (Color -> Vector3, Vector2 -> Vector3, partial/extra keys)
    //    must be rejected without clearing the original warning or altering target properties.
    EXPECT_FALSE(stack.Execute(std::make_unique<RebindPropertyOverrideCommand>(
            robot->GetInstanceId(), NodePath("OldColorNode"), "surface_color", NodePath("MeshA"), "position")));
    EXPECT_FALSE(stack.Execute(std::make_unique<RebindPropertyOverrideCommand>(
            robot->GetInstanceId(), NodePath("OldVec2Node"), "size", NodePath("MeshA"), "position")));
    EXPECT_TRUE(live_mesh_a->GetPosition().isApprox(Vector3(2.0, 3.0, 4.0), 1.0e-5));
    ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("OldColorNode"), "surface_color", &check));
    EXPECT_EQ(check.status, PropertyOverrideStatus::Unresolved);
    ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("OldVec2Node"), "size", &check));
    EXPECT_EQ(check.status, PropertyOverrideStatus::Unresolved);

    {
        PropertyOverride partial_color;
        partial_color.property = "surface_color";
        partial_color.raw_json = Json{{"red", 1.0}};
        Variant parsed;
        EXPECT_FALSE(PackedScene::ResolvePropertyOverrideValueForTarget(
                live_mesh_a, "surface_color", partial_color, &parsed));

        PropertyOverride extra_key_color;
        extra_key_color.property = "surface_color";
        extra_key_color.raw_json = Json{{"red", 1.0}, {"green", 0.2}, {"blue", 0.1}, {"alpha", 1.0}, {"extra", 0.0}};
        EXPECT_FALSE(PackedScene::ResolvePropertyOverrideValueForTarget(
                live_mesh_a, "surface_color", extra_key_color, &parsed));
    }

    // Compatible compound raw_json payloads (Color -> Color, Vector3 -> Vector3) rebind and undo cleanly.
    ASSERT_TRUE(stack.Execute(std::make_unique<RebindPropertyOverrideCommand>(
            robot->GetInstanceId(), NodePath("OldColorNode"), "surface_color", NodePath("MeshA"), "surface_color")));
    EXPECT_FALSE(robot->HasPropertyOverride(NodePath("OldColorNode"), "surface_color"));
    EXPECT_NEAR(live_mesh_a->GetSurfaceColor().red(), 1.0f, 1.0e-5f);
    EXPECT_NEAR(live_mesh_a->GetSurfaceColor().green(), 0.2f, 1.0e-5f);
    EXPECT_NEAR(live_mesh_a->GetSurfaceColor().blue(), 0.1f, 1.0e-5f);
    ASSERT_TRUE(stack.Undo());
    ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("OldColorNode"), "surface_color", &check));
    EXPECT_EQ(check.status, PropertyOverrideStatus::Unresolved);

    ASSERT_TRUE(stack.Execute(std::make_unique<RebindPropertyOverrideCommand>(
            robot->GetInstanceId(), NodePath("OldVec3Node"), "position", NodePath("MeshA"), "position")));
    EXPECT_FALSE(robot->HasPropertyOverride(NodePath("OldVec3Node"), "position"));
    EXPECT_TRUE(live_mesh_a->GetPosition().isApprox(Vector3(5.0, 6.0, 7.0), 1.0e-5));
    ASSERT_TRUE(stack.Undo());
    EXPECT_TRUE(live_mesh_a->GetPosition().isApprox(Vector3(2.0, 3.0, 4.0), 1.0e-5));

    // 5. Out-of-range values, fixed-width overflows (float Color, int32_t image_width), and non-finite
    //    numeric values must be rejected before mutating any override record, target value, or undo stack.
    {
        SceneCommandStack overflow_stack;
        EXPECT_FALSE(overflow_stack.Execute(std::make_unique<RebindPropertyOverrideCommand>(
                robot->GetInstanceId(), NodePath("RemovedCam"), "fov_y", NodePath("Cam"), "fov_y")));
        EXPECT_FALSE(overflow_stack.Execute(std::make_unique<RebindPropertyOverrideCommand>(
                robot->GetInstanceId(), NodePath("RemovedNegCam"), "fov_y", NodePath("Cam"), "fov_y")));
        EXPECT_FALSE(overflow_stack.Execute(std::make_unique<RebindPropertyOverrideCommand>(
                robot->GetInstanceId(), NodePath("OverflowColorNode"), "surface_color",
                NodePath("MeshA"), "surface_color")));
        EXPECT_FALSE(overflow_stack.Execute(std::make_unique<RebindPropertyOverrideCommand>(
                robot->GetInstanceId(), NodePath("OverflowWidthNode"), "image_width",
                NodePath("Cam"), "image_width")));
        EXPECT_FALSE(overflow_stack.Execute(std::make_unique<RebindPropertyOverrideCommand>(
                robot->GetInstanceId(), NodePath("TypedInfVec3Node"), "position", NodePath("MeshA"), "position")));
        if constexpr (std::is_same_v<RealType, float>) {
            EXPECT_FALSE(overflow_stack.Execute(std::make_unique<RebindPropertyOverrideCommand>(
                    robot->GetInstanceId(), NodePath("OverflowVec3Node"), "position", NodePath("MeshA"), "position")));
        }
        EXPECT_FALSE(overflow_stack.CanUndo());
        EXPECT_TRUE(std::isfinite(live_cam->GetFovy()));
        EXPECT_DOUBLE_EQ(static_cast<double>(live_cam->GetFovy()), static_cast<double>(initial_fovy));
        EXPECT_EQ(live_cam->GetImageWidth(), initial_image_width);
        EXPECT_FLOAT_EQ(live_mesh_a->GetSurfaceColor().red(), initial_mesh_a_color.red());
        EXPECT_FLOAT_EQ(live_mesh_a->GetSurfaceColor().green(), initial_mesh_a_color.green());
        EXPECT_FLOAT_EQ(live_mesh_a->GetSurfaceColor().blue(), initial_mesh_a_color.blue());
        EXPECT_FLOAT_EQ(live_mesh_a->GetSurfaceColor().alpha(), initial_mesh_a_color.alpha());
        EXPECT_TRUE(live_mesh_a->GetPosition().isApprox(Vector3(2.0, 3.0, 4.0), 1.0e-5));
        EXPECT_FALSE(robot->HasPropertyOverride(NodePath("Cam"), "fov_y"));
        EXPECT_FALSE(robot->HasPropertyOverride(NodePath("Cam"), "image_width"));
        EXPECT_FALSE(robot->HasPropertyOverride(NodePath("MeshA"), "surface_color"));
        EXPECT_FALSE(robot->HasPropertyOverride(NodePath("MeshA"), "position"));
        ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("RemovedCam"), "fov_y", &check));
        EXPECT_EQ(check.status, PropertyOverrideStatus::Unresolved);
        ASSERT_TRUE(check.raw_json.has_value());
        EXPECT_DOUBLE_EQ(check.raw_json->get<double>(), 1e60);
        ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("RemovedNegCam"), "fov_y", &check));
        EXPECT_EQ(check.status, PropertyOverrideStatus::Unresolved);
        ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("OverflowColorNode"), "surface_color", &check));
        EXPECT_EQ(check.status, PropertyOverrideStatus::Unresolved);
        ASSERT_TRUE(check.raw_json.has_value());
        EXPECT_DOUBLE_EQ(check.raw_json->at("red").get<double>(), 1e60);
        ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("OverflowWidthNode"), "image_width", &check));
        EXPECT_EQ(check.status, PropertyOverrideStatus::Unresolved);
        ASSERT_TRUE(check.raw_json.has_value());
        EXPECT_EQ(check.raw_json->get<std::int64_t>(), 4294967296LL);
        ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("OverflowVec3Node"), "position", &check));
        EXPECT_EQ(check.status, PropertyOverrideStatus::Unresolved);
        ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("TypedInfVec3Node"), "position", &check));
        EXPECT_EQ(check.status, PropertyOverrideStatus::Unresolved);

        if constexpr (std::is_same_v<RealType, double>) {
            // In f64 builds, 1e60 is a valid finite double Vector3 component: rebind succeeds with exact
            // readback and clean Undo/Redo, while a subsequent non-finite rebind remains atomic.
            ASSERT_TRUE(overflow_stack.Execute(std::make_unique<RebindPropertyOverrideCommand>(
                    robot->GetInstanceId(), NodePath("OverflowVec3Node"), "position", NodePath("MeshA"), "position")));
            EXPECT_FALSE(robot->HasPropertyOverride(NodePath("OverflowVec3Node"), "position"));
            EXPECT_DOUBLE_EQ(live_mesh_a->GetPosition().x(), 1e60);
            EXPECT_DOUBLE_EQ(live_mesh_a->GetPosition().y(), 0.0);
            EXPECT_DOUBLE_EQ(live_mesh_a->GetPosition().z(), 0.0);
            ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("MeshA"), "position", &check));
            EXPECT_EQ(check.status, PropertyOverrideStatus::Applied);
            EXPECT_DOUBLE_EQ(check.value.get_value<Vector3>().x(), 1e60);

            EXPECT_FALSE(overflow_stack.Execute(std::make_unique<RebindPropertyOverrideCommand>(
                    robot->GetInstanceId(), NodePath("TypedInfVec3Node"), "position", NodePath("MeshA"), "position")));
            EXPECT_DOUBLE_EQ(live_mesh_a->GetPosition().x(), 1e60);
            ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("TypedInfVec3Node"), "position", &check));
            EXPECT_EQ(check.status, PropertyOverrideStatus::Unresolved);

            ASSERT_TRUE(overflow_stack.Undo());
            EXPECT_TRUE(live_mesh_a->GetPosition().isApprox(Vector3(2.0, 3.0, 4.0), 1.0e-12));
            EXPECT_FALSE(robot->HasPropertyOverride(NodePath("MeshA"), "position"));
            ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("OverflowVec3Node"), "position", &check));
            EXPECT_EQ(check.status, PropertyOverrideStatus::Unresolved);
            ASSERT_TRUE(check.raw_json.has_value());
            EXPECT_DOUBLE_EQ(check.raw_json->at("matrix_data").at("storage").at(0).get<double>(), 1e60);

            ASSERT_TRUE(overflow_stack.Redo());
            EXPECT_DOUBLE_EQ(live_mesh_a->GetPosition().x(), 1e60);
            ASSERT_TRUE(overflow_stack.Undo());
            EXPECT_TRUE(live_mesh_a->GetPosition().isApprox(Vector3(2.0, 3.0, 4.0), 1.0e-12));
        }

        // Typed-variant range/fixed-width overflow and non-finite scalar/compound values are also rejected.
        PropertyOverride typed_overflow;
        typed_overflow.property = "fov_y";
        typed_overflow.value = Variant(1e60);
        Variant parsed;
        EXPECT_FALSE(PackedScene::ResolvePropertyOverrideValueForTarget(
                live_cam, "fov_y", typed_overflow, &parsed));

        PropertyOverride typed_int_overflow;
        typed_int_overflow.property = "image_width";
        typed_int_overflow.value = Variant(std::int64_t{4294967296LL});
        EXPECT_FALSE(PackedScene::ResolvePropertyOverrideValueForTarget(
                live_cam, "image_width", typed_int_overflow, &parsed));

        PropertyOverride typed_inf;
        typed_inf.property = "fov_y";
        typed_inf.value = Variant(std::numeric_limits<float>::infinity());
        EXPECT_FALSE(PackedScene::ResolvePropertyOverrideValueForTarget(
                live_cam, "fov_y", typed_inf, &parsed));

        PropertyOverride typed_neg_inf;
        typed_neg_inf.property = "fov_y";
        typed_neg_inf.value = Variant(-std::numeric_limits<double>::infinity());
        EXPECT_FALSE(PackedScene::ResolvePropertyOverrideValueForTarget(
                live_cam, "fov_y", typed_neg_inf, &parsed));

        PropertyOverride typed_nan;
        typed_nan.property = "fov_y";
        typed_nan.value = Variant(std::numeric_limits<double>::quiet_NaN());
        EXPECT_FALSE(PackedScene::ResolvePropertyOverrideValueForTarget(
                live_cam, "fov_y", typed_nan, &parsed));

        PropertyOverride typed_nan_vec3;
        typed_nan_vec3.property = "position";
        typed_nan_vec3.value = Variant(Vector3(std::numeric_limits<RealType>::quiet_NaN(), 0.0, 0.0));
        EXPECT_FALSE(PackedScene::ResolvePropertyOverrideValueForTarget(
                live_mesh_a, "position", typed_nan_vec3, &parsed));

        PropertyOverride typed_inf_color;
        typed_inf_color.property = "surface_color";
        typed_inf_color.value = Variant(Color(std::numeric_limits<float>::infinity(), 0.0f, 0.0f, 1.0f));
        EXPECT_FALSE(PackedScene::ResolvePropertyOverrideValueForTarget(
                live_mesh_a, "surface_color", typed_inf_color, &parsed));

        // Fixed-width float Color fields enforce IEEE-754 float FLT_MAX half-ULP boundary in both f32 and f64.
        PropertyOverride color_flt_max;
        color_flt_max.property = "surface_color";
        color_flt_max.raw_json = Json{{"red", 3.4028235e38}, {"green", 0.0}, {"blue", 0.0}, {"alpha", 1.0}};
        ASSERT_TRUE(PackedScene::ResolvePropertyOverrideValueForTarget(
                live_mesh_a, "surface_color", color_flt_max, &parsed));
        EXPECT_TRUE(std::isfinite(parsed.get_value<Color>().red()));
        EXPECT_FLOAT_EQ(parsed.get_value<Color>().red(), std::numeric_limits<float>::max());

        PropertyOverride color_beyond_flt_max;
        color_beyond_flt_max.property = "surface_color";
        color_beyond_flt_max.raw_json = Json{{"red", 3.4028236e38}, {"green", 0.0}, {"blue", 0.0}, {"alpha", 1.0}};
        EXPECT_FALSE(PackedScene::ResolvePropertyOverrideValueForTarget(
                live_mesh_a, "surface_color", color_beyond_flt_max, &parsed));

        // RealType z_far: legacy decimal FLT_MAX (3.4028235e38) narrows to finite FLT_MAX in f32
        // and rejects beyond half-ULP; in f64 both resolve cleanly to finite double while non-finite rejects.
        PropertyOverride legacy_flt_max;
        legacy_flt_max.property = "z_far";
        legacy_flt_max.raw_json = Json(3.4028235e38);
        ASSERT_TRUE(PackedScene::ResolvePropertyOverrideValueForTarget(
                live_cam, "z_far", legacy_flt_max, &parsed));
        if constexpr (std::is_same_v<RealType, float>) {
            EXPECT_TRUE(std::isfinite(parsed.get_value<float>()));
            EXPECT_FLOAT_EQ(parsed.get_value<float>(), std::numeric_limits<float>::max());

            PropertyOverride beyond_flt_max;
            beyond_flt_max.property = "z_far";
            beyond_flt_max.raw_json = Json(3.4028236e38);
            EXPECT_FALSE(PackedScene::ResolvePropertyOverrideValueForTarget(
                    live_cam, "z_far", beyond_flt_max, &parsed));
        } else {
            EXPECT_TRUE(std::isfinite(parsed.get_value<double>()));
            EXPECT_DOUBLE_EQ(parsed.get_value<double>(), 3.4028235e38);

            PropertyOverride beyond_flt_max;
            beyond_flt_max.property = "z_far";
            beyond_flt_max.raw_json = Json(3.4028236e38);
            ASSERT_TRUE(PackedScene::ResolvePropertyOverrideValueForTarget(
                    live_cam, "z_far", beyond_flt_max, &parsed));
            EXPECT_DOUBLE_EQ(parsed.get_value<double>(), 3.4028236e38);

            PropertyOverride large_double;
            large_double.property = "z_far";
            large_double.raw_json = Json(1e60);
            ASSERT_TRUE(PackedScene::ResolvePropertyOverrideValueForTarget(
                    live_cam, "z_far", large_double, &parsed));
            EXPECT_DOUBLE_EQ(parsed.get_value<double>(), 1e60);

            PropertyOverride z_far_inf;
            z_far_inf.property = "z_far";
            z_far_inf.value = Variant(std::numeric_limits<double>::infinity());
            EXPECT_FALSE(PackedScene::ResolvePropertyOverrideValueForTarget(
                    live_cam, "z_far", z_far_inf, &parsed));

            PropertyOverride z_far_nan;
            z_far_nan.property = "z_far";
            z_far_nan.value = Variant(std::numeric_limits<double>::quiet_NaN());
            EXPECT_FALSE(PackedScene::ResolvePropertyOverrideValueForTarget(
                    live_cam, "z_far", z_far_nan, &parsed));
        }
    }

    Object::Delete(world);
}

TEST_F(TestSceneCommand, p13d_transform_command_validates_target_local_and_rolls_back_on_failure) {
    using namespace gobot;

    SceneTree* tree = SceneTree::New<SceneTree>();
    tree->Initialize();

    // 1. Singular parent scale (0, 1, 1) makes parent global transform non-invertible.
    //    Global transform command must reject BEFORE mutating the node or its overrides.
    auto* base_src = Object::New<Node3D>();
    base_src->SetName("Base");
    auto asset = MakeRef<PackedScene>();
    ASSERT_TRUE(asset->Pack(base_src));
    Object::Delete(base_src);

    auto* world = Object::New<Node3D>();
    world->SetName("World");
    tree->GetRoot()->AddChild(world);
    world->SetScale(Vector3(0.0, 1.0, 1.0));

    auto* instance = Object::PointerCastTo<Node3D>(asset->Instantiate());
    ASSERT_NE(instance, nullptr);
    instance->SetName("Instance");
    instance->SetSceneInstance(asset);
    world->AddChild(instance);

    auto* plain_child = Object::New<Node3D>();
    plain_child->SetName("PlainChild");
    plain_child->SetPosition(Vector3(2.0, 3.0, 4.0));
    plain_child->SetScale(Vector3(1.0, 2.0, 3.0));
    world->AddChild(plain_child);

    ASSERT_TRUE(instance->SetPropertyOverride(NodePath("."), "position", Variant(Vector3(1.0, 2.0, 3.0))));
    ASSERT_TRUE(instance->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), CMP_EPSILON));

    SceneCommandStack stack;
    Affine3 finite_global = Affine3::Identity();
    finite_global.translation() = Vector3(4.0, 5.0, 6.0);

    EXPECT_FALSE(stack.Execute(std::make_unique<SetNode3DTransformCommand>(
            instance->GetInstanceId(), finite_global, true)));
    EXPECT_FALSE(stack.CanUndo());
    EXPECT_TRUE(instance->GetTransform().matrix().allFinite());
    EXPECT_TRUE(instance->GetPosition().allFinite());
    EXPECT_TRUE(instance->GetScale().allFinite());
    EXPECT_TRUE(instance->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), CMP_EPSILON));
    EXPECT_TRUE(instance->GetScale().isApprox(Vector3(1.0, 1.0, 1.0), CMP_EPSILON));
    PropertyOverride pos_record;
    ASSERT_TRUE(instance->TryGetPropertyOverrideRecord(NodePath("."), "position", &pos_record));
    EXPECT_TRUE(pos_record.value.get_value<Vector3>().isApprox(Vector3(1.0, 2.0, 3.0), CMP_EPSILON));
    EXPECT_FALSE(instance->HasPropertyOverride(NodePath("."), "scale"));

    // Non-instance Node3D under the same singular parent must also reject without NaN corruption.
    EXPECT_FALSE(stack.Execute(std::make_unique<SetNode3DTransformCommand>(
            plain_child->GetInstanceId(), finite_global, true)));
    EXPECT_FALSE(stack.CanUndo());
    EXPECT_TRUE(plain_child->GetTransform().matrix().allFinite());
    EXPECT_TRUE(plain_child->GetPosition().isApprox(Vector3(2.0, 3.0, 4.0), CMP_EPSILON));
    EXPECT_TRUE(plain_child->GetScale().isApprox(Vector3(1.0, 2.0, 3.0), CMP_EPSILON));

    // 2. Partial component override write failure (position succeeds, scale fails) must roll back
    //    both the node's live pose and any overrides written earlier in the same command.
    auto* reject_src = Object::New<RejectLargeScaleNode3D>();
    reject_src->SetName("RejectScale");
    auto reject_asset = MakeRef<PackedScene>();
    ASSERT_TRUE(reject_asset->Pack(reject_src));
    Object::Delete(reject_src);

    world->SetScale(Vector3(1.0, 1.0, 1.0));
    auto* reject_inst = Object::PointerCastTo<RejectLargeScaleNode3D>(reject_asset->Instantiate());
    ASSERT_NE(reject_inst, nullptr);
    reject_inst->SetName("RejectInstance");
    reject_inst->SetSceneInstance(reject_asset);
    world->AddChild(reject_inst);
    ASSERT_TRUE(reject_inst->SetPropertyOverride(NodePath("."), "position", Variant(Vector3(1.0, 2.0, 3.0))));

    Affine3 bad_scale_tf = Affine3::Identity();
    bad_scale_tf.translation() = Vector3(8.0, 9.0, 10.0);
    bad_scale_tf.SetEulerAngleScaled(Vector3::Zero(), Vector3(10.0, 1.0, 1.0), EulerOrder::SXYZ);

    EXPECT_FALSE(stack.Execute(std::make_unique<SetNode3DTransformCommand>(
            reject_inst->GetInstanceId(), bad_scale_tf, false)));
    EXPECT_FALSE(stack.CanUndo());
    EXPECT_TRUE(reject_inst->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), CMP_EPSILON));
    EXPECT_TRUE(reject_inst->GetScale().isApprox(Vector3(1.0, 1.0, 1.0), CMP_EPSILON));
    PropertyOverride rolled_back_pos;
    ASSERT_TRUE(reject_inst->TryGetPropertyOverrideRecord(NodePath("."), "position", &rolled_back_pos));
    EXPECT_TRUE(rolled_back_pos.value.get_value<Vector3>().isApprox(Vector3(1.0, 2.0, 3.0), CMP_EPSILON));
    EXPECT_FALSE(reject_inst->HasPropertyOverride(NodePath("."), "scale"));

    tree->Finalize();
    SceneTree::Delete(tree);
}

TEST_F(TestSceneCommand, p13d_rotated_singular_ancestor_rejects_global_transform_without_corrupting_scene) {
    using namespace gobot;

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_p13d_rotated_singular_transform";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    ResourceSaver saver;
    ResourceLoader loader;
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    ResourceSaver::AddResourceFormatSaver(scene_saver);
    ResourceLoader::AddResourceFormatLoader(scene_loader);
    struct SceneFormatCleanup {
        Ref<ResourceFormatSaverScene> saver;
        Ref<ResourceFormatLoaderScene> loader;
        std::filesystem::path dir;
        ~SceneFormatCleanup() {
            ResourceSaver::RemoveResourceFormatSaver(saver);
            ResourceLoader::RemoveResourceFormatLoader(loader);
            std::filesystem::remove_all(dir);
        }
    } cleanup{scene_saver, scene_loader, project_dir};

    SceneTree* tree = SceneTree::New<SceneTree>();
    tree->Initialize();

    auto* base_src = Object::New<Node3D>();
    base_src->SetName("Base");
    auto asset = MakeRef<PackedScene>();
    ASSERT_TRUE(asset->Pack(base_src));
    Object::Delete(base_src);
    ASSERT_TRUE(ResourceSaver::Save(asset, "res://asset.jscn"));
    asset = dynamic_pointer_cast<PackedScene>(ResourceLoader::Load("res://asset.jscn"));
    ASSERT_TRUE(asset.IsValid());

    auto* world = Object::New<Node3D>();
    world->SetName("World");
    tree->GetRoot()->AddChild(world);
    world->SetEulerDegree(Vector3(30.0, 20.0, 10.0));
    world->SetScale(Vector3(0.0, 1.0, 1.0));

    auto* tilt = Object::New<Node3D>();
    tilt->SetName("Tilt");
    tilt->SetEulerDegree(Vector3(18.0, 33.0, 60.0));
    world->AddChild(tilt);

    auto* instance = Object::PointerCastTo<Node3D>(asset->Instantiate());
    ASSERT_NE(instance, nullptr);
    instance->SetName("Instance");
    instance->SetSceneInstance(asset);
    tilt->AddChild(instance);

    SceneCommandStack stack;
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            instance->GetInstanceId(), "position", Variant(Vector3(1.0, 2.0, 3.0)))));
    ASSERT_TRUE(instance->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), CMP_EPSILON));
    const std::uint64_t version_before = stack.GetVersion();

    // Rotated singular ancestor produces tiny non-zero floating-point determinant (~1e-8 in float32);
    // relative-scale rank/invertibility validation must still reject before mutating pose, stack, or disk.
    Affine3 finite_global = Affine3::Identity();
    finite_global.translation() = Vector3(4.0, 5.0, 6.0);
    EXPECT_FALSE(stack.Execute(std::make_unique<SetNode3DTransformCommand>(
            instance->GetInstanceId(), finite_global, true)));
    EXPECT_EQ(stack.GetVersion(), version_before);
    EXPECT_TRUE(instance->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), CMP_EPSILON));
    EXPECT_TRUE(instance->GetEulerDegree().isApprox(Vector3::Zero(), CMP_EPSILON));
    EXPECT_TRUE(instance->GetScale().isApprox(Vector3(1.0, 1.0, 1.0), CMP_EPSILON));

    PropertyOverride pos_record;
    ASSERT_TRUE(instance->TryGetPropertyOverrideRecord(NodePath("."), "position", &pos_record));
    EXPECT_TRUE(pos_record.value.get_value<Vector3>().isApprox(Vector3(1.0, 2.0, 3.0), CMP_EPSILON));
    EXPECT_FALSE(instance->HasPropertyOverride(NodePath("."), "rotation_degrees"));
    EXPECT_FALSE(instance->HasPropertyOverride(NodePath("."), "scale"));

    // Persisted .jscn must keep only the clean (1, 2, 3) position override.
    auto saved_world = MakeRef<PackedScene>();
    ASSERT_TRUE(saved_world->Pack(world));
    ASSERT_TRUE(ResourceSaver::Save(saved_world, "res://result.jscn"));
    auto reloaded_packed = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load("res://result.jscn", "", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(reloaded_packed.IsValid());
    Node* reloaded_world = reloaded_packed->Instantiate();
    ASSERT_NE(reloaded_world, nullptr);
    auto* reloaded_instance = Object::PointerCastTo<Node3D>(reloaded_world->GetNodeOrNull(NodePath("Tilt/Instance")));
    ASSERT_NE(reloaded_instance, nullptr);
    EXPECT_TRUE(reloaded_instance->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), CMP_EPSILON));
    EXPECT_FALSE(reloaded_instance->HasPropertyOverride(NodePath("."), "rotation_degrees"));
    EXPECT_FALSE(reloaded_instance->HasPropertyOverride(NodePath("."), "scale"));
    Object::Delete(reloaded_world);

    // Undo stack must remain intact: undoing reverts the earlier valid position=(1,2,3) override cleanly.
    ASSERT_TRUE(stack.Undo());
    EXPECT_TRUE(instance->GetPosition().isApprox(Vector3::Zero(), CMP_EPSILON));
    EXPECT_FALSE(instance->HasPropertyOverride(NodePath("."), "position"));
    EXPECT_FALSE(stack.CanUndo());

    // Valid uniformly small rotated ancestor (1e-3, 1e-3, 1e-3) has condition number 1 and must succeed.
    world->SetScale(Vector3(1.0e-3, 1.0e-3, 1.0e-3));
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNode3DTransformCommand>(
            instance->GetInstanceId(), finite_global, true)));
    EXPECT_TRUE(instance->GetGlobalPosition().isApprox(Vector3(4.0, 5.0, 6.0), static_cast<RealType>(1.0e-2)));

    tree->Finalize();
    SceneTree::Delete(tree);
}

TEST_F(TestSceneCommand, p13d_global_transform_matches_rotated_large_offset_parent_without_spurious_override) {
    using namespace gobot;

    SceneTree* tree = SceneTree::New<SceneTree>();
    tree->Initialize();

    auto* parent = Object::New<Node3D>();
    parent->SetName("LargeOffsetParent");
    tree->GetRoot()->AddChild(parent);
    parent->SetEulerDegree(Vector3(30.0, 20.0, 10.0));

    auto* base = Object::New<Node3D>();
    base->SetName("AssetRoot");
    auto asset = MakeRef<PackedScene>();
    ASSERT_TRUE(asset->Pack(base));
    Object::Delete(base);

    auto* child = Object::PointerCastTo<Node3D>(asset->Instantiate());
    ASSERT_NE(child, nullptr);
    child->SetName("ChildInstance");
    child->SetSceneInstance(asset);
    parent->AddChild(child);

    for (const RealType size : {static_cast<RealType>(1000.0),
                                static_cast<RealType>(10000.0),
                                static_cast<RealType>(1000000.0)}) {
        SCOPED_TRACE(size);
        parent->SetPosition(Vector3(size, size * static_cast<RealType>(2.0), -size * static_cast<RealType>(3.0)));
        const Affine3 target = parent->GetGlobalTransform();

        SetNode3DTransformCommand command(child->GetInstanceId(), target, true);
        ASSERT_TRUE(command.Do());
        EXPECT_TRUE(child->GetPosition().isZero(static_cast<RealType>(1.0e-6)))
                << child->GetPosition().transpose();
        EXPECT_TRUE(child->GetEulerDegree().isZero(static_cast<RealType>(1.0e-4)))
                << child->GetEulerDegree().transpose();
        EXPECT_TRUE(child->GetScale().isApprox(Vector3::Ones(), static_cast<RealType>(1.0e-6)))
                << child->GetScale().transpose();
        EXPECT_FALSE(child->HasPropertyOverride(NodePath("."), "position"));
        EXPECT_FALSE(child->HasPropertyOverride(NodePath("."), "rotation_degrees"));
        EXPECT_FALSE(child->HasPropertyOverride(NodePath("."), "scale"));
        ASSERT_TRUE(command.Undo());
    }

    tree->Finalize();
    SceneTree::Delete(tree);
}

TEST_F(TestSceneCommand, p13d_global_rotate_around_existing_pivot_preserves_local_position_override) {
    using namespace gobot;

    SceneTree* tree = SceneTree::New<SceneTree>();
    tree->Initialize();

    auto* parent = Object::New<Node3D>();
    parent->SetName("OffsetParent");
    tree->GetRoot()->AddChild(parent);
    parent->SetEulerDegree(Vector3(30.0, 20.0, 10.0));

    auto* base = Object::New<Node3D>();
    base->SetName("AssetRoot");
    base->SetPosition(Vector3(1.0, 2.0, 3.0));
    auto asset = MakeRef<PackedScene>();
    ASSERT_TRUE(asset->Pack(base));
    Object::Delete(base);

    auto* child = Object::PointerCastTo<Node3D>(asset->Instantiate());
    ASSERT_NE(child, nullptr);
    child->SetName("ChildInstance");
    child->SetSceneInstance(asset);
    parent->AddChild(child);

    // 1. Rotating around the existing world pivot must preserve inherited local position without
    //    authoring a spurious position override, even at large parent offsets (1e3, 1e6).
    for (const RealType offset : {static_cast<RealType>(1000.0), static_cast<RealType>(1000000.0)}) {
        SCOPED_TRACE(offset);
        parent->SetPosition(Vector3(offset, offset * static_cast<RealType>(2.0), -offset * static_cast<RealType>(3.0)));
        Affine3 target = child->GetGlobalTransform();
        target.linear() = target.linear() *
                          Eigen::AngleAxis<RealType>(static_cast<RealType>(0.4), Vector3::UnitZ()).toRotationMatrix();

        SetNode3DTransformCommand cmd(child->GetInstanceId(), target, true);
        ASSERT_TRUE(cmd.Do());
        EXPECT_FALSE(child->HasPropertyOverride(NodePath("."), "position"))
                << "offset " << offset << " -> " << child->GetPosition().transpose();
        EXPECT_TRUE(child->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), static_cast<RealType>(1.0e-6)));
        EXPECT_TRUE(child->HasPropertyOverride(NodePath("."), "rotation_degrees"));
        EXPECT_FALSE(child->HasPropertyOverride(NodePath("."), "scale"));

        // Undo -> Redo -> Undo must keep exact inherited position and never create a position override.
        ASSERT_TRUE(cmd.Undo());
        EXPECT_FALSE(child->HasPropertyOverride(NodePath("."), "position"));
        EXPECT_FALSE(child->HasPropertyOverride(NodePath("."), "rotation_degrees"));
        EXPECT_TRUE(child->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), static_cast<RealType>(1.0e-6)));

        ASSERT_TRUE(cmd.Do());
        EXPECT_FALSE(child->HasPropertyOverride(NodePath("."), "position"));
        EXPECT_TRUE(child->HasPropertyOverride(NodePath("."), "rotation_degrees"));
        EXPECT_TRUE(child->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), static_cast<RealType>(1.0e-6)));

        ASSERT_TRUE(cmd.Undo());
    }

    // 2. Existing position override must also stay exact (no drift) when rotating around pivot at offset 1e6.
    parent->SetPosition(Vector3(static_cast<RealType>(1000000.0),
                                static_cast<RealType>(2000000.0),
                                static_cast<RealType>(-3000000.0)));
    ASSERT_TRUE(child->SetPropertyOverride(NodePath("."), "position", Variant(Vector3(1.0, 2.0, 3.0))));
    {
        Affine3 target = child->GetGlobalTransform();
        target.linear() = target.linear() *
                          Eigen::AngleAxis<RealType>(static_cast<RealType>(0.4), Vector3::UnitZ()).toRotationMatrix();
        SetNode3DTransformCommand cmd(child->GetInstanceId(), target, true);
        ASSERT_TRUE(cmd.Do());
        EXPECT_TRUE(child->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), static_cast<RealType>(1.0e-6)));
        PropertyOverride pos_record;
        ASSERT_TRUE(child->TryGetPropertyOverrideRecord(NodePath("."), "position", &pos_record));
        EXPECT_TRUE(pos_record.value.get_value<Vector3>().isApprox(
                Vector3(1.0, 2.0, 3.0), static_cast<RealType>(1.0e-6)));
        ASSERT_TRUE(cmd.Undo());
    }
    ASSERT_TRUE(child->ClearPropertyOverride(NodePath("."), "position"));

    // 3. Real small translation at normal scale must still author a position override (no loosened threshold).
    parent->SetPosition(Vector3::Zero());
    {
        Affine3 target = child->GetGlobalTransform();
        target.translation().x() += static_cast<RealType>(1.0e-4);
        SetNode3DTransformCommand cmd(child->GetInstanceId(), target, true);
        ASSERT_TRUE(cmd.Do());
        EXPECT_TRUE(child->HasPropertyOverride(NodePath("."), "position"));
        EXPECT_FALSE(child->HasPropertyOverride(NodePath("."), "rotation_degrees"));
        EXPECT_FALSE(child->HasPropertyOverride(NodePath("."), "scale"));
        ASSERT_TRUE(cmd.Undo());
    }

    tree->Finalize();
    SceneTree::Delete(tree);
}

TEST_F(TestSceneCommand, p13d_translating_mirrored_node_preserves_rotation_and_scale_inheritance) {
    using namespace gobot;

    SceneTree* tree = SceneTree::New<SceneTree>();
    tree->Initialize();

    auto* parent = Object::New<Node3D>();
    parent->SetName("Parent");
    tree->GetRoot()->AddChild(parent);

    // 1. Identity parent + mirrored scene instance translated in global mode.
    {
        auto* base = Object::New<Node3D>();
        base->SetName("MirroredAsset");
        base->SetScale(Vector3(1.0, 2.0, -3.0));
        auto asset = MakeRef<PackedScene>();
        ASSERT_TRUE(asset->Pack(base));
        Object::Delete(base);

        auto* child = Object::PointerCastTo<Node3D>(asset->Instantiate());
        ASSERT_NE(child, nullptr);
        child->SetSceneInstance(asset);
        parent->AddChild(child);

        Affine3 target = child->GetGlobalTransform();
        target.translation().x() += static_cast<RealType>(2.0);
        SetNode3DTransformCommand cmd(child->GetInstanceId(), target, true);
        ASSERT_TRUE(cmd.Do());
        EXPECT_TRUE(child->HasPropertyOverride(NodePath("."), "position"));
        EXPECT_TRUE(child->GetPosition().isApprox(Vector3(2.0, 0.0, 0.0), static_cast<RealType>(1.0e-5)));
        EXPECT_FALSE(child->HasPropertyOverride(NodePath("."), "rotation_degrees"))
                << child->GetEulerDegree().transpose();
        EXPECT_FALSE(child->HasPropertyOverride(NodePath("."), "scale"))
                << child->GetScale().transpose();
        EXPECT_TRUE(child->GetEulerDegree().isZero(static_cast<RealType>(1.0e-5)));
        EXPECT_TRUE(child->GetScale().isApprox(Vector3(1.0, 2.0, -3.0), static_cast<RealType>(1.0e-6)));

        ASSERT_TRUE(cmd.Undo());
        EXPECT_FALSE(child->HasPropertyOverride(NodePath("."), "position"));
        EXPECT_FALSE(child->HasPropertyOverride(NodePath("."), "rotation_degrees"));
        EXPECT_FALSE(child->HasPropertyOverride(NodePath("."), "scale"));
        EXPECT_TRUE(child->GetScale().isApprox(Vector3(1.0, 2.0, -3.0), static_cast<RealType>(1.0e-6)));

        ASSERT_TRUE(cmd.Do());
        EXPECT_TRUE(child->HasPropertyOverride(NodePath("."), "position"));
        EXPECT_FALSE(child->HasPropertyOverride(NodePath("."), "rotation_degrees"));
        EXPECT_FALSE(child->HasPropertyOverride(NodePath("."), "scale"));
        EXPECT_TRUE(child->GetScale().isApprox(Vector3(1.0, 2.0, -3.0), static_cast<RealType>(1.0e-6)));

        parent->RemoveChild(child);
        Object::Delete(child);
    }

    // 2. Rotated parent + rotated mirrored scene instance translated in both global and local modes.
    parent->SetEulerDegree(Vector3(30.0, 20.0, 10.0));
    parent->SetPosition(Vector3(10.0, -20.0, 30.0));
    {
        auto* base = Object::New<Node3D>();
        base->SetName("RotatedMirroredAsset");
        base->SetEulerDegree(Vector3(15.0, -25.0, 40.0));
        base->SetScale(Vector3(1.0, 2.0, -3.0));
        auto asset = MakeRef<PackedScene>();
        ASSERT_TRUE(asset->Pack(base));
        Object::Delete(base);

        auto* child = Object::PointerCastTo<Node3D>(asset->Instantiate());
        ASSERT_NE(child, nullptr);
        child->SetSceneInstance(asset);
        parent->AddChild(child);

        for (const bool global_mode : {true, false}) {
            SCOPED_TRACE(global_mode);
            Affine3 target = global_mode ? child->GetGlobalTransform() : child->GetTransform();
            target.translation() += Vector3(2.0, -1.0, 3.0);
            SetNode3DTransformCommand cmd(child->GetInstanceId(), target, global_mode);
            ASSERT_TRUE(cmd.Do());
            EXPECT_TRUE(child->HasPropertyOverride(NodePath("."), "position"));
            EXPECT_FALSE(child->HasPropertyOverride(NodePath("."), "rotation_degrees"))
                    << child->GetEulerDegree().transpose();
            EXPECT_FALSE(child->HasPropertyOverride(NodePath("."), "scale"))
                    << child->GetScale().transpose();
            EXPECT_TRUE(child->GetEulerDegree().isApprox(Vector3(15.0, -25.0, 40.0), static_cast<RealType>(1.0e-4)));
            EXPECT_TRUE(child->GetScale().isApprox(Vector3(1.0, 2.0, -3.0), static_cast<RealType>(1.0e-6)));
            ASSERT_TRUE(cmd.Undo());
            EXPECT_FALSE(child->HasPropertyOverride(NodePath("."), "position"));
            EXPECT_TRUE(child->GetScale().isApprox(Vector3(1.0, 2.0, -3.0), static_cast<RealType>(1.0e-6)));
        }

        parent->RemoveChild(child);
        Object::Delete(child);
    }

    // 3. Non-instance mirrored Node3D also keeps exact signed scale and Euler angles across Do and Undo.
    {
        auto* plain = Object::New<Node3D>();
        plain->SetName("PlainMirrored");
        plain->SetEulerDegree(Vector3(15.0, -25.0, 40.0));
        plain->SetScale(Vector3(1.0, 2.0, -3.0));
        parent->AddChild(plain);

        Affine3 target = plain->GetGlobalTransform();
        target.translation().x() += static_cast<RealType>(2.0);
        SetNode3DTransformCommand cmd(plain->GetInstanceId(), target, true);
        ASSERT_TRUE(cmd.Do());
        EXPECT_TRUE(plain->GetEulerDegree().isApprox(Vector3(15.0, -25.0, 40.0), static_cast<RealType>(1.0e-4)));
        EXPECT_TRUE(plain->GetScale().isApprox(Vector3(1.0, 2.0, -3.0), static_cast<RealType>(1.0e-6)));
        ASSERT_TRUE(cmd.Undo());
        EXPECT_TRUE(plain->GetPosition().isZero(static_cast<RealType>(1.0e-6)));
        EXPECT_TRUE(plain->GetEulerDegree().isApprox(Vector3(15.0, -25.0, 40.0), static_cast<RealType>(1.0e-4)));
        EXPECT_TRUE(plain->GetScale().isApprox(Vector3(1.0, 2.0, -3.0), static_cast<RealType>(1.0e-6)));

        parent->RemoveChild(plain);
        Object::Delete(plain);
    }

    tree->Finalize();
    SceneTree::Delete(tree);
}

TEST_F(TestSceneCommand, p13d_rotating_or_scaling_mirrored_instance_preserves_other_inherited_properties) {
    using namespace gobot;

    auto* tree = SceneTree::New<SceneTree>();
    tree->Initialize();
    auto* parent = Object::New<Node3D>();
    parent->SetPosition(Vector3(10.0, -20.0, 30.0));
    parent->SetEulerDegree(Vector3(30.0, 20.0, 10.0));
    tree->GetRoot()->AddChild(parent);

    const Vector3 inherited_scale(1.0, 2.0, -3.0);
    auto* base = Object::New<Node3D>();
    base->SetPosition(Vector3(1.0, 2.0, 3.0));
    base->SetEulerDegree(Vector3(15.0, -25.0, 40.0));
    base->SetScale(inherited_scale);
    auto asset = MakeRef<PackedScene>();
    ASSERT_TRUE(asset->Pack(base));
    Object::Delete(base);

    auto* child = Object::PointerCastTo<Node3D>(asset->Instantiate());
    ASSERT_NE(child, nullptr);
    child->SetSceneInstance(asset);
    parent->AddChild(child);

    const NodePath instance_root(".");
    const Vector3 inherited_rotation = child->GetEulerDegree();
    const Affine3 initial_local = child->GetTransform();
    const Affine3 initial_global = child->GetGlobalTransform();
    for (const bool rotation_only : {true, false}) {
        SCOPED_TRACE(rotation_only ? "rotation only" : "scale only");
        auto expect_authored_transform = [&](const Affine3& target) {
            EXPECT_TRUE(child->GetGlobalTransform().matrix().isApprox(target.matrix(), CMP_EPSILON));
            EXPECT_FALSE(child->HasPropertyOverride(instance_root, "position"));
            EXPECT_EQ(child->HasPropertyOverride(instance_root, "rotation_degrees"), rotation_only);
            EXPECT_EQ(child->HasPropertyOverride(instance_root, "scale"), !rotation_only);
            if (rotation_only) {
                EXPECT_EQ(child->GetScale(), inherited_scale);
            } else {
                EXPECT_EQ(child->GetEulerDegree(), inherited_rotation);
            }
        };

        SceneCommandStack stack;
        Affine3 final_target = initial_global;
        for (const RealType step : {RealType{1}, RealType{2}}) {
            Affine3 target_local = initial_local;
            if (rotation_only) {
                const Eigen::AngleAxis<RealType> rotation(step * static_cast<RealType>(0.2), Vector3::UnitZ());
                target_local.linear() = rotation.toRotationMatrix() * initial_local.linear();
            } else {
                target_local.linear().col(0) *= RealType{1} + step;
            }
            final_target = parent->GetGlobalTransform() * target_local;
            ASSERT_TRUE(stack.Execute(std::make_unique<SetNode3DTransformCommand>(
                    child->GetInstanceId(), final_target, true)));
            expect_authored_transform(final_target);
        }

        ASSERT_TRUE(stack.Undo());
        EXPECT_FALSE(stack.CanUndo());
        EXPECT_TRUE(child->GetGlobalTransform().matrix().isApprox(initial_global.matrix(), CMP_EPSILON));
        EXPECT_FALSE(child->HasPropertyOverride(instance_root, "position"));
        EXPECT_FALSE(child->HasPropertyOverride(instance_root, "rotation_degrees"));
        EXPECT_FALSE(child->HasPropertyOverride(instance_root, "scale"));

        ASSERT_TRUE(stack.Redo());
        expect_authored_transform(final_target);
        ASSERT_TRUE(stack.Undo());
    }

    tree->Finalize();
    SceneTree::Delete(tree);
}

TEST_F(TestSceneCommand, p13d_merged_translation_preserves_sheared_local_transform_through_undo_and_redo) {
    using namespace gobot;

    root = Object::New<Node3D>();
    Affine3 initial = Affine3::Identity();
    initial.translation().x() = static_cast<RealType>(1.0e6);
    initial.linear()(0, 1) = static_cast<RealType>(0.5);
    root->SetTransform(initial);

    SceneCommandStack stack;
    Affine3 target = initial;
    for (const RealType delta : {RealType{1}, RealType{2}}) {
        target.translation() += Vector3(delta, RealType{0}, RealType{3});
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNode3DTransformCommand>(
                root->GetInstanceId(), target, false)));
        EXPECT_EQ(root->GetTransform().matrix(), target.matrix());
    }

    ASSERT_TRUE(stack.Undo());
    EXPECT_FALSE(stack.CanUndo());
    EXPECT_EQ(root->GetTransform().matrix(), initial.matrix());
    ASSERT_TRUE(stack.Redo());
    EXPECT_EQ(root->GetTransform().matrix(), target.matrix());
}

TEST_F(TestSceneCommand, p14c_spotlight_dependent_property_undo_merged_drag_and_batch_rollback) {
    using namespace gobot;

    root = Object::New<Node3D>();
    auto* spot = Object::New<SpotLight3D>();
    spot->SetName("Spot");
    spot->SetOuterAngle(static_cast<RealType>(40.0));
    spot->SetInnerAngle(static_cast<RealType>(25.0));
    root->AddChild(spot);

    auto* joint = Object::New<Joint3D>();
    joint->SetName("Joint");
    root->AddChild(joint);

    auto* silent = Object::New<SilentRejectCoupledNode3D>();
    silent->SetName("Silent");
    silent->reject_below_twenty = true;
    root->AddChild(silent);

    SceneCommandStack stack;

    // 1. SetObjectPropertyCommand: outer 40 -> 10 clamps inner 25 -> 10; Undo must restore (25, 40).
    ASSERT_TRUE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(
            spot->GetInstanceId(), "outer_angle", Variant(static_cast<RealType>(10.0)), false, 0)));
    EXPECT_NEAR(spot->GetOuterAngle(), 10.0, 1.0e-5);
    EXPECT_NEAR(spot->GetInnerAngle(), 10.0, 1.0e-5);

    ASSERT_TRUE(stack.Undo());
    EXPECT_NEAR(spot->GetOuterAngle(), 40.0, 1.0e-5);
    EXPECT_NEAR(spot->GetInnerAngle(), 25.0, 1.0e-5);

    ASSERT_TRUE(stack.Redo());
    EXPECT_NEAR(spot->GetOuterAngle(), 10.0, 1.0e-5);
    EXPECT_NEAR(spot->GetInnerAngle(), 10.0, 1.0e-5);

    ASSERT_TRUE(stack.Undo());
    EXPECT_NEAR(spot->GetOuterAngle(), 40.0, 1.0e-5);
    EXPECT_NEAR(spot->GetInnerAngle(), 25.0, 1.0e-5);
    stack.Clear();

    // 2. SetNodePropertyCommand: same dependent-property Undo/Redo semantics.
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            spot->GetInstanceId(), "outer_angle", Variant(static_cast<RealType>(10.0)))));
    EXPECT_NEAR(spot->GetOuterAngle(), 10.0, 1.0e-5);
    EXPECT_NEAR(spot->GetInnerAngle(), 10.0, 1.0e-5);

    ASSERT_TRUE(stack.Undo());
    EXPECT_NEAR(spot->GetOuterAngle(), 40.0, 1.0e-5);
    EXPECT_NEAR(spot->GetInnerAngle(), 25.0, 1.0e-5);

    ASSERT_TRUE(stack.Redo());
    EXPECT_NEAR(spot->GetOuterAngle(), 10.0, 1.0e-5);
    EXPECT_NEAR(spot->GetInnerAngle(), 10.0, 1.0e-5);

    ASSERT_TRUE(stack.Undo());
    stack.Clear();

    // 3. Merged drag (40 -> 10 -> 30): Undo restores (25, 40), Redo restores (10, 30).
    constexpr std::uint64_t kGestureId = 7001;
    ASSERT_TRUE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(
            spot->GetInstanceId(), "outer_angle", Variant(static_cast<RealType>(10.0)), true, kGestureId)));
    ASSERT_TRUE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(
            spot->GetInstanceId(), "outer_angle", Variant(static_cast<RealType>(30.0)), true, kGestureId)));
    EXPECT_NEAR(spot->GetOuterAngle(), 30.0, 1.0e-5);
    EXPECT_NEAR(spot->GetInnerAngle(), 10.0, 1.0e-5);

    ASSERT_TRUE(stack.Undo());
    EXPECT_FALSE(stack.CanUndo());
    EXPECT_NEAR(spot->GetOuterAngle(), 40.0, 1.0e-5);
    EXPECT_NEAR(spot->GetInnerAngle(), 25.0, 1.0e-5);

    ASSERT_TRUE(stack.Redo());
    EXPECT_NEAR(spot->GetOuterAngle(), 30.0, 1.0e-5);
    EXPECT_NEAR(spot->GetInnerAngle(), 10.0, 1.0e-5);

    ASSERT_TRUE(stack.Undo());
    stack.Clear();

    // 4. Mid-batch transaction failure (invalid limit_impedance) rolls back SpotLight3D to (25, 40).
    ASSERT_TRUE(stack.BeginTransaction("BatchWithInvalidImpedance"));
    ASSERT_TRUE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(
            spot->GetInstanceId(), "outer_angle", Variant(static_cast<RealType>(10.0)), false, 0)));
    EXPECT_NEAR(spot->GetInnerAngle(), 10.0, 1.0e-5);
    const std::vector<RealType> invalid_imp = {
            static_cast<RealType>(0.98), static_cast<RealType>(0.95),
            static_cast<RealType>(0.001), static_cast<RealType>(0.5), static_cast<RealType>(2.0)};
    EXPECT_FALSE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(
            joint->GetInstanceId(), "limit_impedance", Variant(invalid_imp), false, 0)));
    ASSERT_TRUE(stack.CancelTransaction());
    EXPECT_NEAR(spot->GetOuterAngle(), 40.0, 1.0e-5);
    EXPECT_NEAR(spot->GetInnerAngle(), 25.0, 1.0e-5);
    EXPECT_FALSE(stack.CanUndo());
    EXPECT_FALSE(stack.IsDirty());

    // 5. Mid-batch transaction failure caused by silent-reject void setter also rolls back SpotLight3D.
    ASSERT_TRUE(stack.BeginTransaction("BatchWithSilentReject"));
    ASSERT_TRUE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(
            spot->GetInstanceId(), "outer_angle", Variant(static_cast<RealType>(10.0)), false, 0)));
    EXPECT_FALSE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(
            silent->GetInstanceId(), "outer_value", Variant(static_cast<RealType>(10.0)), false, 0)));
    ASSERT_TRUE(stack.CancelTransaction());
    EXPECT_NEAR(spot->GetOuterAngle(), 40.0, 1.0e-5);
    EXPECT_NEAR(spot->GetInnerAngle(), 25.0, 1.0e-5);
    EXPECT_NEAR(silent->GetOuterValue(), 40.0, 1.0e-5);
    EXPECT_NEAR(silent->GetInnerValue(), 25.0, 1.0e-5);
    EXPECT_FALSE(stack.CanUndo());
    EXPECT_FALSE(stack.IsDirty());
}

TEST_F(TestSceneCommand, p14c_gesture_scoped_compound_merge_produces_one_undo_per_drag) {
    using namespace gobot;

    root = Object::New<Node3D>();
    auto* light_a = Object::New<SpotLight3D>();
    light_a->SetName("LightA");
    light_a->SetOuterAngle(static_cast<RealType>(40.0));
    light_a->SetInnerAngle(static_cast<RealType>(25.0));
    root->AddChild(light_a);

    auto* light_b = Object::New<SpotLight3D>();
    light_b->SetName("LightB");
    light_b->SetOuterAngle(static_cast<RealType>(35.0));
    light_b->SetInnerAngle(static_cast<RealType>(20.0));
    root->AddChild(light_b);

    SceneCommandStack stack;
    auto apply_batch = [&](RealType value, std::uint64_t gesture_id, bool include_b = true) {
        ASSERT_TRUE(stack.BeginTransaction("DragOuter"));
        ASSERT_TRUE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(
                light_a->GetInstanceId(), "outer_angle", Variant(value), true, gesture_id)));
        if (include_b) {
            ASSERT_TRUE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(
                    light_b->GetInstanceId(), "outer_angle", Variant(value), true, gesture_id)));
        }
        ASSERT_TRUE(stack.CommitTransaction(true, gesture_id));
    };

    // Drag gesture 1 (3 frames -> 1 Undo step).
    apply_batch(static_cast<RealType>(18.0), 101);
    apply_batch(static_cast<RealType>(15.0), 101);
    apply_batch(static_cast<RealType>(12.0), 101);
    EXPECT_NEAR(light_a->GetOuterAngle(), 12.0, 1.0e-5);
    EXPECT_NEAR(light_a->GetInnerAngle(), 12.0, 1.0e-5);
    EXPECT_NEAR(light_b->GetOuterAngle(), 12.0, 1.0e-5);
    EXPECT_NEAR(light_b->GetInnerAngle(), 12.0, 1.0e-5);

    // Drag gesture 2 on the same targets & property (3 frames -> distinct 2nd Undo step).
    apply_batch(static_cast<RealType>(22.0), 102);
    apply_batch(static_cast<RealType>(26.0), 102);
    apply_batch(static_cast<RealType>(30.0), 102);
    EXPECT_NEAR(light_a->GetOuterAngle(), 30.0, 1.0e-5);
    EXPECT_NEAR(light_a->GetInnerAngle(), 12.0, 1.0e-5);
    EXPECT_NEAR(light_b->GetOuterAngle(), 30.0, 1.0e-5);
    EXPECT_NEAR(light_b->GetInnerAngle(), 12.0, 1.0e-5);

    // Different target subset with same gesture id must not merge.
    apply_batch(static_cast<RealType>(50.0), 102, false);
    EXPECT_NEAR(light_a->GetOuterAngle(), 50.0, 1.0e-5);
    EXPECT_NEAR(light_b->GetOuterAngle(), 30.0, 1.0e-5);

    // Undo #1: reverts single-target batch.
    ASSERT_TRUE(stack.Undo());
    EXPECT_NEAR(light_a->GetOuterAngle(), 30.0, 1.0e-5);
    EXPECT_NEAR(light_b->GetOuterAngle(), 30.0, 1.0e-5);

    // Undo #2: reverts entire gesture 2 -> back to end of gesture 1.
    ASSERT_TRUE(stack.Undo());
    EXPECT_NEAR(light_a->GetOuterAngle(), 12.0, 1.0e-5);
    EXPECT_NEAR(light_a->GetInnerAngle(), 12.0, 1.0e-5);
    EXPECT_NEAR(light_b->GetOuterAngle(), 12.0, 1.0e-5);
    EXPECT_NEAR(light_b->GetInnerAngle(), 12.0, 1.0e-5);

    // Undo #3: reverts entire gesture 1 -> back to original (25,40) and (20,35).
    ASSERT_TRUE(stack.Undo());
    EXPECT_FALSE(stack.CanUndo());
    EXPECT_NEAR(light_a->GetOuterAngle(), 40.0, 1.0e-5);
    EXPECT_NEAR(light_a->GetInnerAngle(), 25.0, 1.0e-5);
    EXPECT_NEAR(light_b->GetOuterAngle(), 35.0, 1.0e-5);
    EXPECT_NEAR(light_b->GetInnerAngle(), 20.0, 1.0e-5);

    // Redo steps back through gesture 1 -> gesture 2 cleanly.
    ASSERT_TRUE(stack.Redo());
    EXPECT_NEAR(light_a->GetOuterAngle(), 12.0, 1.0e-5);
    EXPECT_NEAR(light_a->GetInnerAngle(), 12.0, 1.0e-5);
    EXPECT_NEAR(light_b->GetOuterAngle(), 12.0, 1.0e-5);
    EXPECT_NEAR(light_b->GetInnerAngle(), 12.0, 1.0e-5);

    ASSERT_TRUE(stack.Redo());
    EXPECT_NEAR(light_a->GetOuterAngle(), 30.0, 1.0e-5);
    EXPECT_NEAR(light_a->GetInnerAngle(), 12.0, 1.0e-5);
    EXPECT_NEAR(light_b->GetOuterAngle(), 30.0, 1.0e-5);
    EXPECT_NEAR(light_b->GetInnerAngle(), 12.0, 1.0e-5);
}

TEST_F(TestSceneCommand, p20_delete_preserves_object_id_order_exact_name_and_frees_on_history_clear) {
    using namespace gobot;

    root = Object::New<Node3D>();
    root->SetName("Root");
    auto* a = Object::New<Node3D>();
    a->SetName("A");
    auto* b = Object::New<Node3D>();
    b->SetName("B");
    auto* b_child = Object::New<Node3D>();
    b_child->SetName("BChild");
    b->AddChild(b_child);
    auto* c = Object::New<Node3D>();
    c->SetName("C");
    root->AddChild(a);
    root->AddChild(b);
    root->AddChild(c);

    const ObjectID b_id = b->GetInstanceId();
    const ObjectID b_child_id = b_child->GetInstanceId();

    SceneCommandStack stack;
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            b_id, "position", Variant(Vector3(1.0, 2.0, 3.0)))));
    ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
            root->GetInstanceId(), b_id, true)));

    EXPECT_EQ(root->GetChildCount(), 2u);
    EXPECT_EQ(ObjectDB::GetInstance(b_id), b);
    EXPECT_EQ(ObjectDB::GetInstance(b_child_id), b_child);
    EXPECT_TRUE(b->IsDeletedInUndo());
    EXPECT_TRUE(b_child->IsDeletedInUndo());

    // Undo restores the exact ObjectIDs, name, and original middle sibling index (1).
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(root->GetChildCount(), 3u);
    EXPECT_EQ(root->GetChild(0), a);
    EXPECT_EQ(root->GetChild(1), b);
    EXPECT_EQ(root->GetChild(2), c);
    EXPECT_EQ(b->GetInstanceId(), b_id);
    EXPECT_EQ(b_child->GetInstanceId(), b_child_id);
    EXPECT_FALSE(b->IsDeletedInUndo());
    EXPECT_FALSE(b_child->IsDeletedInUndo());
    EXPECT_TRUE(b->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), 1.0e-5));

    // Earlier edit before delete remains undoable across the preserved ObjectID.
    ASSERT_TRUE(stack.Undo());
    EXPECT_TRUE(b->GetPosition().isApprox(Vector3::Zero(), 1.0e-5));
    ASSERT_TRUE(stack.Redo());
    ASSERT_TRUE(stack.Redo());
    EXPECT_TRUE(b->IsDeletedInUndo());

    // Removing C before Undo clamps original index 1 to the end without failing.
    root->RemoveChild(c);
    Object::Delete(c);
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(root->GetChildCount(), 2u);
    EXPECT_EQ(root->GetChild(0), a);
    EXPECT_EQ(root->GetChild(1), b);

    // Re-delete then Clear() must free the entire tombstoned subtree (no memory leak).
    ASSERT_TRUE(stack.Redo());
    EXPECT_TRUE(b->IsDeletedInUndo());
    stack.Clear();
    EXPECT_EQ(ObjectDB::GetInstance(b_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(b_child_id), nullptr);
}

TEST_F(TestSceneCommand, p20_tombstone_blocks_tree_mutations_and_reparent_validates_before_detach) {
    using namespace gobot;

    root = Object::New<Node3D>();
    root->SetName("Root");
    auto* live = Object::New<Node3D>();
    live->SetName("Live");
    auto* doomed = Object::New<Node3D>();
    doomed->SetName("Doomed");
    auto* doomed_child = Object::New<Node3D>();
    doomed_child->SetName("DoomedChild");
    doomed->AddChild(doomed_child);
    root->AddChild(live);
    root->AddChild(doomed);

    SceneCommandStack stack;
    ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
            root->GetInstanceId(), doomed->GetInstanceId(), true)));
    ASSERT_TRUE(doomed->IsDeletedInUndo());
    ASSERT_TRUE(doomed_child->IsDeletedInUndo());

    // Commands targeting tombstoned nodes or descendants must fail.
    EXPECT_FALSE(stack.Execute(std::make_unique<RenameNodeCommand>(doomed->GetInstanceId(), "Nope")));
    EXPECT_FALSE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            doomed_child->GetInstanceId(), "position", Variant(Vector3(5.0, 0.0, 0.0)))));

    // Direct Reparent() to a tombstoned target must reject BEFORE detaching the live node.
    live->Reparent(doomed);
    EXPECT_EQ(live->GetParent(), root);

    // Direct Reparent() from a tombstoned subtree to a live parent must also reject.
    doomed_child->Reparent(root);
    EXPECT_EQ(doomed_child->GetParent(), doomed);
    EXPECT_EQ(root->GetChildCount(), 1u);

    // Undo restores both nodes intact.
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(doomed->GetParent(), root);
    EXPECT_EQ(doomed_child->GetParent(), doomed);
}

TEST_F(TestSceneCommand, p20_history_cap_trims_undo_and_redo_and_configurable_on_engine_context) {
    using namespace gobot;

    ProjectSettings settings;
    SimulationServer simulation(PhysicsBackendType::Null, false);
    EngineContext context(&settings, &simulation);
    EXPECT_EQ(context.GetSceneCommandHistoryLimit(), SceneCommandStack::kDefaultMaxHistorySize);

    auto* scene_root = Object::New<Node3D>();
    scene_root->SetName("Scene");
    context.SetSceneRoot(scene_root, false);

    // Lowering the limit while all commands are in Redo must also trim the Redo queue.
    for (int i = 0; i < 4; ++i) {
        ASSERT_TRUE(context.ExecuteSceneCommand(std::make_unique<RenameNodeCommand>(
                scene_root->GetInstanceId(), "Name" + std::to_string(i))));
        // Prevent merge across distinct commands by inserting a non-merging position edit?
        // Actually RenameNodeCommand merges if consecutive; alternate with distinct nodes instead.
    }
    context.SetSceneRoot(scene_root, false);

    std::vector<ObjectID> deleted_ids;
    for (int i = 0; i < 4; ++i) {
        auto* n = Object::New<Node3D>();
        n->SetName("Victim" + std::to_string(i));
        scene_root->AddChild(n);
        deleted_ids.push_back(n->GetInstanceId());
        ASSERT_TRUE(context.ExecuteSceneCommand(std::make_unique<RemoveChildNodeCommand>(
                scene_root->GetInstanceId(), n->GetInstanceId(), true)));
    }
    for (int i = 0; i < 4; ++i) {
        ASSERT_TRUE(context.UndoSceneCommand());
    }
    ASSERT_TRUE(context.CanRedoSceneCommand());

    context.SetSceneCommandHistoryLimit(1);
    EXPECT_EQ(context.GetSceneCommandHistoryLimit(), 1u);
    ASSERT_TRUE(context.RedoSceneCommand());
    EXPECT_FALSE(context.CanRedoSceneCommand());

    // Evicting the oldest deleted command frees its tombstoned subtree.
    ASSERT_TRUE(context.ExecuteSceneCommand(std::make_unique<RemoveChildNodeCommand>(
            scene_root->GetInstanceId(), deleted_ids[1], true)));
    EXPECT_EQ(ObjectDB::GetInstance(deleted_ids[0]), nullptr);
    EXPECT_NE(ObjectDB::GetInstance(deleted_ids[1]), nullptr);

    context.ClearScene();
    Object::Delete(scene_root);
}

TEST_F(TestSceneCommand, p20_exact_name_restoration_on_reparent_detach_add_and_rename_undo_redo) {
    using namespace gobot;

    root = Object::New<Node3D>();
    root->SetName("Root");
    auto* first = Object::New<Node3D>();
    first->SetName("First");
    auto* second = Object::New<Node3D>();
    second->SetName("Second");
    root->AddChild(first);
    root->AddChild(second);

    auto* first_link = Object::New<Node3D>();
    first_link->SetName("link");
    auto* first_other = Object::New<Node3D>();
    first_other->SetName("other");
    first->AddChild(first_link);
    first->AddChild(first_other);

    auto* second_link = Object::New<Node3D>();
    second_link->SetName("link");
    second->AddChild(second_link);

    SceneCommandStack stack;

    // 1. Reparent colliding into sibling 'link' then cancel transaction restores exact name 'link' and index 0.
    ASSERT_TRUE(stack.BeginTransaction("reparent collide"));
    ASSERT_TRUE(stack.Execute(std::make_unique<ReparentNodeCommand>(
            first_link->GetInstanceId(), second->GetInstanceId())));
    ASSERT_EQ(first_link->GetParent(), second);
    const std::string generated_name = first_link->GetName();
    ASSERT_NE(generated_name, "link");
    ASSERT_TRUE(stack.CancelTransaction());
    EXPECT_EQ(first_link->GetParent(), first);
    EXPECT_EQ(first_link->GetName(), "link");
    EXPECT_EQ(first_link->GetIndex(), 0);
    EXPECT_FALSE(stack.IsDirty());

    // 2. Two-step Detach + Add colliding into sibling 'link' then Undo restores exact 'first/link' at index 0.
    ASSERT_TRUE(stack.BeginTransaction("two-step reparent"));
    ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
            first->GetInstanceId(), first_link->GetInstanceId(), false)));
    ASSERT_TRUE(stack.Execute(std::make_unique<AddChildNodeCommand>(
            second->GetInstanceId(), first_link->GetInstanceId(), false)));
    ASSERT_TRUE(stack.CommitTransaction());
    ASSERT_EQ(first_link->GetParent(), second);
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(first_link->GetParent(), first);
    EXPECT_EQ(first_link->GetName(), "link");
    EXPECT_EQ(first_link->GetIndex(), 0);

    // 3. Engine-generated '@' name preserved on Undo across Rename / SetObjectProperty / SetNodeProperty,
    // and occupied Redo target name is rejected without silent substitution.
    auto* generated = Object::New<Node3D>();
    generated->SetName("link");
    second->AddChild(generated, false);
    const std::string at_name = generated->GetName();
    ASSERT_NE(at_name.find('@'), std::string::npos);

    ASSERT_TRUE(stack.Execute(std::make_unique<RenameNodeCommand>(generated->GetInstanceId(), "user")));
    EXPECT_EQ(generated->GetName(), "user");
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(generated->GetName(), at_name);

    // Block 'user' on Redo -> Redo rejects without mutating and succeeds once blocker is removed.
    auto* blocker = Object::New<Node3D>();
    blocker->SetName("user");
    second->AddChild(blocker);
    EXPECT_FALSE(stack.Redo());
    EXPECT_EQ(generated->GetName(), at_name);
    EXPECT_TRUE(stack.CanRedo());
    second->RemoveChild(blocker);
    Object::Delete(blocker);
    ASSERT_TRUE(stack.Redo());
    EXPECT_EQ(generated->GetName(), "user");
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(generated->GetName(), at_name);

    // Same exact '@' name preservation for reflected SetObjectPropertyCommand("name") and SetNodePropertyCommand("name").
    ASSERT_TRUE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(
            generated->GetInstanceId(), "name", Variant(std::string("via_obj")), false)));
    EXPECT_EQ(generated->GetName(), "via_obj");
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(generated->GetName(), at_name);

    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            generated->GetInstanceId(), "name", Variant(std::string("via_node")))));
    EXPECT_EQ(generated->GetName(), "via_node");
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(generated->GetName(), at_name);
}

TEST_F(TestSceneCommand, p20_cancel_transaction_retry_lock_and_abort_escape_hatch) {
    using namespace gobot;

    root = Object::New<Node3D>();
    root->SetName("Root");
    auto* a = Object::New<Node3D>();
    a->SetName("A");
    auto* b = Object::New<Node3D>();
    b->SetName("B");
    root->AddChild(a);
    root->AddChild(b);
    const ObjectID a_id = a->GetInstanceId();

    SceneCommandStack stack;
    stack.MarkClean();

    // 1. Failed cancel locks transaction (blocks Commit/Execute) and preserves tombstoned A for retry.
    ASSERT_TRUE(stack.BeginTransaction("delete A and B"));
    ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
            root->GetInstanceId(), a_id, true)));
    ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
            root->GetInstanceId(), b->GetInstanceId(), true)));

    auto* conflict = Object::New<Node3D>();
    conflict->SetName("A");
    root->AddChild(conflict);

    EXPECT_FALSE(stack.CancelTransaction());
    EXPECT_TRUE(stack.IsInTransaction());
    EXPECT_TRUE(stack.IsCancellingTransaction());
    EXPECT_EQ(b->GetParent(), root);
    EXPECT_EQ(ObjectDB::GetInstance(a_id), a);
    EXPECT_TRUE(a->IsDeletedInUndo());
    EXPECT_TRUE(stack.IsDirty());

    // Cannot commit or execute new edits while cancelling.
    EXPECT_FALSE(stack.CommitTransaction());
    EXPECT_FALSE(stack.Execute(std::make_unique<RenameNodeCommand>(b->GetInstanceId(), "Blocked")));

    // Resolving conflict and retrying CancelTransaction restores A cleanly.
    root->RemoveChild(conflict);
    Object::Delete(conflict);
    ASSERT_TRUE(stack.CancelTransaction());
    EXPECT_FALSE(stack.IsInTransaction());
    EXPECT_FALSE(stack.IsCancellingTransaction());
    EXPECT_EQ(a->GetParent(), root);
    EXPECT_FALSE(stack.IsDirty());

    // 2. Permanent failure (conflict remains): AbortTransaction unlocks the stack, frees remaining
    // tombstoned subtree, marks dirty, and lets subsequent transactions succeed.
    ASSERT_TRUE(stack.BeginTransaction("unrecoverable cancel"));
    ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
            root->GetInstanceId(), a_id, true)));
    conflict = Object::New<Node3D>();
    conflict->SetName("A");
    root->AddChild(conflict);
    EXPECT_FALSE(stack.CancelTransaction());
    EXPECT_TRUE(stack.IsCancellingTransaction());

    ASSERT_TRUE(stack.AbortTransaction());
    EXPECT_FALSE(stack.IsInTransaction());
    EXPECT_FALSE(stack.IsCancellingTransaction());
    EXPECT_TRUE(stack.IsDirty());
    EXPECT_EQ(ObjectDB::GetInstance(a_id), nullptr);

    ASSERT_TRUE(stack.BeginTransaction("fresh tx"));
    ASSERT_TRUE(stack.Execute(std::make_unique<RenameNodeCommand>(b->GetInstanceId(), "B2")));
    ASSERT_TRUE(stack.CommitTransaction());
    EXPECT_EQ(b->GetName(), "B2");
}

TEST_F(TestSceneCommand, p20_compound_partial_failure_best_effort_rollback_marks_dirty_and_retries) {
    using namespace gobot;

    root = Object::New<Node3D>();
    root->SetName("Root");
    auto* a = Object::New<Node3D>();
    a->SetName("A");
    auto* b = Object::New<Node3D>();
    b->SetName("B");
    root->AddChild(a);
    root->AddChild(b);

    SceneCommandStack stack;
    ASSERT_TRUE(stack.BeginTransaction("delete A and rename B"));
    ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
            root->GetInstanceId(), a->GetInstanceId(), true)));
    ASSERT_TRUE(stack.Execute(std::make_unique<RenameNodeCommand>(
            b->GetInstanceId(), "B_renamed")));
    ASSERT_TRUE(stack.CommitTransaction());
    stack.MarkClean();
    ASSERT_FALSE(stack.IsDirty());

    // Block restoring A during Undo -> B is undone then best-effort re-applied,
    // and the stack conservatively marks dirty and notifies mutation.
    auto* conflict = Object::New<Node3D>();
    conflict->SetName("A");
    root->AddChild(conflict);

    EXPECT_FALSE(stack.Undo());
    EXPECT_TRUE(stack.DidLastOperationMutateScene());
    EXPECT_TRUE(stack.IsDirty());
    EXPECT_EQ(b->GetName(), "B_renamed");
    EXPECT_TRUE(stack.CanUndo());

    // Once the conflict is removed, retrying Undo succeeds cleanly.
    root->RemoveChild(conflict);
    Object::Delete(conflict);
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(a->GetParent(), root);
    EXPECT_EQ(b->GetName(), "B");
    // Dirty flag persists across history navigation until explicitly saved/marked clean.
    EXPECT_TRUE(stack.IsDirty());

    // Likewise for Redo failing partway after applying step 0: step 0 rolls back, stack stays dirty & retryable.
    stack.MarkClean();
    auto* blocker_b = Object::New<Node3D>();
    blocker_b->SetName("B_renamed");
    root->AddChild(blocker_b);

    EXPECT_FALSE(stack.Redo());
    EXPECT_TRUE(stack.DidLastOperationMutateScene());
    EXPECT_TRUE(stack.IsDirty());
    EXPECT_EQ(a->GetParent(), root);
    EXPECT_EQ(b->GetName(), "B");
    EXPECT_TRUE(stack.CanRedo());

    root->RemoveChild(blocker_b);
    Object::Delete(blocker_b);
    ASSERT_TRUE(stack.Redo());
    EXPECT_TRUE(a->IsDeletedInUndo());
    EXPECT_EQ(b->GetName(), "B_renamed");
    EXPECT_TRUE(stack.IsDirty());
}

TEST_F(TestSceneCommand, p20_engine_context_teardown_clears_tombstoned_camera_and_mesh_cleanly) {
    using namespace gobot;

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation(PhysicsBackendType::Null, false);

    ObjectID mesh_id;
    ObjectID cam_id;
    {
        EngineContext context(&settings, &simulation);
        auto* scene_root = Object::New<Node3D>();
        scene_root->SetName("TeardownRoot");
        auto* mesh_node = Object::New<MeshInstance3D>();
        mesh_node->SetName("DoomedMesh");
        mesh_node->SetMesh(MakeRef<BoxMesh>());
        mesh_node->SetMaterial(MakeRef<PBRMaterial3D>());
        auto* cam_node = Object::New<Camera3D>();
        cam_node->SetName("DoomedCam");
        scene_root->AddChild(mesh_node);
        scene_root->AddChild(cam_node);
        mesh_id = mesh_node->GetInstanceId();
        cam_id = cam_node->GetInstanceId();
        context.SetSceneRoot(scene_root, true);

        ASSERT_TRUE(context.ExecuteSceneCommand(std::make_unique<RemoveChildNodeCommand>(
                scene_root->GetInstanceId(), mesh_id, true)));
        ASSERT_TRUE(context.ExecuteSceneCommand(std::make_unique<RemoveChildNodeCommand>(
                scene_root->GetInstanceId(), cam_id, true)));
        ASSERT_TRUE(mesh_node->IsDeletedInUndo());
        ASSERT_TRUE(cam_node->IsDeletedInUndo());
        // Destroy EngineContext without undoing while RenderServer & ProjectSettings are still alive.
    }

    EXPECT_EQ(ObjectDB::GetInstance(mesh_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(cam_id), nullptr);
}

TEST_F(TestSceneCommand, add_and_add_packed_undo_respect_motion_edit_locks) {
    using namespace gobot;

    for (const bool packed : {false, true}) {
        SCOPED_TRACE(packed);
        root = Object::New<Node3D>();
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        root->AddChild(robot);
        auto* slider = Object::New<Joint3D>();
        slider->SetName("Slider");
        robot->AddChild(slider);
        slider->SetJointType(JointType::Prismatic);
        slider->SetMotionReferencePosition(0.0);
        slider->SetJointPosition(0.0);

        SceneCommandStack stack;
        Node3D* link = nullptr;
        if (!packed) {
            link = Object::New<Link3D>();
            link->SetName("Link");
            ASSERT_TRUE(stack.Execute(std::make_unique<AddChildNodeCommand>(
                    slider->GetInstanceId(), link->GetInstanceId(), true)));
        } else {
            auto* proto = Object::New<Link3D>();
            proto->SetName("Link");
            auto asset = MakeRef<PackedScene>();
            ASSERT_TRUE(asset->Pack(proto));
            Object::Delete(proto);
            ASSERT_TRUE(stack.Execute(std::make_unique<AddPackedSceneChildCommand>(
                    slider->GetInstanceId(), asset, true, true)));
            link = Object::PointerCastTo<Node3D>(slider->GetChild(0));
            ASSERT_NE(link, nullptr);
        }

        const Affine3 assembly_pose = link->GetTransform();
        robot->SetMode(RobotMode::Motion);
        slider->SetJointPosition(2.0);
        ASSERT_TRUE(slider->IsMotionEditLocked());
        stack.MarkClean();

        EXPECT_FALSE(stack.Undo());
        EXPECT_EQ(link->GetParent(), slider);
        EXPECT_FALSE(stack.DidLastOperationMutateScene());
        EXPECT_FALSE(stack.IsDirty());

        robot->SetMode(RobotMode::Assembly);
        EXPECT_TRUE(link->GetTransform().isApprox(assembly_pose, CMP_EPSILON));
        ASSERT_TRUE(stack.Undo());
        EXPECT_EQ(link->GetParent(), nullptr);
        ASSERT_TRUE(stack.Redo());
        EXPECT_EQ(link->GetParent(), slider);

        stack.Clear();
        Object::Delete(root);
        root = nullptr;
    }
}
TEST_F(TestSceneCommand, robot3d_reparent_rejects_posed_subtree_that_would_lock_on_attach) {
    using namespace gobot;

    root = Object::New<Node3D>();
    auto* source = Object::New<Node3D>();
    source->SetName("Source");
    root->AddChild(source);
    auto* arm = Object::New<Node3D>();
    arm->SetName("Arm");
    source->AddChild(arm);
    auto* slider = Object::New<Joint3D>();
    slider->SetName("Slider");
    arm->AddChild(slider);
    auto* link = Object::New<Link3D>();
    link->SetName("Link");
    slider->AddChild(link);
    slider->SetJointType(JointType::Prismatic);
    slider->SetMotionReferencePosition(0.0);
    slider->SetJointPosition(2.0);
    const Affine3 assembly_transform = link->GetTransform();

    auto* robot = Object::New<Robot3D>();
    robot->SetName("Robot");
    root->AddChild(robot);
    auto* target = Object::New<Node3D>();
    target->SetName("Target");
    robot->AddChild(target);
    robot->SetMode(RobotMode::Motion);

    SceneCommandStack stack;
    stack.MarkClean();
    ASSERT_FALSE(stack.Execute(std::make_unique<ReparentNodeCommand>(
            arm->GetInstanceId(), target->GetInstanceId())));
    EXPECT_EQ(arm->GetParent(), source);
    EXPECT_FALSE(slider->IsMotionModeEnabled());
    EXPECT_TRUE(link->GetTransform().isApprox(assembly_transform, CMP_EPSILON));
    EXPECT_FALSE(stack.IsDirty());
    EXPECT_FALSE(stack.DidLastOperationMutateScene());
    EXPECT_FALSE(stack.CanUndo());

    slider->SetJointPosition(0.0);
    ASSERT_TRUE(stack.Execute(std::make_unique<ReparentNodeCommand>(
            arm->GetInstanceId(), target->GetInstanceId())));
    EXPECT_TRUE(slider->IsMotionModeEnabled());
    EXPECT_FALSE(slider->IsMotionEditLocked());
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(arm->GetParent(), source);
    EXPECT_FALSE(slider->IsMotionModeEnabled());
}

TEST_F(TestSceneCommand, robot3d_mode_undo_and_redo_respect_current_joint_ownership) {
    using namespace gobot;

    root = Object::New<Node3D>();
    auto* first = Object::New<Robot3D>();
    first->SetName("First");
    root->AddChild(first);
    auto* second = Object::New<Robot3D>();
    second->SetName("Second");
    root->AddChild(second);
    auto* arm = Object::New<Node3D>();
    arm->SetName("Arm");
    first->AddChild(arm);
    auto* joint = Object::New<Joint3D>();
    joint->SetName("Slider");
    arm->AddChild(joint);
    joint->SetJointType(JointType::Prismatic);
    joint->SetMotionReferencePosition(0.0);
    joint->SetJointPosition(2.0);
    first->SetMode(RobotMode::Motion);

    SceneCommandStack stack;
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            first->GetInstanceId(), "mode", Variant(RobotMode::Assembly))));

    // Reparent arm into a different Robot3D and update its joint reference there.
    SceneCommandStack external;
    ASSERT_TRUE(external.Execute(std::make_unique<ReparentNodeCommand>(
            arm->GetInstanceId(), second->GetInstanceId())));
    joint->SetMotionReferencePosition(7.0);

    // Undoing/redoing First's mode must NOT overwrite the joint now owned by Second.
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(first->GetMode(), RobotMode::Motion);
    EXPECT_EQ(joint->GetMotionReferencePosition(), 7.0);

    joint->SetMotionReferencePosition(9.0);
    ASSERT_TRUE(stack.Redo());
    EXPECT_EQ(first->GetMode(), RobotMode::Assembly);
    EXPECT_EQ(joint->GetMotionReferencePosition(), 9.0);
}

TEST_F(TestSceneCommand, p21a1_six_category_ownership_truth_table_and_unified_binding) {
    using namespace gobot;

    // Build source nested Hand scene: HandRoot -> Palm
    auto hand_scene = MakeRef<PackedScene>();
    {
        auto* hand_root = Object::New<Node3D>();
        hand_root->SetName("Hand");
        auto* palm = Object::New<Node3D>();
        palm->SetName("Palm");
        hand_root->AddChild(palm);
        ASSERT_TRUE(hand_scene->Pack(hand_root));
        Object::Delete(hand_root);
    }

    // Build source Robot scene containing Wrist + source-nested Hand instance.
    auto robot_scene = MakeRef<PackedScene>();
    {
        auto* robot_root = Object::New<Node3D>();
        robot_root->SetName("Robot");
        auto* wrist = Object::New<Node3D>();
        wrist->SetName("Wrist");
        robot_root->AddChild(wrist);

        Node* hand_inst = hand_scene->Instantiate();
        ASSERT_NE(hand_inst, nullptr);
        hand_inst->SetSceneInstance(hand_scene);
        wrist->AddChild(hand_inst);

        ASSERT_TRUE(robot_scene->Pack(robot_root));
        Object::Delete(robot_root);
    }

    // Build source Gripper scene for local nested instance mounting: Gripper -> Finger
    auto gripper_scene = MakeRef<PackedScene>();
    {
        auto* gripper_root = Object::New<Node3D>();
        gripper_root->SetName("Gripper");
        auto* finger = Object::New<Node3D>();
        finger->SetName("Finger");
        gripper_root->AddChild(finger);
        ASSERT_TRUE(gripper_scene->Pack(gripper_root));
        Object::Delete(gripper_root);
    }

    // Assemble World with all 6 node categories.
    root = Object::New<Node3D>();
    root->SetName("World");

    auto* regular_light = Object::New<Node3D>();
    regular_light->SetName("Light");
    root->AddChild(regular_light);

    Node* robot = robot_scene->Instantiate();
    ASSERT_NE(robot, nullptr);
    robot->SetSceneInstance(robot_scene);
    root->AddChild(robot);

    Node* wrist = robot->GetNodeOrNull(NodePath("Wrist"));
    Node* source_hand = robot->GetNodeOrNull(NodePath("Wrist/Hand"));
    Node* source_palm = robot->GetNodeOrNull(NodePath("Wrist/Hand/Palm"));
    ASSERT_NE(wrist, nullptr);
    ASSERT_NE(source_hand, nullptr);
    ASSERT_NE(source_palm, nullptr);

    // Local regular child + descendant attached after binding Robot.
    auto* rgb_camera = Object::New<Camera3D>();
    rgb_camera->SetName("RGBCamera");
    rgb_camera->SetFovy(static_cast<RealType>(55.0));
    auto* lens = Object::New<Node3D>();
    lens->SetName("Lens");
    rgb_camera->AddChild(lens);
    wrist->AddChild(rgb_camera);

    // Local nested scene instance + local child inside that nested instance.
    Node* gripper = gripper_scene->Instantiate();
    ASSERT_NE(gripper, nullptr);
    gripper->SetSceneInstance(gripper_scene);
    Node* finger = gripper->GetNodeOrNull(NodePath("Finger"));
    ASSERT_NE(finger, nullptr);
    auto* tip_sensor = Object::New<Node3D>();
    tip_sensor->SetName("TipSensor");
    finger->AddChild(tip_sensor);
    wrist->AddChild(gripper);

    // Verify all 6 categories with both scene_root = nullptr and scene_root = root.
    for (const Node* scope : {static_cast<const Node*>(nullptr), static_cast<const Node*>(root)}) {
        // 1. Regular node
        EXPECT_FALSE(regular_light->IsInheritedFromSceneInstance());
        EXPECT_EQ(Node::FindOwningSceneInstance(regular_light, scope), nullptr);
        EXPECT_FALSE(Node::IsInheritedSceneInstanceNode(regular_light, scope));
        EXPECT_EQ(Node::FindEnclosingSceneInstance(regular_light, scope), nullptr);
        EXPECT_FALSE(Node::IsLocalChildInsideSceneInstance(regular_light, scope));

        // 2. Top-level instance root
        EXPECT_FALSE(robot->IsInheritedFromSceneInstance());
        EXPECT_EQ(Node::FindOwningSceneInstance(robot, scope), robot);
        EXPECT_FALSE(Node::IsInheritedSceneInstanceNode(robot, scope));
        EXPECT_EQ(Node::FindEnclosingSceneInstance(robot, scope), nullptr);
        EXPECT_FALSE(Node::IsLocalChildInsideSceneInstance(robot, scope));

        // 3. Inherited descendants (including source-nested Hand and Palm)
        EXPECT_TRUE(wrist->IsInheritedFromSceneInstance());
        EXPECT_EQ(Node::FindOwningSceneInstance(wrist, scope), robot);
        EXPECT_TRUE(Node::IsInheritedSceneInstanceNode(wrist, scope));
        EXPECT_EQ(Node::FindEnclosingSceneInstance(wrist, scope), robot);
        EXPECT_FALSE(Node::IsLocalChildInsideSceneInstance(wrist, scope));

        EXPECT_TRUE(source_hand->IsInheritedFromSceneInstance());
        EXPECT_EQ(Node::FindOwningSceneInstance(source_hand, scope), robot);
        EXPECT_TRUE(Node::IsInheritedSceneInstanceNode(source_hand, scope));
        EXPECT_EQ(Node::FindEnclosingSceneInstance(source_hand, scope), robot);
        EXPECT_FALSE(Node::IsLocalChildInsideSceneInstance(source_hand, scope));

        EXPECT_TRUE(source_palm->IsInheritedFromSceneInstance());
        EXPECT_EQ(Node::FindOwningSceneInstance(source_palm, scope), robot);
        EXPECT_TRUE(Node::IsInheritedSceneInstanceNode(source_palm, scope));
        EXPECT_EQ(Node::FindEnclosingSceneInstance(source_palm, scope), source_hand);
        EXPECT_FALSE(Node::IsLocalChildInsideSceneInstance(source_palm, scope));

        // 4. Local regular child and its descendant
        EXPECT_FALSE(rgb_camera->IsInheritedFromSceneInstance());
        EXPECT_EQ(Node::FindOwningSceneInstance(rgb_camera, scope), nullptr);
        EXPECT_FALSE(Node::IsInheritedSceneInstanceNode(rgb_camera, scope));
        EXPECT_EQ(Node::FindEnclosingSceneInstance(rgb_camera, scope), robot);
        EXPECT_TRUE(Node::IsLocalChildInsideSceneInstance(rgb_camera, scope));
        EXPECT_EQ(Node::FindOutermostSceneInstance(rgb_camera, scope), robot);

        EXPECT_FALSE(lens->IsInheritedFromSceneInstance());
        EXPECT_EQ(Node::FindOwningSceneInstance(lens, scope), nullptr);
        EXPECT_FALSE(Node::IsInheritedSceneInstanceNode(lens, scope));
        EXPECT_EQ(Node::FindEnclosingSceneInstance(lens, scope), robot);
        EXPECT_TRUE(Node::IsLocalChildInsideSceneInstance(lens, scope));

        // 5. Local nested instance root
        EXPECT_FALSE(gripper->IsInheritedFromSceneInstance());
        EXPECT_EQ(Node::FindOwningSceneInstance(gripper, scope), gripper);
        EXPECT_FALSE(Node::IsInheritedSceneInstanceNode(gripper, scope));
        EXPECT_EQ(Node::FindEnclosingSceneInstance(gripper, scope), robot);
        EXPECT_TRUE(Node::IsLocalChildInsideSceneInstance(gripper, scope));
        EXPECT_EQ(Node::FindOutermostSceneInstance(gripper, scope), robot);

        // 6. Inherited descendant of local nested instance
        EXPECT_TRUE(finger->IsInheritedFromSceneInstance());
        EXPECT_EQ(Node::FindOwningSceneInstance(finger, scope), gripper);
        EXPECT_TRUE(Node::IsInheritedSceneInstanceNode(finger, scope));
        EXPECT_EQ(Node::FindEnclosingSceneInstance(finger, scope), gripper);
        EXPECT_FALSE(Node::IsLocalChildInsideSceneInstance(finger, scope));
        EXPECT_EQ(Node::FindOutermostSceneInstance(finger, scope), robot);

        // Local child inside local nested instance
        EXPECT_FALSE(tip_sensor->IsInheritedFromSceneInstance());
        EXPECT_EQ(Node::FindOwningSceneInstance(tip_sensor, scope), nullptr);
        EXPECT_FALSE(Node::IsInheritedSceneInstanceNode(tip_sensor, scope));
        EXPECT_EQ(Node::FindEnclosingSceneInstance(tip_sensor, scope), gripper);
        EXPECT_TRUE(Node::IsLocalChildInsideSceneInstance(tip_sensor, scope));
    }

    // Verify scene_root truncation when scene_root is an inherited descendant.
    EXPECT_EQ(Node::FindOwningSceneInstance(wrist, wrist), nullptr);
    EXPECT_EQ(Node::FindOwningSceneInstance(source_palm, source_hand), nullptr);

    // Verify ResolveOwnedOverrideTarget & SetPropertyOverride boundaries.
    EXPECT_EQ(robot->ResolveOwnedOverrideTarget(NodePath(".")), robot);
    EXPECT_EQ(robot->ResolveOwnedOverrideTarget(NodePath("Wrist")), wrist);
    EXPECT_EQ(robot->ResolveOwnedOverrideTarget(NodePath("Wrist/Hand")), source_hand);
    EXPECT_EQ(robot->ResolveOwnedOverrideTarget(NodePath("Wrist/Hand/Palm")), source_palm);
    EXPECT_EQ(robot->ResolveOwnedOverrideTarget(NodePath("Wrist/RGBCamera")), nullptr);
    EXPECT_EQ(robot->ResolveOwnedOverrideTarget(NodePath("Wrist/RGBCamera/Lens")), nullptr);
    EXPECT_EQ(robot->ResolveOwnedOverrideTarget(NodePath("Wrist/Gripper")), nullptr);
    EXPECT_EQ(robot->ResolveOwnedOverrideTarget(NodePath("Wrist/Gripper/Finger")), nullptr);
    EXPECT_EQ(source_hand->ResolveOwnedOverrideTarget(NodePath("Palm")), nullptr);
    EXPECT_EQ(gripper->ResolveOwnedOverrideTarget(NodePath(".")), gripper);
    EXPECT_EQ(gripper->ResolveOwnedOverrideTarget(NodePath("Finger")), finger);
    EXPECT_EQ(gripper->ResolveOwnedOverrideTarget(NodePath("Finger/TipSensor")), nullptr);

    // Outer Robot cannot author overrides on local children or local nested instances.
    EXPECT_FALSE(robot->SetPropertyOverride(
            NodePath("Wrist/RGBCamera"), "fov_y", Variant(static_cast<RealType>(90.0))));
    EXPECT_NEAR(rgb_camera->GetFovy(), static_cast<RealType>(55.0), CMP_EPSILON);
    EXPECT_FALSE(robot->SetPropertyOverride(
            NodePath("Wrist/Gripper"), "position", Variant(Vector3(1.0, 2.0, 3.0))));
    EXPECT_FALSE(robot->SetPropertyOverride(
            NodePath("Wrist/Gripper/Finger"), "position", Variant(Vector3(1.0, 2.0, 3.0))));
    // Source-nested Hand cannot author overrides directly.
    EXPECT_FALSE(source_hand->SetPropertyOverride(
            NodePath("Palm"), "position", Variant(Vector3(1.0, 0.0, 0.0))));

    // Property editing commands route to the right channel per node category.
    SceneCommandStack stack;
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            rgb_camera->GetInstanceId(), "fov_y", Variant(static_cast<RealType>(62.0)))));
    EXPECT_NEAR(rgb_camera->GetFovy(), static_cast<RealType>(62.0), CMP_EPSILON);
    EXPECT_TRUE(robot->GetPropertyOverrides().empty());

    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            finger->GetInstanceId(), "position", Variant(Vector3(0.0, 0.5, 0.0)))));
    EXPECT_TRUE(robot->GetPropertyOverrides().empty());
    EXPECT_TRUE(gripper->HasPropertyOverride(NodePath("Finger"), "position"));

    // Local children and local nested instance roots can be renamed; inherited nodes cannot.
    ASSERT_TRUE(stack.Execute(std::make_unique<RenameNodeCommand>(
            rgb_camera->GetInstanceId(), "DepthCamera")));
    EXPECT_EQ(rgb_camera->GetName(), "DepthCamera");
    EXPECT_FALSE(stack.Execute(std::make_unique<RenameNodeCommand>(
            wrist->GetInstanceId(), "RenamedWrist")));
    EXPECT_FALSE(stack.Execute(std::make_unique<RenameNodeCommand>(
            finger->GetInstanceId(), "RenamedFinger")));
    ASSERT_TRUE(stack.Execute(std::make_unique<RenameNodeCommand>(
            gripper->GetInstanceId(), "LeftGripper")));
    EXPECT_EQ(gripper->GetName(), "LeftGripper");

    // Unbinding Robot promotes source-nested Hand to an independent instance root and leaves
    // local nested Gripper (and its inherited Finger) intact.
    robot->SetSceneInstance({});
    EXPECT_FALSE(wrist->IsInheritedFromSceneInstance());
    EXPECT_FALSE(source_hand->IsInheritedFromSceneInstance());
    EXPECT_TRUE(source_hand->GetSceneInstance().IsValid());
    EXPECT_TRUE(source_palm->IsInheritedFromSceneInstance());
    EXPECT_EQ(Node::FindOwningSceneInstance(source_palm, root), source_hand);

    EXPECT_FALSE(gripper->IsInheritedFromSceneInstance());
    EXPECT_TRUE(gripper->GetSceneInstance().IsValid());
    EXPECT_TRUE(finger->IsInheritedFromSceneInstance());
    EXPECT_EQ(Node::FindOwningSceneInstance(finger, root), gripper);
    EXPECT_FALSE(tip_sensor->IsInheritedFromSceneInstance());
    EXPECT_EQ(Node::FindEnclosingSceneInstance(tip_sensor, root), gripper);
}

TEST_F(TestSceneCommand, p21a1_dangling_override_never_bleeds_into_same_name_local_child_across_undo_redo) {
    using namespace gobot;

    const auto tmp_dir = std::filesystem::temp_directory_path() / "gobot_p21a1_override_isolation_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(tmp_dir.string()));
    ResourceSaver saver;
    ResourceLoader loader;
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    ResourceSaver::AddResourceFormatSaver(scene_saver);
    ResourceLoader::AddResourceFormatLoader(scene_loader);
    struct SceneFormatCleanup {
        Ref<ResourceFormatSaverScene> saver;
        Ref<ResourceFormatLoaderScene> loader;
        std::filesystem::path dir;
        ~SceneFormatCleanup() {
            ResourceSaver::RemoveResourceFormatSaver(saver);
            ResourceLoader::RemoveResourceFormatLoader(loader);
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } cleanup{scene_saver, scene_loader, tmp_dir};

    const std::string robot_path = "res://p21a1_robot.jscn";
    const std::string world_path = "res://p21a1_world.jscn";

    // 1. Author Robot with Wrist/Camera (fov_y = 60).
    {
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        auto* wrist = Object::New<Node3D>();
        wrist->SetName("Wrist");
        auto* cam = Object::New<Camera3D>();
        cam->SetName("Camera");
        cam->SetFovy(static_cast<RealType>(60.0));
        wrist->AddChild(cam);
        robot->AddChild(wrist);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }

    // 2. Author World instancing Robot and overriding Wrist/Camera.fov_y = 75.
    {
        auto robot_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
        ASSERT_TRUE(robot_asset.IsValid());

        auto* world = Object::New<Node3D>();
        world->SetName("World");
        Node* robot_inst = robot_asset->Instantiate();
        ASSERT_NE(robot_inst, nullptr);
        robot_inst->SetSceneInstance(robot_asset);
        world->AddChild(robot_inst);

        ASSERT_TRUE(robot_inst->SetPropertyOverride(
                NodePath("Wrist/Camera"), "fov_y", Variant(static_cast<RealType>(75.0))));

        auto world_packed = MakeRef<PackedScene>();
        ASSERT_TRUE(world_packed->Pack(world, PackedScene::PackMode::Authoring));
        ASSERT_TRUE(ResourceSaver::Save(world_packed, world_path));
        Object::Delete(world);
    }

    // 3. Remove Camera from source Robot asset and reload World -> override becomes Unresolved.
    {
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        auto* wrist = Object::New<Node3D>();
        wrist->SetName("Wrist");
        auto* spare_cam = Object::New<Camera3D>();
        spare_cam->SetName("SpareCamera");
        spare_cam->SetFovy(static_cast<RealType>(50.0));
        wrist->AddChild(spare_cam);
        robot->AddChild(wrist);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }

    auto world_reloaded = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(world_reloaded.IsValid());
    root = Object::PointerCastTo<Node3D>(world_reloaded->Instantiate());
    ASSERT_NE(root, nullptr);

    Node* robot_inst = root->GetNodeOrNull(NodePath("Robot"));
    Node* wrist = root->GetNodeOrNull(NodePath("Robot/Wrist"));
    ASSERT_NE(robot_inst, nullptr);
    ASSERT_NE(wrist, nullptr);

    PropertyOverride unresolved_record;
    ASSERT_TRUE(robot_inst->TryGetPropertyOverrideRecord(
            NodePath("Wrist/Camera"), "fov_y", &unresolved_record));
    EXPECT_EQ(unresolved_record.status, PropertyOverrideStatus::Unresolved);

    // 4. Attach a brand new local Camera under Wrist with the EXACT same name and fov_y = 45.
    auto* local_cam = Object::New<Camera3D>();
    local_cam->SetName("Camera");
    local_cam->SetFovy(static_cast<RealType>(45.0));
    wrist->AddChild(local_cam);

    ASSERT_EQ(robot_inst->GetNodeOrNull(NodePath("Wrist/Camera")), local_cam);
    EXPECT_EQ(robot_inst->ResolveOwnedOverrideTarget(NodePath("Wrist/Camera")), nullptr);

    // SetPropertyOverride must reject targeting the same-name local child.
    EXPECT_FALSE(robot_inst->SetPropertyOverride(
            NodePath("Wrist/Camera"), "fov_y", Variant(static_cast<RealType>(88.0))));
    EXPECT_NEAR(local_cam->GetFovy(), static_cast<RealType>(45.0), CMP_EPSILON);

    // RebindPropertyOverrideCommand must reject targeting the same-name local child.
    SceneCommandStack stack;
    EXPECT_FALSE(stack.Execute(std::make_unique<RebindPropertyOverrideCommand>(
            robot_inst->GetInstanceId(),
            NodePath("Wrist/Camera"),
            "fov_y",
            NodePath("Wrist/Camera"),
            "fov_y")));
    EXPECT_NEAR(local_cam->GetFovy(), static_cast<RealType>(45.0), CMP_EPSILON);

    // Deleting the dangling warning and UNDOING must NOT bleed saved value 75 onto local_cam!
    ASSERT_TRUE(stack.Execute(std::make_unique<ClearPropertyOverrideCommand>(
            robot_inst->GetInstanceId(), NodePath("Wrist/Camera"), "fov_y")));
    EXPECT_FALSE(robot_inst->HasPropertyOverride(NodePath("Wrist/Camera"), "fov_y"));
    EXPECT_NEAR(local_cam->GetFovy(), static_cast<RealType>(45.0), CMP_EPSILON);

    ASSERT_TRUE(stack.Undo());
    PropertyOverride restored_record;
    ASSERT_TRUE(robot_inst->TryGetPropertyOverrideRecord(
            NodePath("Wrist/Camera"), "fov_y", &restored_record));
    EXPECT_EQ(restored_record.status, PropertyOverrideStatus::Unresolved);
    EXPECT_NEAR(local_cam->GetFovy(), static_cast<RealType>(45.0), CMP_EPSILON);

    ASSERT_TRUE(stack.Redo());
    EXPECT_FALSE(robot_inst->HasPropertyOverride(NodePath("Wrist/Camera"), "fov_y"));
    EXPECT_NEAR(local_cam->GetFovy(), static_cast<RealType>(45.0), CMP_EPSILON);

    ASSERT_TRUE(stack.Undo());
    EXPECT_TRUE(robot_inst->HasPropertyOverride(NodePath("Wrist/Camera"), "fov_y"));
    EXPECT_NEAR(local_cam->GetFovy(), static_cast<RealType>(45.0), CMP_EPSILON);

    // Rebinding to a real inherited SpareCamera still succeeds and leaves local_cam untouched.
    ASSERT_TRUE(stack.Execute(std::make_unique<RebindPropertyOverrideCommand>(
            robot_inst->GetInstanceId(),
            NodePath("Wrist/Camera"),
            "fov_y",
            NodePath("Wrist/SpareCamera"),
            "fov_y")));
    auto* spare_cam = Object::PointerCastTo<Camera3D>(robot_inst->GetNodeOrNull(NodePath("Wrist/SpareCamera")));
    ASSERT_NE(spare_cam, nullptr);
    EXPECT_NEAR(spare_cam->GetFovy(), static_cast<RealType>(75.0), CMP_EPSILON);
    EXPECT_NEAR(local_cam->GetFovy(), static_cast<RealType>(45.0), CMP_EPSILON);

    // Undo rebind must restore the dangling record as Unresolved without touching local_cam.
    ASSERT_TRUE(stack.Undo());
    EXPECT_NEAR(spare_cam->GetFovy(), static_cast<RealType>(50.0), CMP_EPSILON);
    EXPECT_NEAR(local_cam->GetFovy(), static_cast<RealType>(45.0), CMP_EPSILON);
    ASSERT_TRUE(robot_inst->TryGetPropertyOverrideRecord(
            NodePath("Wrist/Camera"), "fov_y", &restored_record));
    EXPECT_EQ(restored_record.status, PropertyOverrideStatus::Unresolved);

    // ClearAllPropertyOverrides must also leave local_cam untouched.
    robot_inst->ClearAllPropertyOverrides();
    EXPECT_TRUE(robot_inst->GetPropertyOverrides().empty());
    EXPECT_NEAR(local_cam->GetFovy(), static_cast<RealType>(45.0), CMP_EPSILON);

    Object::Delete(root);
    root = nullptr;
}

TEST_F(TestSceneCommand, p21a1_local_joint_inside_instance_restores_undo_state_normally) {
    using namespace gobot;

    auto base_scene = MakeRef<PackedScene>();
    {
        auto* mount = Object::New<Node3D>();
        mount->SetName("Mount");
        ASSERT_TRUE(base_scene->Pack(mount));
        Object::Delete(mount);
    }

    root = Object::New<Node3D>();
    root->SetName("World");
    Node* inst = base_scene->Instantiate();
    ASSERT_NE(inst, nullptr);
    inst->SetSceneInstance(base_scene);
    root->AddChild(inst);

    auto* local_joint = Object::New<Joint3D>();
    local_joint->SetName("LocalJoint");
    local_joint->SetJointType(JointType::Revolute);
    local_joint->SetLowerLimit(static_cast<RealType>(-2.0));
    local_joint->SetUpperLimit(static_cast<RealType>(2.0));
    local_joint->SetJointPosition(static_cast<RealType>(1.5));
    inst->AddChild(local_joint);

    ASSERT_TRUE(Node::IsLocalChildInsideSceneInstance(local_joint, root));
    ASSERT_EQ(Node::FindOwningSceneInstance(local_joint, root), nullptr);

    SceneCommandStack stack;
    // Tightening upper_limit clamps joint_position to 0.5; Undo must restore joint_position to 1.5!
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            local_joint->GetInstanceId(), "upper_limit", Variant(static_cast<RealType>(0.5)))));
    EXPECT_NEAR(local_joint->GetUpperLimit(), static_cast<RealType>(0.5), CMP_EPSILON);
    EXPECT_NEAR(local_joint->GetJointPosition(), static_cast<RealType>(0.5), CMP_EPSILON);

    ASSERT_TRUE(stack.Undo());
    EXPECT_NEAR(local_joint->GetUpperLimit(), static_cast<RealType>(2.0), CMP_EPSILON);
    EXPECT_NEAR(local_joint->GetJointPosition(), static_cast<RealType>(1.5), CMP_EPSILON);
}

TEST_F(TestSceneCommand, p21b1_local_child_and_local_nested_instance_commands_round_trip) {
    using namespace gobot;

    auto robot_scene = MakeRef<PackedScene>();
    {
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        auto* wrist_a = Object::New<Node3D>();
        wrist_a->SetName("WristA");
        auto* wrist_b = Object::New<Node3D>();
        wrist_b->SetName("WristB");
        robot->AddChild(wrist_a);
        robot->AddChild(wrist_b);
        ASSERT_TRUE(robot_scene->Pack(robot));
        Object::Delete(robot);
    }

    auto gripper_scene = MakeRef<PackedScene>();
    {
        auto* gripper = Object::New<Node3D>();
        gripper->SetName("Gripper");
        auto* finger = Object::New<Joint3D>();
        finger->SetName("Finger");
        finger->SetDriveStiffness(static_cast<RealType>(100.0));
        gripper->AddChild(finger);
        ASSERT_TRUE(gripper_scene->Pack(gripper));
        Object::Delete(gripper);
    }

    root = Object::New<Node3D>();
    root->SetName("World");
    Node* robot_inst = robot_scene->Instantiate();
    ASSERT_NE(robot_inst, nullptr);
    robot_inst->SetSceneInstance(robot_scene);
    root->AddChild(robot_inst);

    Node* wrist_a = robot_inst->GetNodeOrNull(NodePath("WristA"));
    Node* wrist_b = robot_inst->GetNodeOrNull(NodePath("WristB"));
    ASSERT_NE(wrist_a, nullptr);
    ASSERT_NE(wrist_b, nullptr);

    SceneCommandStack stack;

    // 1. Add a local Camera3D under inherited WristA, edit its property directly (no Robot override), rename, reparent, delete+undo.
    auto* cam = Object::New<Camera3D>();
    cam->SetName("RGBCamera");
    const ObjectID cam_id = cam->GetInstanceId();
    ASSERT_TRUE(stack.Execute(std::make_unique<AddChildNodeCommand>(wrist_a->GetInstanceId(), cam_id, true)));
    EXPECT_TRUE(Node::IsLocalChildInsideSceneInstance(cam, root));
    EXPECT_EQ(Node::FindOwningSceneInstance(cam, root), nullptr);

    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            cam_id, "fov_y", Variant(static_cast<RealType>(72.0)))));
    EXPECT_TRUE(robot_inst->GetPropertyOverrides().empty());
    EXPECT_NEAR(cam->GetFovy(), static_cast<RealType>(72.0), CMP_EPSILON);

    ASSERT_TRUE(stack.Execute(std::make_unique<RenameNodeCommand>(cam_id, "WristCam")));
    EXPECT_EQ(cam->GetName(), "WristCam");

    // Reparent inside -> inside (WristA -> WristB), inside -> outside (World), outside -> inside (WristA).
    ASSERT_TRUE(stack.Execute(std::make_unique<ReparentNodeCommand>(cam_id, wrist_b->GetInstanceId())));
    EXPECT_EQ(cam->GetParent(), wrist_b);
    ASSERT_TRUE(stack.Execute(std::make_unique<ReparentNodeCommand>(cam_id, root->GetInstanceId())));
    EXPECT_EQ(cam->GetParent(), root);
    EXPECT_FALSE(Node::IsLocalChildInsideSceneInstance(cam, root));
    ASSERT_TRUE(stack.Execute(std::make_unique<ReparentNodeCommand>(cam_id, wrist_a->GetInstanceId())));
    EXPECT_EQ(cam->GetParent(), wrist_a);
    EXPECT_TRUE(Node::IsLocalChildInsideSceneInstance(cam, root));

    // Delete local camera (delete=true), undo delete preserves ObjectID, then undo back to WristB and redo!
    ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(wrist_a->GetInstanceId(), cam_id, true)));
    EXPECT_TRUE(cam->IsDeletedInUndo());
    ASSERT_TRUE(stack.Undo());
    EXPECT_FALSE(cam->IsDeletedInUndo());
    EXPECT_EQ(cam->GetInstanceId(), cam_id);
    EXPECT_EQ(cam->GetParent(), wrist_a);

    // 2. Add a local nested scene instance (Gripper) under WristA.
    auto add_gripper = std::make_unique<AddPackedSceneChildCommand>(
            wrist_a->GetInstanceId(), gripper_scene, true, true);
    AddPackedSceneChildCommand* add_gripper_ptr = add_gripper.get();
    ASSERT_TRUE(stack.Execute(std::move(add_gripper)));
    Node* gripper = Object::PointerCastTo<Node>(ObjectDB::GetInstance(add_gripper_ptr->GetChildId()));
    ASSERT_NE(gripper, nullptr);
    Node* finger = gripper->GetNodeOrNull(NodePath("Finger"));
    ASSERT_NE(finger, nullptr);

    EXPECT_TRUE(Node::IsLocalChildInsideSceneInstance(gripper, root));
    EXPECT_EQ(Node::FindOwningSceneInstance(gripper, root), gripper);
    EXPECT_TRUE(Node::IsInheritedSceneInstanceNode(finger, root));
    EXPECT_EQ(Node::FindOwningSceneInstance(finger, root), gripper);

    // Local nested instance root CAN be renamed; its inherited Finger CANNOT be renamed/removed/reparented.
    ASSERT_TRUE(stack.Execute(std::make_unique<RenameNodeCommand>(gripper->GetInstanceId(), "LeftGripper")));
    EXPECT_EQ(gripper->GetName(), "LeftGripper");
    EXPECT_FALSE(stack.Execute(std::make_unique<RenameNodeCommand>(finger->GetInstanceId(), "BadFinger")));
    EXPECT_FALSE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(gripper->GetInstanceId(), finger->GetInstanceId(), true)));
    EXPECT_FALSE(stack.Execute(std::make_unique<ReparentNodeCommand>(finger->GetInstanceId(), root->GetInstanceId())));

    // Editing Finger writes an override to LeftGripper, NOT Robot!
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            finger->GetInstanceId(), "drive_stiffness", Variant(static_cast<RealType>(185.0)))));
    EXPECT_TRUE(robot_inst->GetPropertyOverrides().empty());
    EXPECT_TRUE(gripper->HasPropertyOverride(NodePath("Finger"), "drive_stiffness"));

    // Pack(Authoring) -> Instantiate round-trips both local camera and local nested gripper with its override.
    auto world_packed = MakeRef<PackedScene>();
    ASSERT_TRUE(world_packed->Pack(root, PackedScene::PackMode::Authoring));
    Node* reloaded = world_packed->Instantiate();
    ASSERT_NE(reloaded, nullptr);
    auto* reloaded_cam = Object::PointerCastTo<Camera3D>(reloaded->GetNodeOrNull(NodePath("Robot/WristA/WristCam")));
    auto* reloaded_finger = Object::PointerCastTo<Joint3D>(
            reloaded->GetNodeOrNull(NodePath("Robot/WristA/LeftGripper/Finger")));
    ASSERT_NE(reloaded_cam, nullptr);
    ASSERT_NE(reloaded_finger, nullptr);
    EXPECT_NEAR(reloaded_cam->GetFovy(), static_cast<RealType>(72.0), CMP_EPSILON);
    EXPECT_NEAR(reloaded_finger->GetDriveStiffness(), static_cast<RealType>(185.0), CMP_EPSILON);
    Object::Delete(reloaded);
}

TEST_F(TestSceneCommand, p21b1_delete_and_reattach_unresolved_attachment_atomic_callbacks_object_id_and_motion_lock) {
    using namespace gobot;

    auto robot_scene = MakeRef<PackedScene>();
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* base_link = Object::New<Link3D>();
        base_link->SetName("BaseLink");
        auto* slider = Object::New<Joint3D>();
        slider->SetName("Slider");
        slider->SetJointType(JointType::Prismatic);
        slider->SetAxis(Vector3(1.0, 0.0, 0.0));
        auto* wrist = Object::New<Link3D>();
        wrist->SetName("Wrist");
        auto* existing_cam = Object::New<Camera3D>();
        existing_cam->SetName("RGBCam");
        wrist->AddChild(existing_cam);
        slider->AddChild(wrist);
        robot->AddChild(base_link);
        robot->AddChild(slider);
        ASSERT_TRUE(robot_scene->Pack(robot));
        Object::Delete(robot);
    }

    auto probe_slice = MakeRef<PackedScene>();
    probe_slice->GetState()->AddNode(SceneState::NodeData{
            .type = "P21bCommandProbeNode",
            .name = "RGBCam",
            .parent = -1,
            .properties = {{"semantic_label", Variant(std::string("saved_probe"))}}});

    root = Object::New<Node3D>();
    root->SetName("World");
    auto* robot_inst = Object::PointerCastTo<Robot3D>(robot_scene->Instantiate());
    ASSERT_NE(robot_inst, nullptr);
    robot_inst->SetSceneInstance(robot_scene);
    root->AddChild(robot_inst);

    // Add two unresolved attachments on robot_inst.
    UnresolvedInstanceAttachment missing_att;
    missing_att.parent_subpath = NodePath("OldWrist");
    missing_att.node_name = "RGBCam";
    missing_att.node_type = "P21bCommandProbeNode";
    missing_att.reason = UnresolvedAttachmentReason::MissingParent;
    missing_att.subtree = probe_slice;
    const std::uint64_t id_1 = robot_inst->AddUnresolvedInstanceAttachment(missing_att);

    UnresolvedInstanceAttachment second_att = missing_att;
    second_att.node_name = "AuxProbe";
    const std::uint64_t id_2 = robot_inst->AddUnresolvedInstanceAttachment(second_att);
    ASSERT_EQ(robot_inst->GetUnresolvedInstanceAttachments().size(), 2u);

    SceneCommandStack stack;

    // 1. DeleteUnresolvedAttachmentCommand + Undo preserves exact index and id.
    ASSERT_TRUE(stack.Execute(std::make_unique<DeleteUnresolvedAttachmentCommand>(robot_inst->GetInstanceId(), id_1)));
    ASSERT_EQ(robot_inst->GetUnresolvedInstanceAttachments().size(), 1u);
    EXPECT_EQ(robot_inst->GetUnresolvedInstanceAttachments()[0].id, id_2);
    ASSERT_TRUE(stack.Undo());
    ASSERT_EQ(robot_inst->GetUnresolvedInstanceAttachments().size(), 2u);
    EXPECT_EQ(robot_inst->GetUnresolvedInstanceAttachments()[0].id, id_1);
    EXPECT_EQ(robot_inst->GetUnresolvedInstanceAttachments()[1].id, id_2);

    // 2. Raw string path validation rejects empty segments ("Slider//Wrist"), leading slash, and ".." BEFORE instantiating.
    P21bCommandProbeNode::s_instantiated_count = 0;
    EXPECT_FALSE(stack.Execute(std::make_unique<ReattachUnresolvedAttachmentCommand>(
            robot_inst->GetInstanceId(), id_1, std::string("Slider//Wrist"))));
    EXPECT_FALSE(stack.Execute(std::make_unique<ReattachUnresolvedAttachmentCommand>(
            robot_inst->GetInstanceId(), id_1, std::string("/Slider/Wrist"))));
    EXPECT_FALSE(stack.Execute(std::make_unique<ReattachUnresolvedAttachmentCommand>(
            robot_inst->GetInstanceId(), id_1, std::string("Slider/../BaseLink"))));
    EXPECT_EQ(P21bCommandProbeNode::s_instantiated_count, 0);

    // 3. NameConflict under Slider/Wrist (already has "RGBCam") strictly rejected by default with 0 callbacks.
    EXPECT_FALSE(stack.Execute(std::make_unique<ReattachUnresolvedAttachmentCommand>(
            robot_inst->GetInstanceId(), id_1, std::string("Slider/Wrist"))));
    EXPECT_EQ(P21bCommandProbeNode::s_instantiated_count, 0);
    EXPECT_EQ(robot_inst->GetUnresolvedInstanceAttachments().size(), 2u);

    // 4. Motion-locked Joint3D rejects BOTH Reattach and AddPackedSceneChild atomically with ZERO OnSceneInstantiated() callbacks!
    auto* slider = Object::PointerCastTo<Joint3D>(robot_inst->GetNodeOrNull(NodePath("Slider")));
    ASSERT_NE(slider, nullptr);
    robot_inst->SetMode(RobotMode::Motion);
    slider->SetJointPosition(static_cast<RealType>(1.5));
    ASSERT_TRUE(slider->IsMotionEditLocked());
    stack.MarkClean();

    P21bCommandProbeNode::s_instantiated_count = 0;
    EXPECT_FALSE(stack.Execute(std::make_unique<ReattachUnresolvedAttachmentCommand>(
            robot_inst->GetInstanceId(), id_1, std::string("Slider/Wrist"), std::string("RGBCam2"))));
    EXPECT_EQ(P21bCommandProbeNode::s_instantiated_count, 0);
    EXPECT_EQ(robot_inst->GetUnresolvedInstanceAttachments().size(), 2u);
    EXPECT_FALSE(stack.IsDirty());

    EXPECT_FALSE(stack.Execute(std::make_unique<AddPackedSceneChildCommand>(
            slider->GetInstanceId(), probe_slice, true, false)));
    EXPECT_EQ(P21bCommandProbeNode::s_instantiated_count, 0);
    EXPECT_FALSE(stack.IsDirty());

    // 5. Switch back to Assembly: explicit target_name "RGBCam2" resolves NameConflict cleanly!
    robot_inst->SetMode(RobotMode::Assembly);
    P21bCommandProbeNode::s_instantiated_count = 0;
    P21bCommandProbeNode::s_last_parent_name.clear();
    auto reattach_cmd = std::make_unique<ReattachUnresolvedAttachmentCommand>(
            robot_inst->GetInstanceId(), id_1, std::string("Slider/Wrist"), std::string("RGBCam2"));
    ReattachUnresolvedAttachmentCommand* reattach_ptr = reattach_cmd.get();
    ASSERT_TRUE(stack.Execute(std::move(reattach_cmd)));
    EXPECT_EQ(P21bCommandProbeNode::s_instantiated_count, 1);
    EXPECT_EQ(P21bCommandProbeNode::s_last_parent_name, "Wrist");
    ASSERT_EQ(robot_inst->GetUnresolvedInstanceAttachments().size(), 1u);

    const ObjectID reattached_id = reattach_ptr->GetReattachedNodeId();
    auto* reattached = Object::PointerCastTo<P21bCommandProbeNode>(ObjectDB::GetInstance(reattached_id));
    ASSERT_NE(reattached, nullptr);
    EXPECT_EQ(reattached->GetName(), "RGBCam2");
    EXPECT_EQ(reattached->GetSemanticLabel(), "saved_probe");
    EXPECT_TRUE(Node::IsLocalChildInsideSceneInstance(reattached, root));

    // Edit property -> Undo property -> Undo Reattach (tombstoned & attachment restored) ->
    // Redo Reattach (SAME ObjectID, NO duplicate OnSceneInstantiated!) -> Redo property!
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            reattached_id, "semantic_label", Variant(std::string("edited_after_reattach")))));
    EXPECT_EQ(reattached->GetSemanticLabel(), "edited_after_reattach");

    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(reattached->GetSemanticLabel(), "saved_probe");

    ASSERT_TRUE(stack.Undo());
    EXPECT_TRUE(reattached->IsDeletedInUndo());
    EXPECT_EQ(reattached->GetParent(), nullptr);
    ASSERT_EQ(robot_inst->GetUnresolvedInstanceAttachments().size(), 2u);
    EXPECT_EQ(robot_inst->GetUnresolvedInstanceAttachments()[0].id, id_1);

    ASSERT_TRUE(stack.Redo());
    EXPECT_FALSE(reattached->IsDeletedInUndo());
    EXPECT_EQ(reattached->GetInstanceId(), reattached_id);
    EXPECT_EQ(reattached->GetParent(), robot_inst->GetNodeOrNull(NodePath("Slider/Wrist")));
    EXPECT_EQ(P21bCommandProbeNode::s_instantiated_count, 1); // No duplicate callback on Redo!
    EXPECT_EQ(robot_inst->GetUnresolvedInstanceAttachments().size(), 1u);

    ASSERT_TRUE(stack.Redo());
    EXPECT_EQ(reattached->GetSemanticLabel(), "edited_after_reattach");

    // Undo back to tombstoned state and Clear() stack: tombstoned node must be freed with zero leak.
    ASSERT_TRUE(stack.Undo());
    ASSERT_TRUE(stack.Undo());
    ASSERT_TRUE(reattached->IsDeletedInUndo());
    stack.Clear();
    EXPECT_EQ(ObjectDB::GetInstance(reattached_id), nullptr);
}

TEST_F(TestSceneCommand, p21b1_rename_resource_file_updates_unresolved_attachment_subtree_references) {
    using namespace gobot;

    const std::filesystem::path temp_dir =
            std::filesystem::temp_directory_path() / "gobot_p21b1_rename_unresolved_test";
    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);
    std::filesystem::create_directories(temp_dir, ec);
    ASSERT_FALSE(ec);

    struct CleanupDir {
        std::filesystem::path dir;
        ~CleanupDir() {
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } cleanup_dir{temp_dir};

    ProjectSettings project_settings(false);
    ASSERT_TRUE(project_settings.SetProjectPath(temp_dir.string()));
    ProjectSettings::Scope project_scope(&project_settings);
    ResourceSaver saver;
    ResourceLoader loader;
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    ResourceSaver::AddResourceFormatSaver(scene_saver);
    ResourceLoader::AddResourceFormatLoader(scene_loader);
    struct IoCleanup {
        Ref<ResourceFormatSaverScene> saver;
        Ref<ResourceFormatLoaderScene> loader;
        ~IoCleanup() {
            ResourceSaver::RemoveResourceFormatSaver(saver);
            ResourceLoader::RemoveResourceFormatLoader(loader);
        }
    } io_cleanup{scene_saver, scene_loader};

    const std::string gripper_old = "res://gripper_old.jscn";
    const std::string gripper_new = "res://gripper_new.jscn";
    {
        auto* g = Object::New<Node3D>();
        g->SetName("Gripper");
        auto packed_g = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_g->Pack(g));
        ASSERT_TRUE(ResourceSaver::Save(packed_g, gripper_old));
        Object::Delete(g);
    }

    auto loaded_gripper = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(gripper_old, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(loaded_gripper.IsValid());
    loaded_gripper->SetPathWithoutCache(gripper_old);
    ASSERT_EQ(loaded_gripper->GetPath(), gripper_old);

    auto host_scene = MakeRef<PackedScene>();
    host_scene->GetState()->AddNode(SceneState::NodeData{.type = "Node3D", .name = "Robot", .parent = -1});

    root = Object::New<Node3D>();
    root->SetName("World");
    Node* robot = host_scene->Instantiate();
    ASSERT_NE(robot, nullptr);
    robot->SetSceneInstance(host_scene);
    root->AddChild(robot);

    auto unresolved_slice = MakeRef<PackedScene>();
    unresolved_slice->GetState()->AddNode(SceneState::NodeData{
            .type = "Node3D",
            .name = "LocalGripper",
            .parent = -1,
            .instance = loaded_gripper});
    UnresolvedInstanceAttachment att;
    att.parent_subpath = NodePath("MissingWrist");
    att.node_name = "LocalGripper";
    att.node_type = "Node3D";
    att.reason = UnresolvedAttachmentReason::MissingParent;
    att.subtree = unresolved_slice;
    robot->AddUnresolvedInstanceAttachment(std::move(att));

    SceneCommandStack stack;
    ASSERT_TRUE(stack.Execute(std::make_unique<RenameResourceFileCommand>(
            gripper_old, gripper_new, root->GetInstanceId())));
    EXPECT_EQ(loaded_gripper->GetPath(), gripper_new);

    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(loaded_gripper->GetPath(), gripper_old);
}

TEST_F(TestSceneCommand, p21b4_command_node_result_survives_zero_history_limit_destruction) {
    using namespace gobot;

    struct TrackedAddPacked final : AddPackedSceneChildCommand {
        using AddPackedSceneChildCommand::AddPackedSceneChildCommand;
        bool* destroyed_flag{nullptr};
        ~TrackedAddPacked() override {
            if (destroyed_flag != nullptr) {
                *destroyed_flag = true;
            }
        }
    };
    struct TrackedReattach final : ReattachUnresolvedAttachmentCommand {
        using ReattachUnresolvedAttachmentCommand::ReattachUnresolvedAttachmentCommand;
        bool* destroyed_flag{nullptr};
        ~TrackedReattach() override {
            if (destroyed_flag != nullptr) {
                *destroyed_flag = true;
            }
        }
    };

    root = Object::New<Node3D>();
    root->SetName("World");

    auto scene = MakeRef<PackedScene>();
    scene->GetState()->AddNode(SceneState::NodeData{.type = "Node3D", .name = "Robot", .parent = -1});

    SceneCommandStack stack;
    stack.SetMaxHistorySize(0);

    bool add_destroyed = false;
    auto add_result = std::make_shared<SceneCommandNodeResult>();
    auto add_cmd = std::make_unique<TrackedAddPacked>(
            root->GetInstanceId(), scene, true, true, add_result);
    add_cmd->destroyed_flag = &add_destroyed;
    ASSERT_TRUE(stack.Execute(std::move(add_cmd)));
    ASSERT_TRUE(add_destroyed);
    ASSERT_TRUE(add_result->node_id.IsValid());
    Node* robot = Object::PointerCastTo<Node>(ObjectDB::GetInstance(add_result->node_id));
    ASSERT_NE(robot, nullptr);
    EXPECT_EQ(robot->GetParent(), root);

    auto att_slice = MakeRef<PackedScene>();
    att_slice->GetState()->AddNode(SceneState::NodeData{.type = "Node3D", .name = "LocalSensor", .parent = -1});
    UnresolvedInstanceAttachment att;
    att.parent_subpath = NodePath("OldMount");
    att.node_name = "LocalSensor";
    att.node_type = "Node3D";
    att.reason = UnresolvedAttachmentReason::MissingParent;
    att.subtree = att_slice;
    const std::uint64_t att_id = robot->AddUnresolvedInstanceAttachment(std::move(att));

    bool reattach_destroyed = false;
    auto reattach_result = std::make_shared<SceneCommandNodeResult>();
    auto reattach_cmd = std::make_unique<TrackedReattach>(
            robot->GetInstanceId(), att_id, std::string("."), std::string(), reattach_result);
    reattach_cmd->destroyed_flag = &reattach_destroyed;
    ASSERT_TRUE(stack.Execute(std::move(reattach_cmd)));
    ASSERT_TRUE(reattach_destroyed);
    ASSERT_TRUE(reattach_result->node_id.IsValid());
    Node* sensor = Object::PointerCastTo<Node>(ObjectDB::GetInstance(reattach_result->node_id));
    ASSERT_NE(sensor, nullptr);
    EXPECT_EQ(sensor->GetParent(), robot);
    EXPECT_EQ(sensor->GetName(), "LocalSensor");
}

TEST_F(TestSceneCommand, p22_flatten_scene_instance_preserves_local_instances_and_round_trips_undo_redo) {
    using namespace gobot;

    const auto tmp_dir = std::filesystem::temp_directory_path() / "gobot_p22_flatten_cmd_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(tmp_dir.string()));
    ResourceSaver saver;
    ResourceLoader loader;
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    ResourceSaver::AddResourceFormatSaver(scene_saver);
    ResourceLoader::AddResourceFormatLoader(scene_loader);
    struct SceneFormatCleanup {
        Ref<ResourceFormatSaverScene> saver;
        Ref<ResourceFormatLoaderScene> loader;
        std::filesystem::path dir;
        ~SceneFormatCleanup() {
            ResourceSaver::RemoveResourceFormatSaver(saver);
            ResourceLoader::RemoveResourceFormatLoader(loader);
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } cleanup{scene_saver, scene_loader, tmp_dir};

    const std::string hand_path = "res://p22_cmd_hand.jscn";
    const std::string robot_path = "res://p22_cmd_robot.jscn";
    const std::string gripper_path = "res://p22_cmd_gripper.jscn";
    const std::string world_path = "res://p22_cmd_world.jscn";

    // Build Hand -> Finger
    {
        auto* hand = Object::New<Node3D>();
        hand->SetName("Hand");
        auto* finger = Object::New<Node3D>();
        finger->SetName("Finger");
        hand->AddChild(finger);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(hand));
        ASSERT_TRUE(ResourceSaver::Save(packed, hand_path));
        Object::Delete(hand);
    }

    // Build Robot3D (Motion mode) -> Base -> Knee (Revolute) -> Wrist -> Hand[inst] & SiblingLink
    {
        Ref<PackedScene> hand_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(hand_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(hand_asset.IsValid());

        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* base = Object::New<Link3D>();
        base->SetName("Base");
        auto* knee = Object::New<Joint3D>();
        knee->SetName("Knee");
        knee->SetJointType(JointType::Revolute);
        knee->SetAxis(Vector3(0.0, 0.0, 1.0));
        knee->SetLowerLimit(static_cast<RealType>(-1.5));
        knee->SetUpperLimit(static_cast<RealType>(1.5));
        knee->SetDriveStiffness(static_cast<RealType>(100.0));
        knee->SetParentLink("Base");
        knee->SetChildLink("Wrist");

        auto* wrist = Object::New<Link3D>();
        wrist->SetName("Wrist");
        wrist->SetPosition(Vector3(0.4, 0.0, 0.0));
        Node* hand_inst = hand_asset->Instantiate();
        ASSERT_NE(hand_inst, nullptr);
        hand_inst->SetSceneInstance(hand_asset);
        wrist->AddChild(hand_inst);

        auto* extra_link = Object::New<Node3D>();
        extra_link->SetName("ExtraLink");
        wrist->AddChild(extra_link);

        auto* stale_mount = Object::New<Node3D>();
        stale_mount->SetName("StaleMount");
        wrist->AddChild(stale_mount);

        knee->AddChild(wrist);
        base->AddChild(knee);
        robot->AddChild(base);
        robot->SetMode(RobotMode::Motion);
        knee->SetJointPosition(static_cast<RealType>(0.35));

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }

    // Build Gripper -> GripFinger
    {
        auto* gripper = Object::New<Node3D>();
        gripper->SetName("Gripper");
        auto* grip_finger = Object::New<Camera3D>();
        grip_finger->SetName("GripFinger");
        grip_finger->SetFovy(static_cast<RealType>(48.0));
        gripper->AddChild(grip_finger);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(gripper));
        ASSERT_TRUE(ResourceSaver::Save(packed, gripper_path));
        Object::Delete(gripper);
    }

    // Author World -> Robot[inst] with stale override + stale attachment + local RGBCam->Lens + local Gripper[inst].
    {
        Ref<PackedScene> robot_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        Ref<PackedScene> gripper_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(gripper_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(robot_asset.IsValid() && gripper_asset.IsValid());

        auto* world = Object::New<Node3D>();
        world->SetName("World");
        Node* robot_inst = robot_asset->Instantiate();
        ASSERT_NE(robot_inst, nullptr);
        robot_inst->SetSceneInstance(robot_asset);
        world->AddChild(robot_inst);

        ASSERT_TRUE(robot_inst->SetPropertyOverride(
                NodePath("Base/Knee/Wrist/StaleMount"), "position", Variant(Vector3(1.0, 2.0, 3.0))));

        Node* wrist = robot_inst->GetNodeOrNull(NodePath("Base/Knee/Wrist"));
        Node* stale = robot_inst->GetNodeOrNull(NodePath("Base/Knee/Wrist/StaleMount"));
        ASSERT_NE(wrist, nullptr);
        ASSERT_NE(stale, nullptr);

        auto* rgb = Object::New<Camera3D>();
        rgb->SetName("RGBCam");
        auto* lens = Object::New<Node3D>();
        lens->SetName("Lens");
        rgb->AddChild(lens);
        wrist->AddChild(rgb);

        Node* gripper_inst = gripper_asset->Instantiate();
        ASSERT_NE(gripper_inst, nullptr);
        gripper_inst->SetSceneInstance(gripper_asset);
        wrist->AddChild(gripper_inst);
        ASSERT_TRUE(gripper_inst->SetPropertyOverride(
                NodePath("GripFinger"), "fov_y", Variant(static_cast<RealType>(70.0))));

        auto* orphaned = Object::New<Node3D>();
        orphaned->SetName("OrphanedSensor");
        stale->AddChild(orphaned);

        auto packed_world = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_world->Pack(world, PackedScene::PackMode::Authoring));
        ASSERT_TRUE(ResourceSaver::Save(packed_world, world_path));
        Object::Delete(world);
    }

    // Remove StaleMount from Robot source and add a rejected override in World JSON.
    {
        Ref<PackedScene> hand_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(hand_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* base = Object::New<Link3D>();
        base->SetName("Base");
        auto* knee = Object::New<Joint3D>();
        knee->SetName("Knee");
        knee->SetJointType(JointType::Revolute);
        knee->SetAxis(Vector3(0.0, 0.0, 1.0));
        knee->SetLowerLimit(static_cast<RealType>(-1.5));
        knee->SetUpperLimit(static_cast<RealType>(1.5));
        knee->SetDriveStiffness(static_cast<RealType>(100.0));
        knee->SetParentLink("Base");
        knee->SetChildLink("Wrist");

        auto* wrist = Object::New<Link3D>();
        wrist->SetName("Wrist");
        wrist->SetPosition(Vector3(0.4, 0.0, 0.0));
        Node* hand_inst = hand_asset->Instantiate();
        hand_inst->SetSceneInstance(hand_asset);
        wrist->AddChild(hand_inst);

        auto* extra_link = Object::New<Node3D>();
        extra_link->SetName("ExtraLink");
        wrist->AddChild(extra_link);

        knee->AddChild(wrist);
        base->AddChild(knee);
        robot->AddChild(base);
        robot->SetMode(RobotMode::Motion);
        knee->SetJointPosition(static_cast<RealType>(0.35));

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }
    {
        const std::string world_disk = settings.GlobalizePath(world_path);
        std::ifstream in(world_disk);
        Json doc = Json::parse(in);
        for (auto& node_json : doc["__NODES__"]) {
            if (node_json["name"] == "Robot") {
                node_json["overrides"]["Base/Knee"]["joint_type"] = "bogus_enum_value";
            }
        }
        std::ofstream out(world_disk, std::ios::trunc);
        out << doc.dump(4);
    }

    Ref<PackedScene> reloaded_world = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(reloaded_world.IsValid());
    root = Object::PointerCastTo<Node3D>(reloaded_world->Instantiate());
    ASSERT_NE(root, nullptr);

    auto* robot = Object::PointerCastTo<Robot3D>(root->GetNodeOrNull(NodePath("Robot")));
    auto* knee = Object::PointerCastTo<Joint3D>(root->GetNodeOrNull(NodePath("Robot/Base/Knee")));
    auto* wrist = Object::PointerCastTo<Link3D>(root->GetNodeOrNull(NodePath("Robot/Base/Knee/Wrist")));
    Node* hand = root->GetNodeOrNull(NodePath("Robot/Base/Knee/Wrist/Hand"));
    Node* finger = root->GetNodeOrNull(NodePath("Robot/Base/Knee/Wrist/Hand/Finger"));
    Node* rgb = root->GetNodeOrNull(NodePath("Robot/Base/Knee/Wrist/RGBCam"));
    Node* lens = root->GetNodeOrNull(NodePath("Robot/Base/Knee/Wrist/RGBCam/Lens"));
    Node* gripper = root->GetNodeOrNull(NodePath("Robot/Base/Knee/Wrist/Gripper"));
    auto* grip_finger = Object::PointerCastTo<Camera3D>(root->GetNodeOrNull(NodePath("Robot/Base/Knee/Wrist/Gripper/GripFinger")));
    ASSERT_NE(robot, nullptr);
    ASSERT_NE(knee, nullptr);
    ASSERT_NE(wrist, nullptr);
    ASSERT_NE(hand, nullptr);
    ASSERT_NE(finger, nullptr);
    ASSERT_NE(rgb, nullptr);
    ASSERT_NE(lens, nullptr);
    ASSERT_NE(gripper, nullptr);
    ASSERT_NE(grip_finger, nullptr);

    const ObjectID robot_id = robot->GetInstanceId();
    const ObjectID knee_id = knee->GetInstanceId();
    const ObjectID hand_id = hand->GetInstanceId();
    const ObjectID finger_id = finger->GetInstanceId();
    const ObjectID gripper_id = gripper->GetInstanceId();
    const Vector3 wrist_motion_pos = wrist->GetPosition();
    ASSERT_EQ(robot->GetUnresolvedInstanceAttachments().size(), 1u);
    const std::uint64_t original_att_id = robot->GetUnresolvedInstanceAttachments()[0].id;

    // Permission checks.
    EXPECT_TRUE(Node::CanFlattenSceneInstance(robot, root));
    EXPECT_TRUE(Node::CanFlattenSceneInstance(gripper, root));
    std::string inherited_reason;
    EXPECT_FALSE(Node::CanFlattenSceneInstance(hand, root, &inherited_reason));
    EXPECT_FALSE(inherited_reason.empty());
    EXPECT_FALSE(Node::CanFlattenSceneInstance(rgb, root));
    EXPECT_FALSE(Node::CanFlattenSceneInstance(root, root));

    // Preview checks.
    const FlattenSceneInstancePreview preview = Node::InspectFlattenSceneInstance(robot);
    EXPECT_EQ(preview.flattened_nested_instance_count, 1u);
    EXPECT_EQ(preview.preserved_local_child_count, 2u);    // RGBCam + Gripper
    EXPECT_EQ(preview.preserved_local_instance_count, 1u); // Gripper
    EXPECT_EQ(preview.discarded_unresolved_overrides, 1u);
    EXPECT_EQ(preview.discarded_rejected_overrides, 1u);
    EXPECT_EQ(preview.discarded_unresolved_attachments, 1u);
    EXPECT_TRUE(preview.HasDiscardedWarnings());

    SceneCommandStack stack;

    // Inherited nested instance cannot be flattened directly.
    EXPECT_FALSE(stack.Execute(std::make_unique<FlattenSceneInstanceCommand>(hand_id)));

    // 1. Pre-flatten override command.
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            knee_id, "drive_stiffness", Variant(static_cast<RealType>(88.0)))));
    EXPECT_TRUE(robot->HasPropertyOverride(NodePath("Base/Knee"), "drive_stiffness"));
    EXPECT_NEAR(knee->GetDriveStiffness(), static_cast<RealType>(88.0), CMP_EPSILON);

    // 2. Flatten Robot in-place.
    ASSERT_TRUE(stack.Execute(std::make_unique<FlattenSceneInstanceCommand>(robot_id)));

    // Zero ObjectID churn & Motion pose preserved.
    EXPECT_EQ(ObjectDB::GetInstance(robot_id), robot);
    EXPECT_EQ(ObjectDB::GetInstance(knee_id), knee);
    EXPECT_EQ(ObjectDB::GetInstance(hand_id), hand);
    EXPECT_EQ(ObjectDB::GetInstance(finger_id), finger);
    EXPECT_EQ(ObjectDB::GetInstance(gripper_id), gripper);
    EXPECT_EQ(robot->GetMode(), RobotMode::Motion);
    EXPECT_TRUE(wrist->GetPosition().isApprox(wrist_motion_pos, static_cast<RealType>(1e-4)));
    EXPECT_NEAR(knee->GetDriveStiffness(), static_cast<RealType>(88.0), CMP_EPSILON);

    // Owned inherited subtree flattened completely (including nested Hand -> Finger depth 2 -> 0).
    EXPECT_FALSE(robot->GetSceneInstance().IsValid());
    EXPECT_TRUE(robot->GetPropertyOverrides().empty());
    EXPECT_TRUE(robot->GetUnresolvedInstanceAttachments().empty());
    EXPECT_FALSE(hand->GetSceneInstance().IsValid());
    EXPECT_FALSE(hand->IsInheritedFromSceneInstance());
    EXPECT_FALSE(finger->IsInheritedFromSceneInstance());
    EXPECT_EQ(Node::FindOwningSceneInstance(finger, root), nullptr);

    // Local ordinary child & local nested instance preserved intact!
    EXPECT_FALSE(rgb->IsInheritedFromSceneInstance());
    EXPECT_FALSE(lens->IsInheritedFromSceneInstance());
    EXPECT_TRUE(gripper->GetSceneInstance().IsValid());
    EXPECT_FALSE(gripper->IsInheritedFromSceneInstance());
    EXPECT_TRUE(grip_finger->IsInheritedFromSceneInstance());
    EXPECT_EQ(Node::FindOwningSceneInstance(grip_finger, root), gripper);
    EXPECT_TRUE(gripper->HasPropertyOverride(NodePath("GripFinger"), "fov_y"));
    EXPECT_NEAR(grip_finger->GetFovy(), static_cast<RealType>(70.0), CMP_EPSILON);

    // Undo stack must report retained PackedScenes (Robot, Hand, and unresolved attachment subtree).
    std::vector<Ref<PackedScene>> retained_scenes;
    stack.CollectReferencedPackedScenes(&retained_scenes);
    EXPECT_GE(retained_scenes.size(), 3u);

    // 3. Post-flatten edits on former inherited nodes now succeed (while Motion lock is still respected).
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            knee_id, "drive_stiffness", Variant(static_cast<RealType>(123.0)))));
    EXPECT_NEAR(knee->GetDriveStiffness(), static_cast<RealType>(123.0), CMP_EPSILON);
    ASSERT_TRUE(stack.Execute(std::make_unique<RenameNodeCommand>(hand_id, "HandRenamed")));
    EXPECT_EQ(hand->GetName(), "HandRenamed");
    // While Motion mode is active on driven Knee, deleting Finger under Hand is still blocked by Motion lock.
    EXPECT_FALSE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(hand_id, finger_id, true)));
    ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            robot_id, "mode", Variant(RobotMode::Assembly))));
    ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(hand_id, finger_id, true)));
    EXPECT_TRUE(finger->IsDeletedInUndo());

    // 4. Full Undo chain (delete -> Assembly->Motion -> rename -> direct edit -> flatten -> pre-flatten override).
    ASSERT_TRUE(stack.Undo()); // undo delete finger
    EXPECT_FALSE(finger->IsDeletedInUndo());
    EXPECT_EQ(finger->GetParent(), hand);
    ASSERT_TRUE(stack.Undo()); // undo Assembly -> Motion
    EXPECT_EQ(robot->GetMode(), RobotMode::Motion);
    EXPECT_TRUE(wrist->GetPosition().isApprox(wrist_motion_pos, static_cast<RealType>(1e-4)));
    ASSERT_TRUE(stack.Undo()); // undo rename hand
    EXPECT_EQ(hand->GetName(), "Hand");
    ASSERT_TRUE(stack.Undo()); // undo direct edit 123 -> 88
    EXPECT_NEAR(knee->GetDriveStiffness(), static_cast<RealType>(88.0), CMP_EPSILON);
    ASSERT_TRUE(stack.Undo()); // undo Flatten!

    EXPECT_TRUE(robot->GetSceneInstance().IsValid());
    EXPECT_TRUE(hand->GetSceneInstance().IsValid());
    EXPECT_TRUE(hand->IsInheritedFromSceneInstance());
    EXPECT_TRUE(finger->IsInheritedFromSceneInstance());
    EXPECT_EQ(Node::FindOwningSceneInstance(hand, root), robot);
    EXPECT_EQ(Node::FindOwningSceneInstance(finger, root), robot);
    EXPECT_TRUE(robot->HasPropertyOverride(NodePath("Base/Knee"), "drive_stiffness"));
    EXPECT_EQ(robot->GetUnresolvedInstanceAttachments().size(), 1u);
    EXPECT_EQ(robot->GetUnresolvedInstanceAttachments()[0].id, original_att_id);
    {
        PropertyOverride stale_ov;
        ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("Base/Knee/Wrist/StaleMount"), "position", &stale_ov));
        EXPECT_EQ(stale_ov.status, PropertyOverrideStatus::Unresolved);
        PropertyOverride rej_ov;
        ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("Base/Knee"), "joint_type", &rej_ov));
        EXPECT_EQ(rej_ov.status, PropertyOverrideStatus::Rejected);
    }

    ASSERT_TRUE(stack.Undo()); // undo pre-flatten override 88 -> 100!
    EXPECT_FALSE(robot->HasPropertyOverride(NodePath("Base/Knee"), "drive_stiffness"));
    EXPECT_NEAR(knee->GetDriveStiffness(), static_cast<RealType>(100.0), CMP_EPSILON);

    // 5. Full Redo chain (6 steps).
    ASSERT_TRUE(stack.Redo());
    EXPECT_NEAR(knee->GetDriveStiffness(), static_cast<RealType>(88.0), CMP_EPSILON);
    ASSERT_TRUE(stack.Redo());
    EXPECT_FALSE(robot->GetSceneInstance().IsValid());
    EXPECT_FALSE(hand->GetSceneInstance().IsValid());
    EXPECT_TRUE(gripper->GetSceneInstance().IsValid());
    ASSERT_TRUE(stack.Redo());
    EXPECT_NEAR(knee->GetDriveStiffness(), static_cast<RealType>(123.0), CMP_EPSILON);
    ASSERT_TRUE(stack.Redo());
    EXPECT_EQ(hand->GetName(), "HandRenamed");
    ASSERT_TRUE(stack.Redo());
    EXPECT_EQ(robot->GetMode(), RobotMode::Assembly);
    ASSERT_TRUE(stack.Redo());
    EXPECT_TRUE(finger->IsDeletedInUndo());
}

TEST_F(TestSceneCommand, p22_flatten_local_nested_instance_and_reject_out_of_band_topology_drift) {
    using namespace gobot;

    const auto tmp_dir = std::filesystem::temp_directory_path() / "gobot_p22_flatten_topology_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(tmp_dir.string()));
    ResourceSaver saver;
    ResourceLoader loader;
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    ResourceSaver::AddResourceFormatSaver(scene_saver);
    ResourceLoader::AddResourceFormatLoader(scene_loader);
    struct SceneFormatCleanup {
        Ref<ResourceFormatSaverScene> saver;
        Ref<ResourceFormatLoaderScene> loader;
        std::filesystem::path dir;
        ~SceneFormatCleanup() {
            ResourceSaver::RemoveResourceFormatSaver(saver);
            ResourceLoader::RemoveResourceFormatLoader(loader);
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } cleanup{scene_saver, scene_loader, tmp_dir};

    const std::string robot_path = "res://p22_topo_robot.jscn";
    const std::string gripper_path = "res://p22_topo_gripper.jscn";
    const std::string world_path = "res://p22_topo_world.jscn";

    {
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        auto* a = Object::New<Node3D>();
        a->SetName("A");
        auto* b = Object::New<Node3D>();
        b->SetName("B");
        auto* wrist = Object::New<Node3D>();
        wrist->SetName("Wrist");
        robot->AddChild(a);
        robot->AddChild(b);
        robot->AddChild(wrist);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }
    {
        auto* gripper = Object::New<Node3D>();
        gripper->SetName("Gripper");
        auto* jaw = Object::New<Camera3D>();
        jaw->SetName("Jaw");
        jaw->SetFovy(static_cast<RealType>(55.0));
        gripper->AddChild(jaw);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(gripper));
        ASSERT_TRUE(ResourceSaver::Save(packed, gripper_path));
        Object::Delete(gripper);
    }

    Ref<PackedScene> robot_asset = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
    Ref<PackedScene> gripper_asset = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(gripper_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
    ASSERT_TRUE(robot_asset.IsValid() && gripper_asset.IsValid());

    root = Object::New<Node3D>();
    root->SetName("World");
    Node* robot = robot_asset->Instantiate();
    robot->SetSceneInstance(robot_asset);
    root->AddChild(robot);

    Node* a = robot->GetNodeOrNull(NodePath("A"));
    Node* b = robot->GetNodeOrNull(NodePath("B"));
    Node* wrist = robot->GetNodeOrNull(NodePath("Wrist"));
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    ASSERT_NE(wrist, nullptr);

    Node* gripper = gripper_asset->Instantiate();
    gripper->SetSceneInstance(gripper_asset);
    wrist->AddChild(gripper);
    ASSERT_TRUE(gripper->SetPropertyOverride(NodePath("Jaw"), "fov_y", Variant(static_cast<RealType>(77.0))));

    // 1. Independently flatten the local nested instance Gripper; Robot stays an instance.
    SceneCommandStack stack;
    ASSERT_TRUE(stack.Execute(std::make_unique<FlattenSceneInstanceCommand>(gripper->GetInstanceId())));
    EXPECT_TRUE(robot->GetSceneInstance().IsValid());
    EXPECT_FALSE(gripper->GetSceneInstance().IsValid());
    EXPECT_TRUE(Node::IsLocalChildInsideSceneInstance(gripper, root));
    Node* jaw = gripper->GetNodeOrNull(NodePath("Jaw"));
    ASSERT_NE(jaw, nullptr);
    EXPECT_FALSE(jaw->IsInheritedFromSceneInstance());
    EXPECT_TRUE(Node::IsLocalChildInsideSceneInstance(jaw, root));

    // Save & reload Authoring world -> Gripper persists as local non-instance subtree, no Gripper.jscn dependency.
    {
        auto packed_world = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_world->Pack(root, PackedScene::PackMode::Authoring));
        ASSERT_TRUE(ResourceSaver::Save(packed_world, world_path));
        Ref<PackedScene> reloaded = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(reloaded.IsValid());
        Node* reloaded_root = reloaded->Instantiate();
        ASSERT_NE(reloaded_root, nullptr);
        Node* rl_robot = reloaded_root->GetNodeOrNull(NodePath("Robot"));
        Node* rl_gripper = reloaded_root->GetNodeOrNull(NodePath("Robot/Wrist/Gripper"));
        auto* rl_jaw = Object::PointerCastTo<Camera3D>(reloaded_root->GetNodeOrNull(NodePath("Robot/Wrist/Gripper/Jaw")));
        ASSERT_NE(rl_robot, nullptr);
        ASSERT_NE(rl_gripper, nullptr);
        ASSERT_NE(rl_jaw, nullptr);
        EXPECT_TRUE(rl_robot->GetSceneInstance().IsValid());
        EXPECT_FALSE(rl_gripper->GetSceneInstance().IsValid());
        EXPECT_FALSE(rl_jaw->IsInheritedFromSceneInstance());
        EXPECT_NEAR(rl_jaw->GetFovy(), static_cast<RealType>(77.0), CMP_EPSILON);
        Object::Delete(reloaded_root);
    }

    // 2. Flatten Robot and verify Undo strictly rejects out-of-band parent/name/sibling-order drift atomically.
    FlattenSceneInstanceCommand flatten_robot(robot->GetInstanceId());
    ASSERT_TRUE(flatten_robot.Do());
    ASSERT_FALSE(robot->GetSceneInstance().IsValid());

    // 2a. Out-of-band reparent A under B (both in snapshot set, but parent_id mismatches!).
    a->Reparent(b);
    EXPECT_FALSE(flatten_robot.Undo());
    EXPECT_FALSE(robot->GetSceneInstance().IsValid());
    EXPECT_FALSE(a->IsInheritedFromSceneInstance());
    EXPECT_FALSE(b->IsInheritedFromSceneInstance());
    a->Reparent(robot);
    robot->MoveChild(a, 0);

    // 2b. Out-of-band rename of A.
    a->SetName("A_Drifted");
    EXPECT_FALSE(flatten_robot.Undo());
    EXPECT_FALSE(robot->GetSceneInstance().IsValid());
    a->SetName("A");

    // 2c. Out-of-band sibling reorder (B before A).
    robot->MoveChild(b, 0);
    EXPECT_FALSE(flatten_robot.Undo());
    EXPECT_FALSE(robot->GetSceneInstance().IsValid());
    robot->MoveChild(a, 0);

    // Restored original topology -> Undo succeeds atomically!
    ASSERT_TRUE(flatten_robot.Undo());
    EXPECT_TRUE(robot->GetSceneInstance().IsValid());
    EXPECT_TRUE(a->IsInheritedFromSceneInstance());
    EXPECT_TRUE(b->IsInheritedFromSceneInstance());
    EXPECT_TRUE(wrist->IsInheritedFromSceneInstance());

    // 2d. Redo succeeds when topology matches.
    ASSERT_TRUE(flatten_robot.Do());
    EXPECT_FALSE(robot->GetSceneInstance().IsValid());
}

TEST_F(TestSceneCommand, p3_2b_group_commands_undo_redo_runtime_preservation_flatten_and_tombstone) {
    using namespace gobot;

    auto* tree = Object::New<SceneTree>();
    tree->Initialize();

    auto* world = Object::New<Node3D>();
    world->SetName("World");
    tree->GetRoot()->AddChild(world);

    // 1. Plain node: P2-1 orthogonal runtime preservation, non-merging commands, and invalid rejection.
    auto* unit = Object::New<Node3D>();
    unit->SetName("Unit");
    world->AddChild(unit);
    ASSERT_TRUE(unit->AddToGroup("robots", false));
    ASSERT_TRUE(unit->AddToGroup("temp_focus", false));

    SceneCommandStack stack;
    stack.MarkClean();

    // Invalid group names & wrong types are rejected atomically with zero mutation / zero dirtying.
    EXPECT_EQ(MakeAddNodeToGroupCommand(unit, ""), nullptr);
    EXPECT_EQ(MakeAddNodeToGroupCommand(unit, " bad"), nullptr);
    EXPECT_EQ(MakeAddNodeToGroupCommand(unit, "\xFF"), nullptr);
    EXPECT_EQ(MakeRemoveNodeFromGroupCommand(unit, "robots"), nullptr); // runtime-only is untouched
    LOG_OFF;
    EXPECT_FALSE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            unit->GetInstanceId(), "groups", Variant(std::string("robots")))));
    EXPECT_FALSE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
            unit->GetInstanceId(), "groups", Variant(std::vector<std::string>{"ok", " bad"}))));
    LOG_ON;
    EXPECT_FALSE(stack.IsDirty());
    EXPECT_TRUE(unit->GetPersistentGroups().empty());
    EXPECT_TRUE(unit->IsInRuntimeGroup("robots"));
    EXPECT_TRUE(unit->IsInRuntimeGroup("temp_focus"));

    // Promote runtime "robots" -> persistent, then add "sensors": commands must NOT auto-merge.
    auto add_robots = MakeAddNodeToGroupCommand(unit, "robots");
    ASSERT_NE(add_robots, nullptr);
    EXPECT_EQ(add_robots->GetName(), "Add Group 'robots'");
    ASSERT_TRUE(stack.Execute(std::move(add_robots)));
    EXPECT_EQ(MakeAddNodeToGroupCommand(unit, "robots"), nullptr); // already persistent -> no-op
    EXPECT_TRUE(unit->IsInPersistentGroup("robots"));
    EXPECT_TRUE(unit->IsInRuntimeGroup("robots"));

    auto add_sensors = MakeAddNodeToGroupCommand(unit, "sensors");
    ASSERT_NE(add_sensors, nullptr);
    EXPECT_EQ(add_sensors->GetName(), "Add Group 'sensors'");
    ASSERT_TRUE(stack.Execute(std::move(add_sensors)));
    EXPECT_EQ(stack.GetUndoName(), "Add Group 'sensors'");
    EXPECT_EQ(unit->GetPersistentGroups(), (std::vector<std::string>{"robots", "sensors"}));
    EXPECT_EQ(tree->GetNodesInGroup("sensors"), (std::vector<Node*>{unit}));

    // Undo #1 removes only "sensors".
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(stack.GetUndoName(), "Add Group 'robots'");
    EXPECT_EQ(unit->GetPersistentGroups(), (std::vector<std::string>{"robots"}));
    EXPECT_FALSE(tree->HasGroup("sensors"));
    EXPECT_TRUE(unit->IsInPersistentGroup("robots"));
    EXPECT_TRUE(unit->IsInRuntimeGroup("robots"));
    EXPECT_TRUE(unit->IsInRuntimeGroup("temp_focus"));

    // Undo #2 demotes "robots" back to runtime-only (preserving runtime membership & tree index!).
    ASSERT_TRUE(stack.Undo());
    EXPECT_TRUE(unit->GetPersistentGroups().empty());
    EXPECT_FALSE(unit->IsInPersistentGroup("robots"));
    EXPECT_TRUE(unit->IsInRuntimeGroup("robots"));
    EXPECT_TRUE(unit->IsInGroup("robots"));
    EXPECT_TRUE(tree->HasGroup("robots"));
    EXPECT_EQ(tree->GetNodesInGroup("robots"), (std::vector<Node*>{unit}));
    EXPECT_TRUE(unit->IsInRuntimeGroup("temp_focus"));
    EXPECT_FALSE(stack.IsDirty());

    // Redo restores both persistent groups while keeping runtime flags intact.
    ASSERT_TRUE(stack.Redo());
    EXPECT_TRUE(unit->IsInPersistentGroup("robots"));
    EXPECT_TRUE(unit->IsInRuntimeGroup("robots"));
    ASSERT_TRUE(stack.Redo());
    EXPECT_EQ(unit->GetPersistentGroups(), (std::vector<std::string>{"robots", "sensors"}));

    // 2. Scene instance + Motion-mode Joint3D + explicit [] override + Revert to Source + runtime preservation.
    auto* robot_src = Object::New<Robot3D>();
    robot_src->SetName("Robot");
    ASSERT_TRUE(robot_src->AddToGroup("robots", true));
    auto* base_link = Object::New<Link3D>();
    base_link->SetName("Base");
    auto* arm_joint = Object::New<Joint3D>();
    arm_joint->SetName("ArmJoint");
    ASSERT_TRUE(arm_joint->AddToGroup("manipulator", true));
    auto* wrist = Object::New<Link3D>();
    wrist->SetName("Wrist");
    ASSERT_TRUE(wrist->AddToGroup("end_links", true));
    arm_joint->AddChild(wrist);
    base_link->AddChild(arm_joint);
    robot_src->AddChild(base_link);

    auto robot_prefab = MakeRef<PackedScene>();
    ASSERT_TRUE(robot_prefab->Pack(robot_src));
    Object::Delete(robot_src);

    auto* bot_inst = Object::PointerCastTo<Robot3D>(robot_prefab->Instantiate());
    ASSERT_NE(bot_inst, nullptr);
    bot_inst->SetName("BotInst");
    bot_inst->SetSceneInstance(robot_prefab);
    world->AddChild(bot_inst);

    auto* live_joint = Object::PointerCastTo<Joint3D>(bot_inst->GetNodeOrNull(NodePath("Base/ArmJoint")));
    Node* live_wrist = bot_inst->GetNodeOrNull(NodePath("Base/ArmJoint/Wrist"));
    ASSERT_NE(live_joint, nullptr);
    ASSERT_NE(live_wrist, nullptr);

    // Add both overlapping ("manipulator") and unrelated ("live_debug") runtime groups on ArmJoint.
    ASSERT_TRUE(live_joint->AddToGroup("manipulator", false));
    ASSERT_TRUE(live_joint->AddToGroup("live_debug", false));

    // Switch Robot3D to Motion mode: "groups" must still be editable!
    bot_inst->SetMode(RobotMode::Motion);
    ASSERT_TRUE(stack.Execute(MakeAddNodeToGroupCommand(live_joint, "active")));
    EXPECT_TRUE(bot_inst->HasPropertyOverride(NodePath("Base/ArmJoint"), "groups"));
    EXPECT_EQ(live_joint->GetPersistentGroups(), (std::vector<std::string>{"active", "manipulator"}));

    // Remove both persistent groups -> authors explicit "groups": [] override while preserving runtime bits!
    ASSERT_TRUE(stack.Execute(MakeRemoveNodeFromGroupCommand(live_joint, "active")));
    ASSERT_TRUE(stack.Execute(MakeRemoveNodeFromGroupCommand(live_joint, "manipulator")));
    EXPECT_TRUE(bot_inst->HasPropertyOverride(NodePath("Base/ArmJoint"), "groups"));
    EXPECT_TRUE(live_joint->GetPersistentGroups().empty());
    EXPECT_TRUE(live_joint->IsInRuntimeGroup("manipulator"));
    EXPECT_TRUE(live_joint->IsInRuntimeGroup("live_debug"));
    EXPECT_TRUE(tree->HasGroup("manipulator")); // still indexed via runtime bit!

    // Revert to Source restores inherited ["manipulator"] and preserves BOTH runtime bits.
    ASSERT_TRUE(stack.Execute(std::make_unique<ClearPropertyOverrideCommand>(
            bot_inst->GetInstanceId(), NodePath("Base/ArmJoint"), "groups")));
    EXPECT_FALSE(bot_inst->HasPropertyOverride(NodePath("Base/ArmJoint"), "groups"));
    EXPECT_EQ(live_joint->GetPersistentGroups(), (std::vector<std::string>{"manipulator"}));
    EXPECT_TRUE(live_joint->IsInRuntimeGroup("manipulator"));
    EXPECT_TRUE(live_joint->IsInRuntimeGroup("live_debug"));

    // Undo Revert restores explicit [] override and keeps runtime bits untouched.
    ASSERT_TRUE(stack.Undo());
    EXPECT_TRUE(bot_inst->HasPropertyOverride(NodePath("Base/ArmJoint"), "groups"));
    EXPECT_TRUE(live_joint->GetPersistentGroups().empty());
    EXPECT_TRUE(live_joint->IsInRuntimeGroup("manipulator"));
    EXPECT_TRUE(live_joint->IsInRuntimeGroup("live_debug"));

    // 3. FlattenSceneInstanceCommand preserves effective groups & Undo restores overrides + tree indices.
    ASSERT_TRUE(stack.Execute(MakeRemoveNodeFromGroupCommand(live_wrist, "end_links")));
    EXPECT_TRUE(bot_inst->HasPropertyOverride(NodePath("Base/ArmJoint/Wrist"), "groups"));
    EXPECT_FALSE(tree->HasGroup("end_links"));

    ASSERT_TRUE(stack.Execute(std::make_unique<FlattenSceneInstanceCommand>(bot_inst->GetInstanceId())));
    EXPECT_FALSE(bot_inst->GetSceneInstance().IsValid());
    EXPECT_EQ(bot_inst->GetPersistentGroups(), (std::vector<std::string>{"robots"}));
    EXPECT_TRUE(live_joint->GetPersistentGroups().empty());
    EXPECT_TRUE(live_wrist->GetPersistentGroups().empty());
    EXPECT_FALSE(tree->HasGroup("end_links"));

    ASSERT_TRUE(stack.Undo());
    EXPECT_TRUE(bot_inst->GetSceneInstance().IsValid());
    EXPECT_TRUE(bot_inst->HasPropertyOverride(NodePath("Base/ArmJoint"), "groups"));
    EXPECT_TRUE(bot_inst->HasPropertyOverride(NodePath("Base/ArmJoint/Wrist"), "groups"));
    EXPECT_TRUE(live_wrist->GetPersistentGroups().empty());
    EXPECT_FALSE(tree->HasGroup("end_links"));

    // 4. RemoveChildNodeCommand tombstones subtree out of SceneTree index; Undo resurrects groups & types.
    auto* sub_parent = Object::New<Node3D>();
    sub_parent->SetName("SubParent");
    ASSERT_TRUE(sub_parent->AddToGroup("tombstone_p", true));
    ASSERT_TRUE(sub_parent->AddToGroup("tombstone_rt", false));
    auto* sub_child = Object::New<Camera3D>();
    sub_child->SetName("SubCam");
    ASSERT_TRUE(sub_child->AddToGroup("tombstone_p", true));
    sub_parent->AddChild(sub_child);
    world->AddChild(sub_parent);

    EXPECT_EQ(tree->GetNodesInGroup("tombstone_p"), (std::vector<Node*>{sub_parent, sub_child}));
    EXPECT_EQ(tree->GetNodesInGroup("tombstone_rt"), (std::vector<Node*>{sub_parent}));
    EXPECT_EQ(tree->GetNodesByType<Camera3D>(world), (std::vector<Camera3D*>{sub_child}));

    ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
            world->GetInstanceId(), sub_parent->GetInstanceId(), true)));
    EXPECT_FALSE(tree->HasGroup("tombstone_p"));
    EXPECT_FALSE(tree->HasGroup("tombstone_rt"));
    EXPECT_TRUE(tree->GetNodesByType<Camera3D>(world).empty());

    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(tree->GetNodesInGroup("tombstone_p"), (std::vector<Node*>{sub_parent, sub_child}));
    EXPECT_EQ(tree->GetNodesInGroup("tombstone_rt"), (std::vector<Node*>{sub_parent}));
    EXPECT_EQ(tree->GetNodesByType<Camera3D>(world), (std::vector<Camera3D*>{sub_child}));

    ASSERT_TRUE(stack.Redo());
    EXPECT_FALSE(tree->HasGroup("tombstone_p"));
    EXPECT_FALSE(tree->HasGroup("tombstone_rt"));

    tree->Finalize();
    Object::Delete(tree);
}

TEST_F(TestSceneCommand, p3_2b_compound_group_commands_read_live_state_and_preserve_undo_redo) {
    using namespace gobot;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* world = Object::New<Node3D>();
    world->SetName("World");
    tree->GetRoot()->AddChild(world);

    // 1. Sequential adds on the same node pre-created into a CompoundSceneCommand must accumulate.
    auto* unit = Object::New<Node3D>();
    unit->SetName("Unit");
    world->AddChild(unit);
    ASSERT_TRUE(unit->AddToGroup("original", true));
    ASSERT_TRUE(unit->AddToGroup("a", false)); // runtime membership promoted during compound

    SceneCommandStack stack;
    stack.MarkClean();
    {
        std::vector<std::unique_ptr<SceneCommand>> commands;
        commands.push_back(MakeAddNodeToGroupCommand(unit, "a"));
        commands.push_back(MakeAddNodeToGroupCommand(unit, "b"));
        ASSERT_NE(commands[0], nullptr);
        ASSERT_NE(commands[1], nullptr);
        ASSERT_TRUE(stack.Execute(std::make_unique<CompoundSceneCommand>("Add Groups", std::move(commands))));
    }
    EXPECT_EQ(unit->GetPersistentGroups(), (std::vector<std::string>{"a", "b", "original"}));
    EXPECT_TRUE(tree->HasGroup("a"));
    EXPECT_TRUE(tree->HasGroup("b"));
    EXPECT_TRUE(tree->HasGroup("original"));
    EXPECT_TRUE(unit->IsInPersistentGroup("a"));
    EXPECT_TRUE(unit->IsInRuntimeGroup("a"));

    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(unit->GetPersistentGroups(), (std::vector<std::string>{"original"}));
    EXPECT_FALSE(unit->IsInPersistentGroup("a"));
    EXPECT_TRUE(unit->IsInRuntimeGroup("a"));
    EXPECT_TRUE(tree->HasGroup("a")); // preserved via runtime bit
    EXPECT_FALSE(tree->HasGroup("b"));

    ASSERT_TRUE(stack.Redo());
    EXPECT_EQ(unit->GetPersistentGroups(), (std::vector<std::string>{"a", "b", "original"}));
    EXPECT_TRUE(unit->IsInPersistentGroup("a"));
    EXPECT_TRUE(unit->IsInRuntimeGroup("a"));
    EXPECT_TRUE(tree->HasGroup("b"));

    // 2. Sequential removes on the same node in a CompoundSceneCommand must both take effect.
    {
        std::vector<std::unique_ptr<SceneCommand>> commands;
        commands.push_back(MakeRemoveNodeFromGroupCommand(unit, "a"));
        commands.push_back(MakeRemoveNodeFromGroupCommand(unit, "b"));
        ASSERT_TRUE(stack.Execute(std::make_unique<CompoundSceneCommand>("Remove Groups", std::move(commands))));
    }
    EXPECT_EQ(unit->GetPersistentGroups(), (std::vector<std::string>{"original"}));
    EXPECT_FALSE(unit->IsInPersistentGroup("a"));
    EXPECT_TRUE(unit->IsInRuntimeGroup("a"));
    EXPECT_FALSE(tree->HasGroup("b"));

    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(unit->GetPersistentGroups(), (std::vector<std::string>{"a", "b", "original"}));
    EXPECT_TRUE(unit->IsInRuntimeGroup("a"));
    ASSERT_TRUE(stack.Redo());
    EXPECT_EQ(unit->GetPersistentGroups(), (std::vector<std::string>{"original"}));

    // 3. Mixed add/remove (including duplicate no-ops & add-then-remove) on the same node in a compound.
    {
        std::vector<std::unique_ptr<SceneCommand>> commands;
        commands.push_back(MakeRemoveNodeFromGroupCommand(unit, "original"));
        commands.push_back(MakeAddNodeToGroupCommand(unit, "c"));
        commands.push_back(MakeAddNodeToGroupCommand(unit, "c")); // duplicate becomes deterministic no-op
        commands.push_back(std::make_unique<ModifyNodeGroupCommand>(
                unit->GetInstanceId(), ModifyNodeGroupCommand::Operation::Add, "transient"));
        commands.push_back(std::make_unique<ModifyNodeGroupCommand>(
                unit->GetInstanceId(), ModifyNodeGroupCommand::Operation::Remove, "transient"));
        commands.push_back(MakeAddNodeToGroupCommand(unit, "d"));
        ASSERT_TRUE(stack.Execute(std::make_unique<CompoundSceneCommand>("Mixed Groups", std::move(commands))));
    }
    EXPECT_EQ(unit->GetPersistentGroups(), (std::vector<std::string>{"c", "d"}));
    EXPECT_FALSE(tree->HasGroup("original"));
    EXPECT_FALSE(tree->HasGroup("transient"));
    EXPECT_TRUE(tree->HasGroup("c"));
    EXPECT_TRUE(tree->HasGroup("d"));

    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(unit->GetPersistentGroups(), (std::vector<std::string>{"original"}));
    EXPECT_TRUE(tree->HasGroup("original"));
    EXPECT_FALSE(tree->HasGroup("c"));
    EXPECT_FALSE(tree->HasGroup("d"));

    ASSERT_TRUE(stack.Redo());
    EXPECT_EQ(unit->GetPersistentGroups(), (std::vector<std::string>{"c", "d"}));

    // 4. External mutation between command creation and first Do() is preserved, not overwritten.
    auto deferred_add = MakeAddNodeToGroupCommand(unit, "late");
    ASSERT_NE(deferred_add, nullptr);
    ASSERT_TRUE(unit->AddToGroup("external", true));
    ASSERT_TRUE(stack.Execute(std::move(deferred_add)));
    EXPECT_EQ(unit->GetPersistentGroups(), (std::vector<std::string>{"c", "d", "external", "late"}));
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(unit->GetPersistentGroups(), (std::vector<std::string>{"c", "d", "external"}));
    ASSERT_TRUE(stack.Redo());
    EXPECT_EQ(unit->GetPersistentGroups(), (std::vector<std::string>{"c", "d", "external", "late"}));

    // 5. Failed sub-command inside CompoundSceneCommand rolls back earlier ModifyNodeGroupCommand cleanly.
    {
        std::vector<std::unique_ptr<SceneCommand>> commands;
        commands.push_back(MakeAddNodeToGroupCommand(unit, "rolled_back"));
        commands.push_back(std::make_unique<ModifyNodeGroupCommand>(
                unit->GetInstanceId(), ModifyNodeGroupCommand::Operation::Add, " invalid"));
        LOG_OFF;
        EXPECT_FALSE(stack.Execute(std::make_unique<CompoundSceneCommand>("Fail Compound", std::move(commands))));
        LOG_ON;
    }
    EXPECT_EQ(unit->GetPersistentGroups(), (std::vector<std::string>{"c", "d", "external", "late"}));
    EXPECT_FALSE(tree->HasGroup("rolled_back"));

    // 6. Scene instance node: compound removes & adds author clean overrides, Undo restores inheritance,
    //    and Redo deterministically restores the exact override state.
    auto* prefab_src = Object::New<Node3D>();
    prefab_src->SetName("Prefab");
    ASSERT_TRUE(prefab_src->AddToGroup("src_a", true));
    ASSERT_TRUE(prefab_src->AddToGroup("src_b", true));
    auto prefab = MakeRef<PackedScene>();
    ASSERT_TRUE(prefab->Pack(prefab_src));
    Object::Delete(prefab_src);

    auto* inst = Object::PointerCastTo<Node3D>(prefab->Instantiate());
    ASSERT_NE(inst, nullptr);
    inst->SetName("Inst");
    inst->SetSceneInstance(prefab);
    world->AddChild(inst);
    ASSERT_TRUE(inst->AddToGroup("src_a", false)); // overlapping runtime flag

    {
        std::vector<std::unique_ptr<SceneCommand>> commands;
        commands.push_back(MakeRemoveNodeFromGroupCommand(inst, "src_a"));
        commands.push_back(MakeRemoveNodeFromGroupCommand(inst, "src_b"));
        commands.push_back(MakeAddNodeToGroupCommand(inst, "inst_x"));
        commands.push_back(MakeAddNodeToGroupCommand(inst, "inst_y"));
        ASSERT_TRUE(stack.Execute(std::make_unique<CompoundSceneCommand>("Instance Groups", std::move(commands))));
    }
    EXPECT_TRUE(inst->HasPropertyOverride(NodePath("."), "groups"));
    EXPECT_EQ(inst->GetPersistentGroups(), (std::vector<std::string>{"inst_x", "inst_y"}));
    EXPECT_TRUE(inst->IsInRuntimeGroup("src_a"));
    EXPECT_FALSE(inst->IsInPersistentGroup("src_a"));
    EXPECT_FALSE(tree->HasGroup("src_b"));

    ASSERT_TRUE(stack.Undo());
    EXPECT_FALSE(inst->HasPropertyOverride(NodePath("."), "groups"));
    EXPECT_EQ(inst->GetPersistentGroups(), (std::vector<std::string>{"src_a", "src_b"}));
    EXPECT_TRUE(inst->IsInRuntimeGroup("src_a"));
    EXPECT_TRUE(tree->HasGroup("src_b"));

    ASSERT_TRUE(stack.Redo());
    EXPECT_TRUE(inst->HasPropertyOverride(NodePath("."), "groups"));
    EXPECT_EQ(inst->GetPersistentGroups(), (std::vector<std::string>{"inst_x", "inst_y"}));
    EXPECT_TRUE(inst->IsInRuntimeGroup("src_a"));
    EXPECT_FALSE(tree->HasGroup("src_b"));

    tree->Finalize();
    Object::Delete(tree);
}

TEST_F(TestSceneCommand, s46b_mark_dirty_baseline_clears_history_and_persists_dirty_until_clean) {
    using namespace gobot;

    auto* world = Object::New<Node3D>();
    world->SetName("World");
    root = world;

    SceneCommandStack stack;
    stack.MarkClean();
    ASSERT_FALSE(stack.IsDirty());

    ASSERT_TRUE(stack.Execute(std::make_unique<RenameNodeCommand>(world->GetInstanceId(), "Renamed")));
    ASSERT_TRUE(stack.CanUndo());
    ASSERT_TRUE(stack.IsDirty());

    // MarkDirtyBaseline clears undo/redo history while marking the baseline itself unsaved/dirty.
    const std::size_t version_before = stack.GetVersion();
    stack.MarkDirtyBaseline();
    EXPECT_FALSE(stack.CanUndo());
    EXPECT_FALSE(stack.CanRedo());
    EXPECT_TRUE(stack.IsDirty());
    EXPECT_GT(stack.GetVersion(), version_before);

    // Executing and undoing back to the unsaved baseline must remain dirty.
    ASSERT_TRUE(stack.Execute(std::make_unique<RenameNodeCommand>(world->GetInstanceId(), "AfterImport")));
    EXPECT_TRUE(stack.IsDirty());
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(world->GetName(), "Renamed");
    EXPECT_TRUE(stack.IsDirty());

    // Once saved (MarkClean), dirty clears and subsequent edit + undo returns cleanly to saved state.
    stack.MarkClean();
    EXPECT_FALSE(stack.IsDirty());
    ASSERT_TRUE(stack.Execute(std::make_unique<RenameNodeCommand>(world->GetInstanceId(), "PostSave")));
    EXPECT_TRUE(stack.IsDirty());
    ASSERT_TRUE(stack.Undo());
    EXPECT_FALSE(stack.IsDirty());
}
