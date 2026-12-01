#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/python_script.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/object.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/scene_command.hpp"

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

TEST_F(TestSceneCommand, delete_undo_restores_new_node_without_reviving_old_id) {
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
    detached = nullptr;

    EXPECT_EQ(root->GetChildCount(), 0);
    EXPECT_EQ(gobot::ObjectDB::GetInstance(old_child_id), nullptr);

    ASSERT_TRUE(stack.Undo());
    ASSERT_EQ(root->GetChildCount(), 1);
    gobot::Node* restored = root->GetChild(0);
    ASSERT_NE(restored, nullptr);
    EXPECT_EQ(restored->GetName(), "child");
    EXPECT_NE(restored->GetInstanceId(), old_child_id);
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
    "__VERSION__": 2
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
