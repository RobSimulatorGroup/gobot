/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-1-15
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <gobot/core/ref_counted.hpp>
#include <gobot/core/registration.hpp>
#include <gobot/core/io/resource_format_scene.hpp>
#include <gobot/core/io/scene_document_migration.hpp>
#include <gobot/core/io/resource_format_mesh.hpp>
#include <gobot/core/io/resource_format_urdf.hpp>
#include <gobot/core/io/variant_serializer.hpp>
#include <gobot/core/io/python_script.hpp>
#include <gobot/core/config/project_setting.hpp>
#include <gobot/scene/collision_shape_3d.hpp>
#include <gobot/scene/deformable_body_3d.hpp>
#include <gobot/scene/joint_3d.hpp>
#include <gobot/scene/resources/cylinder_shape_3d.hpp>
#include <gobot/scene/resources/joint_actuator_config.hpp>
#include <gobot/scene/resources/physics_material_3d.hpp>
#include <gobot/scene/resources/sensor_noise_model.hpp>
#include <gobot/scene/mesh_instance_3d.hpp>
#include <gobot/scene/node.hpp>
#include <gobot/scene/node_path.hpp>
#include <gobot/scene/node_3d.hpp>
#include <gobot/scene/resources/array_mesh.hpp>
#include <gobot/scene/resources/packed_scene.hpp>
#include <gobot/scene/resources/primitive_mesh.hpp>
#include <gobot/scene/link_3d.hpp>
#include <gobot/scene/robot_3d.hpp>
#include <gobot/scene/sensor_3d.hpp>
#include <gobot/rendering/render_server.hpp>
#include <gobot/core/types.hpp>
#include <gobot/log.hpp>

#include <cstdlib>
#include <fstream>

namespace {

gobot::Json LoadJsonFile(const std::string& path) {
    std::ifstream input(path);
    gobot::Json json;
    input >> json;
    return json;
}

gobot::Json CoreSceneJson(gobot::Json json) {
    json.erase("__SUB_RESOURCES__");
    json.erase("__EXT_RESOURCES__");
    return json;
}

} // namespace

class TestResourceFormatScene : public testing::Test {
protected:
    static void SetUpTestSuite() {
        static gobot::Ref<gobot::ResourceFormatLoaderScene> resource_loader_scene;
        static gobot::Ref<gobot::ResourceFormatSaverScene> resource_saver_scene;
        static gobot::Ref<gobot::ResourceFormatLoaderPythonScript> resource_loader_python_script;

        resource_saver_scene = gobot::MakeRef<gobot::ResourceFormatSaverScene>();
        gobot::ResourceSaver::AddResourceFormatSaver(resource_saver_scene, true);

        resource_loader_scene = gobot::MakeRef<gobot::ResourceFormatLoaderScene>();
        gobot::ResourceLoader::AddResourceFormatLoader(resource_loader_scene, true);

        resource_loader_python_script = gobot::MakeRef<gobot::ResourceFormatLoaderPythonScript>();
        gobot::ResourceLoader::AddResourceFormatLoader(resource_loader_python_script, true);
    }

    static void TearDownTestSuite() {
    }

    void SetUp() override {
        setenv("HOME", "/tmp/gobot-test-home", 1);
        std::filesystem::create_directories("/tmp/test_project");
        auto* project_setting = gobot::ProjectSettings::GetInstance();
        project_setting->SetProjectPath("/tmp/test_project");

        render_server = std::make_unique<gobot::RenderServer>();
    }

    void TearDown() override {
    }

    gobot::ProjectSettings project_settings;
    std::unique_ptr<gobot::RenderServer> render_server;
};

TEST_F(TestResourceFormatScene, test_save_load) {
    gobot::Ref<gobot::CylinderShape3D> cy = gobot::MakeRef<gobot::CylinderShape3D>();
    cy->SetRadius(1.1);

    USING_ENUM_BITWISE_OPERATORS;
    gobot::ResourceSaver::Save(cy, "res://cyl.jres",
                               gobot::ResourceSaverFlags::ReplaceSubResourcePaths |
                               gobot::ResourceSaverFlags::ChangePath);

    gobot::Ref<gobot::Resource> cylinder = gobot::ResourceLoader::Load("res://cyl.jres");
    ASSERT_TRUE(cylinder->get_type().get_name() == "CylinderShape3D");
    cy = gobot::dynamic_pointer_cast<gobot::CylinderShape3D>(cylinder);
    ASSERT_TRUE(cy->GetRadius() ==  1.1f);
}

TEST_F(TestResourceFormatScene, test_subresource) {
    gobot::Ref<gobot::BoxMesh> box_mesh = gobot::MakeRef<gobot::BoxMesh>();
    box_mesh->SetWidth(1.1);
    auto material_3d = gobot::MakeRef<gobot::PBRMaterial3D>();
    material_3d->SetAlbedo(gobot::Color(0.5f, 0.5f, 0.1f));
    box_mesh->SetMaterial(material_3d);


    USING_ENUM_BITWISE_OPERATORS;
    gobot::ResourceSaver::Save(box_mesh, "res://box_mesh.jres",
                               gobot::ResourceSaverFlags::ReplaceSubResourcePaths |
                               gobot::ResourceSaverFlags::ChangePath);

    gobot::Ref<gobot::Resource> box = gobot::ResourceLoader::Load("res://box_mesh.jres");
    ASSERT_TRUE(box->get_type().get_name() == "BoxMesh");
    auto box_load = gobot::dynamic_pointer_cast<gobot::BoxMesh>(box);
    ASSERT_TRUE(box_load->GetWidth() ==  1.1f);
    auto material3d = gobot::dynamic_pointer_cast<gobot::PBRMaterial3D>(box_load->GetMaterial());
    ASSERT_TRUE(material3d.IsValid());
    ASSERT_TRUE(material3d->GetAlbedo().blue() == 0.1f);
}

TEST_F(TestResourceFormatScene, atomic_save_preserves_existing_file_permissions) {
    namespace fs = std::filesystem;
    const fs::path file = "/tmp/test_project/private_cylinder.jres";
    auto cylinder = gobot::MakeRef<gobot::CylinderShape3D>();
    ASSERT_TRUE(gobot::ResourceSaver::Save(cylinder, "res://private_cylinder.jres"));
    const auto private_mode = fs::perms::owner_read | fs::perms::owner_write;
    fs::permissions(file, private_mode);

    cylinder->SetRadius(3);
    ASSERT_TRUE(gobot::ResourceSaver::Save(cylinder, "res://private_cylinder.jres"));
    EXPECT_EQ(fs::status(file).permissions(), private_mode);
    EXPECT_EQ(LoadJsonFile(file.string())["__RESOURCE__"]["radius"], 3);
}

TEST_F(TestResourceFormatScene, atomic_save_follows_relative_and_dangling_symlinks) {
    namespace fs = std::filesystem;
    const fs::path directory = "/tmp/test_project/scene_save_links";
    const fs::path target = directory / "targets" / "cylinder.jres";
    const fs::path alias = directory / "linked.jres";
    const fs::path alias_chain = directory / "chained.jres";
    fs::create_directories(target.parent_path());
    fs::remove(alias);
    fs::remove(alias_chain);
    fs::remove(target);
    fs::create_symlink("targets/cylinder.jres", alias);
    fs::create_symlink(alias.filename(), alias_chain);

    auto cylinder = gobot::MakeRef<gobot::CylinderShape3D>();
    for (int radius : {2, 3}) {
        cylinder->SetRadius(radius);
        ASSERT_TRUE(gobot::ResourceSaver::Save(cylinder, "res://scene_save_links/chained.jres"));
        EXPECT_TRUE(fs::is_symlink(alias));
        EXPECT_TRUE(fs::is_symlink(alias_chain));
        ASSERT_TRUE(fs::is_regular_file(target));
        EXPECT_EQ(LoadJsonFile(target.string())["__RESOURCE__"]["radius"], radius);
    }
}

TEST_F(TestResourceFormatScene, test_extresource) {
    gobot::Ref<gobot::BoxMesh> box_mesh = gobot::MakeRef<gobot::BoxMesh>();
    box_mesh->SetWidth(1.1);
    auto material_3d = gobot::MakeRef<gobot::PBRMaterial3D>();
    material_3d->SetAlbedo(gobot::Color(0.5f, 0.5f, 0.1f));
    material_3d->SetPath("res://material_ext.jres", true);
    USING_ENUM_BITWISE_OPERATORS;
    ASSERT_TRUE(gobot::ResourceSaver::Save(material_3d, "res://material_ext.jres",
                                           gobot::ResourceSaverFlags::ReplaceSubResourcePaths));


    box_mesh->SetMaterial(material_3d);

    ASSERT_TRUE(gobot::ResourceSaver::Save(box_mesh, "res://box_mesh_ext.jres",
                                           gobot::ResourceSaverFlags::ReplaceSubResourcePaths));
    material_3d->SetPath("", true);

    gobot::Ref<gobot::Resource> box = gobot::ResourceLoader::Load("res://box_mesh_ext.jres");
    ASSERT_TRUE(box->get_type().get_name() == "BoxMesh");
    auto box_load = gobot::dynamic_pointer_cast<gobot::BoxMesh>(box);
    ASSERT_TRUE(box_load->GetWidth() ==  1.1f);
    auto material3d = gobot::dynamic_pointer_cast<gobot::PBRMaterial3D>(box_load->GetMaterial());
    ASSERT_TRUE(material3d.IsValid());
    ASSERT_TRUE(material3d->GetAlbedo().blue() == 0.1f);
}

TEST_F(TestResourceFormatScene, packed_scene_round_trips_nodes_transforms_and_mesh_resource) {
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("RobotRoot");
    root->SetPosition({1.0f, 2.0f, 3.0f});

    auto* box = gobot::Object::New<gobot::MeshInstance3D>();
    box->SetName("Box");
    box->SetPosition({4.0f, 5.0f, 6.0f});

    gobot::Ref<gobot::BoxMesh> box_mesh = gobot::MakeRef<gobot::BoxMesh>();
    box_mesh->SetSize({2.0f, 3.0f, 4.0f});
    box->SetMesh(box_mesh);
    root->AddChild(box);

    gobot::Ref<gobot::PackedScene> packed_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed_scene->Pack(root));

    USING_ENUM_BITWISE_OPERATORS;
    ASSERT_TRUE(gobot::ResourceSaver::Save(packed_scene, "res://robot_scene.jscn",
                                           gobot::ResourceSaverFlags::ReplaceSubResourcePaths |
                                           gobot::ResourceSaverFlags::ChangePath));

    gobot::Ref<gobot::Resource> loaded_resource = gobot::ResourceLoader::Load(
            "res://robot_scene.jscn", "PackedScene", gobot::ResourceFormatLoader::CacheMode::Ignore);
    ASSERT_TRUE(loaded_resource.IsValid());

    gobot::Ref<gobot::PackedScene> loaded_scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(loaded_resource);
    ASSERT_TRUE(loaded_scene.IsValid());
    ASSERT_EQ(loaded_scene->GetState()->GetNodeCount(), 2);

    gobot::Node* instance = loaded_scene->Instantiate();
    ASSERT_NE(instance, nullptr);
    EXPECT_EQ(instance->GetName(), "RobotRoot");

    auto* instanced_root = gobot::Object::PointerCastTo<gobot::Node3D>(instance);
    ASSERT_NE(instanced_root, nullptr);
    EXPECT_TRUE(instanced_root->GetPosition().isApprox(gobot::Vector3(1.0f, 2.0f, 3.0f), CMP_EPSILON));
    ASSERT_EQ(instanced_root->GetChildCount(), 1);

    auto* instanced_box = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(instanced_root->GetChild(0));
    ASSERT_NE(instanced_box, nullptr);
    EXPECT_EQ(instanced_box->GetName(), "Box");
    EXPECT_TRUE(instanced_box->GetPosition().isApprox(gobot::Vector3(4.0f, 5.0f, 6.0f), CMP_EPSILON));

    gobot::Ref<gobot::BoxMesh> instanced_mesh = gobot::dynamic_pointer_cast<gobot::BoxMesh>(instanced_box->GetMesh());
    ASSERT_TRUE(instanced_mesh.IsValid());
    EXPECT_TRUE(instanced_mesh->GetSize().isApprox(gobot::Vector3(2.0f, 3.0f, 4.0f), CMP_EPSILON));

    gobot::Object::Delete(root);
    gobot::Object::Delete(instance);
}

TEST_F(TestResourceFormatScene, packed_scene_round_trips_collision_shape_resource) {
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("RobotRoot");

    auto* collision_shape = gobot::Object::New<gobot::CollisionShape3D>();
    collision_shape->SetName("Collision");
    collision_shape->SetPosition({1.0f, 2.0f, 3.0f});
    collision_shape->SetCollisionLayer(4);
    collision_shape->SetCollisionMask(7);
    collision_shape->SetContactOffset(0.01);
    collision_shape->SetRestOffset(0.008);

    gobot::Ref<gobot::PhysicsMaterial3D> material = gobot::MakeRef<gobot::PhysicsMaterial3D>();
    material->SetSlidingFriction(0.75);
    material->SetRestitution(0.2);
    collision_shape->SetPhysicsMaterial(material);

    gobot::Ref<gobot::CylinderShape3D> cylinder_shape = gobot::MakeRef<gobot::CylinderShape3D>();
    cylinder_shape->SetRadius(0.25f);
    cylinder_shape->SetHeight(2.0f);
    collision_shape->SetShape(cylinder_shape);
    root->AddChild(collision_shape);

    gobot::Ref<gobot::PackedScene> packed_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed_scene->Pack(root));

    USING_ENUM_BITWISE_OPERATORS;
    ASSERT_TRUE(gobot::ResourceSaver::Save(packed_scene, "res://collision_scene.jscn",
                                           gobot::ResourceSaverFlags::ReplaceSubResourcePaths |
                                           gobot::ResourceSaverFlags::ChangePath));

    gobot::Ref<gobot::Resource> loaded_resource = gobot::ResourceLoader::Load(
            "res://collision_scene.jscn", "PackedScene", gobot::ResourceFormatLoader::CacheMode::Ignore);
    ASSERT_TRUE(loaded_resource.IsValid());

    gobot::Ref<gobot::PackedScene> loaded_scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(loaded_resource);
    ASSERT_TRUE(loaded_scene.IsValid());

    gobot::Node* instance = loaded_scene->Instantiate();
    ASSERT_NE(instance, nullptr);

    auto* instanced_root = gobot::Object::PointerCastTo<gobot::Node3D>(instance);
    ASSERT_NE(instanced_root, nullptr);
    ASSERT_EQ(instanced_root->GetChildCount(), 1);

    auto* instanced_collision = gobot::Object::PointerCastTo<gobot::CollisionShape3D>(instanced_root->GetChild(0));
    ASSERT_NE(instanced_collision, nullptr);
    EXPECT_EQ(instanced_collision->GetName(), "Collision");
    EXPECT_TRUE(instanced_collision->GetPosition().isApprox(gobot::Vector3(1.0f, 2.0f, 3.0f), CMP_EPSILON));
    EXPECT_EQ(instanced_collision->GetCollisionLayer(), 4u);
    EXPECT_EQ(instanced_collision->GetCollisionMask(), 7u);
    EXPECT_NEAR(instanced_collision->GetContactOffset(), 0.01, 1.0e-6);
    EXPECT_NEAR(instanced_collision->GetRestOffset(), 0.008, 1.0e-6);
    ASSERT_TRUE(instanced_collision->GetPhysicsMaterial().IsValid());
    EXPECT_DOUBLE_EQ(instanced_collision->GetPhysicsMaterial()->GetSlidingFriction(), 0.75);
    EXPECT_NEAR(instanced_collision->GetPhysicsMaterial()->GetRestitution(), 0.2, 1.0e-6);

    gobot::Ref<gobot::CylinderShape3D> instanced_shape =
            gobot::dynamic_pointer_cast<gobot::CylinderShape3D>(instanced_collision->GetShape());
    ASSERT_TRUE(instanced_shape.IsValid());
    EXPECT_FLOAT_EQ(instanced_shape->GetRadius(), 0.25f);
    EXPECT_FLOAT_EQ(instanced_shape->GetHeight(), 2.0f);

    gobot::Object::Delete(root);
    gobot::Object::Delete(instance);
}

TEST_F(TestResourceFormatScene, packed_scene_round_trips_link_inertial_orientation) {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("InertialBot");

    auto* base_link = gobot::Object::New<gobot::Link3D>();
    base_link->SetName("base");
    base_link->SetHasInertial(true);
    base_link->SetMass(2.0);
    base_link->SetCenterOfMass({0.1, 0.2, 0.3});
    base_link->SetInertiaOrientation(gobot::Quaternion(0.5, 0.5, -0.5, 0.5));
    base_link->SetInertiaDiagonal({1.0, 2.0, 3.0});
    robot->AddChild(base_link);

    gobot::Ref<gobot::PackedScene> packed_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed_scene->Pack(robot));

    USING_ENUM_BITWISE_OPERATORS;
    ASSERT_TRUE(gobot::ResourceSaver::Save(packed_scene, "res://inertial_scene.jscn",
                                           gobot::ResourceSaverFlags::ReplaceSubResourcePaths |
                                           gobot::ResourceSaverFlags::ChangePath));

    gobot::Ref<gobot::Resource> loaded_resource = gobot::ResourceLoader::Load(
            "res://inertial_scene.jscn", "PackedScene", gobot::ResourceFormatLoader::CacheMode::Ignore);
    ASSERT_TRUE(loaded_resource.IsValid());
    gobot::Ref<gobot::PackedScene> loaded_scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(loaded_resource);
    ASSERT_TRUE(loaded_scene.IsValid());

    gobot::Node* instance = loaded_scene->Instantiate();
    ASSERT_NE(instance, nullptr);
    auto* loaded_robot = gobot::Object::PointerCastTo<gobot::Robot3D>(instance);
    ASSERT_NE(loaded_robot, nullptr);
    ASSERT_EQ(loaded_robot->GetChildCount(), 1);

    auto* loaded_link = gobot::Object::PointerCastTo<gobot::Link3D>(loaded_robot->GetChild(0));
    ASSERT_NE(loaded_link, nullptr);
    EXPECT_TRUE(loaded_link->HasInertial());
    EXPECT_NEAR(loaded_link->GetMass(), 2.0, 1.0e-9);
    EXPECT_TRUE(loaded_link->GetCenterOfMass().isApprox(gobot::Vector3(0.1, 0.2, 0.3), CMP_EPSILON));
    EXPECT_TRUE(loaded_link->GetInertiaOrientation().isApprox(gobot::Quaternion(0.5, 0.5, -0.5, 0.5), CMP_EPSILON));
    EXPECT_TRUE(loaded_link->GetInertiaDiagonal().isApprox(gobot::Vector3(1.0, 2.0, 3.0), CMP_EPSILON));

    gobot::Object::Delete(robot);
    gobot::Object::Delete(instance);
}

TEST_F(TestResourceFormatScene, packed_scene_round_trips_sensor_nodes_under_link) {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("SensorBot");

    auto* base_link = gobot::Object::New<gobot::Link3D>();
    base_link->SetName("base");
    robot->AddChild(base_link);

    auto* imu = gobot::Object::New<gobot::IMUSensor3D>();
    imu->SetName("imu");
    imu->SetPosition({0.1, 0.2, 0.3});
    imu->SetSensorPeriod(0.005);
    imu->SetNoiseStddev(0.01);
    imu->SetVisualizeDebug(true);
    base_link->AddChild(imu);

    auto* angular_momentum = gobot::Object::New<gobot::AngularMomentumSensor3D>();
    angular_momentum->SetName("root_angmom");
    angular_momentum->SetSensorPeriod(0.02);
    angular_momentum->SetPosition({0.0, 0.1, 0.0});
    base_link->AddChild(angular_momentum);

    auto* contact = gobot::Object::New<gobot::ContactSensor3D>();
    contact->SetName("foot_contact");
    contact->SetEnabled(false);
    contact->SetRadius(0.04);
    contact->SetMinThreshold(0.2);
    contact->SetMaxThreshold(50.0);
    contact->SetPosition({0.0, 0.0, -0.2});
    base_link->AddChild(contact);

    gobot::Ref<gobot::PackedScene> packed_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed_scene->Pack(robot));

    USING_ENUM_BITWISE_OPERATORS;
    ASSERT_TRUE(gobot::ResourceSaver::Save(packed_scene, "res://sensor_scene.jscn",
                                           gobot::ResourceSaverFlags::ReplaceSubResourcePaths |
                                           gobot::ResourceSaverFlags::ChangePath));

    gobot::Ref<gobot::Resource> loaded_resource = gobot::ResourceLoader::Load(
            "res://sensor_scene.jscn", "PackedScene", gobot::ResourceFormatLoader::CacheMode::Ignore);
    ASSERT_TRUE(loaded_resource.IsValid());
    gobot::Ref<gobot::PackedScene> loaded_scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(loaded_resource);
    ASSERT_TRUE(loaded_scene.IsValid());

    gobot::Node* instance = loaded_scene->Instantiate();
    ASSERT_NE(instance, nullptr);
    auto* loaded_robot = gobot::Object::PointerCastTo<gobot::Robot3D>(instance);
    ASSERT_NE(loaded_robot, nullptr);
    ASSERT_EQ(loaded_robot->GetChildCount(), 1);

    auto* loaded_link = gobot::Object::PointerCastTo<gobot::Link3D>(loaded_robot->GetChild(0));
    ASSERT_NE(loaded_link, nullptr);
    ASSERT_EQ(loaded_link->GetChildCount(), 3);

    auto* loaded_imu = gobot::Object::PointerCastTo<gobot::IMUSensor3D>(loaded_link->GetChild(0));
    ASSERT_NE(loaded_imu, nullptr);
    EXPECT_EQ(loaded_imu->GetName(), "imu");
    EXPECT_TRUE(loaded_imu->GetPosition().isApprox(gobot::Vector3(0.1, 0.2, 0.3), CMP_EPSILON));
    EXPECT_NEAR(loaded_imu->GetSensorPeriod(), 0.005, 1.0e-6);
    EXPECT_NEAR(loaded_imu->GetNoiseStddev(), 0.01, 1.0e-6);
    EXPECT_TRUE(loaded_imu->ShouldVisualizeDebug());

    auto* loaded_angular_momentum =
            gobot::Object::PointerCastTo<gobot::AngularMomentumSensor3D>(loaded_link->GetChild(1));
    ASSERT_NE(loaded_angular_momentum, nullptr);
    EXPECT_EQ(loaded_angular_momentum->GetName(), "root_angmom");
    EXPECT_NEAR(loaded_angular_momentum->GetSensorPeriod(), 0.02, 1.0e-6);
    EXPECT_TRUE(loaded_angular_momentum->GetPosition().isApprox(gobot::Vector3(0.0, 0.1, 0.0), CMP_EPSILON));

    auto* loaded_contact = gobot::Object::PointerCastTo<gobot::ContactSensor3D>(loaded_link->GetChild(2));
    ASSERT_NE(loaded_contact, nullptr);
    EXPECT_EQ(loaded_contact->GetName(), "foot_contact");
    EXPECT_FALSE(loaded_contact->IsEnabled());
    EXPECT_NEAR(loaded_contact->GetRadius(), 0.04, 1.0e-6);
    EXPECT_NEAR(loaded_contact->GetMinThreshold(), 0.2, 1.0e-6);
    EXPECT_NEAR(loaded_contact->GetMaxThreshold(), 50.0, 1.0e-6);
    EXPECT_TRUE(loaded_contact->GetPosition().isApprox(gobot::Vector3(0.0, 0.0, -0.2), CMP_EPSILON));

    gobot::Object::Delete(robot);
    gobot::Object::Delete(instance);
}

TEST_F(TestResourceFormatScene, packed_scene_round_trips_actuator_and_sensor_noise_resources) {
    auto* root = gobot::Object::New<gobot::Node>();
    root->SetName("PhysicsResources");

    auto* joint = gobot::Object::New<gobot::Joint3D>();
    joint->SetName("joint");
    gobot::Ref<gobot::JointActuatorConfig> actuator =
            gobot::MakeRef<gobot::JointActuatorConfig>();
    actuator->SetCommandDelaySteps(3);
    actuator->SetCommandDeadband(0.02);
    actuator->SetCommandSlewRate(4.0);
    actuator->SetStrengthScale(0.8);
    actuator->SetMotorVelocityLimit(12.0);
    actuator->SetMotorStallEffort(25.0);
    joint->SetActuatorConfig(actuator);
    root->AddChild(joint);

    auto* sensor = gobot::Object::New<gobot::IMUSensor3D>();
    sensor->SetName("imu");
    gobot::Ref<gobot::SensorNoiseModel> noise =
            gobot::MakeRef<gobot::SensorNoiseModel>();
    noise->SetWhiteNoiseStddev(0.01);
    noise->SetBiasMean(0.1);
    noise->SetBiasStddev(0.02);
    noise->SetRandomWalkStddev(0.003);
    noise->SetQuantizationStep(0.005);
    noise->SetClipMin(-2.0);
    noise->SetClipMax(2.0);
    noise->SetSeedOffset(17);
    sensor->SetNoiseModel(noise);
    root->AddChild(sensor);

    gobot::Ref<gobot::PackedScene> packed = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed->Pack(root));
    USING_ENUM_BITWISE_OPERATORS;
    ASSERT_TRUE(gobot::ResourceSaver::Save(
            packed,
            "res://physics_resources.jscn",
            gobot::ResourceSaverFlags::ReplaceSubResourcePaths |
                    gobot::ResourceSaverFlags::ChangePath));

    gobot::Ref<gobot::PackedScene> loaded =
            gobot::dynamic_pointer_cast<gobot::PackedScene>(
                    gobot::ResourceLoader::Load(
                            "res://physics_resources.jscn",
                            "PackedScene",
                            gobot::ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(loaded.IsValid());
    gobot::Node* instance = loaded->Instantiate();
    ASSERT_NE(instance, nullptr);

    auto* loaded_joint = gobot::Object::PointerCastTo<gobot::Joint3D>(
            instance->GetChild(0));
    ASSERT_NE(loaded_joint, nullptr);
    ASSERT_TRUE(loaded_joint->GetActuatorConfig().IsValid());
    EXPECT_EQ(loaded_joint->GetActuatorConfig()->GetCommandDelaySteps(), 3u);
    EXPECT_NEAR(loaded_joint->GetActuatorConfig()->GetCommandDeadband(), 0.02, 1.0e-6);
    EXPECT_NEAR(loaded_joint->GetActuatorConfig()->GetCommandSlewRate(), 4.0, 1.0e-6);
    EXPECT_NEAR(loaded_joint->GetActuatorConfig()->GetStrengthScale(), 0.8, 1.0e-6);
    EXPECT_NEAR(loaded_joint->GetActuatorConfig()->GetMotorVelocityLimit(), 12.0, 1.0e-6);
    EXPECT_NEAR(loaded_joint->GetActuatorConfig()->GetMotorStallEffort(), 25.0, 1.0e-6);

    auto* loaded_sensor = gobot::Object::PointerCastTo<gobot::IMUSensor3D>(
            instance->GetChild(1));
    ASSERT_NE(loaded_sensor, nullptr);
    ASSERT_TRUE(loaded_sensor->GetNoiseModel().IsValid());
    EXPECT_NEAR(loaded_sensor->GetNoiseModel()->GetWhiteNoiseStddev(), 0.01, 1.0e-6);
    EXPECT_NEAR(loaded_sensor->GetNoiseModel()->GetBiasMean(), 0.1, 1.0e-6);
    EXPECT_NEAR(loaded_sensor->GetNoiseModel()->GetBiasStddev(), 0.02, 1.0e-6);
    EXPECT_NEAR(loaded_sensor->GetNoiseModel()->GetRandomWalkStddev(), 0.003, 1.0e-6);
    EXPECT_NEAR(loaded_sensor->GetNoiseModel()->GetQuantizationStep(), 0.005, 1.0e-6);
    EXPECT_NEAR(loaded_sensor->GetNoiseModel()->GetClipMin(), -2.0, 1.0e-6);
    EXPECT_NEAR(loaded_sensor->GetNoiseModel()->GetClipMax(), 2.0, 1.0e-6);
    EXPECT_EQ(loaded_sensor->GetNoiseModel()->GetSeedOffset(), 17u);

    gobot::Object::Delete(root);
    gobot::Object::Delete(instance);
}

TEST_F(TestResourceFormatScene, packed_scene_save_load_instantiate_repack_keeps_core_json_semantics) {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("RoundTripBot");

    auto* base_link = gobot::Object::New<gobot::Link3D>();
    base_link->SetName("base");
    base_link->SetPosition({0.1, 0.2, 0.3});
    robot->AddChild(base_link);

    auto* imu = gobot::Object::New<gobot::IMUSensor3D>();
    imu->SetName("imu");
    imu->SetSensorPeriod(0.01);
    imu->SetNoiseStddev(0.02);
    base_link->AddChild(imu);

    auto* angular_momentum = gobot::Object::New<gobot::AngularMomentumSensor3D>();
    angular_momentum->SetName("root_angmom");
    base_link->AddChild(angular_momentum);

    auto* contact = gobot::Object::New<gobot::ContactSensor3D>();
    contact->SetName("foot_contact");
    contact->SetPosition({0.0, 0.0, -0.25});
    contact->SetRadius(0.05);
    contact->SetMinThreshold(0.1);
    contact->SetMaxThreshold(20.0);
    base_link->AddChild(contact);

    gobot::Ref<gobot::PackedScene> first_pack = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(first_pack->Pack(robot));

    USING_ENUM_BITWISE_OPERATORS;
    ASSERT_TRUE(gobot::ResourceSaver::Save(first_pack, "res://round_trip_first.jscn",
                                           gobot::ResourceSaverFlags::ReplaceSubResourcePaths |
                                           gobot::ResourceSaverFlags::ChangePath));

    gobot::Ref<gobot::PackedScene> loaded_scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(
            gobot::ResourceLoader::Load("res://round_trip_first.jscn",
                                        "PackedScene",
                                        gobot::ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(loaded_scene.IsValid());
    gobot::Node* instance = loaded_scene->Instantiate();
    ASSERT_NE(instance, nullptr);

    gobot::Ref<gobot::PackedScene> second_pack = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(second_pack->Pack(instance));
    ASSERT_TRUE(gobot::ResourceSaver::Save(second_pack, "res://round_trip_second.jscn",
                                           gobot::ResourceSaverFlags::ReplaceSubResourcePaths |
                                           gobot::ResourceSaverFlags::ChangePath));

    EXPECT_EQ(CoreSceneJson(LoadJsonFile("/tmp/test_project/round_trip_first.jscn")),
              CoreSceneJson(LoadJsonFile("/tmp/test_project/round_trip_second.jscn")));

    gobot::Object::Delete(robot);
    gobot::Object::Delete(instance);
}

TEST_F(TestResourceFormatScene, packed_scene_round_trips_node_python_script_resource) {
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("ScriptedRobot");

    gobot::Ref<gobot::PythonScript> script = gobot::MakeRef<gobot::PythonScript>();
    script->SetSourceCode("def reset(env):\n    return None\n");
    root->SetScript(script);

    gobot::Ref<gobot::PackedScene> packed_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed_scene->Pack(root));

    USING_ENUM_BITWISE_OPERATORS;
    ASSERT_TRUE(gobot::ResourceSaver::Save(packed_scene, "res://scripted_robot.jscn",
                                           gobot::ResourceSaverFlags::ReplaceSubResourcePaths |
                                           gobot::ResourceSaverFlags::ChangePath));

    gobot::Ref<gobot::Resource> loaded_resource = gobot::ResourceLoader::Load(
            "res://scripted_robot.jscn", "PackedScene", gobot::ResourceFormatLoader::CacheMode::Ignore);
    ASSERT_TRUE(loaded_resource.IsValid());

    gobot::Ref<gobot::PackedScene> loaded_scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(loaded_resource);
    ASSERT_TRUE(loaded_scene.IsValid());

    gobot::Node* instance = loaded_scene->Instantiate();
    ASSERT_NE(instance, nullptr);

    gobot::Ref<gobot::PythonScript> loaded_script =
            gobot::dynamic_pointer_cast<gobot::PythonScript>(instance->GetScript());
    ASSERT_TRUE(loaded_script.IsValid());
    EXPECT_EQ(loaded_script->GetSourceCode(), "def reset(env):\n    return None\n");

    gobot::Object::Delete(root);
    gobot::Object::Delete(instance);
}

TEST_F(TestResourceFormatScene, packed_scene_saves_external_node_python_script_reference) {
    std::filesystem::create_directories("/tmp/test_project/scripts");
    {
        std::ofstream output("/tmp/test_project/scripts/controller.py", std::ios::out | std::ios::trunc);
        output << "import gobot\n\nclass Script(gobot.NodeScript):\n    pass\n";
    }

    gobot::Ref<gobot::Resource> script_resource =
            gobot::ResourceLoader::Load("res://scripts/controller.py",
                                        "PythonScript",
                                        gobot::ResourceFormatLoader::CacheMode::Replace);
    gobot::Ref<gobot::PythonScript> script =
            gobot::dynamic_pointer_cast<gobot::PythonScript>(script_resource);
    ASSERT_TRUE(script.IsValid());
    EXPECT_EQ(script->GetPath(), "res://scripts/controller.py");

    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("ScriptedRobot");
    root->SetScript(script);

    gobot::Ref<gobot::PackedScene> packed_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed_scene->Pack(root));

    USING_ENUM_BITWISE_OPERATORS;
    ASSERT_TRUE(gobot::ResourceSaver::Save(packed_scene, "res://scripted_robot_external.jscn",
                                           gobot::ResourceSaverFlags::ReplaceSubResourcePaths |
                                           gobot::ResourceSaverFlags::ChangePath));

    std::ifstream saved_file("/tmp/test_project/scripted_robot_external.jscn");
    ASSERT_TRUE(saved_file.is_open());
    gobot::Json saved_json;
    saved_file >> saved_json;
    ASSERT_TRUE(saved_json.contains("__EXT_RESOURCES__"));
    ASSERT_EQ(saved_json["__EXT_RESOURCES__"].size(), 1);
    EXPECT_EQ(saved_json["__EXT_RESOURCES__"][0]["__PATH__"], "res://scripts/controller.py");

    gobot::Ref<gobot::Resource> loaded_resource = gobot::ResourceLoader::Load(
            "res://scripted_robot_external.jscn", "PackedScene", gobot::ResourceFormatLoader::CacheMode::Ignore);
    gobot::Ref<gobot::PackedScene> loaded_scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(loaded_resource);
    ASSERT_TRUE(loaded_scene.IsValid());

    gobot::Node* instance = loaded_scene->Instantiate();
    ASSERT_NE(instance, nullptr);
    gobot::Ref<gobot::PythonScript> loaded_script =
            gobot::dynamic_pointer_cast<gobot::PythonScript>(instance->GetScript());
    ASSERT_TRUE(loaded_script.IsValid());
    EXPECT_EQ(loaded_script->GetPath(), "res://scripts/controller.py");

    gobot::Object::Delete(root);
    gobot::Object::Delete(instance);
}

TEST_F(TestResourceFormatScene, packed_scene_saves_child_scene_as_external_instance) {
    auto* child_root = gobot::Object::New<gobot::Node3D>();
    child_root->SetName("RobotAsset");

    auto* child_mesh = gobot::Object::New<gobot::MeshInstance3D>();
    child_mesh->SetName("AssetMesh");
    child_mesh->SetPosition({1.0f, 2.0f, 3.0f});
    child_root->AddChild(child_mesh);

    gobot::Ref<gobot::PackedScene> child_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(child_scene->Pack(child_root));

    USING_ENUM_BITWISE_OPERATORS;
    ASSERT_TRUE(gobot::ResourceSaver::Save(child_scene, "res://robot_asset.jscn",
                                           gobot::ResourceSaverFlags::ReplaceSubResourcePaths |
                                           gobot::ResourceSaverFlags::ChangePath));
    child_scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(
            gobot::ResourceLoader::Load("res://robot_asset.jscn", "PackedScene"));
    ASSERT_TRUE(child_scene.IsValid());
    EXPECT_EQ(child_scene->GetPath(), "res://robot_asset.jscn");

    auto* parent_root = gobot::Object::New<gobot::Node3D>();
    parent_root->SetName("World");

    gobot::Node* child_instance_node = child_scene->Instantiate();
    ASSERT_NE(child_instance_node, nullptr);
    auto* child_instance_root = gobot::Object::PointerCastTo<gobot::Node3D>(child_instance_node);
    ASSERT_NE(child_instance_root, nullptr);
    child_instance_root->SetName("robot");
    child_instance_root->SetPosition({4.0f, 5.0f, 6.0f});
    child_instance_root->SetSceneInstance(child_scene);
    parent_root->AddChild(child_instance_root);

    gobot::Ref<gobot::PackedScene> parent_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(parent_scene->Pack(parent_root));
    ASSERT_EQ(parent_scene->GetState()->GetNodeCount(), 2);
    ASSERT_TRUE(parent_scene->GetState()->GetNodeInstance(1).IsValid());

    ASSERT_TRUE(gobot::ResourceSaver::Save(parent_scene, "res://world_with_instance.jscn",
                                           gobot::ResourceSaverFlags::ReplaceSubResourcePaths |
                                           gobot::ResourceSaverFlags::ChangePath));

    std::ifstream input("/tmp/test_project/world_with_instance.jscn");
    ASSERT_TRUE(input.is_open());
    gobot::Json saved_json;
    input >> saved_json;
    ASSERT_EQ(saved_json["__EXT_RESOURCES__"].size(), 1);
    EXPECT_EQ(saved_json["__EXT_RESOURCES__"][0]["__PATH__"], "res://robot_asset.jscn");
    ASSERT_EQ(saved_json["__NODES__"].size(), 2);
    EXPECT_TRUE(saved_json["__NODES__"][1].contains("instance"));
    EXPECT_EQ(saved_json["__NODES__"][1]["name"], "robot");

    gobot::Ref<gobot::Resource> loaded_resource = gobot::ResourceLoader::Load(
            "res://world_with_instance.jscn", "PackedScene", gobot::ResourceFormatLoader::CacheMode::Ignore);
    ASSERT_TRUE(loaded_resource.IsValid());

    gobot::Ref<gobot::PackedScene> loaded_scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(loaded_resource);
    ASSERT_TRUE(loaded_scene.IsValid());
    ASSERT_EQ(loaded_scene->GetState()->GetNodeCount(), 2);
    ASSERT_TRUE(loaded_scene->GetState()->GetNodeInstance(1).IsValid());

    gobot::Node* loaded_instance = loaded_scene->Instantiate();
    ASSERT_NE(loaded_instance, nullptr);
    auto* loaded_root = gobot::Object::PointerCastTo<gobot::Node3D>(loaded_instance);
    ASSERT_NE(loaded_root, nullptr);
    ASSERT_EQ(loaded_root->GetChildCount(), 1);

    auto* loaded_robot = gobot::Object::PointerCastTo<gobot::Node3D>(loaded_root->GetChild(0));
    ASSERT_NE(loaded_robot, nullptr);
    EXPECT_EQ(loaded_robot->GetName(), "robot");
    EXPECT_TRUE(loaded_robot->GetPosition().isApprox(gobot::Vector3(4.0f, 5.0f, 6.0f), CMP_EPSILON));
    ASSERT_EQ(loaded_robot->GetChildCount(), 1);
    EXPECT_EQ(loaded_robot->GetChild(0)->GetName(), "AssetMesh");
    EXPECT_TRUE(loaded_robot->GetSceneInstance().IsValid());

    gobot::Object::Delete(child_root);
    gobot::Object::Delete(parent_root);
    gobot::Object::Delete(loaded_instance);
}

TEST_F(TestResourceFormatScene, packed_scene_subresources_do_not_serialize_resource_path) {
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("World");

    auto* visual = gobot::Object::New<gobot::MeshInstance3D>();
    visual->SetName("Box");
    visual->SetMesh(gobot::MakeRef<gobot::BoxMesh>());
    root->AddChild(visual);

    gobot::Ref<gobot::PackedScene> scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(scene->Pack(root));

    USING_ENUM_BITWISE_OPERATORS;
    ASSERT_TRUE(gobot::ResourceSaver::Save(scene, "res://subresource_path_scene.jscn",
                                           gobot::ResourceSaverFlags::ReplaceSubResourcePaths |
                                           gobot::ResourceSaverFlags::ChangePath));

    std::ifstream input("/tmp/test_project/subresource_path_scene.jscn");
    ASSERT_TRUE(input.is_open());
    gobot::Json saved_json;
    input >> saved_json;

    ASSERT_TRUE(saved_json.contains("__SUB_RESOURCES__"));
    ASSERT_FALSE(saved_json["__SUB_RESOURCES__"].empty());
    for (const auto& sub_resource : saved_json["__SUB_RESOURCES__"]) {
        EXPECT_FALSE(sub_resource.contains("resource_path")) << sub_resource.dump(4);
    }

    gobot::Object::Delete(root);
}

TEST_F(TestResourceFormatScene, packed_scene_instance_node_is_serialized_as_black_box_boundary) {
    auto* child_root = gobot::Object::New<gobot::Node3D>();
    child_root->SetName("RobotAsset");

    auto* child_mesh = gobot::Object::New<gobot::MeshInstance3D>();
    child_mesh->SetName("InternalAssetMesh");
    child_root->AddChild(child_mesh);

    gobot::Ref<gobot::PackedScene> child_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(child_scene->Pack(child_root));

    USING_ENUM_BITWISE_OPERATORS;
    ASSERT_TRUE(gobot::ResourceSaver::Save(child_scene, "res://black_box_robot_asset.jscn",
                                           gobot::ResourceSaverFlags::ReplaceSubResourcePaths |
                                           gobot::ResourceSaverFlags::ChangePath));

    child_scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(
            gobot::ResourceLoader::Load("res://black_box_robot_asset.jscn", "PackedScene",
                                        gobot::ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(child_scene.IsValid());
    ASSERT_EQ(child_scene->GetState()->GetNodeCount(), 2);

    auto* world_root = gobot::Object::New<gobot::Node3D>();
    world_root->SetName("World");

    gobot::Node* instance_node = child_scene->Instantiate();
    ASSERT_NE(instance_node, nullptr);
    auto* instance_root = gobot::Object::PointerCastTo<gobot::Node3D>(instance_node);
    ASSERT_NE(instance_root, nullptr);
    instance_root->SetName("RobotInWorld");
    instance_root->SetPosition({7.0f, 8.0f, 9.0f});
    instance_root->SetSceneInstance(child_scene);
    world_root->AddChild(instance_root);

    gobot::Ref<gobot::PackedScene> world_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(world_scene->Pack(world_root));

    ASSERT_EQ(world_scene->GetState()->GetNodeCount(), 2);
    const gobot::SceneState::NodeData* instance_data = world_scene->GetState()->GetNodeData(1);
    ASSERT_NE(instance_data, nullptr);
    EXPECT_EQ(instance_data->name, "RobotInWorld");
    EXPECT_TRUE(instance_data->instance.IsValid());

    for (std::size_t i = 0; i < world_scene->GetState()->GetNodeCount(); ++i) {
        const gobot::SceneState::NodeData* node_data = world_scene->GetState()->GetNodeData(i);
        ASSERT_NE(node_data, nullptr);
        EXPECT_NE(node_data->name, "InternalAssetMesh");
    }

    bool stored_position = false;
    for (const auto& property : instance_data->properties) {
        if (property.name == "position") {
            gobot::Vector3 position = property.value.convert<gobot::Vector3>();
            EXPECT_TRUE(position.isApprox(gobot::Vector3(7.0f, 8.0f, 9.0f), CMP_EPSILON));
            stored_position = true;
        }
    }
    EXPECT_TRUE(stored_position);

    gobot::Object::Delete(child_root);
    gobot::Object::Delete(world_root);
}

TEST_F(TestResourceFormatScene, packed_scene_rejects_instance_without_resource_path) {
    auto* child_root = gobot::Object::New<gobot::Node3D>();
    child_root->SetName("UnsavedAsset");
    gobot::Ref<gobot::PackedScene> child_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(child_scene->Pack(child_root));
    ASSERT_TRUE(child_scene->GetPath().empty());

    auto* parent_root = gobot::Object::New<gobot::Node3D>();
    parent_root->SetName("World");
    auto* child_instance = gobot::Object::New<gobot::Node3D>();
    child_instance->SetName("UnsavedAssetInstance");
    child_instance->SetSceneInstance(child_scene);
    parent_root->AddChild(child_instance);

    gobot::Ref<gobot::PackedScene> parent_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(parent_scene->Pack(parent_root));

    USING_ENUM_BITWISE_OPERATORS;
    EXPECT_FALSE(gobot::ResourceSaver::Save(parent_scene, "res://invalid_world_with_instance.jscn",
                                            gobot::ResourceSaverFlags::ReplaceSubResourcePaths |
                                            gobot::ResourceSaverFlags::ChangePath));

    gobot::Object::Delete(child_root);
    gobot::Object::Delete(parent_root);
}

TEST_F(TestResourceFormatScene, malformed_external_resource_path_fails_without_throwing) {
    const std::string malformed_path = "/tmp/test_project/malformed_instance.jscn";
    std::ofstream output(malformed_path);
    ASSERT_TRUE(output.is_open());
    output << R"json({
        "__EXT_RESOURCES__": [
            {
                "__ID__": "MissingPath",
                "__PATH__": "",
                "__TYPE__": "PackedScene"
            }
        ],
        "__META_TYPE__": "SCENE",
        "__NODES__": [
            {
                "instance": "ExtResource(MissingPath)",
                "name": "Broken",
                "parent": -1,
                "properties": {},
                "type": "Node3D"
            }
        ],
        "__TYPE__": "PackedScene",
        "__VERSION__": 3
    })json";
    output.close();

    EXPECT_NO_THROW({
        gobot::Ref<gobot::Resource> loaded = gobot::ResourceLoader::Load(
                "res://malformed_instance.jscn", "PackedScene", gobot::ResourceFormatLoader::CacheMode::Ignore);
        EXPECT_FALSE(loaded.IsValid());
    });
}

TEST_F(TestResourceFormatScene, packed_scene_round_trips_mesh_with_null_material_and_surface_color) {
    gobot::Ref<gobot::BoxMesh> mesh = gobot::MakeRef<gobot::BoxMesh>();
    mesh->SetSize({1.0f, 2.0f, 3.0f});
    mesh->SetPath("res://external_visual_mesh.jres", true);

    USING_ENUM_BITWISE_OPERATORS;
    ASSERT_TRUE(gobot::ResourceSaver::Save(mesh, "res://external_visual_mesh.jres",
                                           gobot::ResourceSaverFlags::ReplaceSubResourcePaths));

    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("Robot");

    auto* visual = gobot::Object::New<gobot::MeshInstance3D>();
    visual->SetName("visual");
    visual->SetMesh(mesh);
    visual->SetMaterial({});
    visual->SetSurfaceColor({0.9f, 0.2f, 0.3f, 1.0f});
    root->AddChild(visual);

    gobot::Ref<gobot::PackedScene> packed_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed_scene->Pack(root));
    ASSERT_TRUE(gobot::ResourceSaver::Save(packed_scene, "res://visual_null_material.jscn",
                                           gobot::ResourceSaverFlags::ReplaceSubResourcePaths |
                                           gobot::ResourceSaverFlags::ChangePath));

    gobot::Ref<gobot::Resource> loaded_resource = gobot::ResourceLoader::Load(
            "res://visual_null_material.jscn", "PackedScene", gobot::ResourceFormatLoader::CacheMode::Ignore);
    ASSERT_TRUE(loaded_resource.IsValid());

    gobot::Ref<gobot::PackedScene> loaded_scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(loaded_resource);
    ASSERT_TRUE(loaded_scene.IsValid());

    gobot::Node* instance = loaded_scene->Instantiate();
    ASSERT_NE(instance, nullptr);
    ASSERT_EQ(instance->GetChildCount(), 1);

    auto* loaded_visual = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(instance->GetChild(0));
    ASSERT_NE(loaded_visual, nullptr);
    EXPECT_TRUE(loaded_visual->GetMesh().IsValid());
    EXPECT_FALSE(loaded_visual->GetMaterial().IsValid());
    EXPECT_FLOAT_EQ(loaded_visual->GetSurfaceColor().red(), 0.9f);
    EXPECT_FLOAT_EQ(loaded_visual->GetSurfaceColor().green(), 0.2f);
    EXPECT_FLOAT_EQ(loaded_visual->GetSurfaceColor().blue(), 0.3f);

    gobot::Object::Delete(root);
    gobot::Object::Delete(instance);
}

TEST_F(TestResourceFormatScene, external_mesh_material_round_trips_as_shared_mesh_material) {
    gobot::Ref<gobot::ArrayMesh> mesh = gobot::MakeRef<gobot::ArrayMesh>();

    gobot::Ref<gobot::PBRMaterial3D> material = gobot::MakeRef<gobot::PBRMaterial3D>();
    material->SetAlbedo({0.15f, 0.35f, 0.85f, 1.0f});
    material->SetRoughness(0.25f);
    mesh->SetMaterial(material);
    mesh->SetPath("res://external_array_mesh.jres", true);

    USING_ENUM_BITWISE_OPERATORS;
    ASSERT_TRUE(gobot::ResourceSaver::Save(mesh, "res://external_array_mesh.jres",
                                           gobot::ResourceSaverFlags::ReplaceSubResourcePaths));

    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("Scene");

    auto* visual = gobot::Object::New<gobot::MeshInstance3D>();
    visual->SetName("visual");
    visual->SetMesh(mesh);
    root->AddChild(visual);

    gobot::Ref<gobot::PackedScene> packed_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed_scene->Pack(root));
    ASSERT_TRUE(gobot::ResourceSaver::Save(packed_scene, "res://external_mesh_material_override.jscn",
                                           gobot::ResourceSaverFlags::ReplaceSubResourcePaths |
                                           gobot::ResourceSaverFlags::ChangePath));

    gobot::Ref<gobot::Resource> loaded_resource = gobot::ResourceLoader::Load(
            "res://external_mesh_material_override.jscn", "PackedScene", gobot::ResourceFormatLoader::CacheMode::Ignore);
    ASSERT_TRUE(loaded_resource.IsValid());

    gobot::Ref<gobot::PackedScene> loaded_scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(loaded_resource);
    ASSERT_TRUE(loaded_scene.IsValid());

    gobot::Node* instance = loaded_scene->Instantiate();
    ASSERT_NE(instance, nullptr);

    auto* loaded_visual = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(instance->GetChild(0));
    ASSERT_NE(loaded_visual, nullptr);
    EXPECT_TRUE(loaded_visual->GetMesh().IsValid());
    EXPECT_FALSE(loaded_visual->GetMaterial().IsValid());

    gobot::Ref<gobot::ArrayMesh> loaded_mesh =
            gobot::dynamic_pointer_cast<gobot::ArrayMesh>(loaded_visual->GetMesh());
    ASSERT_TRUE(loaded_mesh.IsValid());
    gobot::Ref<gobot::PBRMaterial3D> loaded_material =
            gobot::dynamic_pointer_cast<gobot::PBRMaterial3D>(loaded_mesh->GetMaterial());
    ASSERT_TRUE(loaded_material.IsValid());
    EXPECT_FLOAT_EQ(loaded_material->GetAlbedo().red(), 0.15f);
    EXPECT_FLOAT_EQ(loaded_material->GetAlbedo().green(), 0.35f);
    EXPECT_FLOAT_EQ(loaded_material->GetAlbedo().blue(), 0.85f);
    EXPECT_FLOAT_EQ(loaded_material->GetRoughness(), 0.25f);

    gobot::Object::Delete(root);
    gobot::Object::Delete(instance);
}

TEST_F(TestResourceFormatScene, imported_mesh_material_is_saved_as_mesh_material) {
    gobot::Ref<gobot::ArrayMesh> mesh = gobot::MakeRef<gobot::ArrayMesh>();
    mesh->SetPath("res://assets/H2/meshes/torso_link.stl", true);

    gobot::Ref<gobot::PBRMaterial3D> material = gobot::MakeRef<gobot::PBRMaterial3D>();
    material->SetAlbedo({0.7f, 0.16f, 0.16f, 1.0f});
    mesh->SetMaterial(material);

    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("Scene");

    auto* visual = gobot::Object::New<gobot::MeshInstance3D>();
    visual->SetName("torso_link_visual");
    visual->SetMesh(mesh);
    root->AddChild(visual);

    gobot::Ref<gobot::PackedScene> packed_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed_scene->Pack(root));
    ASSERT_EQ(packed_scene->GetState()->GetNodeCount(), 2);

    const gobot::SceneState::NodeData* visual_data = packed_scene->GetState()->GetNodeData(1);
    ASSERT_NE(visual_data, nullptr);

    gobot::Ref<gobot::PBRMaterial3D> saved_mesh_material;
    for (const auto& property : visual_data->properties) {
        if (property.name == "mesh_material") {
            saved_mesh_material = gobot::dynamic_pointer_cast<gobot::PBRMaterial3D>(
                    property.value.convert<gobot::Ref<gobot::Resource>>());
            break;
        }
    }

    ASSERT_TRUE(saved_mesh_material.IsValid());
    EXPECT_FLOAT_EQ(saved_mesh_material->GetAlbedo().red(), 0.7f);
    EXPECT_FLOAT_EQ(saved_mesh_material->GetAlbedo().green(), 0.16f);
    EXPECT_FLOAT_EQ(saved_mesh_material->GetAlbedo().blue(), 0.16f);

    gobot::Object::Delete(root);
}

TEST_F(TestResourceFormatScene, imported_mesh_material_and_instance_override_are_distinct) {
    gobot::Ref<gobot::ArrayMesh> mesh = gobot::MakeRef<gobot::ArrayMesh>();
    mesh->SetPath("res://assets/H2/meshes/torso_link.stl", true);

    gobot::Ref<gobot::PBRMaterial3D> mesh_material = gobot::MakeRef<gobot::PBRMaterial3D>();
    mesh_material->SetAlbedo({0.7f, 0.16f, 0.16f, 1.0f});
    mesh->SetMaterial(mesh_material);

    gobot::Ref<gobot::PBRMaterial3D> override_material = gobot::MakeRef<gobot::PBRMaterial3D>();
    override_material->SetAlbedo({0.1f, 0.8f, 0.2f, 1.0f});

    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("Scene");

    auto* visual = gobot::Object::New<gobot::MeshInstance3D>();
    visual->SetName("torso_link_visual");
    visual->SetMesh(mesh);
    visual->SetMaterial(override_material);
    root->AddChild(visual);

    gobot::Ref<gobot::PackedScene> packed_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed_scene->Pack(root));
    ASSERT_EQ(packed_scene->GetState()->GetNodeCount(), 2);

    const gobot::SceneState::NodeData* visual_data = packed_scene->GetState()->GetNodeData(1);
    ASSERT_NE(visual_data, nullptr);

    gobot::Ref<gobot::PBRMaterial3D> saved_mesh_material;
    gobot::Ref<gobot::PBRMaterial3D> saved_override_material;
    for (const auto& property : visual_data->properties) {
        if (property.name == "mesh_material") {
            saved_mesh_material = gobot::dynamic_pointer_cast<gobot::PBRMaterial3D>(
                    property.value.convert<gobot::Ref<gobot::Resource>>());
        } else if (property.name == "material") {
            saved_override_material = gobot::dynamic_pointer_cast<gobot::PBRMaterial3D>(
                    property.value.convert<gobot::Ref<gobot::Resource>>());
        }
    }

    ASSERT_TRUE(saved_mesh_material.IsValid());
    ASSERT_TRUE(saved_override_material.IsValid());
    EXPECT_FLOAT_EQ(saved_mesh_material->GetAlbedo().red(), 0.7f);
    EXPECT_FLOAT_EQ(saved_mesh_material->GetAlbedo().green(), 0.16f);
    EXPECT_FLOAT_EQ(saved_mesh_material->GetAlbedo().blue(), 0.16f);
    EXPECT_FLOAT_EQ(saved_override_material->GetAlbedo().red(), 0.1f);
    EXPECT_FLOAT_EQ(saved_override_material->GetAlbedo().green(), 0.8f);
    EXPECT_FLOAT_EQ(saved_override_material->GetAlbedo().blue(), 0.2f);

    gobot::Node* instance = packed_scene->Instantiate();
    ASSERT_NE(instance, nullptr);

    auto* loaded_visual = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(instance->GetChild(0));
    ASSERT_NE(loaded_visual, nullptr);
    auto loaded_mesh_material = gobot::dynamic_pointer_cast<gobot::PBRMaterial3D>(loaded_visual->GetMeshMaterial());
    auto loaded_override_material = gobot::dynamic_pointer_cast<gobot::PBRMaterial3D>(loaded_visual->GetMaterial());
    ASSERT_TRUE(loaded_mesh_material.IsValid());
    ASSERT_TRUE(loaded_override_material.IsValid());
    EXPECT_FLOAT_EQ(loaded_mesh_material->GetAlbedo().red(), 0.7f);
    EXPECT_FLOAT_EQ(loaded_override_material->GetAlbedo().green(), 0.8f);

    gobot::Object::Delete(root);
    gobot::Object::Delete(instance);
}

TEST_F(TestResourceFormatScene, built_in_mesh_material_and_instance_override_round_trip) {
    gobot::Ref<gobot::BoxMesh> mesh = gobot::MakeRef<gobot::BoxMesh>();
    mesh->SetSize({1.0f, 2.0f, 3.0f});

    gobot::Ref<gobot::PBRMaterial3D> mesh_material = gobot::MakeRef<gobot::PBRMaterial3D>();
    mesh_material->SetAlbedo({0.2f, 0.3f, 0.9f, 1.0f});
    mesh->SetMaterial(mesh_material);

    gobot::Ref<gobot::PBRMaterial3D> override_material = gobot::MakeRef<gobot::PBRMaterial3D>();
    override_material->SetAlbedo({0.9f, 0.5f, 0.1f, 1.0f});
    override_material->SetRoughness(0.4f);

    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("Scene");

    auto* visual = gobot::Object::New<gobot::MeshInstance3D>();
    visual->SetName("box_visual");
    visual->SetMesh(mesh);
    visual->SetMaterial(override_material);
    root->AddChild(visual);

    gobot::Ref<gobot::PackedScene> packed_scene = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed_scene->Pack(root));

    USING_ENUM_BITWISE_OPERATORS;
    ASSERT_TRUE(gobot::ResourceSaver::Save(packed_scene, "res://built_in_mesh_material_override.jscn",
                                           gobot::ResourceSaverFlags::ReplaceSubResourcePaths |
                                           gobot::ResourceSaverFlags::ChangePath));

    gobot::Ref<gobot::Resource> loaded_resource = gobot::ResourceLoader::Load(
            "res://built_in_mesh_material_override.jscn", "PackedScene", gobot::ResourceFormatLoader::CacheMode::Ignore);
    ASSERT_TRUE(loaded_resource.IsValid());

    gobot::Ref<gobot::PackedScene> loaded_scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(loaded_resource);
    ASSERT_TRUE(loaded_scene.IsValid());

    gobot::Node* instance = loaded_scene->Instantiate();
    ASSERT_NE(instance, nullptr);
    ASSERT_EQ(instance->GetChildCount(), 1);

    auto* loaded_visual = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(instance->GetChild(0));
    ASSERT_NE(loaded_visual, nullptr);

    gobot::Ref<gobot::BoxMesh> loaded_mesh = gobot::dynamic_pointer_cast<gobot::BoxMesh>(loaded_visual->GetMesh());
    ASSERT_TRUE(loaded_mesh.IsValid());

    auto loaded_mesh_material = gobot::dynamic_pointer_cast<gobot::PBRMaterial3D>(loaded_mesh->GetMaterial());
    auto loaded_override_material = gobot::dynamic_pointer_cast<gobot::PBRMaterial3D>(loaded_visual->GetMaterial());
    ASSERT_TRUE(loaded_mesh_material.IsValid());
    ASSERT_TRUE(loaded_override_material.IsValid());
    EXPECT_FLOAT_EQ(loaded_mesh_material->GetAlbedo().red(), 0.2f);
    EXPECT_FLOAT_EQ(loaded_mesh_material->GetAlbedo().green(), 0.3f);
    EXPECT_FLOAT_EQ(loaded_mesh_material->GetAlbedo().blue(), 0.9f);
    EXPECT_FLOAT_EQ(loaded_override_material->GetAlbedo().red(), 0.9f);
    EXPECT_FLOAT_EQ(loaded_override_material->GetAlbedo().green(), 0.5f);
    EXPECT_FLOAT_EQ(loaded_override_material->GetAlbedo().blue(), 0.1f);
    EXPECT_FLOAT_EQ(loaded_override_material->GetRoughness(), 0.4f);

    gobot::Object::Delete(root);
    gobot::Object::Delete(instance);
}

TEST_F(TestResourceFormatScene, deformable_round_trips_material_and_uvs_without_runtime_vertices) {
    auto mesh = gobot::MakeRef<gobot::SurfaceMesh>();
    mesh->SetVertices({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}});
    mesh->SetTriangles({0, 1, 2});
    mesh->SetUV0({{0, 0}, {1, 0}, {0, 1}});
    auto material = gobot::MakeRef<gobot::PBRMaterial3D>();
    material->SetRoughness(0.34f);
    auto* body = gobot::Object::New<gobot::DeformableBody3D>();
    body->SetName("Mailer");
    body->SetModel(gobot::DeformableBodyModel::ThinShell);
    body->SetSurfaceMesh(mesh);
    body->SetMaterial(material);
    body->SetRuntimeVertices({{0, 0, 1}, {1, 0, 1}, {0, 1, 1}});
    auto packed = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed->Pack(body));
    ASSERT_TRUE(gobot::ResourceSaver::Save(packed, "res://mailer.jscn"));
    auto loaded = gobot::dynamic_pointer_cast<gobot::PackedScene>(gobot::ResourceLoader::Load(
            "res://mailer.jscn", "PackedScene", gobot::ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(loaded.IsValid());
    auto* restored = gobot::Object::PointerCastTo<gobot::DeformableBody3D>(loaded->Instantiate());
    ASSERT_NE(restored, nullptr);
    EXPECT_EQ(restored->GetSurfaceMesh()->GetUV0(), mesh->GetUV0());
    EXPECT_TRUE(restored->GetRuntimeVertices().empty());
    const auto pbr = gobot::dynamic_pointer_cast<gobot::PBRMaterial3D>(restored->GetMaterial());
    ASSERT_TRUE(pbr.IsValid());
    EXPECT_FLOAT_EQ(pbr->GetRoughness(), 0.34f);
    EXPECT_FLOAT_EQ(restored->GetRenderMesh()->GetVertices()[0].z(), 0);
    gobot::Object::Delete(body);
    gobot::Object::Delete(restored);
}

TEST_F(TestResourceFormatScene, array_mesh_round_trips_multiple_surfaces_and_nested_pbr_assets) {
    auto image = gobot::MakeRef<gobot::Image>(
            2, 1, false, gobot::ImageFormat::RGBA8,
            std::vector<std::uint8_t>{255, 0, 0, 255, 0, 255, 0, 255});
    auto texture = gobot::MakeRef<gobot::Texture2D>(image);
    texture->SetWrapU(gobot::TextureWrap::ClampToEdge);

    auto first_material = gobot::MakeRef<gobot::PBRMaterial3D>();
    first_material->SetAlbedoTexture(texture);
    first_material->SetMetallic(0.35f);
    first_material->SetRoughness(0.65f);

    auto second_material = gobot::MakeRef<gobot::PBRMaterial3D>();
    second_material->SetAlbedo({0.1f, 0.3f, 0.9f, 0.75f});
    second_material->SetAlphaMode(gobot::AlphaMode::Blend);
    second_material->SetDoubleSided(true);

    gobot::MeshSurfaceData first_surface;
    first_surface.vertices = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}};
    first_surface.indices = {0, 1, 2};
    first_surface.uv0 = {{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}};
    first_surface.material = first_material;

    gobot::MeshSurfaceData second_surface;
    second_surface.vertices = {{0.0, 0.0, 1.0}, {1.0, 0.0, 1.0}, {0.0, 1.0, 1.0}};
    second_surface.indices = {0, 1, 2};
    second_surface.material = second_material;

    auto mesh = gobot::MakeRef<gobot::ArrayMesh>();
    mesh->SetSurfaces({first_surface, second_surface});
    const std::uint64_t revision = mesh->GetRevision();
    mesh->SetSurfaces({first_surface, second_surface});
    EXPECT_GT(mesh->GetRevision(), revision);

    USING_ENUM_BITWISE_OPERATORS;
    ASSERT_TRUE(gobot::ResourceSaver::Save(
            mesh, "res://multi_surface_mesh.jres",
            gobot::ResourceSaverFlags::ReplaceSubResourcePaths |
                    gobot::ResourceSaverFlags::ChangePath));

    auto loaded_resource = gobot::ResourceLoader::Load(
            "res://multi_surface_mesh.jres", "ArrayMesh",
            gobot::ResourceFormatLoader::CacheMode::Ignore);
    auto loaded_mesh = gobot::dynamic_pointer_cast<gobot::ArrayMesh>(loaded_resource);
    ASSERT_TRUE(loaded_mesh.IsValid());
    const gobot::MeshSurfaceList surfaces = loaded_mesh->GetSurfaces();
    ASSERT_EQ(surfaces.size(), 2);
    ASSERT_EQ(surfaces[0].uv0.size(), 3);
    ASSERT_EQ(surfaces[0].tangents.size(), 3);
    EXPECT_TRUE(surfaces[1].uv0.empty());
    EXPECT_TRUE(surfaces[1].tangents.empty());

    auto loaded_first = gobot::dynamic_pointer_cast<gobot::PBRMaterial3D>(surfaces[0].material);
    auto loaded_second = gobot::dynamic_pointer_cast<gobot::PBRMaterial3D>(surfaces[1].material);
    ASSERT_TRUE(loaded_first.IsValid());
    ASSERT_TRUE(loaded_second.IsValid());
    EXPECT_FLOAT_EQ(loaded_first->GetMetallic(), 0.35f);
    EXPECT_FLOAT_EQ(loaded_first->GetRoughness(), 0.65f);
    EXPECT_EQ(loaded_second->GetAlphaMode(), gobot::AlphaMode::Blend);
    EXPECT_TRUE(loaded_second->IsDoubleSided());

    const auto loaded_texture = loaded_first->GetAlbedoTexture();
    ASSERT_TRUE(loaded_texture.IsValid());
    EXPECT_EQ(loaded_texture->GetWrapU(), gobot::TextureWrap::ClampToEdge);
    ASSERT_TRUE(loaded_texture->GetImage().IsValid());
    EXPECT_EQ(loaded_texture->GetImage()->GetSize(), gobot::Vector2i(2, 1));
    EXPECT_EQ(loaded_texture->GetImage()->GetDataRef(), image->GetDataRef());
}

TEST_F(TestResourceFormatScene, malformed_mesh_container_does_not_publish_or_throw) {
    const std::string path = "res://malformed_container.jscn";
    const gobot::Json document = {
        {"__VERSION__", 3}, {"__META_TYPE__", "SCENE"}, {"__TYPE__", "PackedScene"},
        {"__NODES__", {{{"type", "Node"}, {"name", "Root"}, {"parent", -1}}}},
        {"__SUB_RESOURCES__", {{{"__TYPE__", "ArrayMesh"}, {"__ID__", "mesh"},
                                {"surfaces", {{"invalid", 1}}}}}}
    };
    std::ofstream(gobot::ProjectSettings::GetInstance()->GlobalizePath(path)) << document.dump();
    auto result = gobot::ResourceLoader::Load(path, "PackedScene", gobot::ResourceFormatLoader::CacheMode::Replace);
    EXPECT_FALSE(result.IsValid());
    EXPECT_FALSE(gobot::ResourceCache::Has(path));
    EXPECT_FALSE(gobot::ResourceCache::Has(path + "::mesh"));

    auto bad_node = document;
    bad_node.erase("__SUB_RESOURCES__");
    bad_node["__NODES__"][0]["type"] = "Terrain3D";
    bad_node["__NODES__"][0]["properties"] = {{"boxes", nullptr}};
    std::ofstream(gobot::ProjectSettings::GetInstance()->GlobalizePath(path)) << bad_node.dump();
    EXPECT_FALSE(gobot::ResourceLoader::Load(path, "PackedScene",
            gobot::ResourceFormatLoader::CacheMode::Replace).IsValid());
    EXPECT_FALSE(gobot::ResourceCache::Has(path));
}

TEST_F(TestResourceFormatScene, failed_second_save_preserves_existing_scene_file_byte_for_byte) {
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("ValidRoot");
    root->SetPosition({1.0, 2.0, 3.0});

    auto valid_packed = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(valid_packed->Pack(root));
    ASSERT_TRUE(gobot::ResourceSaver::Save(valid_packed, "res://atomic_save_test.jscn"));

    const std::string global_path = gobot::ProjectSettings::GetInstance()->GlobalizePath("res://atomic_save_test.jscn");
    std::ifstream before_stream(global_path, std::ios::binary);
    ASSERT_TRUE(before_stream.is_open());
    const std::string before_bytes((std::istreambuf_iterator<char>(before_stream)),
                                   std::istreambuf_iterator<char>());
    ASSERT_FALSE(before_bytes.empty());

    // Trigger a serialization failure (invalid UTF-8 in node name causes Json::dump to throw)
    // and ensure Save returns false without truncating or modifying the previously saved file.
    root->SetName(std::string("Broken\xFF\xFE", 8));
    auto invalid_packed = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(invalid_packed->Pack(root));
    EXPECT_FALSE(gobot::ResourceSaver::Save(invalid_packed, "res://atomic_save_test.jscn"));

    std::ifstream after_stream(global_path, std::ios::binary);
    ASSERT_TRUE(after_stream.is_open());
    const std::string after_bytes((std::istreambuf_iterator<char>(after_stream)),
                                  std::istreambuf_iterator<char>());
    EXPECT_EQ(after_bytes, before_bytes);

    auto reloaded = gobot::dynamic_pointer_cast<gobot::PackedScene>(gobot::ResourceLoader::Load(
            "res://atomic_save_test.jscn",
            "PackedScene",
            gobot::ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(reloaded.IsValid());
    gobot::Node* instantiated = reloaded->Instantiate();
    ASSERT_NE(instantiated, nullptr);
    EXPECT_EQ(instantiated->GetName(), "ValidRoot");

    gobot::Object::Delete(instantiated);
    gobot::Object::Delete(root);
}

TEST_F(TestResourceFormatScene, replace_hot_reload_updates_reused_subresources_and_preserves_old_state_on_failure) {
    auto material = gobot::MakeRef<gobot::PBRMaterial3D>();
    material->SetAlbedo({0.1f, 0.2f, 0.3f, 1.0f});
    material->SetRoughness(0.25f);
    material->SetMetallic(0.8f);

    auto mesh = gobot::MakeRef<gobot::BoxMesh>();
    mesh->SetMaterial(material);

    auto* root = gobot::Object::New<gobot::MeshInstance3D>();
    root->SetName("ReloadRoot");
    root->SetPosition({1.0, 0.0, 0.0});
    root->SetMesh(mesh);

    auto packed = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed->Pack(root));
    ASSERT_TRUE(gobot::ResourceSaver::Save(packed, "res://hot_reload_test.jscn"));

    auto initial_scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(gobot::ResourceLoader::Load(
            "res://hot_reload_test.jscn",
            "PackedScene",
            gobot::ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(initial_scene.IsValid());

    auto* initial_inst = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(initial_scene->Instantiate());
    ASSERT_NE(initial_inst, nullptr);
    auto initial_mesh = gobot::dynamic_pointer_cast<gobot::PrimitiveMesh>(initial_inst->GetMesh());
    ASSERT_TRUE(initial_mesh.IsValid());
    auto cached_mat = gobot::dynamic_pointer_cast<gobot::PBRMaterial3D>(initial_mesh->GetMaterial());
    ASSERT_TRUE(cached_mat.IsValid());
    EXPECT_FLOAT_EQ(cached_mat->GetAlbedo().red(), 0.1f);
    EXPECT_FLOAT_EQ(cached_mat->GetRoughness(), 0.25f);
    EXPECT_FLOAT_EQ(cached_mat->GetMetallic(), 0.8f);

    const std::string global_path = gobot::ProjectSettings::GetInstance()->GlobalizePath("res://hot_reload_test.jscn");
    const gobot::Json original_json = LoadJsonFile(global_path);

    // 1) Failed reload: sub-resource has mutated albedo, but a later node has an unknown type.
    {
        gobot::Json broken_node_json = original_json;
        for (auto& sub_res : broken_node_json["__SUB_RESOURCES__"]) {
            if (sub_res["__TYPE__"] == "PBRMaterial3D") {
                sub_res["albedo"] = gobot::VariantSerializer::VariantToJson(gobot::Color(0.9f, 0.8f, 0.7f, 1.0f));
            }
        }
        broken_node_json["__NODES__"].push_back({{"type", "NonExistentNodeType"}, {"name", "Bad"}, {"parent", 0}});
        std::ofstream out(global_path, std::ios::out | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out << broken_node_json.dump(4);
    }

    auto failed_reload = gobot::ResourceLoader::Load(
            "res://hot_reload_test.jscn",
            "PackedScene",
            gobot::ResourceFormatLoader::CacheMode::Replace);
    EXPECT_FALSE(failed_reload.IsValid());
    // Cached material and old PackedScene must remain completely untouched and usable.
    EXPECT_FLOAT_EQ(cached_mat->GetAlbedo().red(), 0.1f);
    EXPECT_FLOAT_EQ(cached_mat->GetRoughness(), 0.25f);
    EXPECT_FLOAT_EQ(cached_mat->GetMetallic(), 0.8f);
    auto* still_valid_inst = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(initial_scene->Instantiate());
    ASSERT_NE(still_valid_inst, nullptr);
    EXPECT_EQ(still_valid_inst->GetName(), "ReloadRoot");
    gobot::Object::Delete(still_valid_inst);

    // 2) Failed reload with broken JSON syntax must return empty without throwing.
    {
        std::ofstream out(global_path, std::ios::out | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out << "{ invalid json";
    }
    auto syntax_failed = gobot::ResourceLoader::Load(
            "res://hot_reload_test.jscn",
            "PackedScene",
            gobot::ResourceFormatLoader::CacheMode::Replace);
    EXPECT_FALSE(syntax_failed.IsValid());
    EXPECT_FLOAT_EQ(cached_mat->GetAlbedo().red(), 0.1f);

    // 3) Successful Replace reload: updates cached material in place (including resetting omitted properties).
    {
        gobot::Json updated_json = original_json;
        for (auto& sub_res : updated_json["__SUB_RESOURCES__"]) {
            if (sub_res["__TYPE__"] == "PBRMaterial3D") {
                sub_res["albedo"] = gobot::VariantSerializer::VariantToJson(gobot::Color(0.6f, 0.4f, 0.2f, 1.0f));
                sub_res["roughness"] = 0.75f;
                sub_res.erase("metallic");
            }
        }
        updated_json["__NODES__"][0]["properties"]["position"] =
                gobot::VariantSerializer::VariantToJson(gobot::Vector3(5.0, 6.0, 7.0));
        std::ofstream out(global_path, std::ios::out | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out << updated_json.dump(4);
    }

    auto reloaded_scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(gobot::ResourceLoader::Load(
            "res://hot_reload_test.jscn",
            "PackedScene",
            gobot::ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(reloaded_scene.IsValid());

    // Previously held material reference must observe the updated disk values.
    EXPECT_FLOAT_EQ(cached_mat->GetAlbedo().red(), 0.6f);
    EXPECT_FLOAT_EQ(cached_mat->GetAlbedo().green(), 0.4f);
    EXPECT_FLOAT_EQ(cached_mat->GetAlbedo().blue(), 0.2f);
    EXPECT_FLOAT_EQ(cached_mat->GetRoughness(), 0.75f);
    EXPECT_FLOAT_EQ(cached_mat->GetMetallic(), 0.0f);

    auto* reloaded_inst = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(reloaded_scene->Instantiate());
    ASSERT_NE(reloaded_inst, nullptr);
    EXPECT_TRUE(reloaded_inst->GetPosition().isApprox(gobot::Vector3(5.0, 6.0, 7.0), CMP_EPSILON));
    auto reloaded_mesh = gobot::dynamic_pointer_cast<gobot::PrimitiveMesh>(reloaded_inst->GetMesh());
    ASSERT_TRUE(reloaded_mesh.IsValid());
    auto reloaded_mat = gobot::dynamic_pointer_cast<gobot::PBRMaterial3D>(reloaded_mesh->GetMaterial());
    ASSERT_TRUE(reloaded_mat.IsValid());
    EXPECT_EQ(reloaded_mat.Get(), cached_mat.Get());

    gobot::Object::Delete(reloaded_inst);
    gobot::Object::Delete(initial_inst);
    gobot::Object::Delete(root);
}

TEST_F(TestResourceFormatScene, replace_hot_reload_replaces_subresource_when_id_changes_type) {
    const std::string global_path = gobot::ProjectSettings::GetInstance()->GlobalizePath("res://subres_type_change.jscn");
    const std::string box_scene_json = R"json({
    "__VERSION__": 3,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [],
    "__SUB_RESOURCES__": [
        {
            "__ID__": "shape_mesh",
            "__TYPE__": "BoxMesh"
        }
    ],
    "__NODES__": [
        {
            "type": "MeshInstance3D",
            "name": "Geom",
            "parent": -1,
            "properties": {
                "mesh": "SubResource(shape_mesh)"
            }
        }
    ]
})json";
    {
        std::ofstream out(global_path, std::ios::out | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out << box_scene_json;
    }

    auto box_scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(gobot::ResourceLoader::Load(
            "res://subres_type_change.jscn",
            "PackedScene",
            gobot::ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(box_scene.IsValid());
    auto* box_inst = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(box_scene->Instantiate());
    ASSERT_NE(box_inst, nullptr);
    auto cached_box = gobot::dynamic_pointer_cast<gobot::BoxMesh>(box_inst->GetMesh());
    ASSERT_TRUE(cached_box.IsValid());

    const std::string sphere_scene_json = R"json({
    "__VERSION__": 3,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [],
    "__SUB_RESOURCES__": [
        {
            "__ID__": "shape_mesh",
            "__TYPE__": "SphereMesh"
        }
    ],
    "__NODES__": [
        {
            "type": "MeshInstance3D",
            "name": "Geom",
            "parent": -1,
            "properties": {
                "mesh": "SubResource(shape_mesh)"
            }
        }
    ]
})json";
    {
        std::ofstream out(global_path, std::ios::out | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out << sphere_scene_json;
    }

    auto sphere_scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(gobot::ResourceLoader::Load(
            "res://subres_type_change.jscn",
            "PackedScene",
            gobot::ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(sphere_scene.IsValid());
    auto* sphere_inst = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(sphere_scene->Instantiate());
    ASSERT_NE(sphere_inst, nullptr);
    auto loaded_sphere = gobot::dynamic_pointer_cast<gobot::SphereMesh>(sphere_inst->GetMesh());
    EXPECT_TRUE(loaded_sphere.IsValid());

    auto cached_after = gobot::ResourceCache::GetRef("res://subres_type_change.jscn::shape_mesh");
    EXPECT_TRUE(gobot::dynamic_pointer_cast<gobot::SphereMesh>(cached_after).IsValid());

    gobot::Object::Delete(sphere_inst);
    gobot::Object::Delete(box_inst);
}

TEST_F(TestResourceFormatScene, nested_scene_ext_resource_reload_preserves_outer_loader_context) {
    // Child scene with its own sub-resource material.
    auto child_mat = gobot::MakeRef<gobot::PBRMaterial3D>();
    child_mat->SetAlbedo({0.2f, 0.9f, 0.2f, 1.0f});
    auto child_mesh = gobot::MakeRef<gobot::BoxMesh>();
    child_mesh->SetMaterial(child_mat);
    auto* child_root = gobot::Object::New<gobot::MeshInstance3D>();
    child_root->SetName("ChildBox");
    child_root->SetMesh(child_mesh);
    auto child_packed = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(child_packed->Pack(child_root));
    ASSERT_TRUE(gobot::ResourceSaver::Save(child_packed, "res://nested_child.jscn"));
    child_packed->SetPath("res://nested_child.jscn", true);

    // Parent scene with both its own sub-resource material and an ExtResource instance of nested_child.jscn.
    auto parent_mat = gobot::MakeRef<gobot::PBRMaterial3D>();
    parent_mat->SetAlbedo({0.9f, 0.1f, 0.1f, 1.0f});
    auto parent_mesh = gobot::MakeRef<gobot::SphereMesh>();
    parent_mesh->SetMaterial(parent_mat);
    auto* parent_root = gobot::Object::New<gobot::MeshInstance3D>();
    parent_root->SetName("ParentRoot");
    parent_root->SetMesh(parent_mesh);
    auto* instance_node = gobot::Object::New<gobot::Node3D>();
    instance_node->SetName("ChildInstance");
    instance_node->SetSceneInstance(child_packed);
    parent_root->AddChild(instance_node);

    auto parent_packed = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(parent_packed->Pack(parent_root));
    ASSERT_TRUE(gobot::ResourceSaver::Save(parent_packed, "res://nested_parent.jscn"));

    auto loaded_parent = gobot::dynamic_pointer_cast<gobot::PackedScene>(gobot::ResourceLoader::Load(
            "res://nested_parent.jscn",
            "PackedScene",
            gobot::ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(loaded_parent.IsValid());
    auto* instantiated = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(loaded_parent->Instantiate());
    ASSERT_NE(instantiated, nullptr);
    auto loaded_parent_mesh = gobot::dynamic_pointer_cast<gobot::PrimitiveMesh>(instantiated->GetMesh());
    ASSERT_TRUE(loaded_parent_mesh.IsValid());
    auto loaded_parent_mat = gobot::dynamic_pointer_cast<gobot::PBRMaterial3D>(loaded_parent_mesh->GetMaterial());
    ASSERT_TRUE(loaded_parent_mat.IsValid());
    EXPECT_FLOAT_EQ(loaded_parent_mat->GetAlbedo().red(), 0.9f);
    EXPECT_FLOAT_EQ(loaded_parent_mat->GetAlbedo().green(), 0.1f);

    gobot::Object::Delete(instantiated);
    gobot::Object::Delete(parent_root);
    gobot::Object::Delete(child_root);
}

class TestSceneRobotImport : public TestResourceFormatScene {
protected:
    using CacheMode = gobot::ResourceFormatLoader::CacheMode;
    const std::filesystem::path workspace = std::filesystem::temp_directory_path() /
            ("gobot-robot-import-" + gobot::Resource::GenerateResourceUniqueId());
    const std::filesystem::path project = workspace / "project";
    const std::filesystem::path source = workspace / "source";
    const std::filesystem::path assets = project / "assets/robot";
    const std::string parent_path = "res://world.jscn";
    const std::string triangle = "solid triangle\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\n"
                                 "vertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid triangle\n";
    gobot::Ref<gobot::ResourceFormatLoaderURDF> robot_loader = gobot::MakeRef<gobot::ResourceFormatLoaderURDF>();
    gobot::Ref<gobot::ResourceFormatLoaderMesh> mesh_loader = gobot::MakeRef<gobot::ResourceFormatLoaderMesh>();
    gobot::Json parent;

    void SetUp() override {
        TestResourceFormatScene::SetUp();
        ASSERT_TRUE(std::filesystem::create_directory(workspace));
        ASSERT_TRUE(std::filesystem::create_directory(project));
        ASSERT_TRUE(std::filesystem::create_directory(source));
        ASSERT_TRUE(project_settings.SetProjectPath(project.string()));
        gobot::ResourceLoader::AddResourceFormatLoader(robot_loader, true);
        gobot::ResourceLoader::AddResourceFormatLoader(mesh_loader, true);
        const auto urdf = source / "robot.urdf";
        std::ofstream(urdf) << R"(<robot name="Robot"><link name="base">
            <visual><geometry><mesh filename="visual.stl"/></geometry></visual>
            <collision><geometry><mesh filename="collision.stl"/></geometry></collision>
            </link></robot>)";
        std::ofstream(source / "visual.stl") << triangle;
        std::ofstream(source / "collision.stl") << triangle;
        parent = {
            {"__VERSION__", 3}, {"__META_TYPE__", "SCENE"}, {"__TYPE__", "PackedScene"},
            {"__EXT_RESOURCES__", {{{"__ID__", "robot"}, {"__TYPE__", "PackedScene"}, {"__PATH__", urdf.string()}}}},
            {"__NODES__", {{{"type", "Robot3D"}, {"parent", -1}, {"name", "Robot"}, {"instance", "ExtResource(robot)"}}}}
        };
    }

    void TearDown() override {
        gobot::ResourceLoader::RemoveResourceFormatLoader(mesh_loader);
        gobot::ResourceLoader::RemoveResourceFormatLoader(robot_loader);
        std::filesystem::remove_all(workspace);
        TestResourceFormatScene::TearDown();
    }

    gobot::Ref<gobot::PackedScene> Load(const gobot::Json& document, CacheMode mode) {
        std::ofstream(project / "world.jscn") << document.dump();
        return gobot::dynamic_pointer_cast<gobot::PackedScene>(
                gobot::ResourceLoader::Load(parent_path, "PackedScene", mode));
    }

    static std::string ReadBytes(const std::filesystem::path& file) {
        std::ifstream stream(file, std::ios::binary);
        return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
    }
};

TEST_F(TestSceneRobotImport, publishes_external_meshes_only_after_parent_validation) {
    const auto imported = Load(parent, CacheMode::Reuse);
    ASSERT_TRUE(imported.IsValid());
    EXPECT_EQ(ReadBytes(assets / "visual.stl"), triangle);
    EXPECT_EQ(ReadBytes(assets / "collision.stl"), triangle);
    const auto original_child = imported->GetState()->GetNodeInstance(0);
    ASSERT_TRUE(original_child.IsValid());
    const auto original_child_state = original_child->GetState();

    const std::string local_edit = "locally edited mesh\n";
    std::ofstream(assets / "visual.stl") << local_edit;
    auto invalid = parent;
    invalid["__NODES__"] = gobot::Json::array();
    EXPECT_FALSE(Load(invalid, CacheMode::Replace).IsValid());
    EXPECT_EQ(ReadBytes(assets / "visual.stl"), local_edit);
    EXPECT_EQ(original_child->GetState().Get(), original_child_state.Get());

    ASSERT_TRUE(std::filesystem::remove(assets / "collision.stl"));
    ASSERT_TRUE(std::filesystem::create_directory(assets / "collision.stl"));
    EXPECT_FALSE(Load(parent, CacheMode::Replace).IsValid());
    EXPECT_EQ(ReadBytes(assets / "visual.stl"), local_edit);
    EXPECT_TRUE(std::filesystem::is_directory(assets / "collision.stl"));
    EXPECT_EQ(original_child->GetState().Get(), original_child_state.Get());
    EXPECT_EQ(gobot::ResourceCache::GetRef(parent_path).Get(), imported.Get());

    ASSERT_TRUE(std::filesystem::remove(assets / "collision.stl"));
    EXPECT_EQ(Load(parent, CacheMode::Replace).Get(), imported.Get());
    EXPECT_EQ(imported->GetState()->GetNodeInstance(0).Get(), original_child.Get());
    EXPECT_EQ(ReadBytes(assets / "visual.stl"), triangle);
    EXPECT_EQ(ReadBytes(assets / "collision.stl"), triangle);
}

TEST_F(TestSceneRobotImport, ignore_reads_the_external_mesh_without_creating_project_assets) {
    const auto loaded = Load(parent, CacheMode::Ignore);
    ASSERT_TRUE(loaded.IsValid());
    EXPECT_FALSE(std::filesystem::exists(project / "assets"));
    EXPECT_FALSE(gobot::ResourceCache::Has(parent_path));
    EXPECT_FALSE(gobot::ResourceCache::Has((source / "robot.urdf").string()));
    const auto robot = loaded->GetState()->GetNodeInstance(0);
    ASSERT_TRUE(robot.IsValid());
    auto* root = robot->Instantiate();
    ASSERT_NE(root, nullptr);
    auto* visual = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(
            root->GetNodeOrNull(gobot::NodePath("base/base_visual")));
    ASSERT_NE(visual, nullptr);
    const auto mesh = visual->GetMesh();
    ASSERT_TRUE(mesh.IsValid());
    EXPECT_EQ(mesh->GetPath(), (source / "visual.stl").string());
#ifdef GOBOT_HAS_ASSIMP
    const auto geometry = gobot::dynamic_pointer_cast<gobot::ArrayMesh>(mesh);
    ASSERT_TRUE(geometry.IsValid());
    EXPECT_FALSE(geometry->GetSurfaces().empty());
#endif
    gobot::Object::Delete(root);
}

TEST_F(TestResourceFormatScene, nested_dependencies_commit_with_the_parent_and_ignore_keeps_a_private_snapshot) {
    using namespace gobot;
    using CacheMode = ResourceFormatLoader::CacheMode;
    const std::string parent_path = "res://transaction_parent.jscn";
    const std::string child_path = "res://transaction_child.jscn";
    const auto write = [this](const std::string& path, const Json& document) {
        std::ofstream output(project_settings.GlobalizePath(path));
        output << document.dump();
        ASSERT_TRUE(output.good());
    };
    const auto read = [&](CacheMode mode) {
        return dynamic_pointer_cast<PackedScene>(ResourceLoader::Load(parent_path, "PackedScene", mode));
    };
    Json child = Json::parse(R"json({
        "__VERSION__":3, "__META_TYPE__":"SCENE", "__TYPE__":"PackedScene",
        "__SUB_RESOURCES__":[{"__TYPE__":"SphereMesh","__ID__":"ball","radius":1}],
        "__NODES__":[{"type":"MeshInstance3D","name":"Old","parent":-1,"properties":{"mesh":"SubResource(ball)"}}]
    })json");
    Json parent = Json::parse(R"json({
        "__VERSION__":3, "__META_TYPE__":"SCENE", "__TYPE__":"PackedScene",
        "__EXT_RESOURCES__":[{"__ID__":"child","__TYPE__":"PackedScene","__PATH__":"res://transaction_child.jscn"}],
        "__NODES__":[{"type":"Node3D","name":"World","parent":-1},
                     {"type":"MeshInstance3D","name":"Instance","parent":0,"instance":"ExtResource(child)"}]
    })json");
    write(parent_path, parent);
    write(child_path, child);
    const auto scene = read(CacheMode::Replace);
    ASSERT_TRUE(scene.IsValid());
    const auto child_scene = scene->GetState()->GetNodeInstance(1);
    ASSERT_TRUE(child_scene.IsValid());
    const auto mesh = dynamic_pointer_cast<SphereMesh>(ResourceCache::GetRef(child_path + "::ball"));
    ASSERT_TRUE(mesh.IsValid());

    child["__NODES__"][0]["name"] = "New";
    child["__SUB_RESOURCES__"][0]["radius"] = 5;
    write(child_path, child);
    Json invalid_parent = parent;
    invalid_parent["__NODES__"][1]["parent"] = 99;
    write(parent_path, invalid_parent);
    EXPECT_FALSE(read(CacheMode::Replace).IsValid());
    EXPECT_EQ(child_scene->GetPath(), child_path);
    EXPECT_EQ(child_scene->GetState()->GetNodeData(0)->name, "Old");
    EXPECT_FLOAT_EQ(mesh->GetRadius(), 1);
    EXPECT_EQ(ResourceCache::GetRef(parent_path).Get(), scene.Get());
    EXPECT_EQ(ResourceCache::GetRef(child_path).Get(), child_scene.Get());

    write(parent_path, parent);
    const auto isolated = read(CacheMode::Ignore);
    ASSERT_TRUE(isolated.IsValid());
    const auto isolated_child = isolated->GetState()->GetNodeInstance(1);
    ASSERT_TRUE(isolated_child.IsValid());
    EXPECT_NE(isolated_child.Get(), child_scene.Get());
    EXPECT_EQ(isolated_child->GetPath(), child_path);
    EXPECT_EQ(isolated_child->GetState()->GetNodeData(0)->name, "New");
    auto* instance = Object::PointerCastTo<MeshInstance3D>(isolated_child->Instantiate());
    ASSERT_NE(instance, nullptr);
    auto isolated_mesh = dynamic_pointer_cast<SphereMesh>(instance->GetMesh());
    ASSERT_TRUE(isolated_mesh.IsValid());
    EXPECT_FLOAT_EQ(isolated_mesh->GetRadius(), 5);
    Object::Delete(instance);
    EXPECT_EQ(child_scene->GetState()->GetNodeData(0)->name, "Old");
    EXPECT_FLOAT_EQ(mesh->GetRadius(), 1);
    EXPECT_EQ(ResourceCache::GetRef(child_path + "::ball").Get(), mesh.Get());
    EXPECT_TRUE(ResourceSaver::Save(isolated, "res://transaction_private_saved.jscn"));

    const auto reloaded = read(CacheMode::Replace);
    EXPECT_EQ(reloaded.Get(), scene.Get());
    EXPECT_EQ(scene->GetState()->GetNodeInstance(1).Get(), child_scene.Get());
    EXPECT_EQ(child_scene->GetState()->GetNodeData(0)->name, "New");
    EXPECT_FLOAT_EQ(mesh->GetRadius(), 5);
}

TEST_F(TestResourceFormatScene, scene_loader_validates_the_whole_parent_graph_before_replacing_a_scene) {
    using namespace gobot;
    using CacheMode = ResourceFormatLoader::CacheMode;
    const std::string path = "res://reload_topology.jscn";
    const auto load = [&](const Json& parents) {
        Json nodes = Json::array();
        for (const auto& parent : parents) {
            nodes.push_back({{"name", "node" + std::to_string(nodes.size())}, {"type", "Node3D"}, {"parent", parent}});
        }
        Json document = {{"__VERSION__", 3}, {"__META_TYPE__", "SCENE"}, {"__TYPE__", "PackedScene"}, {"__NODES__", nodes}};
        std::ofstream(project_settings.GlobalizePath(path)) << document.dump();
        return dynamic_pointer_cast<PackedScene>(ResourceLoader::Load(path, "PackedScene", CacheMode::Replace));
    };

    // Parent entries may follow their children in an authored file.
    const auto original = load({2, 0, -1});
    ASSERT_TRUE(original.IsValid());
    auto* root = original->Instantiate();
    ASSERT_NE(root, nullptr);
    EXPECT_EQ(root->GetName(), "node2");
    Object::Delete(root);
    for (const auto& parents : Json::parse(R"([[],[-1,-1],[99],[-2],[-1,1],[-1,2,1],[1,0],[-1,4294967296]])")) {
        SCOPED_TRACE(parents.dump());
        EXPECT_FALSE(load(parents).IsValid());
        EXPECT_EQ(ResourceCache::GetRef(path).Get(), original.Get());
        EXPECT_EQ(original->GetState()->GetNodeCount(), 3);
    }
}

namespace gobot {
class MaterialMapTestResource : public Resource {
    GOBCLASS(MaterialMapTestResource, Resource)
public:
    std::map<std::string, Ref<Material>> materials;
};
}

GOBOT_REGISTRATION {
    Class_<MaterialMapTestResource>("MaterialMapTestResource")
            .constructor()(CtorAsRawPtr)
            .property("materials", &MaterialMapTestResource::materials);
}

TEST_F(TestResourceFormatScene, material_map_round_trips_typed_references_and_rejects_wrong_resources) {
    using namespace gobot;
    const std::string path = "res://material_map.jres";
    const auto disk_path = project_settings.GlobalizePath(path);
    const auto load = [&]() {
        return dynamic_pointer_cast<MaterialMapTestResource>(
                ResourceLoader::Load(path, "MaterialMapTestResource", ResourceFormatLoader::CacheMode::Ignore));
    };

    auto source = MakeRef<MaterialMapTestResource>();
    auto material = MakeRef<PBRMaterial3D>();
    material->SetRoughness(0.25f);
    source->materials = {{"filled", material}, {"none", {}}};
    ASSERT_TRUE(ResourceSaver::Save(source, path));
    Json document = LoadJsonFile(disk_path);
    auto& entries = document.at("__RESOURCE__").at("materials");
    ASSERT_TRUE(entries.at(0).at("value").is_string());
    ASSERT_TRUE(entries.at(1).at("value").is_null());
    auto loaded = load();
    ASSERT_TRUE(loaded.IsValid());
    ASSERT_EQ(loaded->materials.size(), 2u);
    auto restored = dynamic_pointer_cast<PBRMaterial3D>(loaded->materials.at("filled"));
    ASSERT_TRUE(restored.IsValid());
    EXPECT_FLOAT_EQ(restored->GetRoughness(), 0.25f);
    EXPECT_FALSE(loaded->materials.at("none").IsValid());

    // Older writers omitted the value member for a null resource reference.
    entries.at(1).erase("value");
    std::ofstream(disk_path) << document;
    loaded = load();
    ASSERT_TRUE(loaded.IsValid());
    EXPECT_FALSE(loaded->materials.at("none").IsValid());

    auto& sub = document.at("__SUB_RESOURCES__").at(0);
    sub = {{"__ID__", sub.at("__ID__")}, {"__TYPE__", "CylinderShape3D"}};
    std::ofstream(disk_path) << document;
    EXPECT_FALSE(load().IsValid());
}

TEST_F(TestResourceFormatScene, deduplicates_external_resources_sharing_type_and_path) {
    using namespace gobot;

    auto* root = Object::New<Node3D>();
    root->SetName("Root");

    auto mesh_a = MakeRef<Mesh>();
    mesh_a->SetPathWithoutCache("res://meshes/shared_link.stl");
    auto mesh_b = MakeRef<Mesh>();
    mesh_b->SetPathWithoutCache("res://meshes/shared_link.stl");
    ASSERT_NE(mesh_a.Get(), mesh_b.Get());

    auto* left = Object::New<MeshInstance3D>();
    left->SetName("Left");
    left->SetMesh(mesh_a);
    root->AddChild(left);

    auto* right = Object::New<MeshInstance3D>();
    right->SetName("Right");
    right->SetMesh(mesh_b);
    root->AddChild(right);

    auto packed = MakeRef<PackedScene>();
    ASSERT_TRUE(packed->Pack(root));
    Object::Delete(root);

    const std::string scene_path = "res://dedup_ext_resources.jscn";
    ASSERT_TRUE(ResourceSaver::Save(packed, scene_path));

    const Json saved = LoadJsonFile(project_settings.GlobalizePath(scene_path));
    ASSERT_TRUE(saved.contains("__EXT_RESOURCES__"));
    ASSERT_EQ(saved["__EXT_RESOURCES__"].size(), 1u);
    EXPECT_EQ(saved["__EXT_RESOURCES__"][0]["__TYPE__"], "Mesh");
    EXPECT_EQ(saved["__EXT_RESOURCES__"][0]["__PATH__"], "res://meshes/shared_link.stl");

    const std::string expected_ref =
            "ExtResource(" + saved["__EXT_RESOURCES__"][0]["__ID__"].get<std::string>() + ")";
    ASSERT_EQ(saved["__NODES__"].size(), 3u);
    EXPECT_EQ(saved["__NODES__"][1]["properties"]["mesh"], expected_ref);
    EXPECT_EQ(saved["__NODES__"][2]["properties"]["mesh"], expected_ref);
}

TEST_F(TestResourceFormatScene, v3_scene_and_resource_documents_load_without_modifying_disk_files) {
    using namespace gobot;

    auto read_file_bytes = [](const std::string& disk_path) {
        std::ifstream input(disk_path, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(input)),
                           std::istreambuf_iterator<char>());
    };

    const std::string material_path = "res://p02_v3_material.jres";
    const std::string scene_path = "res://p02_v3_scene.jscn";
    const std::string material_disk_path = project_settings.GlobalizePath(material_path);
    const std::string scene_disk_path = project_settings.GlobalizePath(scene_path);

    const std::string raw_material = R"({
    "__VERSION__": 3,
    "__META_TYPE__": "RESOURCE",
    "__TYPE__": "PBRMaterial3D",
    "__EXT_RESOURCES__": [],
    "__RESOURCE__": {
        "roughness": 0.35
    }
}
)";
    {
        std::ofstream out(material_disk_path, std::ios::binary | std::ios::trunc);
        out << raw_material;
    }

    const std::string raw_scene = R"JSON({
    "__VERSION__": 3,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [
        {
            "__ID__": "1_mat",
            "__PATH__": "res://p02_v3_material.jres",
            "__TYPE__": "PBRMaterial3D"
        }
    ],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {
            "name": "Root",
            "parent": -1,
            "properties": {},
            "type": "Node3D"
        },
        {
            "name": "Mesh",
            "parent": 0,
            "properties": {
                "material": "ExtResource(1_mat)"
            },
            "type": "MeshInstance3D"
        }
    ]
}
)JSON";
    {
        std::ofstream out(scene_disk_path, std::ios::binary | std::ios::trunc);
        out << raw_scene;
    }

    Ref<Resource> loaded_mat_res = ResourceLoader::Load(
            material_path, "PBRMaterial3D", ResourceFormatLoader::CacheMode::Ignore);
    auto loaded_mat = dynamic_pointer_cast<PBRMaterial3D>(loaded_mat_res);
    ASSERT_TRUE(loaded_mat.IsValid());
    EXPECT_FLOAT_EQ(loaded_mat->GetRoughness(), 0.35f);

    Ref<Resource> loaded_scene_res = ResourceLoader::Load(
            scene_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore);
    auto loaded_scene = dynamic_pointer_cast<PackedScene>(loaded_scene_res);
    ASSERT_TRUE(loaded_scene.IsValid());

    Node* root = loaded_scene->Instantiate();
    ASSERT_NE(root, nullptr);
    ASSERT_EQ(root->GetChildCount(), 1u);
    auto* mesh = Object::PointerCastTo<MeshInstance3D>(root->GetChild(0));
    ASSERT_NE(mesh, nullptr);
    auto scene_mat = dynamic_pointer_cast<PBRMaterial3D>(mesh->GetMaterial());
    ASSERT_TRUE(scene_mat.IsValid());
    EXPECT_FLOAT_EQ(scene_mat->GetRoughness(), 0.35f);
    Object::Delete(root);

    // Loading must never mutate source files on disk.
    EXPECT_EQ(read_file_bytes(material_disk_path), raw_material);
    EXPECT_EQ(read_file_bytes(scene_disk_path), raw_scene);

    // Saving continues writing format version 3.
    const std::string resaved_path = "res://p02_v3_scene_resaved.jscn";
    ASSERT_TRUE(ResourceSaver::Save(loaded_scene, resaved_path));
    const Json resaved_json = LoadJsonFile(project_settings.GlobalizePath(resaved_path));
    ASSERT_TRUE(resaved_json.contains("__VERSION__"));
    EXPECT_EQ(resaved_json["__VERSION__"], kSceneDocumentCurrentVersion);
    EXPECT_EQ(kSceneDocumentCurrentVersion, 3);
}

TEST_F(TestResourceFormatScene, rejects_unsupported_legacy_future_and_malformed_document_versions) {
    using namespace gobot;

    auto read_file_bytes = [](const std::string& disk_path) {
        std::ifstream input(disk_path, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(input)),
                           std::istreambuf_iterator<char>());
    };

    const std::vector<std::string> invalid_version_literals = {
            "",                     // missing __VERSION__
            "-1",                   // unsupported negative legacy
            "0",                    // unsupported legacy
            "1",                    // unsupported legacy
            "2",                    // unsupported legacy
            "4",                    // unsupported future
            "99",                   // unsupported future
            "18446744073709551615", // uint64 future overflow
            "\"3\"",                // string
            "3.0",                  // float
            "true",                 // bool
            "null",                 // null
            "[]",                   // array
            "{}"                    // object
    };

    for (std::size_t idx = 0; idx < invalid_version_literals.size(); ++idx) {
        const std::string& literal = invalid_version_literals[idx];
        const std::string version_field = literal.empty() ? "" : ("\"__VERSION__\": " + literal + ",\n");

        const std::string scene_path = "res://p02_invalid_ver_scene_" + std::to_string(idx) + ".jscn";
        const std::string scene_disk_path = project_settings.GlobalizePath(scene_path);
        const std::string scene_payload = "{\n" + version_field + R"(    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {"type": "Node3D", "name": "Root", "parent": -1, "properties": {}}
    ]
}
)";
        {
            std::ofstream out(scene_disk_path, std::ios::binary | std::ios::trunc);
            out << scene_payload;
        }
        SCOPED_TRACE("scene version literal: " + (literal.empty() ? "<missing>" : literal));
        EXPECT_FALSE(ResourceLoader::Load(
                scene_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse).IsValid());
        EXPECT_FALSE(ResourceCache::GetRef(scene_path).IsValid());
        EXPECT_EQ(read_file_bytes(scene_disk_path), scene_payload);

        const std::string res_path = "res://p02_invalid_ver_res_" + std::to_string(idx) + ".jres";
        const std::string res_disk_path = project_settings.GlobalizePath(res_path);
        const std::string res_payload = "{\n" + version_field + R"(    "__META_TYPE__": "RESOURCE",
    "__TYPE__": "PBRMaterial3D",
    "__EXT_RESOURCES__": [],
    "__RESOURCE__": {
        "roughness": 0.5
    }
}
)";
        {
            std::ofstream out(res_disk_path, std::ios::binary | std::ios::trunc);
            out << res_payload;
        }
        SCOPED_TRACE("resource version literal: " + (literal.empty() ? "<missing>" : literal));
        EXPECT_FALSE(ResourceLoader::Load(
                res_path, "PBRMaterial3D", ResourceFormatLoader::CacheMode::Reuse).IsValid());
        EXPECT_FALSE(ResourceCache::GetRef(res_path).IsValid());
        EXPECT_EQ(read_file_bytes(res_disk_path), res_payload);
    }
}

TEST_F(TestResourceFormatScene, version_migration_runs_before_external_resource_loading_and_caching) {
    using namespace gobot;

    class CountingMaterialLoader final : public ResourceFormatLoader {
    public:
        int load_calls = 0;

        Ref<Resource> Load(const std::string& local_path,
                           const std::string& /*original_path*/ = "",
                           CacheMode cache_mode = CacheMode::Reuse) override {
            ++load_calls;
            auto mat = MakeRef<PBRMaterial3D>();
            mat->SetRoughness(0.4f);
            if (cache_mode != CacheMode::Ignore) {
                mat->SetPath(local_path, cache_mode == CacheMode::Replace);
            }
            return mat;
        }

        [[nodiscard]] bool HandlesType(const std::string& type) const override {
            return type.empty() || type == "PBRMaterial3D" || type == "Material3D" || type == "Resource";
        }

        void GetRecognizedExtensions(std::vector<std::string>* extensions) const override {
            if (extensions != nullptr) {
                extensions->push_back("countmat");
            }
        }
    };

    auto counting_loader = MakeRef<CountingMaterialLoader>();
    ResourceLoader::AddResourceFormatLoader(counting_loader, true);
    struct LoaderGuard {
        Ref<ResourceFormatLoader> loader;
        ~LoaderGuard() { ResourceLoader::RemoveResourceFormatLoader(loader); }
    } loader_guard{counting_loader};

    const std::string dep_path = "res://p02_untouched_ext_mat.countmat";
    const std::string dep_disk_path = project_settings.GlobalizePath(dep_path);
    {
        std::ofstream out(dep_disk_path, std::ios::binary | std::ios::trunc);
        out << "dummy material asset";
    }
    ASSERT_FALSE(ResourceCache::GetRef(dep_path).IsValid());

    const std::string bad_scene_path = "res://p02_bad_version_before_ext.jscn";
    const std::string bad_scene_disk_path = project_settings.GlobalizePath(bad_scene_path);
    {
        std::ofstream out(bad_scene_disk_path, std::ios::binary | std::ios::trunc);
        out << R"JSON({
    "__VERSION__": 4,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [
        {"__ID__": "1_dep", "__PATH__": "res://p02_untouched_ext_mat.countmat", "__TYPE__": "PBRMaterial3D"}
    ],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {"type": "MeshInstance3D", "name": "Root", "parent": -1, "properties": {"material": "ExtResource(1_dep)"}}
    ]
})JSON";
    }

    EXPECT_FALSE(ResourceLoader::Load(
            bad_scene_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse).IsValid());
    EXPECT_EQ(counting_loader->load_calls, 0);
    EXPECT_FALSE(ResourceCache::GetRef(bad_scene_path).IsValid());
    EXPECT_FALSE(ResourceCache::GetRef(dep_path).IsValid());

    // Control check: a valid v3 scene referencing the same external resource invokes the loader.
    const std::string good_scene_path = "res://p02_good_version_loads_ext.jscn";
    const std::string good_scene_disk_path = project_settings.GlobalizePath(good_scene_path);
    {
        std::ofstream out(good_scene_disk_path, std::ios::binary | std::ios::trunc);
        out << R"JSON({
    "__VERSION__": 3,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [
        {"__ID__": "1_dep", "__PATH__": "res://p02_untouched_ext_mat.countmat", "__TYPE__": "PBRMaterial3D"}
    ],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {"type": "MeshInstance3D", "name": "Root", "parent": -1, "properties": {"material": "ExtResource(1_dep)"}}
    ]
})JSON";
    }

    Ref<Resource> good_scene = ResourceLoader::Load(
            good_scene_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse);
    EXPECT_TRUE(good_scene.IsValid());
    EXPECT_EQ(counting_loader->load_calls, 1);
    EXPECT_TRUE(ResourceCache::GetRef(dep_path).IsValid());
}

TEST_F(TestResourceFormatScene, nested_scene_or_resource_version_failure_aborts_parent_and_preserves_cache) {
    using namespace gobot;

    const std::string mat_path = "res://p02_nested_mat.jres";
    const std::string child_path = "res://p02_nested_child.jscn";
    const std::string world_path = "res://p02_nested_world.jscn";

    {
        auto mat = MakeRef<PBRMaterial3D>();
        mat->SetRoughness(0.2f);
        mat->SetPath(mat_path, true);
        ASSERT_TRUE(ResourceSaver::Save(mat, mat_path));

        auto* child_root = Object::New<MeshInstance3D>();
        child_root->SetName("ChildMesh");
        child_root->SetMaterial(mat);
        auto child_scene = MakeRef<PackedScene>();
        ASSERT_TRUE(child_scene->Pack(child_root));
        Object::Delete(child_root);
        child_scene->SetPath(child_path, true);
        ASSERT_TRUE(ResourceSaver::Save(child_scene, child_path));

        auto* world_root = Object::New<Node3D>();
        world_root->SetName("World");
        Node* inst = child_scene->Instantiate();
        ASSERT_NE(inst, nullptr);
        inst->SetName("RobotA");
        inst->SetSceneInstance(child_scene);
        world_root->AddChild(inst);
        auto world_scene = MakeRef<PackedScene>();
        ASSERT_TRUE(world_scene->Pack(world_root));
        Object::Delete(world_root);
        ASSERT_TRUE(ResourceSaver::Save(world_scene, world_path));
    }

    // Seed cache with valid v3 hierarchy.
    Ref<Resource> initial_world_res = ResourceLoader::Load(
            world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace);
    auto initial_world = dynamic_pointer_cast<PackedScene>(initial_world_res);
    ASSERT_TRUE(initial_world.IsValid());
    Ref<Resource> cached_child_before = ResourceCache::GetRef(child_path);
    Ref<Resource> cached_mat_before = ResourceCache::GetRef(mat_path);
    ASSERT_TRUE(cached_child_before.IsValid());
    ASSERT_TRUE(cached_mat_before.IsValid());
    ASSERT_EQ(initial_world->GetState()->GetNodeCount(), 2u);

    // Corrupt nested child scene to unsupported future version 4; Replace reload must fail cleanly
    // without polluting any cached parent/child/material resources.
    const std::string child_disk_path = project_settings.GlobalizePath(child_path);
    Json child_json = LoadJsonFile(child_disk_path);
    child_json["__VERSION__"] = 4;
    const std::string bad_child_text = child_json.dump(4);
    {
        std::ofstream out(child_disk_path, std::ios::binary | std::ios::trunc);
        out << bad_child_text;
    }

    EXPECT_FALSE(ResourceLoader::Load(
            world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace).IsValid());
    EXPECT_EQ(ResourceCache::GetRef(world_path).Get(), initial_world.Get());
    EXPECT_EQ(ResourceCache::GetRef(child_path).Get(), cached_child_before.Get());
    EXPECT_EQ(ResourceCache::GetRef(mat_path).Get(), cached_mat_before.Get());
    ASSERT_EQ(initial_world->GetState()->GetNodeCount(), 2u);
    auto cached_mat = dynamic_pointer_cast<PBRMaterial3D>(ResourceCache::GetRef(mat_path));
    ASSERT_TRUE(cached_mat.IsValid());
    EXPECT_FLOAT_EQ(cached_mat->GetRoughness(), 0.2f);

    // Also test a fresh parent scene referencing an unsupported legacy v2 .jres dependency.
    const std::string bad_mat_path = "res://p02_nested_legacy_v2_mat.jres";
    const std::string parent_with_bad_mat_path = "res://p02_parent_with_legacy_v2_mat.jscn";
    {
        std::ofstream out(project_settings.GlobalizePath(bad_mat_path), std::ios::binary | std::ios::trunc);
        out << R"({
    "__VERSION__": 2,
    "__META_TYPE__": "RESOURCE",
    "__TYPE__": "PBRMaterial3D",
    "__EXT_RESOURCES__": [],
    "__RESOURCE__": {"roughness": 0.8}
})";
    }
    {
        std::ofstream out(project_settings.GlobalizePath(parent_with_bad_mat_path), std::ios::binary | std::ios::trunc);
        out << R"JSON({
    "__VERSION__": 3,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [
        {"__ID__": "1_mat", "__PATH__": "res://p02_nested_legacy_v2_mat.jres", "__TYPE__": "PBRMaterial3D"}
    ],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {"type": "MeshInstance3D", "name": "Root", "parent": -1, "properties": {"material": "ExtResource(1_mat)"}}
    ]
})JSON";
    }
    EXPECT_FALSE(ResourceLoader::Load(
            parent_with_bad_mat_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse).IsValid());
    EXPECT_FALSE(ResourceCache::GetRef(parent_with_bad_mat_path).IsValid());
    EXPECT_FALSE(ResourceCache::GetRef(bad_mat_path).IsValid());
}

TEST_F(TestResourceFormatScene, scene_document_migration_pipeline_runs_steps_in_order_and_is_atomic_on_failure) {
    using namespace gobot;

    std::vector<std::string> execution_log;
    const std::vector<SceneDocumentMigrationStep> steps = {
            {
                    3,
                    4,
                    [&execution_log](Json& doc, SceneDocumentKind kind, const std::string&, std::string*) {
                        execution_log.push_back(kind == SceneDocumentKind::Scene ? "3->4:scene" : "3->4:resource");
                        doc["migrated_v4"] = true;
                        return true;
                    }
            },
            {
                    4,
                    5,
                    [&execution_log](Json& doc, SceneDocumentKind kind, const std::string&, std::string*) {
                        execution_log.push_back(kind == SceneDocumentKind::Scene ? "4->5:scene" : "4->5:resource");
                        doc["migrated_v5"] = doc.value("migrated_v4", false);
                        return true;
                    }
            }
    };

    // Multi-step scene migration.
    Json scene_doc = {
            {"__VERSION__", 3},
            {"__META_TYPE__", "SCENE"},
            {"__TYPE__", "PackedScene"},
            {"__NODES__", Json::array()}
    };
    const SceneDocumentMigrationResult scene_result =
            MigrateSceneDocumentWithSteps(scene_doc, "res://mock.jscn", 3, 5, steps);
    ASSERT_TRUE(scene_result.ok) << scene_result.error;
    EXPECT_TRUE(scene_result.migrated);
    EXPECT_EQ(scene_result.source_version, 3);
    EXPECT_EQ(scene_result.target_version, 5);
    EXPECT_EQ(scene_result.kind, SceneDocumentKind::Scene);
    EXPECT_EQ(scene_doc["__VERSION__"], 5);
    EXPECT_TRUE(scene_doc["migrated_v4"].get<bool>());
    EXPECT_TRUE(scene_doc["migrated_v5"].get<bool>());
    EXPECT_EQ(execution_log, (std::vector<std::string>{"3->4:scene", "4->5:scene"}));

    // Multi-step resource (.jres) migration.
    execution_log.clear();
    Json resource_doc = {
            {"__VERSION__", 3},
            {"__META_TYPE__", "RESOURCE"},
            {"__TYPE__", "PBRMaterial3D"},
            {"__RESOURCE__", Json::object()}
    };
    const SceneDocumentMigrationResult res_result =
            MigrateSceneDocumentWithSteps(resource_doc, "res://mock.jres", 3, 5, steps);
    ASSERT_TRUE(res_result.ok) << res_result.error;
    EXPECT_TRUE(res_result.migrated);
    EXPECT_EQ(res_result.kind, SceneDocumentKind::Resource);
    EXPECT_EQ(resource_doc["__VERSION__"], 5);
    EXPECT_EQ(execution_log, (std::vector<std::string>{"3->4:resource", "4->5:resource"}));

    // Step failure must leave caller's document completely unchanged.
    const std::vector<SceneDocumentMigrationStep> failing_steps = {
            steps[0],
            {
                    4,
                    5,
                    [](Json& doc, SceneDocumentKind, const std::string&, std::string* error) {
                        doc["partial_mutation"] = true;
                        if (error != nullptr) {
                            *error = "simulated schema error";
                        }
                        return false;
                    }
            }
    };
    Json intact_doc = {
            {"__VERSION__", 3},
            {"__META_TYPE__", "SCENE"},
            {"__TYPE__", "PackedScene"}
    };
    const Json original_snapshot = intact_doc;
    const SceneDocumentMigrationResult failed_result =
            MigrateSceneDocumentWithSteps(intact_doc, "res://fail.jscn", 3, 5, failing_steps);
    EXPECT_FALSE(failed_result.ok);
    EXPECT_NE(failed_result.error.find("simulated schema error"), std::string::npos);
    EXPECT_EQ(intact_doc, original_snapshot);

    // Missing intermediate step must fail without mutating caller's document.
    const std::vector<SceneDocumentMigrationStep> incomplete_steps = {steps[0]};
    const SceneDocumentMigrationResult missing_step_result =
            MigrateSceneDocumentWithSteps(intact_doc, "res://missing.jscn", 3, 5, incomplete_steps);
    EXPECT_FALSE(missing_step_result.ok);
    EXPECT_EQ(intact_doc, original_snapshot);
}

TEST_F(TestResourceFormatScene, p11_v3_saver_rejects_scene_with_overrides_and_preserves_existing_file) {
    using namespace gobot;

    // 1. Save a valid v3 source robot/joint asset.
    const std::string asset_path = "res://p11_v3_reject_asset.jscn";
    auto* source = Object::New<Joint3D>();
    source->SetName("Root");
    source->SetDriveStiffness(100.0);
    auto* knee = Object::New<Joint3D>();
    knee->SetName("Knee");
    knee->SetDriveStiffness(80.0);
    source->AddChild(knee);

    auto asset = MakeRef<PackedScene>();
    ASSERT_TRUE(asset->Pack(source));
    Object::Delete(source);
    asset->SetPath(asset_path, true);
    ASSERT_TRUE(ResourceSaver::Save(asset, asset_path));

    // 2. Save an initial valid v3 world scene without overrides so we can verify preservation on disk.
    const std::string world_path = "res://p11_v3_reject_world.jscn";
    const std::string world_disk_path = project_settings.GlobalizePath(world_path);
    {
        auto* clean_instance = asset->Instantiate();
        ASSERT_NE(clean_instance, nullptr);
        clean_instance->SetSceneInstance(asset);
        auto clean_world = MakeRef<PackedScene>();
        ASSERT_TRUE(clean_world->Pack(clean_instance));
        Object::Delete(clean_instance);
        ASSERT_TRUE(ResourceSaver::Save(clean_world, world_path));
    }
    const auto read_raw_file = [](const std::string& disk_path) {
        std::ifstream input(disk_path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
    };
    const std::string original_world_bytes = read_raw_file(world_disk_path);
    ASSERT_FALSE(original_world_bytes.empty());

    // 3. Author root "." and descendant overrides; v3 saver must refuse lossy save and keep existing file.
    auto* overridden_instance = asset->Instantiate();
    ASSERT_NE(overridden_instance, nullptr);
    overridden_instance->SetSceneInstance(asset);
    ASSERT_TRUE(overridden_instance->SetPropertyOverride(NodePath("."), "drive_stiffness", 60.0));
    ASSERT_TRUE(overridden_instance->SetPropertyOverride(NodePath("Knee"), "drive_stiffness", 50.0));

    auto world_with_both = MakeRef<PackedScene>();
    ASSERT_TRUE(world_with_both->Pack(overridden_instance, PackedScene::PackMode::Authoring));
    ASSERT_EQ(world_with_both->GetState()->GetNodeData(0)->overrides.size(), 2u);

    EXPECT_FALSE(ResourceSaver::Save(world_with_both, world_path));
    EXPECT_EQ(read_raw_file(world_disk_path), original_world_bytes);

    const std::string never_created_path = "res://p11_v3_reject_never_created.jscn";
    const std::string never_created_disk_path = project_settings.GlobalizePath(never_created_path);
    std::filesystem::remove(never_created_disk_path);
    EXPECT_FALSE(ResourceSaver::Save(world_with_both, never_created_path));
    EXPECT_FALSE(std::filesystem::exists(never_created_disk_path));

    // Root-only override is also rejected in v3.
    ASSERT_TRUE(overridden_instance->ClearPropertyOverride(NodePath("Knee"), "drive_stiffness"));
    auto world_with_root_only = MakeRef<PackedScene>();
    ASSERT_TRUE(world_with_root_only->Pack(overridden_instance, PackedScene::PackMode::Authoring));
    EXPECT_FALSE(ResourceSaver::Save(world_with_root_only, world_path));
    EXPECT_EQ(read_raw_file(world_disk_path), original_world_bytes);

    // Descendant-only override is also rejected in v3.
    ASSERT_TRUE(overridden_instance->ClearPropertyOverride(NodePath("."), "drive_stiffness"));
    ASSERT_TRUE(overridden_instance->SetPropertyOverride(NodePath("Knee"), "drive_stiffness", 50.0));
    auto world_with_descendant_only = MakeRef<PackedScene>();
    ASSERT_TRUE(world_with_descendant_only->Pack(overridden_instance, PackedScene::PackMode::Authoring));
    EXPECT_FALSE(ResourceSaver::Save(world_with_descendant_only, world_path));
    EXPECT_EQ(read_raw_file(world_disk_path), original_world_bytes);

    // 4. ExpandInstances bakes overrides into regular node properties and saves cleanly in v3.
    ASSERT_TRUE(overridden_instance->SetPropertyOverride(NodePath("."), "drive_stiffness", 60.0));
    auto expanded_world = MakeRef<PackedScene>();
    ASSERT_TRUE(expanded_world->Pack(overridden_instance, PackedScene::PackMode::ExpandInstances));
    Object::Delete(overridden_instance);

    const std::string expanded_path = "res://p11_v3_expanded_world.jscn";
    ASSERT_TRUE(ResourceSaver::Save(expanded_world, expanded_path));
    auto loaded_expanded = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(expanded_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(loaded_expanded.IsValid());
    Node* restored_expanded = loaded_expanded->Instantiate();
    ASSERT_NE(restored_expanded, nullptr);
    EXPECT_DOUBLE_EQ(restored_expanded->Get("drive_stiffness").convert<double>(), 60.0);
    Node* restored_knee = restored_expanded->GetNodeOrNull(NodePath("Knee"));
    ASSERT_NE(restored_knee, nullptr);
    EXPECT_DOUBLE_EQ(restored_knee->Get("drive_stiffness").convert<double>(), 50.0);
    Object::Delete(restored_expanded);
}
